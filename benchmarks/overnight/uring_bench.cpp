// Standalone raw Linux io_uring O_DIRECT vs 8-thread pread microbench (zero deps, no liburing)
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <fcntl.h>
#include <unistd.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

static int sys_io_uring_setup(unsigned entries, struct io_uring_params * p) {
    return (int)syscall(__NR_io_uring_setup, entries, p);
}
static int sys_io_uring_enter(int fd, unsigned to_submit, unsigned min_complete, unsigned flags) {
    return (int)syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, nullptr, 0);
}

struct UringReader {
    int ring_fd = -1;
    void * sq_ptr = nullptr;
    size_t sq_sz = 0;
    struct io_uring_sqe * sqes = nullptr;
    size_t sqe_sz = 0;
    unsigned * sq_head = nullptr;
    unsigned * sq_tail = nullptr;
    unsigned * sq_mask = nullptr;
    unsigned * sq_array = nullptr;
    unsigned * cq_head = nullptr;
    unsigned * cq_tail = nullptr;
    unsigned * cq_mask = nullptr;
    struct io_uring_cqe * cqes = nullptr;

    bool init(unsigned entries = 64) {
        struct io_uring_params p{};
        ring_fd = sys_io_uring_setup(entries, &p);
        if (ring_fd < 0) return false;
        sq_sz = p.sq_off.array + p.sq_entries * sizeof(unsigned);
        sq_ptr = mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQ_RING);
        if (sq_ptr == MAP_FAILED) { close(ring_fd); ring_fd = -1; return false; }
        sqe_sz = p.sq_entries * sizeof(struct io_uring_sqe);
        sqes = (struct io_uring_sqe *)mmap(nullptr, sqe_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQES);
        if (sqes == MAP_FAILED) { munmap(sq_ptr, sq_sz); close(ring_fd); ring_fd = -1; return false; }
        uint8_t * s = (uint8_t *)sq_ptr;
        sq_head = (unsigned *)(s + p.sq_off.head);
        sq_tail = (unsigned *)(s + p.sq_off.tail);
        sq_mask = (unsigned *)(s + p.sq_off.ring_mask);
        sq_array = (unsigned *)(s + p.sq_off.array);
        cq_head = (unsigned *)(s + p.cq_off.head);
        cq_tail = (unsigned *)(s + p.cq_off.tail);
        cq_mask = (unsigned *)(s + p.cq_off.ring_mask);
        cqes = (struct io_uring_cqe *)(s + p.cq_off.cqes);
        return true;
    }

    ~UringReader() {
        if (sqes && sqes != MAP_FAILED) munmap(sqes, sqe_sz);
        if (sq_ptr && sq_ptr != MAP_FAILED) munmap(sq_ptr, sq_sz);
        if (ring_fd >= 0) close(ring_fd);
    }

    bool read_batch(int fd, const std::vector<uint64_t> & offs, uint8_t * base, size_t chunk, size_t qd = 32) {
        size_t i = 0, inflight = 0, done = 0;
        const size_t n = offs.size();
        while (done < n) {
            unsigned submitted = 0;
            unsigned tail = *sq_tail;
            while (i < n && inflight < qd) {
                unsigned idx = tail & *sq_mask;
                struct io_uring_sqe & sqe = sqes[idx];
                memset(&sqe, 0, sizeof(sqe));
                sqe.opcode = IORING_OP_READ;
                sqe.fd = fd;
                sqe.off = offs[i];
                sqe.addr = (uint64_t)(base + (i % qd) * chunk);
                sqe.len = (unsigned)chunk;
                sqe.user_data = i;
                sq_array[idx] = idx;
                tail++;
                i++;
                inflight++;
                submitted++;
            }
            if (submitted) {
                std::atomic_thread_fence(std::memory_order_release);
                *sq_tail = tail;
            }
            unsigned wait_n = (i == n) ? (unsigned)inflight : 1;
            if (sys_io_uring_enter(ring_fd, submitted, wait_n, IORING_ENTER_GETEVENTS) < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            unsigned head = *cq_head;
            std::atomic_thread_fence(std::memory_order_acquire);
            while (head != *cq_tail) {
                struct io_uring_cqe & cqe = cqes[head & *cq_mask];
                if (cqe.res != (int)chunk) return false;
                head++;
                inflight--;
                done++;
            }
            *cq_head = head;
        }
        return true;
    }
};

static double sec_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

int main(int argc, char ** argv) {
    const char * path = argc > 1 ? argv[1] : "/models/qwen4/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf";
    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd < 0) { perror("open"); return 1; }

    // 512 scattered 256 KiB reads = 128 MiB across the expert region (348 MB..10 GB)
    const size_t CHUNK = 256 * 1024;
    const size_t COUNT = 512;
    const size_t QD = 32;
    std::vector<uint64_t> offs(COUNT);
    for (size_t i = 0; i < COUNT; ++i) {
        offs[i] = (350ull * 1024 * 1024) + ((i * 197ull) % 24000) * CHUNK;
    }

    uint8_t * buf = nullptr;
    if (posix_memalign((void **)&buf, 4096, QD * CHUNK) != 0) return 1;

    // 1. 8-thread pread pool
    std::atomic<size_t> next{0};
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> ths;
    for (int t = 0; t < 8; ++t) {
        ths.emplace_back([&] {
            for (;;) {
                size_t i = next.fetch_add(1);
                if (i >= COUNT) break;
                uint8_t * dst = buf + (i % QD) * CHUNK;
                if (pread(fd, dst, CHUNK, (off_t)offs[i]) != (ssize_t)CHUNK) { perror("pread"); exit(1); }
            }
        });
    }
    for (auto & th : ths) th.join();
    double dt_pread = sec_since(t0);
    printf("8-thread pread (512 x 256K scattered):  %5.2f GB/s (%.1f ms)\n",
           (double)COUNT * CHUNK / dt_pread / 1e9, dt_pread * 1000.0);

    // 2. Raw io_uring (QD=32, 0 worker threads, shifted offsets)
    std::vector<uint64_t> offs2(COUNT);
    for (size_t i = 0; i < COUNT; ++i) {
        offs2[i] = (400ull * 1024 * 1024) + ((i * 211ull) % 24000) * CHUNK;
    }
    UringReader ur;
    if (!ur.init(64)) { perror("io_uring_setup"); return 1; }
    t0 = std::chrono::steady_clock::now();
    if (!ur.read_batch(fd, offs2, buf, CHUNK, QD)) { perror("read_batch"); return 1; }
    double dt_ur = sec_since(t0);
    printf("io_uring QD=32 (512 x 256K scattered):  %5.2f GB/s (%.1f ms, 0 threads!)\n",
           (double)COUNT * CHUNK / dt_ur / 1e9, dt_ur * 1000.0);

    free(buf);
    close(fd);
    return 0;
}
