#include <hip/hip_runtime.h>
#include <fcntl.h>
#include <unistd.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define HIP_CHECK(x) do { \
    hipError_t e = (x); \
    if (e != hipSuccess) { \
        fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(e)); \
        return 1; \
    } \
} while (0)

__global__ void sum_u4(const uint4 * __restrict__ data, size_t n, uint64_t * out) {
    uint64_t local = 0;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        uint4 v = data[i];
        local += (uint64_t)v.x + v.y + v.z + v.w;
    }
    atomicAdd((unsigned long long *)out, (unsigned long long)local);
}

static double sec_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

int main(int argc, char ** argv) {
    const char * path = argc > 1 ? argv[1] : "/models/qwen4/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf";
    const size_t N = 128ull * 1024 * 1024;
    const size_t CHUNK = 2ull * 1024 * 1024;
    const size_t NU4 = N / sizeof(uint4);
    const int BLOCK = 256, GRID = 256;
    const int ITERS = 10;

    // 1. hipMalloc device buffer
    uint4 * d_buf = nullptr;
    uint64_t * d_out = nullptr;
    HIP_CHECK(hipMalloc(&d_buf, N));
    HIP_CHECK(hipMalloc(&d_out, sizeof(uint64_t)));
    HIP_CHECK(hipMemset(d_buf, 1, N));
    HIP_CHECK(hipDeviceSynchronize());

    auto t0 = std::chrono::steady_clock::now();
    uint64_t h_sum = 0;
    for (int it = 0; it < ITERS; ++it) {
        HIP_CHECK(hipMemset(d_out, 0, sizeof(uint64_t)));
        sum_u4<<<GRID, BLOCK>>>(d_buf, NU4, d_out);
        HIP_CHECK(hipMemcpy(&h_sum, d_out, sizeof(uint64_t), hipMemcpyDeviceToHost));
    }
    double dt_dev = sec_since(t0);
    printf("(a) hipMalloc GPU read:          %6.2f GB/s (sum=%llu)\n",
           (double)N * ITERS / dt_dev / 1e9, (unsigned long long)h_sum);

    // 2. hipHostMallocMapped host-mapped GTT buffer
    uint4 * h_map = nullptr;
    uint4 * d_map = nullptr;
    HIP_CHECK(hipHostMalloc(&h_map, N, hipHostMallocMapped));
    HIP_CHECK(hipHostGetDevicePointer((void **)&d_map, h_map, 0));
    std::memset(h_map, 1, N);
    HIP_CHECK(hipDeviceSynchronize());

    t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < ITERS; ++it) {
        HIP_CHECK(hipMemset(d_out, 0, sizeof(uint64_t)));
        sum_u4<<<GRID, BLOCK>>>(d_map, NU4, d_out);
        HIP_CHECK(hipMemcpy(&h_sum, d_out, sizeof(uint64_t), hipMemcpyDeviceToHost));
    }
    double dt_map = sec_since(t0);
    printf("(b) hipHostMallocMapped GPU rd:  %6.2f GB/s (sum=%llu)\n",
           (double)N * ITERS / dt_map / 1e9, (unsigned long long)h_sum);

    // 3. O_DIRECT pread: staging+hipMemcpy vs direct into hipHostMallocMapped
    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd < 0) { perror("open O_DIRECT"); return 1; }
    void * stage = nullptr;
    if (posix_memalign(&stage, 4096, CHUNK) != 0) { perror("posix_memalign"); return 1; }

    t0 = std::chrono::steady_clock::now();
    for (size_t off = 0; off < N; off += CHUNK) {
        size_t done = 0;
        while (done < CHUNK) {
            ssize_t r = pread(fd, (uint8_t *)stage + done, CHUNK - done, (off_t)(off + done));
            if (r <= 0) { perror("pread stage"); return 1; }
            done += (size_t)r;
        }
        HIP_CHECK(hipMemcpy((uint8_t *)d_buf + off, stage, CHUNK, hipMemcpyHostToDevice));
    }
    HIP_CHECK(hipDeviceSynchronize());
    double dt_stage = sec_since(t0);
    printf("(c1) O_DIRECT -> stage + H2D:    %6.2f GB/s (%.1f ms for 128 MiB)\n",
           (double)N / dt_stage / 1e9, dt_stage * 1000.0);

    // Direct zero-copy into hipHostMallocMapped (use offset 128 MiB to reduce cache hit bias)
    const size_t OFF2 = 128ull * 1024 * 1024;
    if (((uintptr_t)h_map & 4095) != 0) {
        fprintf(stderr, "h_map not 4096-aligned!\n");
        return 1;
    }
    t0 = std::chrono::steady_clock::now();
    for (size_t off = 0; off < N; off += CHUNK) {
        size_t done = 0;
        while (done < CHUNK) {
            ssize_t r = pread(fd, (uint8_t *)h_map + off + done, CHUNK - done, (off_t)(OFF2 + off + done));
            if (r <= 0) { perror("pread zc"); return 1; }
            done += (size_t)r;
        }
    }
    double dt_zc = sec_since(t0);
    printf("(c2) O_DIRECT -> hipHostMalloc:  %6.2f GB/s (%.1f ms for 128 MiB, zero-copy!)\n",
           (double)N / dt_zc / 1e9, dt_zc * 1000.0);

    close(fd);
    free(stage);
    HIP_CHECK(hipHostFree(h_map));
    HIP_CHECK(hipFree(d_buf));
    HIP_CHECK(hipFree(d_out));
    return 0;
}
