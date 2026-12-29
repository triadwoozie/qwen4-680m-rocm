#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MoeRsStats {
    uint64_t hits;
    uint64_t misses;
    uint64_t prefill_admissions;
    uint64_t decode_promotions;
    uint64_t evictions;
    uint64_t thermal_skips;
} MoeRsStats;

void * moe_rs_init(size_t n_layers, size_t n_experts, size_t n_slots, int32_t thermal_cutoff_c);
int    moe_rs_plan(void * ctx, uint32_t layer, const uint32_t * expert_ids, size_t n_experts,
                   uint8_t is_prefill, uint32_t * out_slots, uint8_t * out_need_load);
void   moe_rs_stats(void * ctx, MoeRsStats * out);
void   moe_rs_free(void * ctx);

#ifdef __cplusplus
}
#endif
