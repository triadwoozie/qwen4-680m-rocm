//! moe-cache-rs: zero-dep ClassLRU + scan-isolation eviction engine with C ABI.

use std::collections::VecDeque;

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct MoeRsStats {
    pub hits: u64,
    pub misses: u64,
    pub prefill_admissions: u64,
    pub decode_promotions: u64,
    pub evictions: u64,
    pub thermal_skips: u64,
}

/// ClassLRU with 4 frequency classes (0 = probation/prefill scan, 1..3 = hot decode).
pub struct MoeRsState {
    pub n_layers: usize,
    pub n_experts: usize,
    pub n_slots: usize,
    pub thermal_cutoff_c: i32,
    slot_map: Vec<u32>,          // [n_layers * n_experts] -> slot or u32::MAX
    slot_owner: Vec<u32>,        // packed (layer << 16) | expert, or u32::MAX
    slot_class: Vec<u8>,         // 0..=3
    queues: [VecDeque<u32>; 4],  // FIFO/LRU order (front = oldest victim)
    stats: MoeRsStats,
}

impl MoeRsState {
    pub fn new(n_layers: usize, n_experts: usize, n_slots: usize, thermal_cutoff_c: i32) -> Self {
        let mut q0 = VecDeque::with_capacity(n_slots);
        for s in 0..n_slots as u32 {
            q0.push_back(s);
        }
        Self {
            n_layers,
            n_experts,
            n_slots,
            thermal_cutoff_c,
            slot_map: vec![u32::MAX; n_layers * n_experts],
            slot_owner: vec![u32::MAX; n_slots],
            slot_class: vec![0; n_slots],
            queues: [q0, VecDeque::new(), VecDeque::new(), VecDeque::new()],
            stats: MoeRsStats::default(),
        }
    }

    fn key(layer: usize, expert: usize) -> u32 {
        ((layer as u32) << 16) | (expert as u32)
    }

    fn remove_from_queue(&mut self, slot: u32, cls: u8) {
        if let Some(pos) = self.queues[cls as usize].iter().position(|&s| s == slot) {
            self.queues[cls as usize].remove(pos);
        }
    }

    fn pick_victim(&mut self, pinned: &[u32]) -> u32 {
        for c in 0..4usize {
            if let Some(pos) = self.queues[c].iter().position(|s| !pinned.contains(s)) {
                return self.queues[c].remove(pos).unwrap();
            }
        }
        // Fallback if all slots pinned
        self.queues[0].pop_front().unwrap_or(0)
    }

    pub fn plan(
        &mut self,
        layer: usize,
        expert_ids: &[u32],
        is_prefill: bool,
        out_slots: &mut [u32],
        out_need_load: &mut [u8],
    ) {
        let mut pinned = Vec::with_capacity(expert_ids.len());
        for (i, &e) in expert_ids.iter().enumerate() {
            let e_idx = e as usize;
            let m_idx = layer * self.n_experts + e_idx;
            let cur = self.slot_map[m_idx];
            if cur != u32::MAX {
                self.stats.hits += 1;
                let cls = self.slot_class[cur as usize];
                self.remove_from_queue(cur, cls);
                let new_cls = if !is_prefill && cls < 3 {
                    self.stats.decode_promotions += 1;
                    cls + 1
                } else {
                    cls
                };
                self.slot_class[cur as usize] = new_cls;
                self.queues[new_cls as usize].push_back(cur);
                out_slots[i] = cur;
                out_need_load[i] = 0;
                pinned.push(cur);
            } else {
                self.stats.misses += 1;
                let victim = self.pick_victim(&pinned);
                let old_owner = self.slot_owner[victim as usize];
                if old_owner != u32::MAX {
                    let ol = (old_owner >> 16) as usize;
                    let oe = (old_owner & 0xffff) as usize;
                    self.slot_map[ol * self.n_experts + oe] = u32::MAX;
                    self.stats.evictions += 1;
                }
                let admit_cls = if is_prefill {
                    self.stats.prefill_admissions += 1;
                    0
                } else {
                    1
                };
                self.slot_owner[victim as usize] = Self::key(layer, e_idx);
                self.slot_class[victim as usize] = admit_cls;
                self.slot_map[m_idx] = victim;
                self.queues[admit_cls as usize].push_back(victim);
                out_slots[i] = victim;
                out_need_load[i] = 1;
                pinned.push(victim);
            }
        }
    }

    pub fn stats(&self) -> MoeRsStats {
        self.stats
    }
}

#[no_mangle]
pub extern "C" fn moe_rs_init(
    n_layers: usize,
    n_experts: usize,
    n_slots: usize,
    thermal_cutoff_c: i32,
) -> *mut MoeRsState {
    if n_layers == 0 || n_experts == 0 || n_slots == 0 {
        return std::ptr::null_mut();
    }
    Box::into_raw(Box::new(MoeRsState::new(n_layers, n_experts, n_slots, thermal_cutoff_c)))
}

#[no_mangle]
pub unsafe extern "C" fn moe_rs_plan(
    ctx: *mut MoeRsState,
    layer: u32,
    expert_ids: *const u32,
    n_experts: usize,
    is_prefill: u8,
    out_slots: *mut u32,
    out_need_load: *mut u8,
) -> i32 {
    if ctx.is_null() || expert_ids.is_null() || out_slots.is_null() || out_need_load.is_null() {
        return -1;
    }
    let state = &mut *ctx;
    let ids = std::slice::from_raw_parts(expert_ids, n_experts);
    let slots = std::slice::from_raw_parts_mut(out_slots, n_experts);
    let need = std::slice::from_raw_parts_mut(out_need_load, n_experts);
    state.plan(layer as usize, ids, is_prefill != 0, slots, need);
    0
}

#[no_mangle]
pub unsafe extern "C" fn moe_rs_stats(ctx: *mut MoeRsState, out: *mut MoeRsStats) {
    if !ctx.is_null() && !out.is_null() {
        *out = (*ctx).stats();
    }
}

#[no_mangle]
pub unsafe extern "C" fn moe_rs_free(ctx: *mut MoeRsState) {
    if !ctx.is_null() {
        drop(Box::from_raw(ctx));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scan_isolation_protects_hot_decode() {
        let mut st = MoeRsState::new(1, 16, 4, 80);
        let mut s = [0u32; 2];
        let mut n = [0u8; 2];
        // Admit hot decode experts 0, 1 and hit them again to promote to class 2
        st.plan(0, &[0, 1], false, &mut s, &mut n);
        assert_eq!(n, [1, 1]);
        st.plan(0, &[0, 1], false, &mut s, &mut n);
        assert_eq!(n, [0, 0]);
        // Prefill scan of 2, 3, 4, 5 should churn class 0 without evicting 0 or 1
        st.plan(0, &[2, 3], true, &mut s, &mut n);
        st.plan(0, &[4, 5], true, &mut s, &mut n);
        // Decode experts 0, 1 must STILL be hits!
        st.plan(0, &[0, 1], false, &mut s, &mut n);
        assert_eq!(n, [0, 0], "hot decode experts were evicted by prefill scan!");
        assert_eq!(st.stats().prefill_admissions, 4);
    }

    #[test]
    fn c_abi_smoke() {
        let ctx = moe_rs_init(2, 8, 4, 80);
        assert!(!ctx.is_null());
        let ids = [1u32, 3];
        let mut slots = [0u32; 2];
        let mut need = [0u8; 2];
        unsafe {
            assert_eq!(moe_rs_plan(ctx, 0, ids.as_ptr(), 2, 0, slots.as_mut_ptr(), need.as_mut_ptr()), 0);
            assert_eq!(need, [1, 1]);
            assert_eq!(moe_rs_plan(ctx, 0, ids.as_ptr(), 2, 0, slots.as_mut_ptr(), need.as_mut_ptr()), 0);
            assert_eq!(need, [0, 0]);
            let mut stats = MoeRsStats::default();
            moe_rs_stats(ctx, &mut stats);
            assert_eq!(stats.hits, 2);
            assert_eq!(stats.misses, 2);
            moe_rs_free(ctx);
        }
    }
}
