#define FEW_ARGS uint8_t* control_raw, \
    uint64_t* dev_comp, \
    int64_t* dir_meta, \
    int32_t* vram_slot, \
    int32_t* ram_slot, \
    int32_t* inflight_slot, \
    int32_t* inflight_is_bypass, \
    int32_t* inflight_comp, \
    uint64_t* inflight_cookie, \
    int32_t* ram_inflight_slot, \
    int32_t* ram_inflight_comp, \
    uint64_t* ram_inflight_cookie, \
    int32_t* admit_score, \
    int32_t* vram_owner, \
    uint64_t* vram_last_use, \
    uint64_t* vram_pin_step, \
    int32_t* vram_slot_comp, \
    uint64_t* vram_slot_cookie, \
    int32_t* ram_owner, \
    uint64_t* ram_last_use, \
    int32_t* ram_slot_comp, \
    uint64_t* ram_slot_cookie, \
    uint8_t* vram_slot_n_cmds, \
    uint8_t* ram_slot_n_cmds, \
    uint8_t* inflight_n_cmds, \
    uint8_t* ram_inflight_n_cmds, \
    uint8_t* ram_slot_format, \
    uint8_t* vram_slot_needs_unpack, \
    uint64_t* comp_slot_expected, \
    const int32_t* route_ids, \
    const float* route_weights, \
    const int32_t* num_valid_tokens_ptr, \
    int32_t* out_local_ids, \
    float* out_weights, \
    int32_t* active_count_out, \
    int32_t* active_expert_ids, \
    int32_t* gather_src_slots, \
    int32_t* wait_comp_slots, \
    uint64_t* wait_cookies, \
    uint8_t* wait_n_cmds, \
    int layer, \
    int E, \
    int T_cap, \
    int top_k, \
    int S_active, \
    int tile_start, \
    int tile_end, \
    int wait_inline, \
    CanonicalAtomConfig atom_cfg, \
    const int64_t* vram_slot_byte_off, \
    const int64_t* ram_slot_byte_off, \
    const int32_t* expert_rate_all, \
    const int64_t* rate_bytes, \
    int num_rates, \
    int direct_p8_mode
