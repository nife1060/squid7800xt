// Comptime-verified Muse Glimmer 1.5 (30B Dense) & DFlash-2 architectural constants.
// Mirrors refs/muse_glimmer/modeling_muse_glimmer.py and models/muse-glimmer-1.5-nvfp4/config.json.

const tiger = @import("tiger.zig");

// Text Decoder Backbone (52 dense layers)
pub const hidden_dim: u32 = 6656;
pub const intermediate_dim: u32 = 19968;
pub const layer_count: u32 = 52;
pub const global_interval: u32 = 4; // [SWA, SWA, SWA, Global] repeating -> global at 3, 7, ..., 51
pub const global_layer_count: u32 = 13;
pub const swa_layer_count: u32 = 39;
pub const sliding_window: u32 = 2048;

// Attention (32 Q heads, 2 KV heads, GQA 16:1, head_dim=128, gated attention)
pub const head_count: u32 = 32;
pub const kv_head_count: u32 = 2;
pub const head_dim: u32 = 128;
pub const gqa_ratio: u32 = head_count / kv_head_count; // 16
pub const q_dim: u32 = head_count * head_dim; // 4096
pub const kv_dim: u32 = kv_head_count * head_dim; // 256
// Concatenated Q+K+V+Gate projection: [q(4096), k(256), v(256), gate(4096)] = 8704
pub const qkvg_dim: u32 = q_dim + 2 * kv_dim + q_dim; // 8704
pub const qkvg_off_q: u32 = 0;
pub const qkvg_off_k: u32 = q_dim; // 4096
pub const qkvg_off_v: u32 = q_dim + kv_dim; // 4352
pub const qkvg_off_gate: u32 = q_dim + 2 * kv_dim; // 4608

// Concatenated SwiGLU MLP Gate+Up projection: [gate(19968), up(19968)] = 39936
pub const mlp_gu_dim: u32 = 2 * intermediate_dim; // 39936

// Vocabulary & Special Tokens
pub const vocab_size: u32 = 202_048;
pub const bos_token_id: i32 = 200_000; // <|begin_of_text|>
pub const eos_token_id: i32 = 200_001; // <|end_of_text|>
pub const eom_token_id: i32 = 200_007; // <|eom|>
pub const eot_token_id: i32 = 200_008; // <|eot|>
pub const pad_token_id: i32 = 200_018; // <|finetune_right_pad|>
pub const start_token_id: i32 = 200_022; // <|start|>
pub const message_token_id: i32 = 200_023; // <|message|>
pub const image_token_id: i32 = 200_092; // <|patch|>
pub const video_token_id: i32 = 200_091; // <|video|>
pub const dflash_mask_token_id: i32 = 201_818;

// Numerics (exact from config.json & modeling_muse_glimmer.py)
pub const rms_norm_eps: f32 = 1e-5;
pub const post_norm_eps: f32 = 1e-8;
pub const rope_theta: f32 = 500_000.0;
pub const qk_scale_factor: f32 = 3.87;
pub const inv_sqrt_head_dim: f32 = 0.08838834764831845; // 1 / sqrt(128)
pub const fused_attn_scale: f32 = qk_scale_factor * inv_sqrt_head_dim; // 0.3420629053632224
pub const output_multiplier: f32 = 0.19611613513818404; // 1 / sqrt(26)
pub const final_logit_softcapping: f32 = 20.0;

// Tiered 16K-chunk Global NVFP4 KV Cache (QAT-native unit global_scale = 1.0, block_size = 16)
// Per token per KV head: 128 elems -> 64 B FP4 data + 8 B FP8 E4M3 scales = 72 B (K) + 72 B (V) = 144 B
// Across 2 KV heads: 288 B/tok/layer; across 13 global layers: 3,744 B/tok (3.656 KiB/tok).
pub const kv_chunk_tokens: u32 = 16_384;
pub const kv_chunk_shift: u5 = 14;
pub const kv_max_chunks: u32 = 64; // up to 1,048,576 tokens!
pub const kv_nvfp4_data_bytes_per_head: u64 = head_dim / 2; // 64 B
pub const kv_nvfp4_scale_bytes_per_head: u64 = head_dim / 16; // 8 B
// Per 16K chunk for 1 global layer, 1 tensor (K or V):
//   data: [kv_head_count=2][16384][64] = 2,097,152 B (2 MiB)
//   scales: [kv_head_count=2][16384][8] = 262,144 B (256 KiB)
// Total per chunk per layer (K_data + K_scale + V_data + V_scale) = 4,718,592 B (4.5 MiB)
pub const kv_chunk_data_bytes: u64 = @as(u64, kv_head_count) * kv_chunk_tokens * kv_nvfp4_data_bytes_per_head; // 2 MiB
pub const kv_chunk_scale_bytes: u64 = @as(u64, kv_head_count) * kv_chunk_tokens * kv_nvfp4_scale_bytes_per_head; // 256 KiB
pub const kv_chunk_layer_total_bytes: u64 = 2 * (kv_chunk_data_bytes + kv_chunk_scale_bytes); // 4.5 MiB
pub const kv_chunk_off_k_data: u64 = 0;
pub const kv_chunk_off_k_scale: u64 = kv_chunk_data_bytes;
pub const kv_chunk_off_v_data: u64 = kv_chunk_off_k_scale + kv_chunk_scale_bytes;
pub const kv_chunk_off_v_scale: u64 = kv_chunk_off_v_data + kv_chunk_data_bytes;

// SWA-2048 BF16 KV Cache (39 sliding layers, exact BF16 as QAT-trained!)
// Ring capacity = 2048 + 64 = 2112 slots so B=16 speculative verify / B=64 prefill NEVER overwrites
// any live token inside the active 2048-token sliding window on rollback (100% bit-exact mtp=0/15 parity!).
// Per layer: K [2, 2112, 128] BF16 (1.031 MiB) + V [2, 2112, 128] BF16 (1.031 MiB) -> 80.4 MiB total.
pub const swa_ring_cap: u32 = sliding_window + 64; // 2112
pub const swa_kv_layer_half_bytes: u64 = @as(u64, kv_head_count) * swa_ring_cap * head_dim * 2; // 1,081,344 B

// DFlash-2 Drafter constants (meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)
pub const dflash_layer_count: u32 = 5;
pub const dflash_hidden_dim: u32 = 6656;
pub const dflash_intermediate_dim: u32 = 19968;
pub const dflash_head_count: u32 = 32;
pub const dflash_kv_head_count: u32 = 8;
pub const dflash_head_dim: u32 = 128;
pub const dflash_gqa_ratio: u32 = dflash_head_count / dflash_kv_head_count; // 4
pub const dflash_sliding_window: u32 = 2048;
pub const dflash_block_size: u32 = 16; // 1 anchor + 15 draft tokens
pub const dflash_draft_tokens: u32 = dflash_block_size - 1; // 15
pub const dflash_conv_kernel: u32 = 2;
pub const dflash_conv_group_size: u32 = 16;
pub const dflash_num_groups: u32 = dflash_hidden_dim / dflash_conv_group_size; // 416
pub const dflash_conv_proj_dim: u32 = 2 * dflash_conv_kernel * dflash_num_groups; // 1664
pub const dflash_selector_rank: u32 = 256;
pub const dflash_selector_top_k: u32 = 16;
pub const dflash_target_layers: [5]u32 = .{ 1, 13, 25, 37, 49 };

pub const vram_alignment_bytes: u64 = 256;

pub inline fn is_global_layer(layer_idx: u32) bool {
    tiger.assert(layer_idx < layer_count);
    return (layer_idx + 1) % global_interval == 0;
}

pub inline fn global_slot_of_layer(layer_idx: u32) u32 {
    tiger.assert(is_global_layer(layer_idx));
    return layer_idx / global_interval;
}

pub inline fn swa_slot_of_layer(layer_idx: u32) u32 {
    tiger.assert(!is_global_layer(layer_idx));
    return layer_idx - (layer_idx / global_interval);
}

pub inline fn dflash_tap_slot(layer_idx: u32) ?u32 {
    // target_layer_ids = [1, 13, 25, 37, 49] are HF hidden_states[id] = INPUT to layer `id`
    // (= post-FFN residual output of layer `id - 1`, matching llama_muse_glimmer.cpp t_layer_inp[il]!).
    inline for (dflash_target_layers, 0..) |tl, idx| {
        if (layer_idx + 1 == tl) return @intCast(idx);
    }
    return null;
}

comptime {
    if (hidden_dim % 256 != 0) @compileError("hidden_dim must be a multiple of 256");
    if (intermediate_dim % 256 != 0) @compileError("intermediate_dim must be a multiple of 256");
    if (qkvg_dim != 8704) @compileError("qkvg_dim must be 8704");
    if (kv_chunk_tokens != (@as(u32, 1) << kv_chunk_shift)) @compileError("kv_chunk_tokens power of two mismatch");
    if (kv_chunk_layer_total_bytes != 4_718_592) @compileError("kv_chunk_layer_total_bytes must be 4.5 MiB");
    if (dflash_conv_proj_dim != 1664) @compileError("dflash_conv_proj_dim must be 1664");
}
