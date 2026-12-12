// Comptime-verified Qwen4-35B-A3B & DFlash2 architectural constants.
// Mirrors refs/qwen4/modeling_qwen4_moe.py and models/qwen4-35b-a3b-nvfp4/config.json.

const tiger = @import("tiger.zig");

// Backbone dimensions
pub const hidden_dim: u32 = 2048;
pub const layer_count: u32 = 40;
pub const full_attention_interval: u32 = 4; // 30 GDN + 10 QSA layers (QSA at 3, 7, ..., 39)
pub const gdn_layer_count: u32 = 30;
pub const qsa_layer_count: u32 = 10;

// 4-stream Gated Hyper-Connections (hc_count=4, hc_lowrank=256)
pub const hc_count: u32 = 4;
pub const hc_dim: u32 = hc_count * hidden_dim; // 8192
pub const hc_lowrank: u32 = 256;

// Gated DeltaNet (linear_attention, 30 layers)
pub const gdn_k_heads: u32 = 16;
pub const gdn_v_heads: u32 = 32;
pub const gdn_k_dim: u32 = 128;
pub const gdn_v_dim: u32 = 128;
pub const gdn_key_width: u32 = gdn_k_heads * gdn_k_dim; // 2048
pub const gdn_val_width: u32 = gdn_v_heads * gdn_v_dim; // 4096
pub const gdn_conv_dim: u32 = 2 * gdn_key_width + gdn_val_width; // 8192
pub const gdn_qkvz_dim: u32 = gdn_conv_dim + gdn_val_width; // 12288 (concatenated in_proj_qkv + in_proj_z)
pub const gdn_ab_dim: u32 = 2 * gdn_v_heads; // 64 (concatenated in_proj_a + in_proj_b)
pub const gdn_conv_kernel: u32 = 4;
pub const gdn_v_per_k: u32 = gdn_v_heads / gdn_k_heads; // 2
pub const gdn_state_floats_per_layer: u64 = @as(u64, gdn_v_heads) * gdn_k_dim * gdn_v_dim; // 524,288 f32 = 2 MiB

// Qwen Sparse Attention (full_attention, 10 layers: 3, 7, ..., 39)
pub const head_count: u32 = 16;
pub const kv_head_count: u32 = 2;
pub const head_dim: u32 = 256;
pub const gqa_ratio: u32 = head_count / kv_head_count; // 8
pub const q_proj_out_dim: u32 = head_count * head_dim * 2; // 8192 (interleaved [q(256), gate(256)] per head)
pub const q_dim: u32 = head_count * head_dim; // 4096
pub const kv_dim: u32 = kv_head_count * head_dim; // 512
pub const rope_dim: u32 = 64; // partial_rotary_factor = 0.25 * 256
pub const rope_theta: f32 = 10_000_000.0;

// QSA Indexer
pub const idx_heads: u32 = 4;
pub const idx_kv_heads: u32 = 1;
pub const idx_head_dim: u32 = 128;
pub const idx_qk_out_dim: u32 = (idx_heads + idx_kv_heads) * idx_head_dim; // 640
pub const qsa_packed_dim: u32 = q_proj_out_dim + 2 * kv_dim + idx_qk_out_dim; // 9856 (q + k + v + idx_qk)
pub const idx_compress_ratio: u32 = 4;
pub const idx_token_budget: u32 = 2048;
pub const idx_block_budget: u32 = idx_token_budget / idx_compress_ratio; // 512

// Layer-1 PLE / Engram (ple_layer_ids = [2] -> 0-indexed layer 1)
pub const ple_layer_idx: u32 = 1;
pub const ple_embed_dim: u32 = 2048;
pub const ple_ngram_size: u32 = 3; // bigrams + trigrams
pub const ple_heads_per_ngram: u32 = 8;
pub const ple_num_heads: u32 = (ple_ngram_size - 1) * ple_heads_per_ngram; // 16
pub const ple_head_dim: u32 = ple_embed_dim / ple_num_heads; // 128 bytes/head in FP8
pub const ple_conv_kernel: u32 = 4;
pub const ple_conv_dilation: u32 = ple_ngram_size; // 3
pub const ple_conv_state_len: u32 = (ple_conv_kernel - 1) * ple_conv_dilation; // 9
pub const ple_ngram_shards: u32 = 128;

// Mixture-of-Experts (40 layers)
pub const expert_count: u32 = 256;
pub const top_k_experts: u32 = 8;
pub const moe_intermediate_dim: u32 = 512;
pub const shared_intermediate_dim: u32 = 512;

// Vocabulary & special tokens
pub const vocab_size: u32 = 248_320;
pub const base_vocab_size: u32 = 248_044;
pub const pad_token_id: i32 = 248_044; // <|endoftext|> (also PLE EOS boundary!)
pub const im_start_token_id: i32 = 248_045; // <|im_start|>
pub const eos_token_id: i32 = 248_046; // <|im_end|>
pub const vision_start_token_id: i32 = 248_053; // <|vision_start|>
pub const vision_end_token_id: i32 = 248_054; // <|vision_end|>
pub const image_pad_token_id: i32 = 248_056; // <|image_pad|>
pub const video_pad_token_id: i32 = 248_057; // <|video_pad|>
pub const tool_call_open_id: i32 = 248_058;
pub const tool_call_close_id: i32 = 248_059;
pub const think_open_id: i32 = 248_068;
pub const think_close_id: i32 = 248_069;
pub const dflash_mask_token_id: i32 = 248_077; // <|MASK|>

// Vision Encoder (Qwen4MoeVisionModel — 27-layer ViT + 2x2 Spatial Merger)
pub const vis_depth: u32 = 27;
pub const vis_hidden_dim: u32 = 1152;
pub const vis_intermediate_dim: u32 = 4304;
pub const vis_num_heads: u32 = 16;
pub const vis_head_dim: u32 = vis_hidden_dim / vis_num_heads; // 72
pub const vis_in_channels: u32 = 3;
pub const vis_patch_size: u32 = 16;
pub const vis_temporal_patch_size: u32 = 2;
pub const vis_spatial_merge_size: u32 = 2;
pub const vis_factor: u32 = vis_patch_size * vis_spatial_merge_size; // 32
pub const vis_patch_dim: u32 = vis_in_channels * vis_temporal_patch_size * vis_patch_size * vis_patch_size; // 1536
pub const vis_num_pos_embed: u32 = 2304;
pub const vis_grid_per_side: u32 = 48; // sqrt(2304)
pub const vis_merger_dim: u32 = vis_hidden_dim * vis_spatial_merge_size * vis_spatial_merge_size; // 4608
pub const vis_out_hidden_dim: u32 = hidden_dim; // 2048
pub const vis_rope_theta: f32 = 10_000.0;
pub const vis_min_pixels: u32 = 65_536; // 256 x 256 (64 merged LLM tokens)
pub const vis_max_pixels: u32 = 4_194_304; // up to 2048 x 2048 (4096 merged LLM tokens)

// Numerics
pub const rms_eps: f32 = 1e-6;
pub const inv_sqrt_head_dim: f32 = 0.0625; // 1 / sqrt(256)
pub const inv_sqrt_gdn_k_dim: f32 = 0.08838834764831845; // 1 / sqrt(128)
pub const inv_sqrt_hidden: f32 = 0.02209708691207961; // 1 / sqrt(2048)

// DFlash2 draft model constants (RadixArk/Qwen4-35B-A3B-Dflash2)
pub const dflash_layer_count: u32 = 5;
pub const dflash_intermediate_dim: u32 = 6144;
pub const dflash_head_count: u32 = 16;
pub const dflash_kv_head_count: u32 = 2;
pub const dflash_head_dim: u32 = 128;
pub const dflash_sliding_window: u32 = 2048;
pub const dflash_block_size: u32 = 8;
pub const dflash_conv_kernel: u32 = 2;
pub const dflash_conv_group_size: u32 = 16;
pub const dflash_selector_rank: u32 = 256;
pub const dflash_selector_top_k: u32 = 16;
pub const dflash_target_layers: [5]u32 = .{ 19, 23, 27, 31, 35 };

// Expert byte sizes (NVFP4, 256-byte aligned per expert for LRU cache slots!)
pub const vram_alignment_bytes: u64 = 256;
// w13 per expert: [2 * 512 = 1024 rows, 2048 cols] -> data = 1024 * 1024 = 1 MiB, scales = 1024 * 128 = 128 KiB
pub const expert_w13_data_bytes: u64 = @as(u64, 2 * moe_intermediate_dim) * (hidden_dim / 2); // 1,048,576 B
pub const expert_w13_scale_bytes: u64 = @as(u64, 2 * moe_intermediate_dim) * (hidden_dim / 16); // 131,072 B
// w2 per expert: [2048 rows, 512 cols] -> data = 2048 * 256 = 512 KiB, scales = 2048 * 32 = 64 KiB
pub const expert_w2_data_bytes: u64 = @as(u64, hidden_dim) * (moe_intermediate_dim / 2); // 524,288 B
pub const expert_w2_scale_bytes: u64 = @as(u64, hidden_dim) * (moe_intermediate_dim / 16); // 65,536 B
// Total packed slot size per expert (contiguous single-DMA blob: w13_data + w13_scales + w2_data + w2_scales!)
pub const expert_slot_bytes: u64 = expert_w13_data_bytes + expert_w13_scale_bytes + expert_w2_data_bytes + expert_w2_scale_bytes; // 1,769,472 B = 1.6875 MiB
pub const expert_off_w13_data: u64 = 0;
pub const expert_off_w13_scale: u64 = expert_w13_data_bytes;
pub const expert_off_w2_data: u64 = expert_off_w13_scale + expert_w13_scale_bytes;
pub const expert_off_w2_scale: u64 = expert_off_w2_data + expert_w2_data_bytes;

pub inline fn is_qsa_layer(layer_idx: u32) bool {
    tiger.assert(layer_idx < layer_count);
    return (layer_idx + 1) % full_attention_interval == 0;
}

pub inline fn qsa_slot_of_layer(layer_idx: u32) u32 {
    tiger.assert(is_qsa_layer(layer_idx));
    return layer_idx / full_attention_interval;
}

pub inline fn gdn_slot_of_layer(layer_idx: u32) u32 {
    tiger.assert(!is_qsa_layer(layer_idx));
    return layer_idx - (layer_idx / full_attention_interval);
}

comptime {
    if (hidden_dim % 256 != 0) @compileError("hidden_dim must be a multiple of 256");
    if (moe_intermediate_dim % 32 != 0) @compileError("moe_intermediate_dim must be a multiple of 32");
    if (gdn_conv_dim != 8192) @compileError("gdn_conv_dim must be 8192");
    if (q_proj_out_dim != 8192) @compileError("q_proj_out_dim must be 8192");
    if (expert_slot_bytes != 1_769_472) @compileError("expert_slot_bytes must be 1,769,472");
    if (expert_slot_bytes % vram_alignment_bytes != 0) @compileError("expert_slot_bytes must be 256B aligned");
    if (expert_off_w13_scale % vram_alignment_bytes != 0) @compileError("w13_scale offset must be 256B aligned");
    if (expert_off_w2_data % vram_alignment_bytes != 0) @compileError("w2_data offset must be 256B aligned");
    if (expert_off_w2_scale % vram_alignment_bytes != 0) @compileError("w2_scale offset must be 256B aligned");
    if (ple_head_dim != 128) @compileError("ple_head_dim must be 128");
}
