// TigerStyle Qwen4-35B-A3B Vulkan 1.4 Inference Engine for AMD Radeon RX 7800 XT.
// Pre-records reusable VkCommandBuffers for B=1 (decode) and B=8 (batched prefill),
// feeding Layer-1 PLE n-grams from mmap'd SSD shards 1..5 and dynamically promoting
// hot MoE experts into the VRAM LRU cache between steps!

const std = @import("std");
const constants = @import("constants.zig");
const engine_mod = @import("engine.zig");
const kernels = @import("kernels.zig");
const q4c = @import("qwen4_constants.zig");
const q4df = @import("qwen4_dflash.zig");
const q4t = @import("qwen4_tokenizer.zig");
const q4v = @import("qwen4_vision.zig");
const q4w = @import("qwen4_weights.zig");
const tokenizer_mod = @import("tokenizer.zig");
const tiger = @import("tiger.zig");
const vk = @import("vulkan.zig");
const vram_arena = @import("vram_arena.zig");
const weights_mod = @import("weights.zig");

const spv_linear_nvfp4 align(4) = @embedFile("spv_linear_nvfp4");
const spv_linear_fp8 align(4) = @embedFile("spv_linear_fp8");
const spv_linear_i8 align(4) = @embedFile("spv_linear_i8");
const spv_linear_bf16 align(4) = @embedFile("spv_linear_bf16");
const spv_linear_wmma_nvfp4 align(4) = @embedFile("spv_linear_wmma_nvfp4");
const spv_linear_wmma_fp8 align(4) = @embedFile("spv_linear_wmma_fp8");
const spv_linear_wmma_i8 align(4) = @embedFile("spv_linear_wmma_i8");
const spv_linear_wmma_i8_128 align(4) = @embedFile("spv_linear_wmma_i8_128");
const spv_moe_up align(4) = @embedFile("spv_moe_up");
const spv_moe_down align(4) = @embedFile("spv_moe_down");
const spv_qwen4_moe_up align(4) = @embedFile("spv_qwen4_moe_up");
const spv_qwen4_moe_down align(4) = @embedFile("spv_qwen4_moe_down");
const spv_lm_head_argmax align(4) = @embedFile("spv_lm_head_argmax");

const spv_qwen4_ops align(4) = @embedFile("spv_qwen4_ops");
const spv_qwen4_hc_up_mix align(4) = @embedFile("spv_qwen4_hc_up_mix");
const spv_qwen4_hc_up_mix_wmma align(4) = @embedFile("spv_qwen4_hc_up_mix_wmma");
const spv_qwen4_ple align(4) = @embedFile("spv_qwen4_ple");
const spv_qwen4_gdn align(4) = @embedFile("spv_qwen4_gdn");
const spv_qwen4_gdn_prep align(4) = @embedFile("spv_qwen4_gdn_prep");
const spv_qwen4_gdn_state_fast align(4) = @embedFile("spv_qwen4_gdn_state_fast");
const spv_qwen4_route_topk align(4) = @embedFile("spv_qwen4_route_topk");
const spv_qwen4_qsa_prep align(4) = @embedFile("spv_qwen4_qsa_prep");
const spv_qwen4_qsa_attn align(4) = @embedFile("spv_qwen4_qsa_attn");
const spv_qwen4_moe_prefill_b64 align(4) = @embedFile("spv_qwen4_moe_prefill_b64");
const spv_qwen4_moe_wmma align(4) = @embedFile("spv_qwen4_moe_wmma");
const spv_qwen4_spec_commit align(4) = @embedFile("spv_qwen4_spec_commit");

const Q4OpsPC = extern struct {
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64 = 0,
    B: u32,
    N: u32,
    mode: u32,
    pad: u32 = 0,
};

const Q4HcUpMixPC = extern struct {
    w_addr: u64,
    s_addr: u64,
    hc_mid_addr: u64,
    h_norm_h_addr: u64,
    sub_in_h_addr: u64,
    global_scale: f32,
    mode: u32 = 2, // matches constants.WeightKind: 0 = bf16, 1 = fp8, 2 = nvfp4, 3 = i8
    split_k: u32 = 1,
    total_B: u32 = 1,
};

const Q4PlePC = extern struct {
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    a6: u64,
    a7: u64,
    B: u32,
    mode: u32,
};

const Q4GdnPC = extern struct {
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    a6: u64,
    a7: u64,
    a8: u64,
    a9: u64 = 0,
    B: u32,
    mode: u32,
};

const Q4GdnFastPC = extern struct {
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64 = 0,
    B: u32,
    mode: u32,
};

const Q4SpecCommitPC = extern struct {
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    mode: u32,
    pad: u32 = 0,
};

const Q4RoutePC = extern struct {
    logits_addr: u64,
    out_ids_addr: u64,
    out_w_addr: u64,
    groups_addr: u64,
    vram_mask_addr: u64,
    B: u32,
    pad: u32 = 0,
};

const Q4QsaPrepPC = extern struct {
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    a6: u64,
    a7: u64,
    a8: u64,
    a9: u64,
    B: u32,
    cap: u32,
    mode: u32,
    kv_fmt: u32,
};

const Q4QsaAttnPC = extern struct {
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    a6: u64,
    B: u32,
    cap: u32,
    mode: u32,
    kv_fmt: u32,
    n_splits: u32 = 1,
    pad: u32 = 0,
};

const Q4MoeB64PC = extern struct {
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    mode: u32,
    n_tok: u32 = 0, // 0 => 64-token chunk; else super-chunk token count (multiple of 64)
};

const Q4MoeWmmaPC = extern struct {
    w_tab: u64,
    s_tab: u64,
    exp_sc: u64,
    x_addr: u64,
    table: u64,
    out_addr: u64,
    mode: u32,
    n_tok: u32,
    chunk0: u32 = 0,
    pad: u32 = 0,
};

const Qwen4ControlBlock = extern struct {
    pos: i32 = 0,
    n_accepted: i32 = 0,
    rope_delta: i32 = 0,
    mrope_active: u32 = 0,
    tokens: [64]i32 = @splat(0),
    out_tokens: [8]i32 = @splat(0),
    sample_inv_temp: f32 = 0.0,
    sample_seed: u32 = 42,
    vis_embed_base: u64 = 0,
    vis_slot: [64]i32 = @splat(-1),
    mrope_thw: [64][4]i32 = @splat(.{ 0, 0, 0, 0 }),
    mrope_blk_thw: [20][4]i32 = @splat(.{ 0, 0, 0, 0 }),
};

comptime {
    if (@offsetOf(Qwen4ControlBlock, "pos") != 0) @compileError("ctrl.pos offset");
    if (@offsetOf(Qwen4ControlBlock, "rope_delta") != 8) @compileError("ctrl.rope_delta offset");
    if (@offsetOf(Qwen4ControlBlock, "mrope_active") != 12) @compileError("ctrl.mrope_active offset");
    if (@offsetOf(Qwen4ControlBlock, "vis_embed_base") != 312) @compileError("ctrl.vis_embed_base offset");
    if (@offsetOf(Qwen4ControlBlock, "vis_slot") != 320) @compileError("ctrl.vis_slot offset");
    if (@offsetOf(Qwen4ControlBlock, "mrope_thw") != 576) @compileError("ctrl.mrope_thw offset");
    if (@offsetOf(Qwen4ControlBlock, "mrope_blk_thw") != 1600) @compileError("ctrl.mrope_blk_thw offset");
}

pub const ImageSpan = struct {
    grid_t: u32 = 1,
    grid_h: u32 = 0,
    grid_w: u32 = 0,
    n_merged: u32 = 0,
    content_hash: u64 = 0,
    embeds_f32: []const f32 = &.{},
};

pub const MultimodalInput = struct {
    images: []const ImageSpan = &.{},
};

const Qwen4Pipelines = struct {
    ctx: *const vk.Context = undefined,
    linear: kernels.SpecPipeSet = .{},
    linear_fp8: kernels.SpecPipeSet = .{},
    linear_i8: kernels.SpecPipeSet = .{},
    linear_bf16: kernels.PipePair = .{},
    linear_wmma: kernels.PipePair = .{},
    linear_wmma_fp8: kernels.PipePair = .{},
    linear_wmma_i8: kernels.PipePair = .{},
    linear_wmma_i8_128: kernels.PipePair = .{},
    moe_up: kernels.SpecPipeSet = .{},
    moe_down: kernels.SpecPipeSet = .{},
    moe_legacy: bool = false,
    lm_head: kernels.SpecPipeSet = .{},

    ops: kernels.PipePair = .{},
    hc_up_mix: kernels.SpecPipeSet = .{},
    hc_up_mix_wmma: kernels.PipePair = .{},
    ple: kernels.PipePair = .{},
    gdn: kernels.PipePair = .{},
    gdn_prep: kernels.PipePair = .{},
    gdn_state_fast: kernels.PipePair = .{},
    route_topk: kernels.PipePair = .{},
    qsa_prep: kernels.PipePair = .{},
    qsa_attn: kernels.PipePair = .{},
    moe_b64: kernels.PipePair = .{},
    moe_wmma: kernels.PipePair = .{},
    spec_commit: kernels.PipePair = .{},

    fn init(ctx: *const vk.Context) Qwen4Pipelines {
        const bs = [_]u32{ 1, 2, 4, 8 };
        const moe_tail = [_]u32{
            q4c.hidden_dim, // SPEC_HIDDEN = 2048
            q4c.moe_intermediate_dim, // SPEC_INTERMEDIATE = 512
            q4c.top_k_experts, // SPEC_TOP_K = 8
            0, // SPEC_SOFTCAP = 0 (standard SwiGLU)
            1, // SPEC_INDIRECT_TABLE = 1 (LRU address table + dual gate/up scales!)
        };
        const lm_tail = [_]u32{
            q4c.hidden_dim, // SPEC_HIDDEN = 2048
            0, // SPEC_USE_SOFTCAP = 0 (no logit softcap)
        };
        var leg_env: [8]u8 = undefined;
        const moe_legacy = tiger.GetEnvironmentVariableA("SQUID_MOE_LEGACY", &leg_env, leg_env.len) > 0 and leg_env[0] == '1';
        return .{
            .ctx = ctx,
            .linear = kernels.SpecPipeSet.create(ctx, @sizeOf(kernels.LinearPC), spv_linear_nvfp4, 64, &bs),
            .linear_fp8 = kernels.SpecPipeSet.create(ctx, @sizeOf(kernels.LinearPC), spv_linear_fp8, 64, &bs),
            .linear_i8 = kernels.SpecPipeSet.create(ctx, @sizeOf(kernels.LinearPC), spv_linear_i8, 64, &bs),
            .linear_bf16 = kernels.PipePair.create(ctx, @sizeOf(kernels.LinearBf16PC), spv_linear_bf16, 64),
            .linear_wmma = if (ctx.has_coop_matrix) kernels.PipePair.create(ctx, @sizeOf(kernels.LinearWmmaPC), spv_linear_wmma_nvfp4, 32) else .{},
            .linear_wmma_fp8 = if (ctx.has_coop_matrix) kernels.PipePair.create(ctx, @sizeOf(kernels.LinearWmmaPC), spv_linear_wmma_fp8, 32) else .{},
            .linear_wmma_i8 = if (ctx.has_coop_matrix) kernels.PipePair.create(ctx, @sizeOf(kernels.LinearWmmaPC), spv_linear_wmma_i8, 32) else .{},
            .linear_wmma_i8_128 = if (ctx.has_coop_matrix) kernels.PipePair.create(ctx, @sizeOf(kernels.LinearWmmaPC), spv_linear_wmma_i8_128, 32) else .{},
            .moe_up = if (moe_legacy)
                kernels.SpecPipeSet.create_multi(ctx, @sizeOf(kernels.MoeUpPC), spv_moe_up, 64, &bs, &moe_tail)
            else
                kernels.SpecPipeSet.create(ctx, @sizeOf(kernels.MoeUpPC), spv_qwen4_moe_up, 64, &bs),
            .moe_down = if (moe_legacy)
                kernels.SpecPipeSet.create_multi(ctx, @sizeOf(kernels.MoeDownPC), spv_moe_down, 64, &bs, &moe_tail)
            else
                kernels.SpecPipeSet.create(ctx, @sizeOf(kernels.MoeDownPC), spv_qwen4_moe_down, 64, &bs),
            .moe_legacy = moe_legacy,
            .lm_head = kernels.SpecPipeSet.create_multi(ctx, @sizeOf(kernels.LmHeadPC), spv_lm_head_argmax, 64, &bs, &lm_tail),
            .ops = kernels.PipePair.create(ctx, @sizeOf(Q4OpsPC), spv_qwen4_ops, 64),
            .hc_up_mix = kernels.SpecPipeSet.create(ctx, @sizeOf(Q4HcUpMixPC), spv_qwen4_hc_up_mix, 64, &bs),
            .hc_up_mix_wmma = if (ctx.has_coop_matrix) kernels.PipePair.create(ctx, @sizeOf(Q4HcUpMixPC), spv_qwen4_hc_up_mix_wmma, 32) else .{},
            .ple = kernels.PipePair.create(ctx, @sizeOf(Q4PlePC), spv_qwen4_ple, 64),
            .gdn = kernels.PipePair.create(ctx, @sizeOf(Q4GdnPC), spv_qwen4_gdn, 64),
            .gdn_prep = kernels.PipePair.create(ctx, @sizeOf(Q4GdnFastPC), spv_qwen4_gdn_prep, 64),
            .gdn_state_fast = kernels.PipePair.create(ctx, @sizeOf(Q4GdnFastPC), spv_qwen4_gdn_state_fast, 64),
            .route_topk = kernels.PipePair.create(ctx, @sizeOf(Q4RoutePC), spv_qwen4_route_topk, 64),
            .qsa_prep = kernels.PipePair.create(ctx, @sizeOf(Q4QsaPrepPC), spv_qwen4_qsa_prep, 64),
            .qsa_attn = kernels.PipePair.create(ctx, @sizeOf(Q4QsaAttnPC), spv_qwen4_qsa_attn, 64),
            .moe_b64 = kernels.PipePair.create(ctx, @sizeOf(Q4MoeB64PC), spv_qwen4_moe_prefill_b64, 64),
            .moe_wmma = if (ctx.has_coop_matrix) kernels.PipePair.create(ctx, @sizeOf(Q4MoeWmmaPC), spv_qwen4_moe_wmma, 32) else .{},
            .spec_commit = kernels.PipePair.create(ctx, @sizeOf(Q4SpecCommitPC), spv_qwen4_spec_commit, 64),
        };
    }

    fn deinit(self: *Qwen4Pipelines) void {
        self.linear.destroy(self.ctx);
        self.linear_fp8.destroy(self.ctx);
        self.linear_i8.destroy(self.ctx);
        self.linear_bf16.destroy(self.ctx);
        self.linear_wmma.destroy(self.ctx);
        self.linear_wmma_fp8.destroy(self.ctx);
        self.linear_wmma_i8.destroy(self.ctx);
        self.linear_wmma_i8_128.destroy(self.ctx);
        self.moe_up.destroy(self.ctx);
        self.moe_down.destroy(self.ctx);
        self.lm_head.destroy(self.ctx);
        self.ops.destroy(self.ctx);
        self.hc_up_mix.destroy(self.ctx);
        self.hc_up_mix_wmma.destroy(self.ctx);
        self.ple.destroy(self.ctx);
        self.gdn.destroy(self.ctx);
        self.gdn_prep.destroy(self.ctx);
        self.gdn_state_fast.destroy(self.ctx);
        self.route_topk.destroy(self.ctx);
        self.qsa_prep.destroy(self.ctx);
        self.qsa_attn.destroy(self.ctx);
        self.moe_b64.destroy(self.ctx);
        self.moe_wmma.destroy(self.ctx);
        self.spec_commit.destroy(self.ctx);
    }

    inline fn dispatch(self: *const Qwen4Pipelines, cmd: vk.VkCommandBuffer, pair: kernels.PipePair, pc: anytype, gx: u32, gy: u32, gz: u32) void {
        self.ctx.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pair.pipe);
        self.ctx.vkCmdPushConstants(cmd, pair.layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, @sizeOf(@TypeOf(pc)), &pc);
        self.ctx.vkCmdDispatch(cmd, gx, gy, gz);
    }

    inline fn cmd_linear(self: *const Qwen4Pipelines, cmd: vk.VkCommandBuffer, lw: *const weights_mod.LinearWeight, x_h: u64, y: u64, B: u32, add_res: bool) void {
        if (lw.kind == .bf16) { // SQUID_DENSE_BF16 ablation: exact BF16 weights
            tiger.assert(!add_res);
            self.cmd_linear_bf16(cmd, lw, x_h, y, B);
            return;
        }
        if (B >= 64 and (B % 64) == 0) {
            if (lw.kind == .i8 and (B % 128) == 0 and lw.rows >= 1024 and self.linear_wmma_i8_128.pipe != vk.VK_NULL_HANDLE) {
                const pc: kernels.LinearWmmaPC = .{
                    .w_addr = lw.data,
                    .s_addr = lw.scales,
                    .x_h_addr = x_h,
                    .y_addr = y,
                    .N = lw.rows,
                    .K = lw.cols,
                    .global_scale = lw.global_scale,
                    .add_residual = if (add_res) 1 else 0,
                };
                self.dispatch(cmd, self.linear_wmma_i8_128, pc, (lw.rows + 127) / 128, B / 128, 1);
                return;
            }
            const wmma_pair = switch (lw.kind) {
                .i8 => self.linear_wmma_i8,
                .fp8 => self.linear_wmma_fp8,
                else => self.linear_wmma,
            };
            tiger.assert(wmma_pair.pipe != vk.VK_NULL_HANDLE);
            const pc: kernels.LinearWmmaPC = .{
                .w_addr = lw.data,
                .s_addr = lw.scales,
                .x_h_addr = x_h,
                .y_addr = y,
                .N = lw.rows,
                .K = lw.cols,
                .global_scale = lw.global_scale,
                .add_residual = if (add_res) 1 else 0,
            };
            self.dispatch(cmd, wmma_pair, pc, (lw.rows + 63) / 64, B / 64, 1);
            return;
        }
        const pc: kernels.LinearPC = .{
            .w_addr = lw.data,
            .s_addr = lw.scales,
            .x_h_addr = x_h,
            .y_addr = y,
            .rows = lw.rows,
            .cols = lw.cols,
            .global_scale = lw.global_scale,
            .B = B,
            .add_residual = if (add_res) 1 else 0,
        };
        const pair = switch (lw.kind) {
            .i8 => self.linear_i8.pair(B),
            .fp8 => self.linear_fp8.pair(B),
            else => self.linear.pair(B),
        };
        self.dispatch(cmd, pair, pc, (lw.rows + 15) / 16, 1, 1);
    }

    inline fn cmd_linear_bf16(self: *const Qwen4Pipelines, cmd: vk.VkCommandBuffer, lw: *const weights_mod.LinearWeight, x_h: u64, y: u64, B: u32) void {
        const pc: kernels.LinearBf16PC = .{
            .w_addr = lw.data,
            .x_h_addr = x_h,
            .y_addr = y,
            .rows = lw.rows,
            .cols = lw.cols,
            .B = B,
        };
        // linear_bf16.comp holds s_part[4][64], so each Grid.y slice must cover <= 64 tokens.
        // Also split narrow-row matrices (hc.block_inject [4, 8192], gdn.in_proj_ab [64, 2048]) across Grid.y to saturate all 60 CUs!
        var gy: u32 = (B + 63) / 64;
        if (B >= 64) {
            if (lw.rows <= 16) {
                gy = @max(gy, @min(B / 4, 64));
            } else if (lw.rows <= 128) {
                gy = @max(gy, @min(B / 16, 16));
            }
        }
        self.dispatch(cmd, self.linear_bf16, pc, lw.rows, gy, 1);
    }
};

pub const max_prefix_slots: usize = 12;
pub const prefix_kv_max_tokens: u32 = 32768;

const Q4PrefixCheckpoint = struct {
    valid: bool = false,
    has_kv: bool = false,
    pos: u32 = 0,
    prev2: i32 = q4c.pad_token_id,
    prev1: i32 = q4c.pad_token_id,
    rope_delta: i32 = 0,
    mm_hash: u64 = 0,
    first_vis_pos: u32 = std.math.maxInt(u32),
    last_used_tick: u64 = 0,
    tokens: []i32 = &.{}, // exact prefix token IDs [0..pos) (lazily allocated/resized)
    state_ram: []u8 = &.{}, // host copy of state_buf (~63.1 MiB, lazily allocated)
    df_kv_ram: []u8 = &.{}, // host copy of dflash.kv_buf (10.0 MiB when DFlash2 loaded, lazily allocated)
    kv_ram: []u8 = &.{}, // tight-packed QSA K+V+IdxK snapshot for [0..pos) (7.04 KiB/tok Q4_1)
};

pub const Q4PrefixCache = struct {
    enabled: bool = true,
    session_tokens: []i32 = &.{},
    session_len: u32 = 0,
    session_mm_hash: u64 = 0,
    session_first_vis_pos: u32 = std.math.maxInt(u32),
    gpu_live_at_pos: u32 = 0,
    gpu_live_prev2: i32 = q4c.pad_token_id,
    gpu_live_prev1: i32 = q4c.pad_token_id,
    gpu_live_rope_delta: i32 = 0,
    lru_tick: u64 = 0,
    hits: u64 = 0,
    evictions: u64 = 0,
    stage_buf: vk.GpuBuffer = .{}, // 16 MiB cached host staging for fast D2H & H2D
    checkpoints: [max_prefix_slots]Q4PrefixCheckpoint = @splat(.{}),
};

pub const Qwen4Engine = struct {
    ctx: *const vk.Context = undefined,
    weights: *q4w.Qwen4ModelWeights = undefined,
    dflash: ?*q4df.DFlash2 = null,
    vision: ?*q4v.Qwen4Vision = null,
    pipes: Qwen4Pipelines = .{},
    rt_arena: vram_arena.VRAMArena = .{},
    ctx_cap: u32 = 8192,
    kv_format: constants.KVFormat = .q4,
    sample_params: engine_mod.SampleParams = .{},
    debug_mtp: bool = false,
    lookup_idx: engine_mod.PromptLookupIndex = .{},
    prefix_cache: Q4PrefixCache = .{},

    // Coherent host-visible I/O buffers
    ctrl_buf: vk.GpuBuffer = .{},
    ctrl: *Qwen4ControlBlock = undefined,
    ple_in_h_buf: vk.GpuBuffer = .{}, // [8, 2048] F16 (32 KiB)
    ple_in_h: [*]u16 = undefined,
    routed_log_buf: vk.GpuBuffer = .{}, // [40, 8, 8] I32 (10 KiB)
    routed_log: [*]i32 = undefined,

    // Persistent recurrent/conv/KV state buffers (zeroed via vkCmdFillBuffer on reset!)
    state_buf: vk.GpuBuffer = .{}, // contiguous buffer holding all GDN S + GDN conv + PLE conv + QSA tails!
    gdn_state: [q4c.gdn_layer_count]u64 = @splat(0),
    gdn_conv_state: [q4c.gdn_layer_count]u64 = @splat(0),
    ple_conv_state: u64 = 0,
    qsa_idx_tail: [q4c.qsa_layer_count]u64 = @splat(0),

    // QSA KV & Indexer K caches (with arena allocations for O(1) batched prefix snapshot/restore)
    qsa_k_cache: [q4c.qsa_layer_count]u64 = @splat(0),
    qsa_v_cache: [q4c.qsa_layer_count]u64 = @splat(0),
    qsa_idx_k_cache: [q4c.qsa_layer_count]u64 = @splat(0),
    qsa_k_alloc: [q4c.qsa_layer_count]vram_arena.Allocation = @splat(.{}),
    qsa_v_alloc: [q4c.qsa_layer_count]vram_arena.Allocation = @splat(.{}),
    qsa_idx_k_alloc: [q4c.qsa_layer_count]vram_arena.Allocation = @splat(.{}),

    // Scratch activation buffers (B <= 8)
    hyper: u64 = 0,
    h_norm_h: u64 = 0,
    h_norm_f: u64 = 0,
    hc_mid: u64 = 0,
    hc_mid_h: u64 = 0,
    hc_up: u64 = 0,
    hc_inj: u64 = 0,
    sub_in_h: u64 = 0,
    sub_out: u64 = 0,
    ple_k: u64 = 0,
    ple_v: u64 = 0,
    ple_gv: u64 = 0,
    ple_gvn: u64 = 0,
    qkv_buf: u64 = 0, // [B, max(12288, 9856)] F32: GDN [qkv(8192), z(4096)] or QSA [q(8192), k(512), v(512), idx_qk(640)]
    qkv_conv: u64 = 0,
    ab_buf: u64 = 0, // [B, 64] F32: GDN [a(32), b(32)]
    gdn_out_h: u64 = 0,
    qsa_q: u64 = 0,
    qsa_gate: u64 = 0,
    qsa_attn_h: u64 = 0,
    qsa_split_buf: u64 = 0,
    idx_q: u64 = 0,
    idx_scores: u64 = 0,
    idx_sel: u64 = 0,
    router_logits: u64 = 0,
    router_w: u64 = 0,
    expert_groups: u64 = 0,
    moe_act_h: u64 = 0,
    shared_gu: u64 = 0,
    shared_act_h: u64 = 0,
    shared_down: u64 = 0,
    lm_blk_val: u64 = 0,
    lm_blk_idx: u64 = 0,

    // Speculative verification + DFlash2 tap & exact rollback buffers (~18.4 MiB)
    aux_h: u64 = 0, // [64, 5 * 2048] F16
    gdn_s_scratch: u64 = 0, // [32, 128, 128] F32 (2 MiB, reused across all 30 GDN layers during verify!)
    gdn_vlog_qkvz_in: u64 = 0, // [30, 8, 12288] F32
    gdn_vlog_qkv_conv: u64 = 0, // [30, 8, 8192] F32
    gdn_vlog_ab: u64 = 0, // [30, 8, 64] F32
    qsa_vlog_idx_k: u64 = 0, // [10, 8, 128] F32
    meta_buf: vk.GpuBuffer = .{}, // host-visible table: gdn_meta[30][2] u64 + qsa_meta[10][2] u64
    gdn_meta_addr: u64 = 0,
    qsa_meta_addr: u64 = 0,

    // Pre-recorded command buffers
    cmd_b1: vk.VkCommandBuffer = null,
    cmd_b8: vk.VkCommandBuffer = null,
    cmd_b2_verify: vk.VkCommandBuffer = null,
    cmd_b4_verify: vk.VkCommandBuffer = null,
    cmd_b8_verify: vk.VkCommandBuffer = null,
    cmd_b8_score: vk.VkCommandBuffer = null,
    cmd_spec_commit: vk.VkCommandBuffer = null,
    cmd_b64: vk.VkCommandBuffer = null,
    cmd_reset: vk.VkCommandBuffer = null,

    // Track 6: layer-major super-chunk prefill (sc_S x 64 tokens per submit). Every routed expert -- including
    // cold DDR5 experts read zero-copy over PCIe -- is read once per layer per super-chunk instead of once per
    // 64-token chunk. Per-token scratch buffers hold sc_S views of 64 rows; view 0 is the regular B<=64 scratch.
    sc_S: u32 = 0,
    use_sc: bool = true,
    cmd_sc: vk.VkCommandBuffer = null,
    cmd_sc_small: vk.VkCommandBuffer = null, // sc_small_S x 64-token super-chunk for prompt tails
    expert_table_sc: u64 = 0,
    // Expert-grouped WMMA MoE for 64-token chunks and super-chunks (else scalar qwen4_moe_prefill_b64 modes 1/2).
    moe_wmma: bool = false,
    dbg_wmma_mask: u32 = 3, // bit0: WMMA gate+up, bit1: WMMA down (debug A/B)
    moe_dslot: u64 = 0, // [SC*64*8, 512] F32 per-(token,slot) down_proj chunk outputs
    sc_pool: u64 = 0, // Contiguous 32 MiB aliased pool: moe_dslot (16 MiB) + moe_act_h (8 MiB) + shared_down (8 MiB)
    score_logits_buf: vk.GpuBuffer = .{},
    // Prefill-path scoring (Track 7 KLD): full logits for every row of a 64-token view after each prefill submit.
    score_logits64: vk.GpuBuffer = .{},
    cmd_score_head: [sc_sub_chunks]vk.VkCommandBuffer = @splat(null),
    score_hook: ?ScoreHook = null,
    // < 0.0 => calibrated expected-tokens-per-ms cost-model selector across B in {1, 2, 4, 8};
    // >= 0.0 => legacy fixed-threshold heuristic (0.0 => always B=8, 0.35 => old default).
    spec_threshold: f32 = -1.0,
    cost_model: VerifyCostModel = .{},
    spec_stats: SpecStats = .{},

    /// Online-calibrated Renewal-Reward (Dinkelbach) verify width selector across B in {1, 2, 4, 8}.
    /// Maximizes steady-state throughput E[T]/E[C] pointwise via argmax_B (E[T(B)] - R* * C_var(B)),
    /// adapting automatically to warm vs cold LRU hit rates, context-length attention growth,
    /// and model/temperature draft calibration (Swift vs Base, T=0 vs T>0).
    pub const VerifyCostModel = struct {
        verify_ms: [4]f64 = .{ 12.8, 14.0, 17.2, 24.8 }, // B = {1, 2, 4, 8}
        commit_ms: f64 = 0.83,
        // Realized end-to-end step throughput R* = ema_tok / ema_step_ms (covers draft + verify + commit + promos)
        ema_tok: f64 = 3.0,
        ema_step_ms: f64 = 25.0,
        // Online Bayesian calibration for DFlash2 selector probs: q(p) = cal_ratio * p^1.15
        cal_acc: f64 = 9.5,
        cal_p: f64 = 10.0,

        pub inline fn update(cur: *f64, sample_ms: f64, lo: f64, hi: f64) void {
            const clamped = std.math.clamp(sample_ms, lo, hi);
            cur.* = cur.* * 0.875 + clamped * 0.125;
        }

        pub fn observe_verify(self: *VerifyCostModel, bi: usize, sample_ms: f64) void {
            const clamped = std.math.clamp(sample_ms, 5.0, 120.0);
            const prev = @max(self.verify_ms[bi], 1.0);
            const ratio = clamped / prev;
            self.verify_ms[bi] = prev * 0.85 + clamped * 0.15;
            // Gently propagate shared GPU latency drift (LRU warm-up, context growth) to unvisited widths.
            const drift = std.math.clamp(1.0 + 0.04 * (ratio - 1.0), 0.92, 1.08);
            for (0..4) |j| {
                if (j != bi) self.verify_ms[j] = std.math.clamp(self.verify_ms[j] * drift, 5.0, 120.0);
            }
            for (1..4) |j| {
                if (self.verify_ms[j] < self.verify_ms[j - 1] + 0.3) {
                    self.verify_ms[j] = self.verify_ms[j - 1] + 0.3;
                }
            }
        }

        pub fn observe_draft(self: *VerifyCostModel, p_raw: f32, accepted: bool) void {
            const p: f64 = @floatCast(std.math.clamp(p_raw, 0.0, 1.0));
            const pb = std.math.pow(f64, p, 1.15);
            const ok: f64 = if (accepted) 1.0 else 0.0;
            self.cal_acc = self.cal_acc * 0.99 + ok;
            self.cal_p = self.cal_p * 0.99 + pb;
        }

        pub fn observe_step(self: *VerifyCostModel, n_acc: u32, step_ms: f64) void {
            const clamped = std.math.clamp(step_ms, 5.0, 150.0);
            self.ema_tok = self.ema_tok * 0.92 + @as(f64, @floatFromInt(n_acc)) * 0.08;
            self.ema_step_ms = self.ema_step_ms * 0.92 + clamped * 0.08;
        }

        pub fn select_b(self: *const VerifyCostModel, probs: *const [7]f32, mtp_k: u32, rem: u32, used_lookup: bool) u32 {
            if (rem <= 1) return 1;
            const cal_ratio = std.math.clamp((self.cal_acc + 1.9) / (self.cal_p + 2.0), 0.70, 1.05);
            var surv: [8]f64 = undefined;
            surv[0] = 1.0;
            for (0..7) |s| {
                const p: f64 = @floatCast(std.math.clamp(probs[s], 0.0, 1.0));
                const q: f64 = if (used_lookup) p else std.math.clamp(cal_ratio * std.math.pow(f64, p, 1.15), 0.01, 0.98);
                surv[s + 1] = surv[s] * q;
            }

            // Dinkelbach fractional programming: draft_block is already sunk (included in R*),
            // so maximize E[T(B)] - R* * C_var(B) where C_var(B) = verify_ms[B] + (B > 1 ? commit_ms : 0).
            const r_star = std.math.clamp(self.ema_tok / @max(self.ema_step_ms, 1.0), 0.04, 0.35);
            const cands = [_]u32{ 1, 2, 4, 8 };
            var best_b: u32 = 2;
            var best_val: f64 = -1.0e9;
            var cum_tok: f64 = 0.0;
            var k: u32 = 0;

            for (cands, 0..) |b, bi| {
                if (b - 1 > mtp_k) break;
                const cap = @min(b, rem);
                while (k < cap) : (k += 1) cum_tok += surv[k];
                const var_ms = self.verify_ms[bi] + (if (b == 1) 0.0 else self.commit_ms);
                const val = cum_tok - r_star * var_ms;
                if (val > best_val) {
                    best_val = val;
                    best_b = b;
                }
                if (b >= rem) break;
            }
            return best_b;
        }
    };

    /// Optional speculative-decode telemetry (SQUID_SPEC_STATS=1): per-B verify wall time, committed tokens,
    /// unique/cold experts touched, and DFlash2 selector calibration (predicted p[s] vs empirical acceptance).
    pub const SpecStats = struct {
        enabled: bool = false,
        n_b: [4]u64 = @splat(0),
        verify_ms: [4]f64 = @splat(0.0),
        commit_tok: [4]u64 = @splat(0),
        uniq: [4]u64 = @splat(0),
        cold: [4]u64 = @splat(0),
        draft_ms: f64 = 0.0,
        commit_ms: f64 = 0.0,
        n_draft: u64 = 0,
        reach: [7]u64 = @splat(0),
        acc: [7]u64 = @splat(0),
        psum: [7]f64 = @splat(0.0),
        bin_n: [10]u64 = @splat(0),
        bin_acc: [10]u64 = @splat(0),
        bin_p: [10]f64 = @splat(0.0),

        pub fn reset(self: *SpecStats) void {
            const en = self.enabled;
            self.* = .{};
            self.enabled = en;
        }

        pub inline fn b_idx(B: u32) usize {
            return switch (B) {
                1 => 0,
                2 => 1,
                4 => 2,
                else => 3,
            };
        }

        pub fn print(self: *const SpecStats) void {
            if (!self.enabled) return;
            const bs = [_]u32{ 1, 2, 4, 8 };
            var steps: u64 = 0;
            for (self.n_b) |n| steps += n;
            tiger.print_stdout("  [spec_stats] steps={d} draft={d:.2} ms/step commit={d:.2} ms/step\n", .{
                steps,
                self.draft_ms / @as(f64, @floatFromInt(@max(self.n_draft, 1))),
                self.commit_ms / @as(f64, @floatFromInt(@max(steps, 1))),
            });
            for (0..4) |i| {
                if (self.n_b[i] == 0) continue;
                const n: f64 = @floatFromInt(self.n_b[i]);
                tiger.print_stdout("    B={d}: n={d} ({d:.1}%) verify={d:.2} ms commit_tok={d:.2} uniq/layer={d:.1} cold/layer={d:.2}\n", .{
                    bs[i], self.n_b[i], 100.0 * n / @as(f64, @floatFromInt(@max(steps, 1))), self.verify_ms[i] / n,
                    @as(f64, @floatFromInt(self.commit_tok[i])) / n,
                    @as(f64, @floatFromInt(self.uniq[i])) / (n * 40.0), @as(f64, @floatFromInt(self.cold[i])) / (n * 40.0),
                });
            }
            tiger.print_stdout("    pos-calib (s: reached, mean p, empirical acc):", .{});
            for (0..7) |s| {
                if (self.reach[s] == 0) continue;
                const r: f64 = @floatFromInt(self.reach[s]);
                tiger.print_stdout(" [{d}: {d} {d:.2} {d:.2}]", .{ s, self.reach[s], self.psum[s] / r, @as(f64, @floatFromInt(self.acc[s])) / r });
            }
            tiger.print_stdout("\n    p-bin calib (mean p -> acc, n):", .{});
            for (0..10) |k| {
                if (self.bin_n[k] == 0) continue;
                const n: f64 = @floatFromInt(self.bin_n[k]);
                tiger.print_stdout(" [{d:.2}->{d:.2} {d}]", .{ self.bin_p[k] / n, @as(f64, @floatFromInt(self.bin_acc[k])) / n, self.bin_n[k] });
            }
            tiger.print_stdout("\n", .{});
        }
    };

    pub const sc_sub_chunks: u32 = 16; // 16 x 64 = 1024-token super-chunks
    pub const sc_small_S: u32 = 4; // 256-token super-chunks for the remainder

    fn sc_view_bytes_per_token(with_dflash: bool) u64 {
        const h: u64 = q4c.hidden_dim;
        var b: u64 = @as(u64, q4c.hc_dim) * 4 + h * 2 + h * 4 + q4c.hc_count * 4 + q4c.top_k_experts * 4 +
            @as(u64, q4c.top_k_experts) * q4c.moe_intermediate_dim * 2 + (2 * @as(u64, q4c.shared_intermediate_dim) + 1) * 4 +
            @as(u64, q4c.shared_intermediate_dim) * 2 + h * 4;
        if (with_dflash) b += 5 * h * 2;
        return b;
    }

    fn sc_table_bytes() u64 {
        return (@as(u64, q4c.expert_count) * (1 + 3 * 64 * @as(u64, sc_sub_chunks))) * 4;
    }

    /// Shallow engine copy whose per-token scratch / control / PLE addresses point at super-chunk view `s`.
    /// Shared temporaries (projection outputs, attention scratch) stay aliased: views run strictly in order.
    fn sc_view(self: *const Qwen4Engine, s: u32) Qwen4Engine {
        var v = self.*;
        const r: u64 = @as(u64, s) * 64;
        v.hyper += r * q4c.hc_dim * 4;
        v.sub_in_h += r * q4c.hidden_dim * 2;
        v.sub_out += r * q4c.hidden_dim * 4;
        v.hc_inj += r * q4c.hc_count * 4;
        v.router_w += r * q4c.top_k_experts * 4;
        v.moe_act_h += r * q4c.top_k_experts * q4c.moe_intermediate_dim * 2;
        v.shared_gu += @as(u64, s) * (64 * 2 * q4c.shared_intermediate_dim + 64) * 4;
        v.shared_act_h += r * q4c.shared_intermediate_dim * 2;
        v.shared_down += r * q4c.hidden_dim * 4;
        if (v.aux_h != 0) v.aux_h += r * 5 * q4c.hidden_dim * 2;
        v.ple_in_h_buf.address += r * q4c.ple_embed_dim * 2;
        v.ctrl_buf.address += @as(u64, s) * @sizeOf(Qwen4ControlBlock);
        return v;
    }

    pub fn estimate_runtime_vram_bytes(ctx_tokens: u32, kv_fmt: constants.KVFormat, with_dflash: bool) u64 {
        const cap: u64 = tiger.align_up_u64(@max(ctx_tokens, 256), 256);
        // Fixed GDN S (60 MiB) + conv (3 MiB) + B=64 scratch (~28 MiB) + QSA KV (Q4_1: 6.4 KiB/tok, BF16: 20.5 KiB/tok) + idx K (0.64 KiB/tok)
        const slot_bytes: u64 = if (kv_fmt == .bf16) (@as(u64, q4c.head_dim) * 2) else 160;
        const kv_bytes = @as(u64, q4c.qsa_layer_count) * 2 * (@as(u64, q4c.kv_head_count) * cap * slot_bytes);
        const idx_bytes = @as(u64, q4c.qsa_layer_count) * ((cap / 4) * q4c.idx_head_dim * 2);
        const scores_bytes = 64 * (cap / 4) * 4;
        const spec_bytes: u64 = if (with_dflash) (24 * 1024 * 1024 + q4df.DFlash2.estimate_vram_bytes()) else 0;
        const sc_bytes: u64 = @as(u64, sc_sub_chunks - 1) * 64 * sc_view_bytes_per_token(with_dflash) + sc_table_bytes() +
            @as(u64, sc_sub_chunks) * 64 * q4c.top_k_experts * 512 * 4;
        return 112 * 1024 * 1024 + kv_bytes + idx_bytes + scores_bytes + spec_bytes + sc_bytes;
    }

    pub fn init(self: *Qwen4Engine, ctx: *const vk.Context, weights: *q4w.Qwen4ModelWeights, dflash: ?*q4df.DFlash2, ctx_tokens: u32, kv_fmt: constants.KVFormat) void {
        self.ctx = ctx;
        self.weights = weights;
        self.dflash = dflash;
        self.ctx_cap = @intCast(tiger.align_up_u64(@max(ctx_tokens, 256), 256));
        self.kv_format = kv_fmt;
        self.pipes = Qwen4Pipelines.init(ctx);

        self.rt_arena = vram_arena.VRAMArena.init(ctx, ctx.mem_type_vram_only, false);
        self.rt_arena.fallback_mem_type_idx = if (ctx.mem_type_host_wc != std.math.maxInt(u32)) ctx.mem_type_host_wc else ctx.mem_type_host_cached;
        self.rt_arena.slab_size_max = 64 * 1024 * 1024;

        // Coherent host-visible buffers
        self.sc_S = if (ctx.has_coop_matrix) sc_sub_chunks else 1;
        const SC: u64 = self.sc_S;
        self.ctrl_buf = ctx.create_host_buffer(SC * @sizeOf(Qwen4ControlBlock), true, true);
        self.ctrl = @ptrCast(@alignCast(self.ctrl_buf.mapped.?));
        {
            const blocks: [*]Qwen4ControlBlock = @ptrCast(self.ctrl);
            for (0..@intCast(SC)) |si| blocks[si] = .{};
        }

        self.ple_in_h_buf = ctx.create_host_buffer(SC * 64 * q4c.ple_embed_dim * 2, false, true);
        self.ple_in_h = @ptrCast(@alignCast(self.ple_in_h_buf.mapped.?));

        self.routed_log_buf = ctx.create_host_buffer(@as(u64, q4c.layer_count) * SC * 64 * q4c.top_k_experts * 4, true, true);
        self.routed_log = @ptrCast(@alignCast(self.routed_log_buf.mapped.?));

        // Contiguous zero-able state buffer in VRAM (GDN S + GDN conv + PLE conv + QSA tails).
        const gdn_s_bytes: u64 = q4c.gdn_state_floats_per_layer * 4; // 2 MiB
        const gdn_c_bytes: u64 = 3 * q4c.gdn_conv_dim * 4; // 96 KiB
        const ple_c_bytes: u64 = q4c.ple_conv_state_len * q4c.hc_dim * 4; // 288 KiB
        const qsa_t_bytes: u64 = 4 * q4c.idx_head_dim * 4; // 2 KiB
        var off: u64 = 0;
        const total_state_bytes: u64 =
            @as(u64, q4c.gdn_layer_count) * (gdn_s_bytes + gdn_c_bytes) +
            ple_c_bytes +
            @as(u64, q4c.qsa_layer_count) * qsa_t_bytes;
        self.state_buf = ctx.create_buffer(tiger.align_up_u64(total_state_bytes, 4096), ctx.mem_type_vram_only, false);
        for (0..q4c.gdn_layer_count) |g| {
            self.gdn_state[g] = self.state_buf.address + off;
            off += gdn_s_bytes;
            self.gdn_conv_state[g] = self.state_buf.address + off;
            off += gdn_c_bytes;
        }
        self.ple_conv_state = self.state_buf.address + off;
        off += ple_c_bytes;
        for (0..q4c.qsa_layer_count) |q| {
            self.qsa_idx_tail[q] = self.state_buf.address + off;
            off += qsa_t_bytes;
        }

        // QSA KV & Indexer K caches (Q4_1: 160 B/slot = 6.4 KiB/tok; BF16: 512 B/slot = 20.5 KiB/tok)
        const slot_bytes: u64 = if (self.kv_format == .bf16) (@as(u64, q4c.head_dim) * 2) else 160;
        const kv_pair_bytes: u64 = @as(u64, q4c.kv_head_count) * self.ctx_cap * slot_bytes;
        const idx_k_bytes: u64 = @as(u64, self.ctx_cap / 4) * q4c.idx_head_dim * 2;
        for (0..q4c.qsa_layer_count) |q| {
            self.qsa_k_alloc[q] = self.rt_arena.alloc(kv_pair_bytes);
            self.qsa_v_alloc[q] = self.rt_arena.alloc(kv_pair_bytes);
            self.qsa_idx_k_alloc[q] = self.rt_arena.alloc(idx_k_bytes);
            self.qsa_k_cache[q] = self.qsa_k_alloc[q].addr;
            self.qsa_v_cache[q] = self.qsa_v_alloc[q].addr;
            self.qsa_idx_k_cache[q] = self.qsa_idx_k_alloc[q].addr;
        }

        // Scratch buffers (B_max = 64 for WMMA prefill!)
        const B: u64 = 64;
        self.hyper = self.rt_arena.alloc_addr(SC * B * q4c.hc_dim * 4);
        self.h_norm_h = self.rt_arena.alloc_addr(B * q4c.hc_dim * 2);
        self.h_norm_f = self.rt_arena.alloc_addr(B * q4c.hc_dim * 4);
        self.hc_mid = self.rt_arena.alloc_addr(4 * B * q4c.hc_lowrank * 4);
        self.hc_mid_h = self.rt_arena.alloc_addr(B * q4c.hc_lowrank * 2);
        self.hc_up = self.rt_arena.alloc_addr(B * q4c.hc_dim * 4);
        self.hc_inj = self.rt_arena.alloc_addr(SC * B * q4c.hc_count * 4);
        self.sub_in_h = self.rt_arena.alloc_addr(SC * B * q4c.hidden_dim * 2);
        self.sub_out = self.rt_arena.alloc_addr(SC * B * q4c.hidden_dim * 4);

        self.ple_k = self.rt_arena.alloc_addr(B * q4c.hc_dim * 4);
        self.ple_v = self.rt_arena.alloc_addr(B * q4c.hidden_dim * 4);
        self.ple_gv = self.rt_arena.alloc_addr(B * q4c.hc_dim * 4);
        self.ple_gvn = self.rt_arena.alloc_addr(B * q4c.hc_dim * 4);

        self.qkv_buf = self.rt_arena.alloc_addr(B * @max(q4c.gdn_qkvz_dim, q4c.qsa_packed_dim) * 4);
        self.qkv_conv = self.rt_arena.alloc_addr(B * q4c.gdn_conv_dim * 4);
        self.ab_buf = self.rt_arena.alloc_addr(B * q4c.gdn_ab_dim * 4);
        self.gdn_out_h = self.rt_arena.alloc_addr(B * q4c.gdn_val_width * 2);

        self.qsa_q = self.rt_arena.alloc_addr(B * q4c.q_dim * 4);
        self.qsa_gate = self.rt_arena.alloc_addr(B * q4c.q_dim * 4);
        self.qsa_attn_h = self.rt_arena.alloc_addr(B * q4c.q_dim * 2);
        // Split-K partials for QSA mode 2/3: uniform n_splits=8 across B=1..8 (64 slots = 1.04 MiB)
        // guarantees bit-identical FlashAttention reduction order between B=1 decode and B=2/4/8 verify!
        self.qsa_split_buf = self.rt_arena.alloc_addr(64 * q4c.head_count * 260 * 4);

        self.idx_q = self.rt_arena.alloc_addr(B * q4c.idx_heads * q4c.idx_head_dim * 4);
        self.idx_scores = self.rt_arena.alloc_addr(B * (self.ctx_cap / 4) * 4);
        self.idx_sel = self.rt_arena.alloc_addr(B * q4c.idx_block_budget * 4);

        self.router_logits = self.rt_arena.alloc_addr(B * q4c.expert_count * 4);
        self.router_w = self.rt_arena.alloc_addr(SC * B * q4c.top_k_experts * 4);
        self.expert_groups = self.rt_arena.alloc_addr(256 * 1024);
        if (self.sc_S > 1) self.expert_table_sc = self.rt_arena.alloc_addr(sc_table_bytes());
        {
            var ev: [16]u8 = undefined;
            const n_ev = tiger.GetEnvironmentVariableA("SQUID_WMMA_MASK", &ev, ev.len);
            if (n_ev > 0 and n_ev < ev.len) self.dbg_wmma_mask = std.fmt.parseInt(u32, ev[0..n_ev], 10) catch 3;
        }
        if (ctx.has_coop_matrix) {
            self.moe_wmma = true;
            const dslot_bytes: u64 = SC * 64 * q4c.top_k_experts * 512 * 4;
            const act_bytes: u64 = SC * B * q4c.top_k_experts * q4c.moe_intermediate_dim * 2;
            const sh_down_bytes: u64 = SC * B * q4c.hidden_dim * 4;
            self.sc_pool = self.rt_arena.alloc_addr(dslot_bytes + act_bytes + sh_down_bytes);
            self.moe_dslot = self.sc_pool;
            self.moe_act_h = self.sc_pool + dslot_bytes;
            self.shared_down = self.sc_pool + dslot_bytes + act_bytes;
        } else {
            self.moe_act_h = self.rt_arena.alloc_addr(SC * B * q4c.top_k_experts * q4c.moe_intermediate_dim * 2);
            self.shared_down = self.rt_arena.alloc_addr(SC * B * q4c.hidden_dim * 4);
        }
        self.shared_gu = self.rt_arena.alloc_addr(SC * (B * 2 * q4c.shared_intermediate_dim + B) * 4);
        self.shared_act_h = self.rt_arena.alloc_addr(SC * B * q4c.shared_intermediate_dim * 2);

        self.lm_blk_val = self.rt_arena.alloc_addr(B * 512 * 4);
        self.lm_blk_idx = self.rt_arena.alloc_addr(B * 512 * 4);

        // Speculative verify rollback + DFlash2 target feature tap buffers
        if (self.dflash != null) {
            self.aux_h = self.rt_arena.alloc_addr(SC * 64 * 5 * q4c.hidden_dim * 2);
            self.gdn_s_scratch = self.rt_arena.alloc_addr(q4c.gdn_state_floats_per_layer * 4);
            self.gdn_vlog_qkvz_in = self.rt_arena.alloc_addr(@as(u64, q4c.gdn_layer_count) * 8 * q4c.gdn_qkvz_dim * 4);
            self.gdn_vlog_qkv_conv = self.rt_arena.alloc_addr(@as(u64, q4c.gdn_layer_count) * 8 * q4c.gdn_conv_dim * 4);
            self.gdn_vlog_ab = self.rt_arena.alloc_addr(@as(u64, q4c.gdn_layer_count) * 8 * q4c.gdn_ab_dim * 4);
            self.qsa_vlog_idx_k = self.rt_arena.alloc_addr(@as(u64, q4c.qsa_layer_count) * 8 * q4c.idx_head_dim * 4);

            self.meta_buf = ctx.create_host_buffer((q4c.gdn_layer_count + q4c.qsa_layer_count) * 2 * 8, false, true);
            const meta_u64: [*]u64 = @ptrCast(@alignCast(self.meta_buf.mapped.?));
            var l: u32 = 0;
            while (l < q4c.layer_count) : (l += 1) {
                if (!q4c.is_qsa_layer(l)) {
                    const gs = q4c.gdn_slot_of_layer(l);
                    meta_u64[gs * 2 + 0] = self.weights.layers[l].gdn.a_log;
                    meta_u64[gs * 2 + 1] = self.weights.layers[l].gdn.dt_bias;
                } else {
                    const qs = q4c.qsa_slot_of_layer(l);
                    const base_q = q4c.gdn_layer_count * 2 + qs * 2;
                    meta_u64[base_q + 0] = self.weights.layers[l].qsa.idx_k_norm;
                    meta_u64[base_q + 1] = self.qsa_idx_k_cache[qs];
                }
            }
            self.gdn_meta_addr = self.meta_buf.address;
            self.qsa_meta_addr = self.meta_buf.address + @as(u64, q4c.gdn_layer_count) * 2 * 8;
        }

        // Pre-record reset + B=1 + B=8 + B=64 WMMA + (optional) DFlash2 verify/commit command buffers!
        self.cmd_reset = ctx.alloc_command_buffer();
        self.record_reset();

        self.cmd_b1 = ctx.alloc_command_buffer();
        self.cmd_b8 = ctx.alloc_command_buffer();
        if (ctx.has_coop_matrix) self.cmd_b64 = ctx.alloc_command_buffer();
        if (self.sc_S > 1) {
            self.cmd_sc = ctx.alloc_command_buffer();
            self.cmd_sc_small = ctx.alloc_command_buffer();
        }
        if (self.dflash != null) {
            self.cmd_b2_verify = ctx.alloc_command_buffer();
            self.cmd_b4_verify = ctx.alloc_command_buffer();
            self.cmd_b8_verify = ctx.alloc_command_buffer();
            self.cmd_spec_commit = ctx.alloc_command_buffer();
        }
        self.re_record_all();

        // Initialize 12-slot Host-RAM Prefix State LRU Pool (slots lazily allocate host RAM on first save, 0 VRAM!)
        self.prefix_cache.session_tokens = tiger.alloc_host_zeroed(i32, self.ctx_cap);
        self.prefix_cache.stage_buf = ctx.try_create_host_buffer(16 * 1024 * 1024, true, true) orelse
            ctx.try_create_host_buffer(8 * 1024 * 1024, true, true) orelse
            ctx.create_host_buffer(4 * 1024 * 1024, true, true);
        {
            var ss_env: [8]u8 = undefined;
            self.spec_stats.enabled = tiger.GetEnvironmentVariableA("SQUID_SPEC_STATS", &ss_env, ss_env.len) > 0 and ss_env[0] == '1';
        }
        const df_kv_bytes: usize = if (self.dflash) |df| @intCast(df.kv_buf.size) else 0;

        tiger.print_stdout("[qwen4_eng] Runtime VRAM={d:.2} GiB (state={d:.1} MiB, ctx={d}, QSA={s} KV + Top512 Indexer{s}) | PrefixCache={d}xLRU ({d:.1} MiB/slot + QSA KV lazy RAM)\n", .{
            @as(f64, @floatFromInt(self.rt_arena.total_reserved_bytes + self.state_buf.size)) / (1024.0 * 1024.0 * 1024.0),
            @as(f64, @floatFromInt(self.state_buf.size)) / (1024.0 * 1024.0),
            self.ctx_cap,
            if (self.kv_format == .bf16) "BF16" else "Q4_1",
            if (self.dflash != null) " + DFlash2" else "",
            max_prefix_slots,
            @as(f64, @floatFromInt(self.state_buf.size + df_kv_bytes)) / (1024.0 * 1024.0),
        });
    }

    const Q4StageId = enum(u8) {
        embed = 0,
        ple = 1,
        hc_read = 2,
        hc_inject = 3,
        gdn_proj = 4,
        gdn_conv = 5,
        gdn_state = 6,
        qsa_proj = 7,
        qsa_prep = 8,
        qsa_idx_score = 9,
        qsa_idx_top512 = 10,
        qsa_attn = 11,
        router_sh = 12,
        route_topk = 13,
        moe_up = 14,
        moe_down = 15,
        shared_add = 16,
        df_ctx = 17,
        lm_head = 18,
    };
    const q4_stage_count: usize = 19;

    const Q4StageProfiler = struct {
        ctx: *const vk.Context,
        pool: vk.VkQueryPool,
        n_queries: u32 = 0,
        stage_ids: [2048]u8 = @splat(0),

        fn begin(self: *Q4StageProfiler, cmd: vk.VkCommandBuffer) void {
            self.n_queries = 0;
            self.ctx.vkCmdResetQueryPool(cmd, self.pool, 0, 2048);
            self.ctx.vkCmdWriteTimestamp(cmd, vk.VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, self.pool, 0);
            self.n_queries = 1;
        }

        fn mark(self: *Q4StageProfiler, cmd: vk.VkCommandBuffer, stage: Q4StageId) void {
            if (self.n_queries >= 2046) return;
            self.stage_ids[self.n_queries] = @backingInt(stage);
            self.ctx.vkCmdWriteTimestamp(cmd, vk.VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, self.pool, self.n_queries);
            self.n_queries += 1;
        }
    };

    inline fn prof_mark(prof: ?*Q4StageProfiler, cmd: vk.VkCommandBuffer, stage: Q4StageId) void {
        if (prof) |pr| pr.mark(cmd, stage);
    }

    pub fn re_record_all(self: *Qwen4Engine) void {
        self.record_forward(self.cmd_b1, 1, true, false, null);
        self.record_forward(self.cmd_b8, 8, false, false, null);
        if (self.cmd_b64 != null) {
            self.record_forward(self.cmd_b64, 64, false, false, null);
        }
        if (self.cmd_sc != null) self.record_superchunk(self.cmd_sc, self.sc_S, null);
        if (self.cmd_sc_small != null) self.record_superchunk(self.cmd_sc_small, sc_small_S, null);
        if (self.dflash) |df| {
            self.record_forward(self.cmd_b2_verify, 2, true, true, null);
            self.record_forward(self.cmd_b4_verify, 4, true, true, null);
            self.record_forward(self.cmd_b8_verify, 8, true, true, null);
            self.record_spec_commit(self.cmd_spec_commit);
            const d_pos_addr = self.ctrl_buf.address + @offsetOf(Qwen4ControlBlock, "pos");
            const d_nacc_addr = self.ctrl_buf.address + @offsetOf(Qwen4ControlBlock, "n_accepted");
            df.record_commands(
                &self.pipes.linear,
                self.pipes.linear_bf16,
                self.pipes.linear_wmma,
                self.weights.embed_tokens,
                &self.weights.lm_head,
                self.aux_h,
                d_pos_addr,
                d_nacc_addr,
            );
        }
    }

    pub fn deinit(self: *Qwen4Engine) void {
        self.pipes.deinit();
        self.rt_arena.deinit();
        self.ctx.destroy_buffer(&self.state_buf);
        self.ctx.destroy_buffer(&self.ctrl_buf);
        self.ctx.destroy_buffer(&self.ple_in_h_buf);
        self.ctx.destroy_buffer(&self.routed_log_buf);
        self.ctx.destroy_buffer(&self.meta_buf);
        self.ctx.destroy_buffer(&self.score_logits_buf);
        self.ctx.destroy_buffer(&self.score_logits64);
        self.ctx.destroy_buffer(&self.prefix_cache.stage_buf);
        if (self.prefix_cache.session_tokens.len > 0) {
            tiger.free_host_slice(i32, self.prefix_cache.session_tokens);
        }
        for (&self.prefix_cache.checkpoints) |*cp| {
            if (cp.tokens.len > 0) tiger.free_host_slice(i32, cp.tokens);
            if (cp.state_ram.len > 0) tiger.free_host_slice(u8, cp.state_ram);
            if (cp.df_kv_ram.len > 0) tiger.free_host_slice(u8, cp.df_kv_ram);
            if (cp.kv_ram.len > 0) tiger.free_host_slice(u8, cp.kv_ram);
        }
        self.* = .{};
    }

    pub fn invalidate_prefix_cache(self: *Qwen4Engine) void {
        self.prefix_cache.session_len = 0;
        self.prefix_cache.session_mm_hash = 0;
        self.prefix_cache.session_first_vis_pos = std.math.maxInt(u32);
        self.prefix_cache.gpu_live_at_pos = 0;
        self.prefix_cache.gpu_live_prev2 = q4c.pad_token_id;
        self.prefix_cache.gpu_live_prev1 = q4c.pad_token_id;
        self.prefix_cache.gpu_live_rope_delta = 0;
        for (&self.prefix_cache.checkpoints) |*cp| {
            cp.valid = false;
            cp.has_kv = false;
            cp.pos = 0;
            cp.rope_delta = 0;
            cp.mm_hash = 0;
            cp.first_vis_pos = std.math.maxInt(u32);
            cp.last_used_tick = 0;
        }
    }

    /// Debug helper: copy `dst.len` bytes starting at a runtime-arena device address back to host memory.
    fn copy_addr_to_host(self: *Qwen4Engine, addr: u64, dst: []u8) void {
        var i: usize = 0;
        while (i < self.rt_arena.slab_count) : (i += 1) {
            const sb = self.rt_arena.slabs[i];
            if (addr >= sb.address and addr + dst.len <= sb.address + sb.size) {
                const view: vk.GpuBuffer = .{ .buffer = sb.buffer, .address = sb.address, .size = (addr - sb.address) + dst.len };
                const tmp = tiger.alloc_host_zeroed(u8, @intCast(view.size));
                defer tiger.free_host_slice(u8, tmp);
                self.copy_gpu_to_host(view, tmp);
                @memcpy(dst, tmp[@intCast(addr - sb.address)..]);
                return;
            }
        }
        tiger.print_stdout("[copy_addr_to_host] address not in runtime arena\n", .{});
    }

    fn copy_gpu_to_host(self: *Qwen4Engine, src: vk.GpuBuffer, dst: []u8) void {
        const stg = &self.prefix_cache.stage_buf;
        if (stg.buffer == vk.VK_NULL_HANDLE or stg.mapped == null or dst.len < src.size) return;
        const total: u64 = src.size;
        var off: u64 = 0;
        const cmd = self.ctx.imm_cmd;
        const bi: vk.VkCommandBufferBeginInfo = .{ .flags = vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
        while (off < total) {
            const chunk: u64 = @min(stg.size, total - off);
            tiger.assert_vk(self.ctx.vkResetCommandBuffer(cmd, 0));
            tiger.assert_vk(self.ctx.vkBeginCommandBuffer(cmd, &bi));
            const region = [_]vk.VkBufferCopy{.{ .srcOffset = off, .dstOffset = 0, .size = chunk }};
            self.ctx.vkCmdCopyBuffer(cmd, src.buffer, stg.buffer, 1, &region);
            tiger.assert_vk(self.ctx.vkEndCommandBuffer(cmd));
            self.ctx.submit_and_wait(cmd);
            @memcpy(dst[@intCast(off)..@intCast(off + chunk)], stg.mapped.?[0..@intCast(chunk)]);
            off += chunk;
        }
    }

    fn copy_host_to_gpu(self: *Qwen4Engine, src: []const u8, dst: vk.GpuBuffer) void {
        const stg = &self.prefix_cache.stage_buf;
        if (stg.buffer == vk.VK_NULL_HANDLE or stg.mapped == null or src.len < dst.size) return;
        const total: u64 = dst.size;
        var off: u64 = 0;
        const cmd = self.ctx.imm_cmd;
        const bi: vk.VkCommandBufferBeginInfo = .{ .flags = vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
        while (off < total) {
            const chunk: u64 = @min(stg.size, total - off);
            @memcpy(stg.mapped.?[0..@intCast(chunk)], src[@intCast(off)..@intCast(off + chunk)]);
            tiger.assert_vk(self.ctx.vkResetCommandBuffer(cmd, 0));
            tiger.assert_vk(self.ctx.vkBeginCommandBuffer(cmd, &bi));
            const region = [_]vk.VkBufferCopy{.{ .srcOffset = 0, .dstOffset = off, .size = chunk }};
            self.ctx.vkCmdCopyBuffer(cmd, stg.buffer, dst.buffer, 1, &region);
            tiger.assert_vk(self.ctx.vkEndCommandBuffer(cmd));
            self.ctx.submit_and_wait(cmd);
            off += chunk;
        }
    }

    const QsaCopySpan = struct {
        vram_buf: vk.VkBuffer,
        vram_off: u64,
        host_off: usize,
        size: u64,
    };

    fn qsa_kv_snapshot_bytes(self: *const Qwen4Engine, pos: u32) usize {
        const slot_bytes: u64 = if (self.kv_format == .bf16) (@as(u64, q4c.head_dim) * 2) else 160;
        const k_head_bytes: u64 = @as(u64, pos) * slot_bytes;
        const idx_bytes: u64 = @as(u64, pos / 4) * @as(u64, q4c.idx_head_dim) * 2;
        return @intCast(@as(u64, q4c.qsa_layer_count) * (4 * k_head_bytes + idx_bytes));
    }

    fn exec_qsa_kv_spans(self: *const Qwen4Engine, spans: []const QsaCopySpan, host_buf: []u8, to_host: bool) void {
        const stg = &self.prefix_cache.stage_buf;
        if (stg.buffer == vk.VK_NULL_HANDLE or stg.mapped == null) return;
        const cmd = self.ctx.imm_cmd;
        const bi: vk.VkCommandBufferBeginInfo = .{ .flags = vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };

        const Entry = struct {
            vram_buf: vk.VkBuffer,
            vram_off: u64,
            stg_off: u64,
            host_off: usize,
            size: u64,
        };
        var batch: [64]Entry = undefined;
        var bcnt: usize = 0;
        var stg_used: u64 = 0;

        const flush_fn = struct {
            fn run(ctx: *const vk.Context, c: vk.VkCommandBuffer, b_info: *const vk.VkCommandBufferBeginInfo, s: *const vk.GpuBuffer, items: []const Entry, hbuf: []u8, d2h: bool) void {
                if (items.len == 0) return;
                if (!d2h) {
                    for (items) |e| {
                        const sz: usize = @intCast(e.size);
                        const so: usize = @intCast(e.stg_off);
                        @memcpy(s.mapped.?[so .. so + sz], hbuf[e.host_off .. e.host_off + sz]);
                    }
                }
                tiger.assert_vk(ctx.vkResetCommandBuffer(c, 0));
                tiger.assert_vk(ctx.vkBeginCommandBuffer(c, b_info));
                for (items) |e| {
                    const region = [_]vk.VkBufferCopy{.{
                        .srcOffset = if (d2h) e.vram_off else e.stg_off,
                        .dstOffset = if (d2h) e.stg_off else e.vram_off,
                        .size = e.size,
                    }};
                    if (d2h) {
                        ctx.vkCmdCopyBuffer(c, e.vram_buf, s.buffer, 1, &region);
                    } else {
                        ctx.vkCmdCopyBuffer(c, s.buffer, e.vram_buf, 1, &region);
                    }
                }
                tiger.assert_vk(ctx.vkEndCommandBuffer(c));
                ctx.submit_and_wait(c);
                if (d2h) {
                    for (items) |e| {
                        const sz: usize = @intCast(e.size);
                        const so: usize = @intCast(e.stg_off);
                        @memcpy(hbuf[e.host_off .. e.host_off + sz], s.mapped.?[so .. so + sz]);
                    }
                }
            }
        }.run;

        for (spans) |sp| {
            var done: u64 = 0;
            while (done < sp.size) {
                if (stg_used == stg.size or bcnt == batch.len) {
                    flush_fn(self.ctx, cmd, &bi, stg, batch[0..bcnt], host_buf, to_host);
                    bcnt = 0;
                    stg_used = 0;
                }
                const chunk: u64 = @min(sp.size - done, stg.size - stg_used);
                batch[bcnt] = .{
                    .vram_buf = sp.vram_buf,
                    .vram_off = sp.vram_off + done,
                    .stg_off = stg_used,
                    .host_off = sp.host_off + @as(usize, @intCast(done)),
                    .size = chunk,
                };
                bcnt += 1;
                stg_used += chunk;
                done += chunk;
            }
        }
        flush_fn(self.ctx, cmd, &bi, stg, batch[0..bcnt], host_buf, to_host);
    }

    fn build_qsa_kv_spans(self: *const Qwen4Engine, saved_pos: u32, from_pos: u32, out_spans: *[q4c.qsa_layer_count * 5]QsaCopySpan) usize {
        const slot_bytes: u64 = if (self.kv_format == .bf16) (@as(u64, q4c.head_dim) * 2) else 160;
        const head_stride: u64 = @as(u64, self.ctx_cap) * slot_bytes;
        const saved_k_head: u64 = @as(u64, saved_pos) * slot_bytes;
        const saved_idx_bytes: u64 = @as(u64, saved_pos / 4) * @as(u64, q4c.idx_head_dim) * 2;
        const layer_stride: usize = @intCast(4 * saved_k_head + saved_idx_bytes);

        const kv_off_bytes: u64 = @as(u64, from_pos) * slot_bytes;
        const kv_copy_bytes: u64 = if (saved_pos > from_pos) (@as(u64, saved_pos - from_pos) * slot_bytes) else 0;
        const blk0: u64 = from_pos / 4;
        const blk1: u64 = saved_pos / 4;
        const idx_blk_bytes: u64 = @as(u64, q4c.idx_head_dim) * 2;
        const idx_off_bytes: u64 = blk0 * idx_blk_bytes;
        const idx_copy_bytes: u64 = if (blk1 > blk0) ((blk1 - blk0) * idx_blk_bytes) else 0;

        var n: usize = 0;
        for (0..q4c.qsa_layer_count) |q| {
            const lbase: usize = q * layer_stride;
            const ka = self.qsa_k_alloc[q];
            const va = self.qsa_v_alloc[q];
            const ia = self.qsa_idx_k_alloc[q];
            const k_buf = self.rt_arena.slabs[ka.slab_idx].buffer;
            const v_buf = self.rt_arena.slabs[va.slab_idx].buffer;
            const i_buf = self.rt_arena.slabs[ia.slab_idx].buffer;

            if (kv_copy_bytes > 0) {
                for (0..2) |h| {
                    out_spans[n] = .{
                        .vram_buf = k_buf,
                        .vram_off = ka.offset + @as(u64, h) * head_stride + kv_off_bytes,
                        .host_off = lbase + h * @as(usize, @intCast(saved_k_head)) + @as(usize, @intCast(kv_off_bytes)),
                        .size = kv_copy_bytes,
                    };
                    n += 1;
                }
                for (0..2) |h| {
                    out_spans[n] = .{
                        .vram_buf = v_buf,
                        .vram_off = va.offset + @as(u64, h) * head_stride + kv_off_bytes,
                        .host_off = lbase + (2 + h) * @as(usize, @intCast(saved_k_head)) + @as(usize, @intCast(kv_off_bytes)),
                        .size = kv_copy_bytes,
                    };
                    n += 1;
                }
            }
            if (idx_copy_bytes > 0) {
                out_spans[n] = .{
                    .vram_buf = i_buf,
                    .vram_off = ia.offset + idx_off_bytes,
                    .host_off = lbase + 4 * @as(usize, @intCast(saved_k_head)) + @as(usize, @intCast(idx_off_bytes)),
                    .size = idx_copy_bytes,
                };
                n += 1;
            }
        }
        return n;
    }

    fn checkpoint_matches_prefix(cp: *const Q4PrefixCheckpoint, prompt_ids: []const i32, mm_hash: u64, first_vis_pos: u32) bool {
        if (!cp.valid or cp.pos == 0 or cp.pos > prompt_ids.len or cp.tokens.len < cp.pos) return false;
        if (cp.mm_hash != mm_hash) {
            const vis_lim = @min(cp.first_vis_pos, first_vis_pos);
            if (cp.pos > vis_lim) return false;
        }
        return std.mem.eql(i32, cp.tokens[0..cp.pos], prompt_ids[0..cp.pos]);
    }

    fn save_prefix_checkpoint_lru(
        self: *Qwen4Engine,
        prompt_ids: []const i32,
        pos: u32,
        prev2: i32,
        prev1: i32,
        rope_delta: i32,
        mm_hash: u64,
        first_vis_pos: u32,
        pinned_slot: ?usize,
    ) void {
        if (pos == 0 or pos > prompt_ids.len) return;
        self.prefix_cache.lru_tick += 1;
        const tick = self.prefix_cache.lru_tick;

        // 1. Deduplicate: if an identical valid checkpoint already exists in the LRU pool, just touch it!
        for (&self.prefix_cache.checkpoints) |*cp| {
            if (cp.valid and cp.pos == pos and checkpoint_matches_prefix(cp, prompt_ids, mm_hash, first_vis_pos)) {
                cp.last_used_tick = tick;
                return;
            }
        }

        // 2. Pick an empty slot, or evict the least-recently-used slot (never evicting pinned_slot!).
        var slot: usize = 0;
        var found_empty: bool = false;
        var oldest_tick: u64 = std.math.maxInt(u64);
        for (self.prefix_cache.checkpoints, 0..) |cp, si| {
            if (pinned_slot != null and si == pinned_slot.?) continue;
            if (!cp.valid) {
                slot = si;
                found_empty = true;
                break;
            }
            if (cp.last_used_tick < oldest_tick) {
                oldest_tick = cp.last_used_tick;
                slot = si;
            }
        }
        if (!found_empty) self.prefix_cache.evictions += 1;

        var cp = &self.prefix_cache.checkpoints[slot];
        // Lazy-allocate host RAM buffers for this slot on first use (0 extra VRAM, unzeroed since overwritten immediately!)
        const state_bytes: usize = @intCast(self.state_buf.size);
        if (cp.state_ram.len < state_bytes) {
            if (cp.state_ram.len > 0) tiger.free_host_slice(u8, cp.state_ram);
            cp.state_ram = tiger.alloc_host_uninit(u8, state_bytes);
        }
        self.copy_gpu_to_host(self.state_buf, cp.state_ram);

        if (self.dflash) |df| {
            if (df.kv_buf.buffer != vk.VK_NULL_HANDLE) {
                const df_bytes: usize = @intCast(df.kv_buf.size);
                if (cp.df_kv_ram.len < df_bytes) {
                    if (cp.df_kv_ram.len > 0) tiger.free_host_slice(u8, cp.df_kv_ram);
                    cp.df_kv_ram = tiger.alloc_host_uninit(u8, df_bytes);
                }
                self.copy_gpu_to_host(df.kv_buf, cp.df_kv_ram);
            }
        }

        // Snapshot QSA KV + Indexer K for [0..pos) so branch switches are 100% self-contained & bit-exact!
        if (pos <= prefix_kv_max_tokens) {
            const need_kv = self.qsa_kv_snapshot_bytes(pos);
            if (cp.kv_ram.len < need_kv) {
                if (cp.kv_ram.len > 0) tiger.free_host_slice(u8, cp.kv_ram);
                const cap_pos: u32 = @intCast(@min(@as(u64, prefix_kv_max_tokens), tiger.align_up_u64(@max(pos, 512), 4096)));
                cp.kv_ram = tiger.alloc_host_uninit(u8, @max(need_kv, self.qsa_kv_snapshot_bytes(cap_pos)));
            }
            var spans: [q4c.qsa_layer_count * 5]QsaCopySpan = undefined;
            const n_sp = self.build_qsa_kv_spans(pos, 0, &spans);
            self.exec_qsa_kv_spans(spans[0..n_sp], cp.kv_ram, true);
            cp.has_kv = true;
        } else {
            cp.has_kv = false;
        }

        if (cp.tokens.len < pos) {
            if (cp.tokens.len > 0) tiger.free_host_slice(i32, cp.tokens);
            const cap_tok: usize = @intCast(tiger.align_up_u64(@max(pos, 512), 4096));
            cp.tokens = tiger.alloc_host_uninit(i32, @max(pos, cap_tok));
        }
        @memcpy(cp.tokens[0..pos], prompt_ids[0..pos]);

        cp.valid = true;
        cp.pos = pos;
        cp.prev2 = prev2;
        cp.prev1 = prev1;
        cp.rope_delta = rope_delta;
        cp.mm_hash = mm_hash;
        cp.first_vis_pos = first_vis_pos;
        cp.last_used_tick = tick;
    }

    fn restore_prefix_checkpoint(self: *Qwen4Engine, slot: usize, live_common: usize) void {
        tiger.assert(slot < self.prefix_cache.checkpoints.len and self.prefix_cache.checkpoints[slot].valid);
        const cp = &self.prefix_cache.checkpoints[slot];
        self.copy_host_to_gpu(cp.state_ram, self.state_buf);
        if (self.dflash) |df| {
            if (df.kv_buf.buffer != vk.VK_NULL_HANDLE and cp.df_kv_ram.len >= df.kv_buf.size) {
                self.copy_host_to_gpu(cp.df_kv_ram, df.kv_buf);
            }
        }
        // Only restore the QSA KV + Indexer K suffix [live_common .. cp.pos) that diverged from live VRAM!
        if (cp.pos > live_common) {
            tiger.assert(cp.has_kv);
            var spans: [q4c.qsa_layer_count * 5]QsaCopySpan = undefined;
            const n_sp = self.build_qsa_kv_spans(cp.pos, @intCast(live_common), &spans);
            self.exec_qsa_kv_spans(spans[0..n_sp], cp.kv_ram, false);
        }
    }

    fn record_reset(self: *const Qwen4Engine) void {
        const bi: vk.VkCommandBufferBeginInfo = .{};
        tiger.assert_vk(self.ctx.vkBeginCommandBuffer(self.cmd_reset, &bi));
        self.ctx.vkCmdFillBuffer(self.cmd_reset, self.state_buf.buffer, 0, self.state_buf.size, 0);
        self.ctx.cmd_full_barrier(self.cmd_reset);
        tiger.assert_vk(self.ctx.vkEndCommandBuffer(self.cmd_reset));
    }

    /// Reset live GPU state only (preserves the host-RAM prefix LRU pool for multi-branch/multi-agent sessions!).
    fn reset_gpu_state(self: *Qwen4Engine) void {
        self.ctx.submit_and_wait(self.cmd_reset);
        self.ctrl.pos = 0;
        self.ctrl.rope_delta = 0;
        self.ctrl.mrope_active = 0;
        self.ctrl.vis_embed_base = 0;
        self.prefix_cache.session_len = 0;
        self.prefix_cache.session_mm_hash = 0;
        self.prefix_cache.session_first_vis_pos = std.math.maxInt(u32);
        self.prefix_cache.gpu_live_at_pos = 0;
        self.prefix_cache.gpu_live_prev2 = q4c.pad_token_id;
        self.prefix_cache.gpu_live_prev1 = q4c.pad_token_id;
        self.prefix_cache.gpu_live_rope_delta = 0;
    }

    fn reset_state(self: *Qwen4Engine) void {
        self.reset_gpu_state();
        self.invalidate_prefix_cache();
    }

    fn record_hc_read(self: *const Qwen4Engine, cmd: vk.VkCommandBuffer, hc: *const q4w.HyperConnWeights, B: u32, want_inject: bool) void {
        self.record_hc_read_at(cmd, hc, B, want_inject, self.h_norm_h, self.hc_mid, self.hc_mid_h);
    }

    fn record_hc_read_at(
        self: *const Qwen4Engine,
        cmd: vk.VkCommandBuffer,
        hc: *const q4w.HyperConnWeights,
        B: u32,
        want_inject: bool,
        h_norm_h_addr: u64,
        hc_mid_addr: u64,
        hc_mid_h_addr: u64,
    ) void {
        // 1. Vectorized Grouped Gemma (1+w) RMSNorm on hyper -> h_norm_h (F16)
        self.pipes.dispatch(cmd, self.pipes.ops, Q4OpsPC{
            .a0 = self.hyper,
            .a1 = hc.hc_norm,
            .a2 = h_norm_h_addr,
            .a3 = 0,
            .B = B,
            .N = 0,
            .mode = 1,
        }, q4c.hc_count, B, 1);
        self.ctx.cmd_compute_barrier(cmd);

        // 2. Low-rank mix_down [256, 8192] + block_inject (both read h_norm_h -> run in parallel!)
        //    For 8-bit weights (i8/fp8) at B=1..8, split K across Grid.z=4 and sum partials inside qwen4_hc_up_mix.
        //    For INT8 B=64*k prefill, split K=8192 across Grid.z=4 in WMMA and sum+silu ONCE in ops mode 6!
        var hc_split_k: u32 = 1;
        if (B <= 8 and (hc.down.kind == .i8 or hc.down.kind == .fp8)) {
            hc_split_k = 4;
            const d_spec_b: u32 = if (B == 8) 4 else B;
            const d_gy: u32 = B / d_spec_b;
            const pc: kernels.LinearPC = .{
                .w_addr = hc.down.data,
                .s_addr = hc.down.scales,
                .x_h_addr = h_norm_h_addr,
                .y_addr = hc_mid_addr,
                .rows = hc.down.rows,
                .cols = hc.down.cols,
                .global_scale = hc.down.global_scale,
                .B = d_spec_b,
                .add_residual = 0,
            };
            const pair = if (hc.down.kind == .i8) self.pipes.linear_i8.pair(d_spec_b) else self.pipes.linear_fp8.pair(d_spec_b);
            self.pipes.dispatch(cmd, pair, pc, (hc.down.rows + 15) / 16, d_gy, hc_split_k);
        } else if (B >= 64 and (B % 64) == 0 and hc.down.kind == .i8 and self.pipes.linear_wmma_i8.pipe != vk.VK_NULL_HANDLE) {
            hc_split_k = 4;
            const pc: kernels.LinearWmmaPC = .{
                .w_addr = hc.down.data,
                .s_addr = hc.down.scales,
                .x_h_addr = h_norm_h_addr,
                .y_addr = hc_mid_addr,
                .N = hc.down.rows,
                .K = hc.down.cols,
                .global_scale = hc.down.global_scale,
                .add_residual = 0,
            };
            self.pipes.dispatch(cmd, self.pipes.linear_wmma_i8, pc, (hc.down.rows + 63) / 64, B / 64, hc_split_k);
        } else {
            self.pipes.cmd_linear(cmd, &hc.down, h_norm_h_addr, hc_mid_addr, B, false);
        }
        if (want_inject) {
            self.pipes.cmd_linear_bf16(cmd, &hc.block_inject, h_norm_h_addr, self.hc_inj, B);
        }
        self.ctx.cmd_compute_barrier(cmd);

        // 3. Fused silu(hc_mid/4) + hc.up + mean_s(sigmoid(up)*h_norm_h) -> sub_in_h [B, 2048] F16!
        if (B >= 64 and (B % 64) == 0 and self.pipes.hc_up_mix_wmma.pipe != vk.VK_NULL_HANDLE) {
            // Reduce split-K slices + apply silu(x*0.25) (* 1/16 if INT8) ONCE -> hc_mid_h [B, 256] F16!
            self.pipes.dispatch(cmd, self.pipes.ops, Q4OpsPC{
                .a0 = hc_mid_addr,
                .a1 = hc_mid_h_addr,
                .a2 = 0,
                .a3 = 0,
                .B = B,
                .N = (hc_split_k << 1) | @as(u32, if (hc.up.kind == .i8) 1 else 0),
                .mode = 6,
            }, B, 1, 1);
            self.ctx.cmd_compute_barrier(cmd);

            self.pipes.dispatch(cmd, self.pipes.hc_up_mix_wmma, Q4HcUpMixPC{
                .w_addr = hc.up.data,
                .s_addr = hc.up.scales,
                .hc_mid_addr = hc_mid_h_addr,
                .h_norm_h_addr = h_norm_h_addr,
                .sub_in_h_addr = self.sub_in_h,
                .global_scale = hc.up.global_scale,
                .mode = @intFromEnum(hc.up.kind),
                .split_k = 1,
                .total_B = B,
            }, q4c.hidden_dim / 16, B / 64, 1);
        } else {
            const spec_b: u32 = if (B == 64) 8 else B;
            const gy: u32 = if (B == 64) 8 else 1;
            self.pipes.dispatch(cmd, self.pipes.hc_up_mix.pair(spec_b), Q4HcUpMixPC{
                .w_addr = hc.up.data,
                .s_addr = hc.up.scales,
                .hc_mid_addr = hc_mid_addr,
                .h_norm_h_addr = h_norm_h_addr,
                .sub_in_h_addr = self.sub_in_h,
                .global_scale = hc.up.global_scale,
                .mode = @intFromEnum(hc.up.kind),
                .split_k = hc_split_k,
                .total_B = B,
            }, q4c.hidden_dim / 16, gy, 1);
        }
        self.ctx.cmd_compute_barrier(cmd);
    }

    fn record_hc_inject(self: *const Qwen4Engine, cmd: vk.VkCommandBuffer, B: u32, fused_shared: bool) void {
        self.pipes.dispatch(cmd, self.pipes.ops, Q4OpsPC{
            .a0 = self.hyper,
            .a1 = self.sub_out,
            .a2 = self.hc_inj,
            .a3 = if (fused_shared) self.shared_down else 0,
            .a4 = if (fused_shared) self.shared_gu else 0,
            .B = B,
            .N = 0,
            .mode = 4,
        }, q4c.hidden_dim / 256, B, 1);
        self.ctx.cmd_compute_barrier(cmd);
    }

    fn find_dflash_next_tap_idx(layer_idx: u32) ?u32 {
        for (q4c.dflash_target_layers, 0..) |tl, idx| {
            if (tl + 1 == layer_idx) return @intCast(idx);
        }
        return null;
    }

    fn find_dflash_tap_idx(layer_idx: u32) ?u32 {
        for (q4c.dflash_target_layers, 0..) |tl, idx| {
            if (tl == layer_idx) return @intCast(idx);
        }
        return null;
    }

    pub fn emit_dflash_tap(self: *const Qwen4Engine, cmd: vk.VkCommandBuffer, df: *const q4df.DFlash2, B: u32, tap_idx: u32, src_addr: u64) void {
        const shader_mode: u32 = if (df.tap_mode == 2 or df.tap_mode == 4 or df.tap_mode == 5) 2 else df.tap_mode;
        self.pipes.dispatch(cmd, df.pipe_ops, q4df.Q4DFlashPC{
            .a0 = src_addr,
            .a1 = self.aux_h,
            .a2 = 0,
            .a3 = 0,
            .a4 = 0,
            .a5 = 0,
            .a6 = 0,
            .p0 = tap_idx,
            .p1 = shader_mode,
            .mode = 7,
        }, q4c.hidden_dim / 128, B, 1);
        self.ctx.cmd_compute_barrier(cmd);
    }

    fn record_spec_commit(self: *const Qwen4Engine, cmd: vk.VkCommandBuffer) void {
        const df = self.dflash.?;
        const bi: vk.VkCommandBufferBeginInfo = .{};
        tiger.assert_vk(self.ctx.vkResetCommandBuffer(cmd, 0));
        tiger.assert_vk(self.ctx.vkBeginCommandBuffer(cmd, &bi));

        const d_pos_addr = self.ctrl_buf.address + @offsetOf(Qwen4ControlBlock, "pos");
        const d_nacc_addr = self.ctrl_buf.address + @offsetOf(Qwen4ControlBlock, "n_accepted");

        // 1. Commit 0..n_accepted-1 across ALL 30 GDN layers + PLE + 10 QSA tails in parallel (~0.17 ms)!
        self.pipes.dispatch(cmd, self.pipes.spec_commit, Q4SpecCommitPC{
            .a0 = self.gdn_state[0],
            .a1 = self.gdn_vlog_qkv_conv,
            .a2 = self.gdn_vlog_ab,
            .a3 = 0,
            .a4 = self.gdn_meta_addr,
            .a5 = d_nacc_addr,
            .mode = 0,
        }, q4c.gdn_v_heads, q4c.gdn_layer_count, 1);

        self.pipes.dispatch(cmd, self.pipes.spec_commit, Q4SpecCommitPC{
            .a0 = self.gdn_conv_state[0],
            .a1 = self.gdn_vlog_qkvz_in,
            .a2 = d_nacc_addr,
            .a3 = 0,
            .a4 = 0,
            .a5 = 0,
            .mode = 1,
        }, q4c.gdn_conv_dim / 128, q4c.gdn_layer_count, 1);

        self.pipes.dispatch(cmd, self.pipes.spec_commit, Q4SpecCommitPC{
            .a0 = self.ple_conv_state,
            .a1 = self.ple_gvn,
            .a2 = d_nacc_addr,
            .a3 = 0,
            .a4 = 0,
            .a5 = 0,
            .mode = 2,
        }, q4c.hc_dim / 128, 1, 1);

        self.pipes.dispatch(cmd, self.pipes.spec_commit, Q4SpecCommitPC{
            .a0 = self.qsa_idx_tail[0],
            .a1 = self.qsa_vlog_idx_k,
            .a2 = self.qsa_meta_addr,
            .a3 = d_pos_addr,
            .a4 = d_nacc_addr,
            .a5 = 0,
            .mode = 3,
        }, q4c.qsa_layer_count, 1, 1);

        // 2. Append the n_accepted target features (aux_h[0..n_accepted-1]) into DFlash2 draft KV cache!
        df.emit_ctx_append(cmd, 8, &self.pipes.linear, self.pipes.linear_wmma, self.aux_h, d_pos_addr, d_nacc_addr);

        tiger.assert_vk(self.ctx.vkEndCommandBuffer(cmd));
    }

    fn record_forward(self: *const Qwen4Engine, cmd: vk.VkCommandBuffer, B: u32, run_lm_head: bool, verify_mode: bool, prof: ?*Q4StageProfiler) void {
        const bi: vk.VkCommandBufferBeginInfo = .{};
        tiger.assert_vk(self.ctx.vkResetCommandBuffer(cmd, 0));
        tiger.assert_vk(self.ctx.vkBeginCommandBuffer(cmd, &bi));
        if (prof) |pr| pr.begin(cmd);

        const d_pos_addr = self.ctrl_buf.address + @offsetOf(Qwen4ControlBlock, "pos");
        const d_tokens_addr = self.ctrl_buf.address + @offsetOf(Qwen4ControlBlock, "tokens");
        const d_out_tok_addr = self.ctrl_buf.address + @offsetOf(Qwen4ControlBlock, "out_tokens");
        const d_sample_addr = self.ctrl_buf.address + @offsetOf(Qwen4ControlBlock, "sample_inv_temp");

        self.rec_embed(cmd, B, prof);

        var l: u32 = 0;
        while (l < q4c.layer_count) : (l += 1) {
            self.rec_attn_block(cmd, l, B, verify_mode, prof);
            const log_addr = self.routed_log_buf.address + @as(u64, l) * B * q4c.top_k_experts * 4;
            self.rec_mlp_pre(cmd, l, B, prof, log_addr, true);
            self.rec_mlp_experts(cmd, l, B, prof);
            self.rec_mlp_post(cmd, l, B, prof);
        }

        // Non-verify passes (prefill B=64/B=8/B=1 and B=1 decode) append target context into DFlash2 KV immediately!
        if (self.dflash) |df| {
            if (!verify_mode) {
                df.emit_ctx_append(cmd, B, &self.pipes.linear, self.pipes.linear_wmma, self.aux_h, d_pos_addr, 0);
                prof_mark(prof, cmd, .df_ctx);
            }
        }

        if (run_lm_head) {
            // Final hyper_connection_mixer -> sub_in_h [B, 2048] F16 -> FP8 LM head + Argmax/Gumbel-Max!
            self.record_hc_read(cmd, &self.weights.final_hc, B, false);
            prof_mark(prof, cmd, .hc_read);

            self.pipes.dispatch(cmd, self.pipes.lm_head.pair(B), kernels.LmHeadPC{
                .w_addr = self.weights.lm_head.data,
                .s_addr = self.weights.lm_head.scales,
                .x_addr = self.sub_in_h,
                .blk_val_addr = self.lm_blk_val,
                .blk_idx_addr = self.lm_blk_idx,
                .out_tokens_addr = d_out_tok_addr,
                .d_pos_addr = d_pos_addr,
                .d_tokens_addr = d_tokens_addr,
                .sample_cfg_addr = d_sample_addr,
                .V = q4c.vocab_size,
                .global_scale = 1.0,
                .B = B,
                .stage = 0,
                .advance_b1 = 0,
            }, 512, 1, 1);
            self.ctx.cmd_compute_barrier(cmd);

            self.pipes.dispatch(cmd, self.pipes.lm_head.pair(B), kernels.LmHeadPC{
                .w_addr = self.weights.lm_head.data,
                .s_addr = self.weights.lm_head.scales,
                .x_addr = self.sub_in_h,
                .blk_val_addr = self.lm_blk_val,
                .blk_idx_addr = self.lm_blk_idx,
                .out_tokens_addr = d_out_tok_addr,
                .d_pos_addr = d_pos_addr,
                .d_tokens_addr = d_tokens_addr,
                .sample_cfg_addr = d_sample_addr,
                .V = q4c.vocab_size,
                .global_scale = 1.0,
                .B = B,
                .stage = 1,
                .advance_b1 = 0,
            }, B, 1, 1);
            prof_mark(prof, cmd, .lm_head);
        }

        tiger.assert_vk(self.ctx.vkEndCommandBuffer(cmd));
    }

    fn rec_embed(self: *const Qwen4Engine, cmd: vk.VkCommandBuffer, B: u32, prof: ?*Q4StageProfiler) void {
        const d_tokens_addr = self.ctrl_buf.address + @offsetOf(Qwen4ControlBlock, "tokens");
        const d_vis_base_addr = self.ctrl_buf.address + @offsetOf(Qwen4ControlBlock, "vis_embed_base");
        const d_vis_slot_addr = self.ctrl_buf.address + @offsetOf(Qwen4ControlBlock, "vis_slot");
        // 0. Embed lookup + 4x stream repeat -> hyper [B, 4, 2048] F32 (splices visual embeddings when vis_slot[b] >= 0!)
        self.pipes.dispatch(cmd, self.pipes.ops, Q4OpsPC{
            .a0 = self.weights.embed_tokens,
            .a1 = d_tokens_addr,
            .a2 = self.hyper,
            .a3 = d_vis_base_addr,
            .a4 = d_vis_slot_addr,
            .B = B,
            .N = 0,
            .mode = 0,
        }, B, 1, 1);
        self.ctx.cmd_compute_barrier(cmd);
        prof_mark(prof, cmd, .embed);
    }

    /// PLE (layer 1) + attention/GDN sub-block + residual inject for one layer.
    fn rec_attn_block(self: *const Qwen4Engine, cmd: vk.VkCommandBuffer, l: u32, B: u32, verify_mode: bool, prof: ?*Q4StageProfiler) void {
        const d_pos_addr = self.ctrl_buf.address + @offsetOf(Qwen4ControlBlock, "pos");
        const lw = &self.weights.layers[l];
        const tap_idx_opt = if (self.dflash != null) find_dflash_tap_idx(l) else null;
        // Optional pre-layer DFlash2 tap (when tap_after_layer == false and tap_mode != 2)
        if (self.dflash) |df| {
            if (tap_idx_opt) |ti| {
                if (!df.tap_after_layer and df.tap_mode != 2) {
                    self.emit_dflash_tap(cmd, df, B, ti, self.hyper);
                }
            }
        }

        // Layer 1 PLE / Engram injection (before attn_hyper_connection!)
        if (l == q4c.ple_layer_idx) {
            const ple = &self.weights.ple;
            self.pipes.cmd_linear(cmd, &ple.key_proj, self.ple_in_h_buf.address, self.ple_k, B, false);
            self.pipes.cmd_linear(cmd, &ple.value_proj, self.ple_in_h_buf.address, self.ple_v, B, false);
            self.ctx.cmd_compute_barrier(cmd);

            self.pipes.dispatch(cmd, self.pipes.ple, Q4PlePC{
                .a0 = self.ple_k,
                .a1 = self.ple_v,
                .a2 = self.hyper,
                .a3 = ple.norm_key,
                .a4 = ple.norm_query,
                .a5 = ple.norm_conv,
                .a6 = self.ple_gv,
                .a7 = self.ple_gvn,
                .B = B,
                .mode = 0,
            }, q4c.hc_count, B, 1);
            self.ctx.cmd_compute_barrier(cmd);

            self.pipes.dispatch(cmd, self.pipes.ple, Q4PlePC{
                .a0 = self.hyper,
                .a1 = self.ple_gv,
                .a2 = self.ple_gvn,
                .a3 = ple.conv1d_w,
                .a4 = self.ple_conv_state,
                .a5 = 0,
                .a6 = 0,
                .a7 = 0,
                .B = B,
                .mode = if (verify_mode) 2 else 1,
            }, q4c.hc_dim / 64, 1, 1);
            self.ctx.cmd_compute_barrier(cmd);
            prof_mark(prof, cmd, .ple);
        }

        // ---- Attention / GDN Block ----
        self.record_hc_read(cmd, &lw.attn_hc, B, true);
        prof_mark(prof, cmd, .hc_read);

        // Zero-overhead DFlash2 target tap: captures layers[19,23,27,31,35] output via next layer's attn_hc sub_in_h!
        if (self.dflash) |df| {
            if (df.tap_mode == 2 and df.tap_after_layer) {
                if (find_dflash_next_tap_idx(l)) |ti| {
                    self.emit_dflash_tap(cmd, df, B, ti, self.sub_in_h);
                }
            } else if (tap_idx_opt) |ti| {
                if (df.tap_mode == 2 and !df.tap_after_layer) {
                    self.emit_dflash_tap(cmd, df, B, ti, self.sub_in_h);
                }
            }
        }

        if (!lw.is_qsa) {
            const gs = q4c.gdn_slot_of_layer(l);
            const g = &lw.gdn;
            const qkvz_in_addr = if (verify_mode) (self.gdn_vlog_qkvz_in + @as(u64, gs) * 8 * q4c.gdn_qkvz_dim * 4) else self.qkv_buf;
            const qkv_cv_addr = if (verify_mode) (self.gdn_vlog_qkv_conv + @as(u64, gs) * 8 * q4c.gdn_conv_dim * 4) else self.qkv_conv;
            const ab_addr = if (verify_mode) (self.gdn_vlog_ab + @as(u64, gs) * 8 * q4c.gdn_ab_dim * 4) else self.ab_buf;

            // Concatenated qkv+z [12288,2048] + concatenated a+b [64,2048] in parallel (2 dispatches instead of 4)!
            self.pipes.cmd_linear(cmd, &g.in_proj_qkvz, self.sub_in_h, qkvz_in_addr, B, false);
            self.pipes.cmd_linear_bf16(cmd, &g.in_proj_ab, self.sub_in_h, ab_addr, B);
            self.ctx.cmd_compute_barrier(cmd);
            prof_mark(prof, cmd, .gdn_proj);

            // Causal conv1d (k=4) + SiLU (fast 128-WG ops mode 7 for non-verify; gdn mode 3 for verify!)
            if (!verify_mode) {
                self.pipes.dispatch(cmd, self.pipes.ops, Q4OpsPC{
                    .a0 = qkvz_in_addr,
                    .a1 = g.conv1d_w,
                    .a2 = self.gdn_conv_state[gs],
                    .a3 = qkv_cv_addr,
                    .B = B,
                    .N = 0,
                    .mode = 7,
                }, q4c.gdn_conv_dim / 64, 1, 1);
            } else {
                self.pipes.dispatch(cmd, self.pipes.gdn, Q4GdnPC{
                    .a0 = qkvz_in_addr,
                    .a1 = g.conv1d_w,
                    .a2 = self.gdn_conv_state[gs],
                    .a3 = qkv_cv_addr,
                    .a4 = 0,
                    .a5 = 0,
                    .a6 = 0,
                    .a7 = 0,
                    .a8 = 0,
                    .a9 = 0,
                    .B = B,
                    .mode = 3,
                }, q4c.gdn_conv_dim / 512, 1, 1);
            }
            self.ctx.cmd_compute_barrier(cmd);
            prof_mark(prof, cmd, .gdn_conv);

            // Gated Delta Rule state update + RMSNormGated -> gdn_out_h
            if (!verify_mode and B >= 64) {
                self.pipes.dispatch(cmd, self.pipes.gdn_prep, Q4GdnFastPC{
                    .a0 = qkv_cv_addr,
                    .a1 = qkvz_in_addr,
                    .a2 = ab_addr,
                    .a3 = g.a_log,
                    .a4 = g.dt_bias,
                    .B = B,
                    .mode = 0,
                }, q4c.gdn_k_heads, B, 1);
                self.ctx.cmd_compute_barrier(cmd);

                self.pipes.dispatch(cmd, self.pipes.gdn_state_fast, Q4GdnFastPC{
                    .a0 = qkv_cv_addr,
                    .a1 = qkvz_in_addr,
                    .a2 = ab_addr,
                    .a3 = self.gdn_state[gs],
                    .B = B,
                    .mode = 0,
                }, q4c.gdn_v_heads, 2, 1);
                self.ctx.cmd_compute_barrier(cmd);

                self.pipes.dispatch(cmd, self.pipes.gdn_prep, Q4GdnFastPC{
                    .a0 = qkv_cv_addr,
                    .a1 = qkvz_in_addr,
                    .a2 = g.norm_w,
                    .a3 = self.gdn_out_h,
                    .B = B,
                    .mode = 1,
                }, q4c.gdn_v_heads, B, 1);
            } else {
                self.pipes.dispatch(cmd, self.pipes.gdn, Q4GdnPC{
                    .a0 = qkv_cv_addr,
                    .a1 = qkvz_in_addr,
                    .a2 = ab_addr,
                    .a3 = 0,
                    .a4 = g.a_log,
                    .a5 = g.dt_bias,
                    .a6 = g.norm_w,
                    .a7 = self.gdn_state[gs],
                    .a8 = self.gdn_out_h,
                    .a9 = if (verify_mode) self.gdn_s_scratch else 0,
                    .B = B,
                    .mode = if (verify_mode) 2 else 1,
                }, q4c.gdn_v_heads, 1, 1);
            }
            self.ctx.cmd_compute_barrier(cmd);
            prof_mark(prof, cmd, .gdn_state);

            // out_proj -> sub_out
            self.pipes.cmd_linear(cmd, &g.out_proj, self.gdn_out_h, self.sub_out, B, false);
            self.ctx.cmd_compute_barrier(cmd);
            prof_mark(prof, cmd, .gdn_proj);
        } else {
            const qs = q4c.qsa_slot_of_layer(l);
            const q = &lw.qsa;
            // Concatenated Q + K + V + Indexer QK [9856, 2048] in ONE single dispatch (4 -> 1, full WMMA at B=64)!
            self.pipes.cmd_linear(cmd, &q.qkv_idx_proj, self.sub_in_h, self.qkv_buf, B, false);
            self.ctx.cmd_compute_barrier(cmd);
            prof_mark(prof, cmd, .qsa_proj);

            const kv_fmt_u32: u32 = @backingInt(self.kv_format);
            // Main QSA prep (split Q/gate, norm, RoPE, KV store) + Indexer prep (4-tok block compress)
            self.pipes.dispatch(cmd, self.pipes.qsa_prep, Q4QsaPrepPC{
                .a0 = self.qkv_buf,
                .a1 = 0,
                .a2 = 0,
                .a3 = q.q_norm,
                .a4 = q.k_norm,
                .a5 = self.qsa_q,
                .a6 = self.qsa_gate,
                .a7 = self.qsa_k_cache[qs],
                .a8 = self.qsa_v_cache[qs],
                .a9 = d_pos_addr,
                .B = B,
                .cap = self.ctx_cap,
                .mode = 0,
                .kv_fmt = kv_fmt_u32,
            }, q4c.head_count + q4c.kv_head_count, B, 1);

            if (!verify_mode and B >= 64) {
                self.pipes.dispatch(cmd, self.pipes.qsa_prep, Q4QsaPrepPC{
                    .a0 = self.qkv_buf,
                    .a1 = q.idx_q_norm,
                    .a2 = 0,
                    .a3 = self.idx_q,
                    .a4 = 0,
                    .a5 = 0,
                    .a6 = d_pos_addr,
                    .a7 = 0,
                    .a8 = 0,
                    .a9 = 0,
                    .B = B,
                    .cap = self.ctx_cap,
                    .mode = 3,
                    .kv_fmt = kv_fmt_u32,
                }, q4c.idx_heads, B, 1);
                self.pipes.dispatch(cmd, self.pipes.qsa_prep, Q4QsaPrepPC{
                    .a0 = self.qkv_buf,
                    .a1 = q.idx_q_norm,
                    .a2 = q.idx_k_norm,
                    .a3 = self.idx_q,
                    .a4 = self.qsa_idx_tail[qs],
                    .a5 = self.qsa_idx_k_cache[qs],
                    .a6 = d_pos_addr,
                    .a7 = 0,
                    .a8 = 0,
                    .a9 = 0,
                    .B = B,
                    .cap = self.ctx_cap,
                    .mode = 4,
                    .kv_fmt = kv_fmt_u32,
                }, 1, 1, 1);
            } else {
                self.pipes.dispatch(cmd, self.pipes.qsa_prep, Q4QsaPrepPC{
                    .a0 = self.qkv_buf,
                    .a1 = q.idx_q_norm,
                    .a2 = q.idx_k_norm,
                    .a3 = self.idx_q,
                    .a4 = self.qsa_idx_tail[qs],
                    .a5 = self.qsa_idx_k_cache[qs],
                    .a6 = d_pos_addr,
                    .a7 = if (verify_mode) (self.qsa_vlog_idx_k + @as(u64, qs) * 8 * q4c.idx_head_dim * 4) else 0,
                    .a8 = 0,
                    .a9 = 0,
                    .B = B,
                    .cap = self.ctx_cap,
                    .mode = if (verify_mode) 2 else 1,
                    .kv_fmt = kv_fmt_u32,
                }, 1, 1, 1);
            }
            self.ctx.cmd_compute_barrier(cmd);
            prof_mark(prof, cmd, .qsa_prep);

            // QSA Indexer scoring (4 rows share each idx_k load!) + O(N) Radix Top-512 block selection
            const score_wgs: u32 = @min((self.ctx_cap / 4 + 3) / 4, 256);
            self.pipes.dispatch(cmd, self.pipes.qsa_attn, Q4QsaAttnPC{
                .a0 = self.idx_q,
                .a1 = self.qsa_idx_k_cache[qs],
                .a2 = self.idx_scores,
                .a3 = d_pos_addr,
                .a4 = 0,
                .a5 = 0,
                .a6 = 0,
                .B = B,
                .cap = self.ctx_cap,
                .mode = 0,
                .kv_fmt = kv_fmt_u32,
            }, score_wgs, (B + 3) / 4, 1);
            self.ctx.cmd_compute_barrier(cmd);
            prof_mark(prof, cmd, .qsa_idx_score);

            self.pipes.dispatch(cmd, self.pipes.qsa_attn, Q4QsaAttnPC{
                .a0 = self.idx_scores,
                .a1 = self.idx_sel,
                .a2 = d_pos_addr,
                .a3 = 0,
                .a4 = 0,
                .a5 = 0,
                .a6 = 0,
                .B = B,
                .cap = self.ctx_cap,
                .mode = 1,
                .kv_fmt = kv_fmt_u32,
            }, B, 1, 1);
            self.ctx.cmd_compute_barrier(cmd);
            prof_mark(prof, cmd, .qsa_idx_top512);

            // GQA-8 Shared Split-K Sparse FlashAttention + sigmoid output gate -> qsa_attn_h
            // Uniform n_splits=8 for B<=8 keeps FlashAttention split-K reduction bit-identical across B=1/2/4/8!
            const n_splits: u32 = if (B <= 8) 8 else 1;
            self.pipes.dispatch(cmd, self.pipes.qsa_attn, Q4QsaAttnPC{
                .a0 = self.qsa_q,
                .a1 = self.qsa_gate,
                .a2 = self.qsa_k_cache[qs],
                .a3 = self.qsa_v_cache[qs],
                .a4 = self.idx_sel,
                .a5 = if (n_splits == 1) self.qsa_attn_h else self.qsa_split_buf,
                .a6 = d_pos_addr,
                .B = B,
                .cap = self.ctx_cap,
                .mode = 2,
                .kv_fmt = kv_fmt_u32,
                .n_splits = n_splits,
            }, q4c.kv_head_count * n_splits, B, 1);
            self.ctx.cmd_compute_barrier(cmd);
            if (n_splits > 1) {
                self.pipes.dispatch(cmd, self.pipes.qsa_attn, Q4QsaAttnPC{
                    .a0 = self.qsa_split_buf,
                    .a1 = self.qsa_gate,
                    .a2 = self.qsa_attn_h,
                    .a3 = 0,
                    .a4 = 0,
                    .a5 = 0,
                    .a6 = 0,
                    .B = B,
                    .cap = self.ctx_cap,
                    .mode = 3,
                    .kv_fmt = kv_fmt_u32,
                    .n_splits = n_splits,
                }, q4c.head_count, B, 1);
                self.ctx.cmd_compute_barrier(cmd);
            }
            prof_mark(prof, cmd, .qsa_attn);

            // o_proj -> sub_out
            self.pipes.cmd_linear(cmd, &q.o_proj, self.qsa_attn_h, self.sub_out, B, false);
            self.ctx.cmd_compute_barrier(cmd);
            prof_mark(prof, cmd, .qsa_proj);
        }

        self.record_hc_inject(cmd, B, false);
        prof_mark(prof, cmd, .hc_inject);
    }

    /// MLP hyper-connection read + router + shared gate_up + top-8 routing into `log_addr` / router_w.
    /// `build_table` = false leaves the ExpertTable to the caller (layer-major super-chunk prefill).
    fn rec_mlp_pre(self: *const Qwen4Engine, cmd: vk.VkCommandBuffer, l: u32, B: u32, prof: ?*Q4StageProfiler, log_addr: u64, build_table: bool) void {
        const lw = &self.weights.layers[l];
        const tap_idx_opt = if (self.dflash != null) find_dflash_tap_idx(l) else null;
        // ---- MoE + Shared Expert Block ----
        self.record_hc_read(cmd, &lw.mlp_hc, B, true);
        prof_mark(prof, cmd, .hc_read);

        // Optional mlp_hc sub_in_h tap (tap_mode == 4)
        if (self.dflash) |df| {
            if (tap_idx_opt) |ti| {
                if (df.tap_mode == 4) {
                    self.emit_dflash_tap(cmd, df, B, ti, self.sub_in_h);
                }
            }
        }

        // Router (BF16 exact) + Shared expert gate_up (NVFP4) in parallel!
        self.pipes.cmd_linear_bf16(cmd, &lw.router, self.sub_in_h, self.router_logits, B);
        self.pipes.cmd_linear(cmd, &lw.shared_gate_up, self.sub_in_h, self.shared_gu, B, false);
        self.ctx.cmd_compute_barrier(cmd);
        prof_mark(prof, cmd, .router_sh);

        // 256-expert softmax top-8 routing (logs routed IDs for CPU LRU cache!) + shared SwiGLU/gate
        if (B == 64) {
            // Parallel 64-WG softmax+top-8 + shared SwiGLU/gate, then zero-barrier 1-WG ExpertTable64 scatter!
            self.pipes.dispatch(cmd, self.pipes.moe_b64, Q4MoeB64PC{
                .a0 = self.router_logits,
                .a1 = log_addr,
                .a2 = self.router_w,
                .a3 = 0,
                .a4 = 0,
                .a5 = 0,
                .mode = 0,
            }, 64, 1, 1);
            self.pipes.dispatch(cmd, self.pipes.ops, Q4OpsPC{
                .a0 = self.sub_in_h,
                .a1 = lw.shared_expert_gate,
                .a2 = self.shared_gu,
                .a3 = self.shared_act_h,
                .B = B,
                .N = 0,
                .mode = 5,
            }, B, 1, 1);
            self.ctx.cmd_compute_barrier(cmd);
            if (build_table) {
                self.pipes.dispatch(cmd, self.pipes.moe_b64, Q4MoeB64PC{
                    .a0 = log_addr,
                    .a1 = self.router_w,
                    .a2 = self.expert_groups,
                    .a3 = 0,
                    .a4 = 0,
                    .a5 = 0,
                    .mode = 3,
                }, q4c.expert_count, 1, 1);
                self.ctx.cmd_compute_barrier(cmd);
            }
        } else {
            self.pipes.dispatch(cmd, self.pipes.route_topk, Q4RoutePC{
                .logits_addr = self.router_logits,
                .out_ids_addr = log_addr,
                .out_w_addr = self.router_w,
                .groups_addr = self.expert_groups,
                .vram_mask_addr = self.weights.experts.layer_vram_mask(l),
                .B = B,
            }, 1, 1, 1);
            self.pipes.dispatch(cmd, self.pipes.ops, Q4OpsPC{
                .a0 = self.sub_in_h,
                .a1 = lw.shared_expert_gate,
                .a2 = self.shared_gu,
                .a3 = self.shared_act_h,
                .B = B,
                .N = 0,
                .mode = 5,
            }, B, 1, 1);
            self.ctx.cmd_compute_barrier(cmd);
        }
        prof_mark(prof, cmd, .route_topk);
    }

    /// Routed gate+up over an NT-token ExpertTable (dispatch only; caller adds the barrier).
    fn rec_routed_up(self: *const Qwen4Engine, cmd: vk.VkCommandBuffer, l: u32, NT: u32, table: u64) void {
        const lw = &self.weights.layers[l];
        if (self.moe_wmma and (self.dbg_wmma_mask & 1) != 0) {
            self.pipes.dispatch(cmd, self.pipes.moe_wmma, Q4MoeWmmaPC{
                .w_tab = self.weights.experts.layer_w13_w_table(l),
                .s_tab = self.weights.experts.layer_w13_s_table(l),
                .exp_sc = lw.w13_exp_scales,
                .x_addr = self.sub_in_h,
                .table = table,
                .out_addr = self.moe_act_h,
                .mode = 1,
                .n_tok = NT,
            }, 2 * q4c.moe_intermediate_dim / 64, q4c.expert_count, 1);
        } else {
            self.pipes.dispatch(cmd, self.pipes.moe_b64, Q4MoeB64PC{
                .a0 = self.weights.experts.layer_w13_w_table(l),
                .a1 = self.weights.experts.layer_w13_s_table(l),
                .a2 = lw.w13_exp_scales,
                .a3 = self.sub_in_h,
                .a4 = table,
                .a5 = self.moe_act_h,
                .mode = 1,
                .n_tok = NT,
            }, 240, 1, 1);
        }
    }

    /// Routed down_proj over an NT-token ExpertTable -> sub_out [NT, 2048] F32 (ends with a barrier).
    fn rec_routed_down(self: *const Qwen4Engine, cmd: vk.VkCommandBuffer, l: u32, NT: u32, table: u64) void {
        const lw = &self.weights.layers[l];
        if (self.moe_wmma and (self.dbg_wmma_mask & 2) != 0) {
            var c0: u32 = 0;
            while (c0 < q4c.hidden_dim) : (c0 += 512) {
                self.pipes.dispatch(cmd, self.pipes.moe_wmma, Q4MoeWmmaPC{
                    .w_tab = self.weights.experts.layer_w2_w_table(l),
                    .s_tab = self.weights.experts.layer_w2_s_table(l),
                    .exp_sc = lw.w2_exp_scales,
                    .x_addr = self.moe_act_h,
                    .table = table,
                    .out_addr = self.moe_dslot,
                    .mode = 2,
                    .n_tok = NT,
                    .chunk0 = c0,
                }, 512 / 64, q4c.expert_count, 1);
                self.ctx.cmd_compute_barrier(cmd);
                self.pipes.dispatch(cmd, self.pipes.moe_wmma, Q4MoeWmmaPC{
                    .w_tab = 0,
                    .s_tab = 0,
                    .exp_sc = 0,
                    .x_addr = self.moe_dslot,
                    .table = table,
                    .out_addr = self.sub_out,
                    .mode = 4,
                    .n_tok = NT,
                    .chunk0 = c0,
                }, NT, 1, 1);
                self.ctx.cmd_compute_barrier(cmd);
            }
        } else {
            self.pipes.dispatch(cmd, self.pipes.moe_b64, Q4MoeB64PC{
                .a0 = self.weights.experts.layer_w2_w_table(l),
                .a1 = self.weights.experts.layer_w2_s_table(l),
                .a2 = lw.w2_exp_scales,
                .a3 = self.moe_act_h,
                .a4 = table,
                .a5 = self.sub_out,
                .mode = 2,
                .n_tok = NT,
            }, q4c.hidden_dim / 16, 1, 1);
            self.ctx.cmd_compute_barrier(cmd);
        }
    }

    /// Routed experts (indirect LRU table) + shared expert down_proj for one layer.
    fn rec_mlp_experts(self: *const Qwen4Engine, cmd: vk.VkCommandBuffer, l: u32, B: u32, prof: ?*Q4StageProfiler) void {
        const lw = &self.weights.layers[l];
        // Routed MoE gate+up (indirect LRU table!) + shared expert down_proj in parallel!
        if (B == 64) {
            self.rec_routed_up(cmd, l, 64, self.expert_groups);
        } else {
            self.pipes.dispatch(cmd, self.pipes.moe_up.pair(B), kernels.MoeUpPC{
                .w_addr = 0,
                .s_addr = 0,
                .exp_sc_addr = lw.w13_exp_scales,
                .x_h_addr = self.sub_in_h,
                .groups_addr = self.expert_groups,
                .out_act_h_addr = self.moe_act_h,
                .B = B,
                .n_lo = 0,
                .w_hi_addr = self.weights.experts.layer_w13_w_table(l),
                .s_hi_addr = self.weights.experts.layer_w13_s_table(l),
            }, 240, 1, 1);
        }
        self.pipes.cmd_linear(cmd, &lw.shared_down, self.shared_act_h, self.shared_down, B, false);
        self.ctx.cmd_compute_barrier(cmd);
        prof_mark(prof, cmd, .moe_up);

        // Routed MoE down_proj (indirect LRU table!) -> sub_out
        if (B == 64) {
            self.rec_routed_down(cmd, l, 64, self.expert_groups);
        } else {
            const down_gx: u32 = if (self.pipes.moe_legacy) q4c.hidden_dim / 16 else q4c.hidden_dim / 4;
            self.pipes.dispatch(cmd, self.pipes.moe_down.pair(B), kernels.MoeDownPC{
                .w_addr = 0,
                .s_addr = 0,
                .exp_sc_addr = lw.w2_exp_scales,
                .act_h_addr = self.moe_act_h,
                .groups_addr = self.expert_groups,
                .out_down_addr = self.sub_out,
                .B = B,
                .n_lo = 0,
                .w_hi_addr = self.weights.experts.layer_w2_w_table(l),
                .s_hi_addr = self.weights.experts.layer_w2_s_table(l),
            }, down_gx, 1, 1);
            self.ctx.cmd_compute_barrier(cmd);
        }
        prof_mark(prof, cmd, .moe_down);
    }

    /// Fused shared-expert add + HC residual inject + optional post-layer DFlash2 taps.
    fn rec_mlp_post(self: *const Qwen4Engine, cmd: vk.VkCommandBuffer, l: u32, B: u32, prof: ?*Q4StageProfiler) void {
        const tap_idx_opt = if (self.dflash != null) find_dflash_tap_idx(l) else null;
        // Fused gated shared-expert add + HC residual inject (eliminates 40 dispatches + 40 barriers!)
        self.record_hc_inject(cmd, B, true);
        prof_mark(prof, cmd, .hc_inject);

        // Optional post-layer DFlash2 tap (for non-default diagnostic modes)
        if (self.dflash) |df| {
            if (tap_idx_opt) |ti| {
                if (df.tap_after_layer and df.tap_mode != 2 and df.tap_mode != 4) {
                    if (df.tap_mode == 5) {
                        self.record_hc_read(cmd, &self.weights.final_hc, B, false);
                        self.emit_dflash_tap(cmd, df, B, ti, self.sub_in_h);
                    } else {
                        self.emit_dflash_tap(cmd, df, B, ti, self.hyper);
                    }
                }
            }
        }
    }

    /// Layer-major super-chunk prefill (Track 6 Phase 2): full B=N (N = 64 * S) dense projections
    /// (hc_read, gdn/qsa projections, router, shared expert, hc_inject) + single routed-expert pass,
    /// using sc_pool (32 MiB aliased across moe_dslot + moe_act_h + shared_down -> zero extra VRAM!).
    /// Sequential state ops (GDN conv/state, QSA prep/attn) preserve bit-exact B=64 numerics.
    fn record_superchunk(self: *const Qwen4Engine, cmd: vk.VkCommandBuffer, S: u32, prof: ?*Q4StageProfiler) void {
        const N: u32 = 64 * S;
        tiger.assert(self.sc_pool != 0 and N <= 64 * sc_sub_chunks);
        const bi: vk.VkCommandBufferBeginInfo = .{};
        tiger.assert_vk(self.ctx.vkResetCommandBuffer(cmd, 0));
        tiger.assert_vk(self.ctx.vkBeginCommandBuffer(cmd, &bi));
        if (prof) |pr| pr.begin(cmd);

        // Aliased 32 MiB temporary views inside self.sc_pool (disjoint lifetimes with MoE!):
        const sc_h_norm_h: u64 = self.sc_pool; // [N, 8192] F16 <= 16 MiB
        const sc_hc_mid: u64 = self.sc_pool + 16 * 1024 * 1024; // [4, N, 256] F32 <= 4 MiB (split-K=4!)
        const sc_hc_mid_h: u64 = self.sc_pool + 20 * 1024 * 1024; // [N, 256] F16 <= 512 KiB
        const sc_qkvz: u64 = self.sc_pool; // [512, 12288] F32 = 24 MiB (in-place conv!)
        const sc_qsa_qkv: u64 = self.sc_pool; // [512, 9856] F32 = 19.25 MiB
        const sc_attn_out_h: u64 = self.sc_pool + 24 * 1024 * 1024; // [N, 4096] F16 <= 8 MiB
        const sc_ab: u64 = self.shared_gu; // [N, 64] F32 <= 256 KiB (unused during attn!)
        const sc_router_logits: u64 = self.sc_pool; // [N, 256] F32 <= 1 MiB
        const sc_ple_k: u64 = self.sc_pool; // [256, 8192] F32 = 8 MiB
        const sc_ple_v: u64 = self.sc_pool + 8 * 1024 * 1024; // [256, 2048] F32 = 2 MiB
        const sc_ple_gv: u64 = self.sc_pool + 10 * 1024 * 1024; // [256, 8192] F32 = 8 MiB
        const sc_ple_gvn: u64 = self.sc_pool + 18 * 1024 * 1024; // [256, 8192] F32 = 8 MiB

        var s: u32 = 0;
        while (s < S) : (s += 1) {
            const v = self.sc_view(s);
            v.rec_embed(cmd, 64, null);
        }
        prof_mark(prof, cmd, .embed);

        const kv_fmt_u32: u32 = @backingInt(self.kv_format);
        var l: u32 = 0;
        while (l < q4c.layer_count) : (l += 1) {
            const lw = &self.weights.layers[l];
            const tap_idx_opt = if (self.dflash != null) find_dflash_tap_idx(l) else null;

            if (self.dflash) |df| {
                if (tap_idx_opt) |ti| {
                    if (!df.tap_after_layer and df.tap_mode != 2) {
                        self.emit_dflash_tap(cmd, df, N, ti, self.hyper);
                    }
                }
            }

            // Layer 1 PLE / Engram injection in 256-token tiles inside sc_pool (bit-exact with B=64!)
            if (l == q4c.ple_layer_idx) {
                const ple = &self.weights.ple;
                var pt0: u32 = 0;
                while (pt0 < N) : (pt0 += 256) {
                    const pm: u32 = @min(256, N - pt0);
                    const hyp_p = self.hyper + @as(u64, pt0) * q4c.hc_dim * 4;
                    const ple_in_p = self.ple_in_h_buf.address + @as(u64, pt0) * q4c.ple_embed_dim * 2;
                    self.pipes.cmd_linear(cmd, &ple.key_proj, ple_in_p, sc_ple_k, pm, false);
                    self.pipes.cmd_linear(cmd, &ple.value_proj, ple_in_p, sc_ple_v, pm, false);
                    self.ctx.cmd_compute_barrier(cmd);

                    self.pipes.dispatch(cmd, self.pipes.ple, Q4PlePC{
                        .a0 = sc_ple_k,
                        .a1 = sc_ple_v,
                        .a2 = hyp_p,
                        .a3 = ple.norm_key,
                        .a4 = ple.norm_query,
                        .a5 = ple.norm_conv,
                        .a6 = sc_ple_gv,
                        .a7 = sc_ple_gvn,
                        .B = pm,
                        .mode = 0,
                    }, q4c.hc_count, pm, 1);
                    self.ctx.cmd_compute_barrier(cmd);

                    self.pipes.dispatch(cmd, self.pipes.ple, Q4PlePC{
                        .a0 = hyp_p,
                        .a1 = sc_ple_gv,
                        .a2 = sc_ple_gvn,
                        .a3 = ple.conv1d_w,
                        .a4 = self.ple_conv_state,
                        .a5 = 0,
                        .a6 = 0,
                        .a7 = 0,
                        .B = pm,
                        .mode = 1,
                    }, q4c.hc_dim / 64, 1, 1);
                    self.ctx.cmd_compute_barrier(cmd);
                }
                prof_mark(prof, cmd, .ple);
            }

            // ---- Attention / GDN Block (full B=N dense projections!) ----
            self.record_hc_read_at(cmd, &lw.attn_hc, N, true, sc_h_norm_h, sc_hc_mid, sc_hc_mid_h);
            prof_mark(prof, cmd, .hc_read);

            if (self.dflash) |df| {
                if (df.tap_mode == 2 and df.tap_after_layer) {
                    if (find_dflash_next_tap_idx(l)) |ti| {
                        self.emit_dflash_tap(cmd, df, N, ti, self.sub_in_h);
                    }
                } else if (tap_idx_opt) |ti| {
                    if (df.tap_mode == 2 and !df.tap_after_layer) {
                        self.emit_dflash_tap(cmd, df, N, ti, self.sub_in_h);
                    }
                }
            }

            if (!lw.is_qsa) {
                const gs = q4c.gdn_slot_of_layer(l);
                const g = &lw.gdn;
                self.pipes.cmd_linear_bf16(cmd, &g.in_proj_ab, self.sub_in_h, sc_ab, N);

                var t0: u32 = 0;
                while (t0 < N) : (t0 += 512) {
                    const M: u32 = @min(512, N - t0);
                    self.pipes.cmd_linear(cmd, &g.in_proj_qkvz, self.sub_in_h + @as(u64, t0) * q4c.hidden_dim * 2, sc_qkvz, M, false);
                    self.ctx.cmd_compute_barrier(cmd);
                    prof_mark(prof, cmd, .gdn_proj);

                    // Fast 128-WG in-place causal conv1d (k=4) + SiLU on sc_qkvz[0..M, 0..8191]
                    self.pipes.dispatch(cmd, self.pipes.ops, Q4OpsPC{
                        .a0 = sc_qkvz,
                        .a1 = g.conv1d_w,
                        .a2 = self.gdn_conv_state[gs],
                        .a3 = sc_qkvz,
                        .B = M,
                        .N = 0,
                        .mode = 7,
                    }, q4c.gdn_conv_dim / 64, 1, 1);
                    self.ctx.cmd_compute_barrier(cmd);
                    prof_mark(prof, cmd, .gdn_conv);

                    // Zero-barrier 128-WG Wave32 GDN state update over M tokens (loads/stores S once per 512 tokens!)
                    const ab_slice = sc_ab + @as(u64, t0) * q4c.gdn_ab_dim * 4;
                    self.pipes.dispatch(cmd, self.pipes.gdn_prep, Q4GdnFastPC{
                        .a0 = sc_qkvz,
                        .a1 = sc_qkvz,
                        .a2 = ab_slice,
                        .a3 = g.a_log,
                        .a4 = g.dt_bias,
                        .B = M,
                        .mode = 0,
                    }, q4c.gdn_k_heads, M, 1);
                    self.ctx.cmd_compute_barrier(cmd);

                    self.pipes.dispatch(cmd, self.pipes.gdn_state_fast, Q4GdnFastPC{
                        .a0 = sc_qkvz,
                        .a1 = sc_qkvz,
                        .a2 = ab_slice,
                        .a3 = self.gdn_state[gs],
                        .B = M,
                        .mode = 0,
                    }, q4c.gdn_v_heads, 2, 1);
                    self.ctx.cmd_compute_barrier(cmd);

                    self.pipes.dispatch(cmd, self.pipes.gdn_prep, Q4GdnFastPC{
                        .a0 = sc_qkvz,
                        .a1 = sc_qkvz,
                        .a2 = g.norm_w,
                        .a3 = sc_attn_out_h + @as(u64, t0) * q4c.gdn_val_width * 2,
                        .B = M,
                        .mode = 1,
                    }, q4c.gdn_v_heads, M, 1);
                    self.ctx.cmd_compute_barrier(cmd);
                    prof_mark(prof, cmd, .gdn_state);
                }

                // Full B=N out_proj -> sub_out
                self.pipes.cmd_linear(cmd, &g.out_proj, sc_attn_out_h, self.sub_out, N, false);
                self.ctx.cmd_compute_barrier(cmd);
                prof_mark(prof, cmd, .gdn_proj);
            } else {
                const qs = q4c.qsa_slot_of_layer(l);
                const q = &lw.qsa;
                const score_wgs: u32 = @min((self.ctx_cap / 4 + 3) / 4, 256);

                var t0: u32 = 0;
                while (t0 < N) : (t0 += 512) {
                    const M: u32 = @min(512, N - t0);
                    self.pipes.cmd_linear(cmd, &q.qkv_idx_proj, self.sub_in_h + @as(u64, t0) * q4c.hidden_dim * 2, sc_qsa_qkv, M, false);
                    self.ctx.cmd_compute_barrier(cmd);
                    prof_mark(prof, cmd, .qsa_proj);

                    const n_sub: u32 = M / 64;
                    var sub: u32 = 0;
                    while (sub < n_sub) : (sub += 1) {
                        const s_idx: u32 = (t0 / 64) + sub;
                        const v = self.sc_view(s_idx);
                        const d_pos_v = v.ctrl_buf.address + @offsetOf(Qwen4ControlBlock, "pos");
                        const qkv_slice = sc_qsa_qkv + @as(u64, sub) * 64 * q4c.qsa_packed_dim * 4;
                        const attn_out_slice = sc_attn_out_h + @as(u64, s_idx) * 64 * q4c.q_dim * 2;

                        self.pipes.dispatch(cmd, self.pipes.qsa_prep, Q4QsaPrepPC{
                            .a0 = qkv_slice,
                            .a1 = 0,
                            .a2 = 0,
                            .a3 = q.q_norm,
                            .a4 = q.k_norm,
                            .a5 = self.qsa_q,
                            .a6 = self.qsa_gate,
                            .a7 = self.qsa_k_cache[qs],
                            .a8 = self.qsa_v_cache[qs],
                            .a9 = d_pos_v,
                            .B = 64,
                            .cap = self.ctx_cap,
                            .mode = 0,
                            .kv_fmt = kv_fmt_u32,
                        }, q4c.head_count + q4c.kv_head_count, 64, 1);

                        self.pipes.dispatch(cmd, self.pipes.qsa_prep, Q4QsaPrepPC{
                            .a0 = qkv_slice,
                            .a1 = q.idx_q_norm,
                            .a2 = 0,
                            .a3 = self.idx_q,
                            .a4 = 0,
                            .a5 = 0,
                            .a6 = d_pos_v,
                            .a7 = 0,
                            .a8 = 0,
                            .a9 = 0,
                            .B = 64,
                            .cap = self.ctx_cap,
                            .mode = 3,
                            .kv_fmt = kv_fmt_u32,
                        }, q4c.idx_heads, 64, 1);

                        self.pipes.dispatch(cmd, self.pipes.qsa_prep, Q4QsaPrepPC{
                            .a0 = qkv_slice,
                            .a1 = q.idx_q_norm,
                            .a2 = q.idx_k_norm,
                            .a3 = self.idx_q,
                            .a4 = self.qsa_idx_tail[qs],
                            .a5 = self.qsa_idx_k_cache[qs],
                            .a6 = d_pos_v,
                            .a7 = 0,
                            .a8 = 0,
                            .a9 = 0,
                            .B = 64,
                            .cap = self.ctx_cap,
                            .mode = 4,
                            .kv_fmt = kv_fmt_u32,
                        }, 1, 1, 1);
                        self.ctx.cmd_compute_barrier(cmd);
                        prof_mark(prof, cmd, .qsa_prep);

                        self.pipes.dispatch(cmd, self.pipes.qsa_attn, Q4QsaAttnPC{
                            .a0 = self.idx_q,
                            .a1 = self.qsa_idx_k_cache[qs],
                            .a2 = self.idx_scores,
                            .a3 = d_pos_v,
                            .a4 = 0,
                            .a5 = 0,
                            .a6 = 0,
                            .B = 64,
                            .cap = self.ctx_cap,
                            .mode = 0,
                            .kv_fmt = kv_fmt_u32,
                        }, score_wgs, 16, 1);
                        self.ctx.cmd_compute_barrier(cmd);
                        prof_mark(prof, cmd, .qsa_idx_score);

                        self.pipes.dispatch(cmd, self.pipes.qsa_attn, Q4QsaAttnPC{
                            .a0 = self.idx_scores,
                            .a1 = self.idx_sel,
                            .a2 = d_pos_v,
                            .a3 = 0,
                            .a4 = 0,
                            .a5 = 0,
                            .a6 = 0,
                            .B = 64,
                            .cap = self.ctx_cap,
                            .mode = 1,
                            .kv_fmt = kv_fmt_u32,
                        }, 64, 1, 1);
                        self.ctx.cmd_compute_barrier(cmd);
                        prof_mark(prof, cmd, .qsa_idx_top512);

                        self.pipes.dispatch(cmd, self.pipes.qsa_attn, Q4QsaAttnPC{
                            .a0 = self.qsa_q,
                            .a1 = self.qsa_gate,
                            .a2 = self.qsa_k_cache[qs],
                            .a3 = self.qsa_v_cache[qs],
                            .a4 = self.idx_sel,
                            .a5 = attn_out_slice,
                            .a6 = d_pos_v,
                            .B = 64,
                            .cap = self.ctx_cap,
                            .mode = 2,
                            .kv_fmt = kv_fmt_u32,
                            .n_splits = 1,
                        }, q4c.kv_head_count, 64, 1);
                        self.ctx.cmd_compute_barrier(cmd);
                        prof_mark(prof, cmd, .qsa_attn);
                    }
                }

                // Full B=N o_proj -> sub_out
                self.pipes.cmd_linear(cmd, &q.o_proj, sc_attn_out_h, self.sub_out, N, false);
                self.ctx.cmd_compute_barrier(cmd);
                prof_mark(prof, cmd, .qsa_proj);
            }

            self.record_hc_inject(cmd, N, false);
            prof_mark(prof, cmd, .hc_inject);

            // ---- MoE + Shared Expert Block (full B=N dense + routed!) ----
            self.record_hc_read_at(cmd, &lw.mlp_hc, N, true, sc_h_norm_h, sc_hc_mid, sc_hc_mid_h);
            prof_mark(prof, cmd, .hc_read);

            if (self.dflash) |df| {
                if (tap_idx_opt) |ti| {
                    if (df.tap_mode == 4) {
                        self.emit_dflash_tap(cmd, df, N, ti, self.sub_in_h);
                    }
                }
            }

            // Full B=N router (BF16) + shared_gate_up (WMMA I8) in parallel!
            self.pipes.cmd_linear_bf16(cmd, &lw.router, self.sub_in_h, sc_router_logits, N);
            self.pipes.cmd_linear(cmd, &lw.shared_gate_up, self.sub_in_h, self.shared_gu, N, false);
            self.ctx.cmd_compute_barrier(cmd);
            prof_mark(prof, cmd, .router_sh);

            // Full B=N softmax+top-8 + shared SwiGLU/gate in parallel, then ExpertTable scatter!
            const log_l = self.routed_log_buf.address + @as(u64, l) * N * q4c.top_k_experts * 4;
            self.pipes.dispatch(cmd, self.pipes.moe_b64, Q4MoeB64PC{
                .a0 = sc_router_logits,
                .a1 = log_l,
                .a2 = self.router_w,
                .a3 = 0,
                .a4 = 0,
                .a5 = 0,
                .mode = 0,
                .n_tok = N,
            }, N, 1, 1);
            self.pipes.dispatch(cmd, self.pipes.ops, Q4OpsPC{
                .a0 = self.sub_in_h,
                .a1 = lw.shared_expert_gate,
                .a2 = self.shared_gu,
                .a3 = self.shared_act_h,
                .B = N,
                .N = 0,
                .mode = 5,
            }, N, 1, 1);
            self.ctx.cmd_compute_barrier(cmd);

            self.pipes.dispatch(cmd, self.pipes.moe_b64, Q4MoeB64PC{
                .a0 = log_l,
                .a1 = self.router_w,
                .a2 = self.expert_table_sc,
                .a3 = 0,
                .a4 = 0,
                .a5 = 0,
                .mode = 3,
                .n_tok = N,
            }, q4c.expert_count, 1, 1);
            self.ctx.cmd_compute_barrier(cmd);
            prof_mark(prof, cmd, .route_topk);

            // Routed gate+up over all N tokens + full B=N shared_down in parallel!
            self.rec_routed_up(cmd, l, N, self.expert_table_sc);
            self.pipes.cmd_linear(cmd, &lw.shared_down, self.shared_act_h, self.shared_down, N, false);
            self.ctx.cmd_compute_barrier(cmd);
            prof_mark(prof, cmd, .moe_up);

            self.rec_routed_down(cmd, l, N, self.expert_table_sc);
            prof_mark(prof, cmd, .moe_down);

            // Full B=N fused shared-expert add + HC residual inject!
            self.record_hc_inject(cmd, N, true);
            if (self.dflash) |df| {
                if (tap_idx_opt) |ti| {
                    if (df.tap_after_layer and df.tap_mode != 2 and df.tap_mode != 4) {
                        if (df.tap_mode == 5) {
                            self.record_hc_read_at(cmd, &self.weights.final_hc, N, false, sc_h_norm_h, sc_hc_mid, sc_hc_mid_h);
                            self.emit_dflash_tap(cmd, df, N, ti, self.sub_in_h);
                        } else {
                            self.emit_dflash_tap(cmd, df, N, ti, self.hyper);
                        }
                    }
                }
            }
            prof_mark(prof, cmd, .hc_inject);
        }

        if (self.dflash) |df| {
            s = 0;
            while (s < S) : (s += 1) {
                const v = self.sc_view(s);
                const d_pos_v = v.ctrl_buf.address + @offsetOf(Qwen4ControlBlock, "pos");
                df.emit_ctx_append(cmd, 64, &self.pipes.linear, self.pipes.linear_wmma, v.aux_h, d_pos_v, 0);
            }
            prof_mark(prof, cmd, .df_ctx);
        }

        tiger.assert_vk(self.ctx.vkEndCommandBuffer(cmd));
    }

    const PrefillMmPlan = struct {
        active: bool = false,
        vis_slot_map: []const i32 = &.{},
        pos_thw: []const [3]i32 = &.{},
    };

    inline fn fill_batch_mrope(self: *Qwen4Engine, mm: PrefillMmPlan, pi: usize, B: usize, pos0: i32) void {
        if (!mm.active) return;
        for (0..B) |b| {
            self.ctrl.vis_slot[b] = mm.vis_slot_map[pi + b];
            const p3 = mm.pos_thw[pi + b];
            self.ctrl.mrope_thw[b] = .{ p3[0], p3[1], p3[2], 0 };
        }
        const blk_first: usize = @as(usize, @intCast(pos0)) >> 2;
        const blk_last: usize = @as(usize, @intCast(pos0 + @as(i32, @intCast(B)) - 1)) >> 2;
        var blk: usize = blk_first;
        while (blk <= blk_last) : (blk += 1) {
            const rel = blk - blk_first;
            const tok_idx = blk * 4;
            const p3 = mm.pos_thw[tok_idx];
            self.ctrl.mrope_blk_thw[rel] = .{ p3[0], p3[1], p3[2], 0 };
        }
    }

    fn prefill_range(
        self: *Qwen4Engine,
        prompt_ids: []const i32,
        start: usize,
        end: usize,
        prev2: *i32,
        prev1: *i32,
        pos: *i32,
        run_final_lm: bool,
        mm: PrefillMmPlan,
    ) void {
        var pi: usize = start;
        if (self.cmd_sc != null and self.use_sc) {
            for ([_]usize{ self.sc_S, sc_small_S }) |S| {
                const sc_cmd = if (S == self.sc_S) self.cmd_sc else self.cmd_sc_small;
                const N: usize = 64 * S;
                const blocks: [*]Qwen4ControlBlock = @ptrCast(self.ctrl);
                const ctrl0 = self.ctrl;
                while (if (run_final_lm) (pi + N < end) else (pi + N <= end)) : (pi += N) {
                    self.weights.ple.prefetch_sequence(prompt_ids[pi .. pi + N], prev2.*, prev1.*);
                    for (0..S) |si| {
                        if (si > 0) blocks[si] = ctrl0.*;
                        self.ctrl = &blocks[si];
                        const p0: i32 = pos.* + @as(i32, @intCast(si * 64));
                        self.ctrl.pos = p0;
                        for (0..64) |b| {
                            const tok = prompt_ids[pi + si * 64 + b];
                            self.ctrl.tokens[b] = tok;
                            self.lookup_idx.push(tok);
                            self.weights.ple.lookup_token_f16(prev2.*, prev1.*, tok, self.ple_in_h + (si * 64 + b) * q4c.ple_embed_dim);
                            if (tok == q4c.pad_token_id) {
                                prev2.* = q4c.pad_token_id;
                                prev1.* = q4c.pad_token_id;
                            } else {
                                prev2.* = prev1.*;
                                prev1.* = tok;
                            }
                        }
                        self.fill_batch_mrope(mm, pi + si * 64, 64, p0);
                    }
                    self.ctrl = ctrl0;
                    self.ctx.submit_and_wait(sc_cmd);
                    self.weights.experts.record_hits(self.routed_log[0 .. q4c.layer_count * N * q4c.top_k_experts], @intCast(N));
                    if (self.score_hook != null) self.score_views(pi, @intCast(S));
                    pos.* += @intCast(N);
                }
            }
        }
        // Batch-prefetch remaining tail (<256 tokens) in one high-QD PrefetchVirtualMemory call!
        if (pi < end) {
            self.weights.ple.prefetch_sequence(prompt_ids[pi..end], prev2.*, prev1.*);
        }
        if (self.cmd_b64 != null) {
            while (if (run_final_lm) (pi + 64 < end) else (pi + 64 <= end)) : (pi += 64) {
                self.ctrl.pos = pos.*;
                for (0..64) |b| {
                    const tok = prompt_ids[pi + b];
                    self.ctrl.tokens[b] = tok;
                    self.lookup_idx.push(tok);
                    self.weights.ple.lookup_token_f16(prev2.*, prev1.*, tok, self.ple_in_h + b * q4c.ple_embed_dim);
                    if (tok == q4c.pad_token_id) {
                        prev2.* = q4c.pad_token_id;
                        prev1.* = q4c.pad_token_id;
                    } else {
                        prev2.* = prev1.*;
                        prev1.* = tok;
                    }
                }
                self.fill_batch_mrope(mm, pi, 64, pos.*);
                self.ctx.submit_and_wait(self.cmd_b64);
                self.weights.experts.record_hits(self.routed_log[0 .. q4c.layer_count * 64 * q4c.top_k_experts], 64);
                if (self.score_hook != null) self.score_views(pi, 1);
                pos.* += 64;
            }
        }
        while (if (run_final_lm) (pi + 8 < end) else (pi + 8 <= end)) : (pi += 8) {
            self.ctrl.pos = pos.*;
            for (0..8) |b| {
                const tok = prompt_ids[pi + b];
                self.ctrl.tokens[b] = tok;
                self.lookup_idx.push(tok);
                self.weights.ple.lookup_token_f16(prev2.*, prev1.*, tok, self.ple_in_h + b * q4c.ple_embed_dim);
                if (tok == q4c.pad_token_id) {
                    prev2.* = q4c.pad_token_id;
                    prev1.* = q4c.pad_token_id;
                } else {
                    prev2.* = prev1.*;
                    prev1.* = tok;
                }
            }
            self.fill_batch_mrope(mm, pi, 8, pos.*);
            self.ctx.submit_and_wait(self.cmd_b8);
            self.weights.experts.record_hits(self.routed_log[0 .. q4c.layer_count * 8 * q4c.top_k_experts], 8);
            pos.* += 8;
        }
        while (pi < end) : (pi += 1) {
            const tok = prompt_ids[pi];
            self.ctrl.pos = pos.*;
            self.ctrl.tokens[0] = tok;
            self.lookup_idx.push(tok);
            self.weights.ple.lookup_token_f16(prev2.*, prev1.*, tok, self.ple_in_h);
            if (tok == q4c.pad_token_id) {
                prev2.* = q4c.pad_token_id;
                prev1.* = q4c.pad_token_id;
            } else {
                prev2.* = prev1.*;
                prev1.* = tok;
            }
            self.fill_batch_mrope(mm, pi, 1, pos.*);
            self.ctx.submit_and_wait(self.cmd_b1);
            self.weights.experts.record_hits(self.routed_log[0 .. q4c.layer_count * q4c.top_k_experts], 1);
            pos.* += 1;
        }
    }

    pub fn generate(
        self: *Qwen4Engine,
        prompt_ids: []const i32,
        max_new_tokens: u32,
        mtp_k: u32,
        out_ids: []i32,
        cb: ?engine_mod.TokenCallbackFn,
        cb_ctx: ?*anyopaque,
    ) engine_mod.GenerateStats {
        return self.generate_multimodal(prompt_ids, 0, .{}, max_new_tokens, mtp_k, out_ids, cb, cb_ctx);
    }

    pub fn generate_with_hint(
        self: *Qwen4Engine,
        prompt_ids: []const i32,
        system_prefix_hint: usize,
        max_new_tokens: u32,
        mtp_k: u32,
        out_ids: []i32,
        cb: ?engine_mod.TokenCallbackFn,
        cb_ctx: ?*anyopaque,
    ) engine_mod.GenerateStats {
        return self.generate_multimodal(prompt_ids, system_prefix_hint, .{}, max_new_tokens, mtp_k, out_ids, cb, cb_ctx);
    }

    pub fn generate_multimodal(
        self: *Qwen4Engine,
        prompt_ids: []const i32,
        system_prefix_hint: usize,
        mm_in: MultimodalInput,
        max_new_tokens: u32,
        mtp_k: u32,
        out_ids: []i32,
        cb: ?engine_mod.TokenCallbackFn,
        cb_ctx: ?*anyopaque,
    ) engine_mod.GenerateStats {
        tiger.assert(prompt_ids.len > 0 and prompt_ids.len + max_new_tokens + 8 <= self.ctx_cap);
        var stats: engine_mod.GenerateStats = .{ .prompt_tokens = @intCast(prompt_ids.len) };

        self.lookup_idx.reset();
        self.ctrl.sample_inv_temp = if (self.sample_params.temperature > 1e-6) (1.0 / self.sample_params.temperature) else 0.0;
        self.ctrl.sample_seed = self.sample_params.seed;

        // ---- Multimodal M-RoPE & Visual Embedding Plan (zero cost when mm_in.images.len == 0!) ----
        const has_mm: bool = (mm_in.images.len > 0);
        var mm_hash: u64 = 0;
        var first_vis_pos: u32 = std.math.maxInt(u32);
        var final_rope_delta: i32 = 0;
        var vis_slot_map: []i32 = &.{};
        var pos_thw: [][3]i32 = &.{};
        var vis_emb_buf: vk.GpuBuffer = .{};
        defer {
            if (vis_slot_map.len > 0) tiger.free_host_slice(i32, vis_slot_map);
            if (pos_thw.len > 0) tiger.free_host_slice([3]i32, pos_thw);
            if (vis_emb_buf.buffer != vk.VK_NULL_HANDLE) self.ctx.destroy_buffer(&vis_emb_buf);
            self.ctrl.vis_embed_base = 0;
            self.ctrl.mrope_active = 0;
        }

        if (has_mm) {
            var total_img_toks: usize = 0;
            mm_hash = 0xcbf29ce484222325;
            for (mm_in.images) |im| {
                total_img_toks += im.n_merged;
                mm_hash = (mm_hash ^ im.content_hash) *% 0x100000001b3;
                mm_hash = (mm_hash ^ (@as(u64, im.grid_h) << 16 | im.grid_w)) *% 0x100000001b3;
            }
            if (mm_hash == 0) mm_hash = 1;

            // Upload all visual embeddings [total_img_toks, 2048] F32 into one temporary pinned host buffer
            const emb_bytes: u64 = @as(u64, total_img_toks) * q4c.hidden_dim * 4;
            vis_emb_buf = self.ctx.create_host_buffer(emb_bytes, false, true);
            var dst_f32: [*]f32 = @ptrCast(@alignCast(vis_emb_buf.mapped.?));
            var off_f: usize = 0;
            for (mm_in.images) |im| {
                const cnt = @as(usize, im.n_merged) * q4c.hidden_dim;
                tiger.assert(im.embeds_f32.len == cnt);
                @memcpy(dst_f32[off_f .. off_f + cnt], im.embeds_f32);
                off_f += cnt;
            }

            // Compute exact Qwen4MoeModel.get_rope_index M-RoPE (t, h, w) triples & vis_slot_map!
            vis_slot_map = tiger.alloc_host_zeroed(i32, prompt_ids.len);
            pos_thw = tiger.alloc_host_zeroed([3]i32, prompt_ids.len);
            @memset(vis_slot_map, -1);

            var cur_pos: i32 = 0;
            var img_idx: usize = 0;
            var next_vis_slot: i32 = 0;
            var idx: usize = 0;
            while (idx < prompt_ids.len) {
                const tok = prompt_ids[idx];
                if (tok == q4c.vision_start_token_id or tok == q4c.image_pad_token_id) {
                    if (first_vis_pos == std.math.maxInt(u32)) first_vis_pos = @intCast(idx);
                }
                if (tok == q4c.image_pad_token_id and img_idx < mm_in.images.len) {
                    const im = mm_in.images[img_idx];
                    const llm_h: i32 = @intCast(im.grid_h / q4c.vis_spatial_merge_size);
                    const llm_w: i32 = @intCast(im.grid_w / q4c.vis_spatial_merge_size);
                    var h: i32 = 0;
                    while (h < llm_h) : (h += 1) {
                        var w: i32 = 0;
                        while (w < llm_w) : (w += 1) {
                            tiger.assert(idx < prompt_ids.len and prompt_ids[idx] == q4c.image_pad_token_id);
                            pos_thw[idx] = .{ cur_pos, cur_pos + h, cur_pos + w };
                            vis_slot_map[idx] = next_vis_slot;
                            next_vis_slot += 1;
                            idx += 1;
                        }
                    }
                    cur_pos += @max(llm_h, llm_w);
                    img_idx += 1;
                } else {
                    pos_thw[idx] = .{ cur_pos, cur_pos, cur_pos };
                    vis_slot_map[idx] = -1;
                    cur_pos += 1;
                    idx += 1;
                }
            }
            tiger.assert(img_idx == mm_in.images.len);
            final_rope_delta = cur_pos - @as(i32, @intCast(prompt_ids.len));
        }

        // ---- 12-Slot Host-RAM LRU Pool + Live-GPU Prefix Cache Lookup ----
        const t_pf0 = tiger.clock_monotonic_ns();
        var start_pos: usize = 0;
        var prev2: i32 = q4c.pad_token_id;
        var prev1: i32 = q4c.pad_token_id;

        if (self.prefix_cache.enabled and prompt_ids.len > 1) {
            // 1. Measure how many leading tokens are ALREADY live in VRAM (zero-copy QSA KV prefix!)
            var live_common: usize = 0;
            if (self.prefix_cache.session_len > 0) {
                var max_cmp = @min(@as(usize, self.prefix_cache.session_len), prompt_ids.len - 1);
                if (self.prefix_cache.session_mm_hash != mm_hash) {
                    max_cmp = @min(max_cmp, @min(@as(usize, self.prefix_cache.session_first_vis_pos), @as(usize, first_vis_pos)));
                }
                while (live_common < max_cmp and self.prefix_cache.session_tokens[live_common] == prompt_ids[live_common]) : (live_common += 1) {}
            }

            // 2. Choose deepest reusable state: live GPU state OR any matching slot in the 12-slot LRU pool!
            var best_pos: usize = 0;
            var best_slot: ?usize = null;
            if (self.prefix_cache.gpu_live_at_pos > 0 and self.prefix_cache.gpu_live_at_pos <= live_common) {
                best_pos = self.prefix_cache.gpu_live_at_pos;
                best_slot = null;
            }
            self.prefix_cache.lru_tick += 1;
            const lookup_tick = self.prefix_cache.lru_tick;
            for (&self.prefix_cache.checkpoints, 0..) |*cp, si| {
                if (!cp.valid or cp.pos == 0 or cp.pos >= prompt_ids.len) continue;
                if (!checkpoint_matches_prefix(cp, prompt_ids, mm_hash, first_vis_pos)) continue;
                // Keep shared ancestor checkpoints (e.g. system prompts) warm in LRU!
                cp.last_used_tick = lookup_tick;
                // Usable if self-contained (has_kv) OR its QSA KV is still intact in live VRAM!
                if (!cp.has_kv and cp.pos > live_common) continue;
                if (cp.pos > best_pos) {
                    best_pos = cp.pos;
                    best_slot = si;
                }
            }

            // Before leaving the current live GPU branch (either switching to another slot or starting cold),
            // spill the completed live GPU state (including previous turn's decode tokens!) into the LRU pool!
            const leaving_live: bool = (best_pos == 0 or best_slot != null);
            if (leaving_live and self.prefix_cache.gpu_live_at_pos >= 32 and self.prefix_cache.gpu_live_at_pos <= self.prefix_cache.session_len) {
                const live_pos = self.prefix_cache.gpu_live_at_pos;
                self.save_prefix_checkpoint_lru(
                    self.prefix_cache.session_tokens[0..live_pos],
                    live_pos,
                    self.prefix_cache.gpu_live_prev2,
                    self.prefix_cache.gpu_live_prev1,
                    self.prefix_cache.gpu_live_rope_delta,
                    self.prefix_cache.session_mm_hash,
                    self.prefix_cache.session_first_vis_pos,
                    best_slot,
                );
            }

            if (best_pos > 0) {
                self.prefix_cache.hits += 1;
                if (best_slot) |si| {
                    self.restore_prefix_checkpoint(si, live_common);
                    prev2 = self.prefix_cache.checkpoints[si].prev2;
                    prev1 = self.prefix_cache.checkpoints[si].prev1;
                    // Sync session_tokens[0..best_pos] to reflect what is now live in GPU VRAM!
                    const sync_len = @min(best_pos, self.prefix_cache.session_tokens.len);
                    @memcpy(self.prefix_cache.session_tokens[0..sync_len], prompt_ids[0..sync_len]);
                    self.prefix_cache.session_len = @intCast(sync_len);
                    self.prefix_cache.session_mm_hash = mm_hash;
                    self.prefix_cache.session_first_vis_pos = first_vis_pos;
                } else {
                    prev2 = self.prefix_cache.gpu_live_prev2;
                    prev1 = self.prefix_cache.gpu_live_prev1;
                }
                start_pos = best_pos;
                // Populate PromptLookupIndex with the cached prefix tokens (~5 us on CPU)
                for (prompt_ids[0..start_pos]) |tok| self.lookup_idx.push(tok);
            }
        }

        if (start_pos == 0) {
            self.reset_gpu_state();
        }
        stats.cached_tokens = @intCast(start_pos);

        // Configure prefill M-RoPE / visual embedding injection state
        const mm_plan: PrefillMmPlan = if (has_mm) .{
            .active = true,
            .vis_slot_map = vis_slot_map,
            .pos_thw = pos_thw,
        } else .{};
        self.ctrl.vis_embed_base = if (has_mm) vis_emb_buf.address else 0;
        self.ctrl.mrope_active = if (has_mm) 1 else 0;
        self.ctrl.rope_delta = 0;

        // ---- Prefill uncached suffix [start_pos .. prompt_ids.len) with LRU Checkpoint Saves ----
        var pos: i32 = @intCast(start_pos);
        var cur_pos: usize = start_pos;

        // System + tools prefix boundary (shared root across branching sessions!)
        const sys_end: usize = if (system_prefix_hint >= 64 and system_prefix_hint < prompt_ids.len) system_prefix_hint else 0;
        if (self.prefix_cache.enabled and sys_end > cur_pos) {
            self.prefill_range(prompt_ids, cur_pos, sys_end, &prev2, &prev1, &pos, false, mm_plan);
            const sys_delta: i32 = if (has_mm) (pos_thw[sys_end - 1][0] + 1 - @as(i32, @intCast(sys_end))) else 0;
            self.save_prefix_checkpoint_lru(prompt_ids, @intCast(sys_end), prev2, prev1, sys_delta, mm_hash, first_vis_pos, null);
            cur_pos = sys_end;
        }

        // Final uncached suffix ending with cmd_b1 (run_lm_head = true).
        // Avoid mid-turn 2K splits: they fragment 1024-token super-chunks and double 200+ MiB GPU->Host copies
        // on linear multi-turn sessions (spill-on-switch + prefill-end checkpoints already cover branching!).
        self.prefill_range(prompt_ids, cur_pos, prompt_ids.len, &prev2, &prev1, &pos, true, mm_plan);

        // Switch cleanly to fast 1D decode mode with exact `final_rope_delta` (0 for text-only)!
        self.ctrl.vis_embed_base = 0;
        self.ctrl.mrope_active = 0;
        self.ctrl.rope_delta = final_rope_delta;

        // Record full prompt into session_tokens and save prefill-end checkpoint into LRU pool when cold
        // or after substantial new prefill (>=512 tokens), avoiding 250 MiB copies on tiny linear turns!
        if (self.prefix_cache.enabled) {
            const copy_len = @min(prompt_ids.len, self.prefix_cache.session_tokens.len);
            @memcpy(self.prefix_cache.session_tokens[start_pos..copy_len], prompt_ids[start_pos..copy_len]);
            self.prefix_cache.session_len = @intCast(copy_len);
            self.prefix_cache.session_mm_hash = mm_hash;
            self.prefix_cache.session_first_vis_pos = first_vis_pos;
            self.prefix_cache.gpu_live_at_pos = @intCast(pos);
            self.prefix_cache.gpu_live_prev2 = prev2;
            self.prefix_cache.gpu_live_prev1 = prev1;
            self.prefix_cache.gpu_live_rope_delta = final_rope_delta;
            if (prompt_ids.len >= 32 and (start_pos == 0 or prompt_ids.len - start_pos >= 512)) {
                self.save_prefix_checkpoint_lru(prompt_ids, @intCast(pos), prev2, prev1, final_rope_delta, mm_hash, first_vis_pos, null);
            }
        }

        // Coupled Gumbel-Max speculative verification works bit-identically for BOTH greedy (T=0) AND sampled (T>0)!
        const use_spec = (mtp_k > 0 and self.dflash != null);

        // Promote the hottest experts observed near the end of prefill, then clear stale prefill
        // cold_hits so decode promotions track only active decode routing instead of thrashing!
        if (prompt_ids.len - start_pos >= 8) {
            self.weights.experts.flush_promotions(self.ctx, 2, 64);
        }
        self.weights.experts.clear_cold_hits();
        stats.prefill_ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t_pf0)) / 1_000_000.0;

        // First sampled token came out of the last prefill step!
        var next_tok: i32 = self.ctrl.out_tokens[0];
        var gen: u32 = 0;
        var dec_steps: u32 = 0;
        const t_dec0 = tiger.clock_monotonic_ns();

        if (!use_spec) {
            while (gen < max_new_tokens) {
                if (gen < out_ids.len) out_ids[gen] = next_tok;
                gen += 1;
                stats.last_token_id = next_tok;
                if (next_tok == q4c.eos_token_id or next_tok == q4c.pad_token_id) break;
                if (cb) |f| {
                    if (!f(cb_ctx.?, next_tok)) break;
                }
                if (gen >= max_new_tokens) break;

                self.ctrl.pos = pos;
                self.ctrl.tokens[0] = next_tok;
                self.weights.ple.prefetch_sequence(self.ctrl.tokens[0..1], prev2, prev1);
                self.weights.ple.lookup_token_f16(prev2, prev1, next_tok, self.ple_in_h);
                prev2 = prev1;
                prev1 = next_tok;

                self.ctx.submit_and_wait(self.cmd_b1);
                const committed_tok = next_tok;
                next_tok = self.ctrl.out_tokens[0];
                self.weights.experts.record_hits(self.routed_log[0 .. q4c.layer_count * q4c.top_k_experts], 1);
                dec_steps += 1;
                if ((dec_steps & 3) == 0 and self.weights.experts.pending_ready > 0) {
                    self.weights.experts.flush_promotions(self.ctx, 2, 32);
                }
                if ((dec_steps & 63) == 0) {
                    self.weights.experts.decay_cold_hits();
                }
                if (self.prefix_cache.enabled and @as(usize, @intCast(pos)) < self.prefix_cache.session_tokens.len) {
                    self.prefix_cache.session_tokens[@intCast(pos)] = committed_tok;
                    self.prefix_cache.session_len = @intCast(pos + 1);
                    self.prefix_cache.gpu_live_at_pos = @intCast(pos + 1);
                    self.prefix_cache.gpu_live_prev2 = prev2;
                    self.prefix_cache.gpu_live_prev1 = prev1;
                }
                pos += 1;
            }
        } else {
            // ---- DFlash2 Block-Diffusion Speculative Decode (Adaptive {2,4,8} Verify) + PromptLookupIndex ----
            const df = self.dflash.?;
            var drafts: [7]i32 = undefined;
            var probs: [7]f32 = @splat(1.0);
            self.lookup_idx.push(next_tok);

            while (gen < max_new_tokens) {
                // 1. Emit anchor token (already verified!)
                if (gen < out_ids.len) out_ids[gen] = next_tok;
                gen += 1;
                stats.last_token_id = next_tok;
                if (next_tok == q4c.eos_token_id or next_tok == q4c.pad_token_id) break;
                if (cb) |f| {
                    if (!f(cb_ctx.?, next_tok)) break;
                }
                if (gen >= max_new_tokens) break;

                // 2. Draft 7 tokens: try zero-cost O(1) PromptLookupIndex (greedy only), else DFlash2 parallel block!
                const t_step0 = tiger.clock_monotonic_ns();
                var used_lookup = false;
                if (self.ctrl.sample_inv_temp <= 0.0 and self.lookup_idx.match(&drafts)) {
                    used_lookup = true;
                    probs = @splat(0.95);
                    stats.lookup_steps += 1;
                } else {
                    const td0 = tiger.clock_monotonic_ns();
                    df.debug_selector = self.debug_mtp and stats.spec_steps < 4;
                    df.draft_block(pos, next_tok, self.ctrl.sample_inv_temp, self.ctrl.sample_seed, &drafts, &probs);
                    const d_ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - td0)) / 1_000_000.0;
                    if (self.spec_stats.enabled) {
                        self.spec_stats.draft_ms += d_ms;
                        self.spec_stats.n_draft += 1;
                    }
                }

                // 3. Adaptive verify width: calibrated expected-tokens/ms cost model across B in {1, 2, 4, 8}
                //    (or legacy fixed spec_threshold heuristic when --spec-threshold >= 0 is explicitly set).
                const rem = max_new_tokens - gen;
                const p_surv_1 = probs[0];
                const p_surv_3 = probs[0] * probs[1] * probs[2];
                var v_b: u32 = 8;
                if (self.spec_threshold < 0.0) {
                    v_b = self.cost_model.select_b(&probs, mtp_k, rem, used_lookup);
                } else {
                    if (mtp_k <= 1 or rem <= 2 or (self.spec_threshold > 0.0 and p_surv_1 < self.spec_threshold * 0.5)) {
                        v_b = 2;
                    } else if (mtp_k <= 3 or rem <= 4 or (self.spec_threshold > 0.0 and p_surv_3 < self.spec_threshold)) {
                        v_b = 4;
                    }
                }
                const n_draft_v: u32 = v_b - 1; // 0, 1, 3, or 7 drafts

                self.ctrl.pos = pos;
                self.ctrl.tokens[0] = next_tok;
                for (0..n_draft_v) |i| self.ctrl.tokens[i + 1] = drafts[i];

                // Batch-prefetch all v_b * 8 PLE mmap pages in parallel at high NVMe QD before CPU lookups!
                self.weights.ple.prefetch_sequence(self.ctrl.tokens[0..v_b], prev2, prev1);

                var p2 = prev2;
                var p1 = prev1;
                for (0..v_b) |b| {
                    const tok = self.ctrl.tokens[b];
                    self.weights.ple.lookup_token_f16(p2, p1, tok, self.ple_in_h + b * q4c.ple_embed_dim);
                    if (tok == q4c.pad_token_id) {
                        p2 = q4c.pad_token_id;
                        p1 = q4c.pad_token_id;
                    } else {
                        p2 = p1;
                        p1 = tok;
                    }
                }

                const v_cmd = switch (v_b) {
                    1 => self.cmd_b1,
                    2 => self.cmd_b2_verify,
                    4 => self.cmd_b4_verify,
                    else => self.cmd_b8_verify,
                };
                const tv0 = tiger.clock_monotonic_ns();
                self.ctx.submit_and_wait(v_cmd);
                const verify_step_ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - tv0)) / 1_000_000.0;
                const v_bi = SpecStats.b_idx(v_b);
                self.cost_model.observe_verify(v_bi, verify_step_ms);

                // 4. Exact greedy / Coupled Gumbel-Max prefix match (capped at remaining max_new_tokens!)
                var k_match: u32 = 0;
                const max_drafts_allowed: u32 = @min(n_draft_v, rem);
                while (k_match < max_drafts_allowed) : (k_match += 1) {
                    if (self.ctrl.out_tokens[k_match] != drafts[k_match]) break;
                }
                const bonus_tok: i32 = self.ctrl.out_tokens[k_match];

                if (!used_lookup) {
                    var s: u32 = 0;
                    while (s < max_drafts_allowed) : (s += 1) {
                        const ok = (s < k_match);
                        self.cost_model.observe_draft(probs[s], ok);
                        if (!ok) break;
                    }
                }

                // Emit accepted drafts FIRST so EOS / stop callbacks / max_new_tokens cap what we commit
                // into GPU recurrent/KV state and prefix_cache.session_tokens (matching B=1 decode!).
                var stop = false;
                var commit_drafts: u32 = 0;
                var ai: u32 = 0;
                while (ai < k_match) : (ai += 1) {
                    const atok = drafts[ai];
                    if (gen < out_ids.len) out_ids[gen] = atok;
                    gen += 1;
                    stats.last_token_id = atok;
                    self.lookup_idx.push(atok);
                    if (atok == q4c.eos_token_id or atok == q4c.pad_token_id) {
                        stop = true;
                        break;
                    }
                    if (cb) |f| {
                        if (!f(cb_ctx.?, atok)) {
                            stop = true;
                            break;
                        }
                    }
                    commit_drafts = ai + 1;
                    if (gen >= max_new_tokens) {
                        stop = true;
                        break;
                    }
                }
                const n_acc: u32 = commit_drafts + 1; // 1..v_b committed tokens

                stats.spec_steps += 1;
                stats.total_drafts += max_drafts_allowed;
                stats.total_accepted += k_match;

                if (self.spec_stats.enabled) {
                    self.spec_stats.n_b[v_bi] += 1;
                    self.spec_stats.verify_ms[v_bi] += verify_step_ms;
                    self.spec_stats.commit_tok[v_bi] += n_acc;
                    var sl: u32 = 0;
                    while (sl < q4c.layer_count) : (sl += 1) {
                        var seen: [q4c.expert_count]bool = @splat(false);
                        const rbase = @as(usize, sl) * v_b * q4c.top_k_experts;
                        for (self.routed_log[rbase .. rbase + v_b * q4c.top_k_experts]) |eid| {
                            if (eid < 0 or eid >= q4c.expert_count) continue;
                            const ue: usize = @intCast(eid);
                            if (seen[ue]) continue;
                            seen[ue] = true;
                            self.spec_stats.uniq[v_bi] += 1;
                            if (!self.weights.experts.is_in_vram[sl][ue]) self.spec_stats.cold[v_bi] += 1;
                        }
                    }
                    if (!used_lookup) {
                        var s: u32 = 0;
                        while (s < n_draft_v) : (s += 1) {
                            const p: f64 = @floatCast(std.math.clamp(probs[s], 0.0, 1.0));
                            const ok: u64 = if (s < k_match) 1 else 0;
                            self.spec_stats.reach[s] += 1;
                            self.spec_stats.acc[s] += ok;
                            self.spec_stats.psum[s] += p;
                            const bk: usize = @min(@as(usize, @intFromFloat(p * 10.0)), 9);
                            self.spec_stats.bin_n[bk] += 1;
                            self.spec_stats.bin_acc[bk] += ok;
                            self.spec_stats.bin_p[bk] += p;
                            if (ok == 0) break;
                        }
                    }
                }

                if (self.debug_mtp and stats.spec_steps <= 12) {
                    tiger.print_stdout("\n[dflash2 step {d}] pos={d} B={d} lookup={} p1={d:.2} p3={d:.2} acc={d}/{d}\n", .{
                        stats.spec_steps, pos, v_b, used_lookup, p_surv_1, p_surv_3, k_match, n_draft_v,
                    });
                }

                // 5. Commit exact n_acc tokens into target recurrent/conv/QSA states AND DFlash2 draft KV!
                //    (When v_b == 1, cmd_b1 already updated target state & appended 1 token to DFlash2 KV!)
                if (v_b > 1) {
                    self.ctrl.n_accepted = @intCast(n_acc);
                    const tc0 = tiger.clock_monotonic_ns();
                    self.ctx.submit_and_wait(self.cmd_spec_commit);
                    const c_ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - tc0)) / 1_000_000.0;
                    VerifyCostModel.update(&self.cost_model.commit_ms, c_ms, 0.2, 10.0);
                    if (self.spec_stats.enabled) {
                        self.spec_stats.commit_ms += c_ms;
                    }
                }

                // Advance (prev2, prev1) and record committed tokens in prefix_cache.session_tokens!
                for (0..n_acc) |b| {
                    const tok = self.ctrl.tokens[b];
                    if (self.prefix_cache.enabled and @as(usize, @intCast(pos)) + b < self.prefix_cache.session_tokens.len) {
                        self.prefix_cache.session_tokens[@as(usize, @intCast(pos)) + b] = tok;
                    }
                    if (tok == q4c.pad_token_id) {
                        prev2 = q4c.pad_token_id;
                        prev1 = q4c.pad_token_id;
                    } else {
                        prev2 = prev1;
                        prev1 = tok;
                    }
                }
                pos += @intCast(n_acc);
                if (self.prefix_cache.enabled) {
                    const new_pos_u: u32 = @intCast(@min(@as(usize, @intCast(pos)), self.prefix_cache.session_tokens.len));
                    self.prefix_cache.session_len = new_pos_u;
                    self.prefix_cache.gpu_live_at_pos = new_pos_u;
                    self.prefix_cache.gpu_live_prev2 = prev2;
                    self.prefix_cache.gpu_live_prev1 = prev1;
                }

                // Record LRU hits ONLY for the n_acc ACCEPTED tokens (never rejected draft noise!)
                self.weights.experts.record_hits_prefix(self.routed_log[0 .. q4c.layer_count * v_b * q4c.top_k_experts], v_b, n_acc);
                dec_steps += 1;
                if ((dec_steps & 3) == 0 and self.weights.experts.pending_ready > 0) {
                    self.weights.experts.flush_promotions(self.ctx, 3, 32);
                }
                if ((dec_steps & 31) == 0) {
                    self.weights.experts.decay_cold_hits();
                }
                const total_step_ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t_step0)) / 1_000_000.0;
                self.cost_model.observe_step(n_acc, total_step_ms);

                if (stop) break;

                next_tok = bonus_tok;
                self.lookup_idx.push(next_tok);
            }
        }

        stats.decode_ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t_dec0)) / 1_000_000.0;
        stats.generated_tokens = gen;
        return stats;
    }

    /// Diagnostic: verifies bit-for-bit greedy parity against B=1 AND sweeps DFlash2 tap configurations
    /// in one single model load to lock in the exact RadixArk Qwen4 target tap!
    pub fn probe_dflash_taps(self: *Qwen4Engine, prompt_ids: []const i32) void {
        const df = self.dflash orelse {
            tiger.print_stderr("[dflashcheck] DFlash2 not loaded!\n", .{});
            return;
        };
        const N: u32 = 128;
        var ref_ids: [256]i32 = @splat(0);
        var test_ids: [256]i32 = @splat(0);

        // Warmup LRU once before measuring!
        _ = self.generate(prompt_ids, 64, 0, &ref_ids, null, null);
        self.invalidate_prefix_cache();
        const ref_st = self.generate(prompt_ids, N, 0, &ref_ids, null, null);
        tiger.print_stdout("[dflashcheck] B=1 reference: gen={d} decode={d:.1}ms ({d:.1} tok/s)\n", .{
            ref_st.generated_tokens,
            ref_st.decode_ms,
            @as(f64, @floatFromInt(if (ref_st.generated_tokens > 0) ref_st.generated_tokens - 1 else 0)) * 1000.0 / @max(ref_st.decode_ms, 0.01),
        });

        const Cfg = struct { name: []const u8, after: bool, tap_mode: u32, causal: bool, sel: bool };
        const cfgs = [_]Cfg{
            .{ .name = "next_attn_hc (l+1) + causal + sel", .after = true, .tap_mode = 2, .causal = true, .sel = true },
            .{ .name = "next_attn_hc (l+1) + causal + NO_SEL", .after = true, .tap_mode = 2, .causal = true, .sel = false },
            .{ .name = "next_attn_hc (l+1) + noncausal + sel", .after = true, .tap_mode = 2, .causal = false, .sel = true },
            .{ .name = "final_hc(after l) + causal + sel", .after = true, .tap_mode = 5, .causal = true, .sel = true },
            .{ .name = "final_hc(after l) + noncausal + sel", .after = true, .tap_mode = 5, .causal = false, .sel = true },
            .{ .name = "mlp_hc(in l) + causal + sel", .after = false, .tap_mode = 4, .causal = true, .sel = true },
            .{ .name = "mlp_hc(in l) + noncausal + sel", .after = false, .tap_mode = 4, .causal = false, .sel = true },
        };

        for (cfgs) |c| {
            df.tap_after_layer = c.after;
            df.tap_mode = c.tap_mode;
            df.is_causal = c.causal;
            df.use_selector = c.sel;
            self.re_record_all();
            self.invalidate_prefix_cache();

            const st = self.generate(prompt_ids, N, 7, &test_ids, null, null);
            var exact_match: u32 = 0;
            const lim = @min(ref_st.generated_tokens, st.generated_tokens);
            while (exact_match < lim and ref_ids[exact_match] == test_ids[exact_match]) : (exact_match += 1) {}
            const dec_toks: f64 = @floatFromInt(if (st.generated_tokens > 0) st.generated_tokens - 1 else 0);
            const tps = dec_toks * 1000.0 / @max(st.decode_ms, 0.01);
            const al = if (st.spec_steps > 0) (dec_toks / @as(f64, @floatFromInt(st.spec_steps))) else 1.0;
            const acc_pct = if (st.total_drafts > 0) (100.0 * @as(f64, @floatFromInt(st.total_accepted)) / @as(f64, @floatFromInt(st.total_drafts))) else 0.0;
            tiger.print_stdout("  [{s: <40}] AL={d:.2} acc={d:.1}% speed={d:.1} tok/s parity={d}/{d}\n", .{
                c.name, al, acc_pct, tps, exact_match, lim,
            });
        }
    }

    pub const ScoreRowFn = *const fn (cb_ctx: ?*anyopaque, pos: usize, logits: []const f32) void;
    pub const ScoreHook = struct { on_row: ScoreRowFn, cb_ctx: ?*anyopaque, n_valid: usize };

    /// Record the final-norm + full-vocab LM head for 64-token view `s` (8 x B=8 LM head dispatches).
    fn record_score_head(self: *const Qwen4Engine, cmd: vk.VkCommandBuffer, s: u32) void {
        const V: u64 = q4c.vocab_size;
        const v = self.sc_view(s);
        const bi: vk.VkCommandBufferBeginInfo = .{};
        tiger.assert_vk(self.ctx.vkBeginCommandBuffer(cmd, &bi));
        v.record_hc_read(cmd, &self.weights.final_hc, 64, false);
        var j: u64 = 0;
        while (j < 8) : (j += 1) {
            self.pipes.dispatch(cmd, self.pipes.lm_head.pair(8), kernels.LmHeadPC{
                .w_addr = self.weights.lm_head.data,
                .s_addr = self.weights.lm_head.scales,
                .x_addr = v.sub_in_h + j * 8 * q4c.hidden_dim * 2,
                .blk_val_addr = self.score_logits64.address + j * 8 * V * 4,
                .blk_idx_addr = 0,
                .out_tokens_addr = 0,
                .d_pos_addr = 0,
                .d_tokens_addr = 0,
                .sample_cfg_addr = 0,
                .V = q4c.vocab_size,
                .global_scale = 1.0,
                .B = 8,
                .stage = 2,
                .advance_b1 = 0,
            }, 512, 1, 1);
        }
        tiger.assert_vk(self.ctx.vkEndCommandBuffer(cmd));
    }

    /// After a prefill submit covering tokens [first, first + 64*S): read full logits row by row and hand them
    /// to the score hook (rows at or past n_valid are padding and skipped).
    fn score_views(self: *Qwen4Engine, first: usize, S: u32) void {
        const hook = self.score_hook.?;
        const V: usize = q4c.vocab_size;
        const logits_all: [*]const f32 = @ptrCast(@alignCast(self.score_logits64.mapped.?));
        var s: u32 = 0;
        while (s < S) : (s += 1) {
            const base = first + @as(usize, s) * 64;
            if (base >= hook.n_valid) break;
            self.ctx.submit_and_wait(self.cmd_score_head[s]);
            for (0..64) |b| {
                if (base + b >= hook.n_valid) break;
                hook.on_row(hook.cb_ctx, base + b, logits_all[b * V ..][0..V]);
            }
        }
    }

    /// Teacher-forced scoring through the real prefill path (super-chunks / B=64 with the WMMA MoE).
    /// `tokens` is padded to a multiple of 64 with pad tokens; padding only follows the scored rows (causal).
    pub fn score_tokens_prefill(self: *Qwen4Engine, tokens: []const i32, on_row: ScoreRowFn, cb_ctx: ?*anyopaque) void {
        const V: u64 = q4c.vocab_size;
        if (self.score_logits64.buffer == vk.VK_NULL_HANDLE) {
            self.score_logits64 = self.ctx.create_host_buffer(64 * V * 4, true, true);
            for (0..sc_sub_chunks) |s| {
                self.cmd_score_head[s] = self.ctx.alloc_command_buffer();
                self.record_score_head(self.cmd_score_head[s], @intCast(s));
            }
        }
        const n_pad = (tokens.len + 63) / 64 * 64;
        tiger.assert(n_pad < self.ctx_cap);
        const padded = tiger.alloc_host_zeroed(i32, n_pad);
        defer tiger.free_host_slice(i32, padded);
        @memcpy(padded[0..tokens.len], tokens);
        for (padded[tokens.len..]) |*t| t.* = q4c.pad_token_id;

        self.reset_state();
        self.ctrl.sample_inv_temp = 0.0;
        self.ctrl.vis_embed_base = 0;
        self.ctrl.mrope_active = 0;
        self.lookup_idx.reset();
        var prev2: i32 = q4c.pad_token_id;
        var prev1: i32 = q4c.pad_token_id;
        var pos: i32 = 0;
        self.score_hook = .{ .on_row = on_row, .cb_ctx = cb_ctx, .n_valid = tokens.len };
        defer self.score_hook = null;
        self.prefill_range(padded, 0, n_pad, &prev2, &prev1, &pos, false, .{});
    }

    /// Runs super-chunk prefill over `tokens` without computing the final LM head (used by
    /// `calibrate-experts` to record per-layer routed expert frequencies at full prefill speed).
    pub fn prefill_only(self: *Qwen4Engine, tokens: []const i32) void {
        if (tokens.len == 0) return;
        tiger.assert(tokens.len < self.ctx_cap);
        self.reset_state();
        self.ctrl.sample_inv_temp = 0.0;
        self.ctrl.vis_embed_base = 0;
        self.ctrl.mrope_active = 0;
        self.lookup_idx.reset();
        var prev2: i32 = q4c.pad_token_id;
        var prev1: i32 = q4c.pad_token_id;
        var pos: i32 = 0;
        self.prefill_range(tokens, 0, tokens.len, &prev2, &prev1, &pos, false, .{});
    }

    /// Teacher-forced full-vocab logit scoring over `tokens` in B=8 chunks (exact decode numerics).
    pub fn score_tokens(self: *Qwen4Engine, tokens: []const i32, on_row: ScoreRowFn, cb_ctx: ?*anyopaque) void {
        const V: u64 = q4c.vocab_size;
        if (self.cmd_b8_score == null) {
            self.score_logits_buf = self.ctx.create_host_buffer(8 * V * 4, true, true);
            const cmd = self.ctx.alloc_command_buffer();
            const bi: vk.VkCommandBufferBeginInfo = .{};
            tiger.assert_vk(self.ctx.vkBeginCommandBuffer(cmd, &bi));
            // Record B=8 forward without LM head, then final HC + LM head stage=2 (full logits)!
            self.record_forward_body(cmd, 8, false);
            self.record_hc_read(cmd, &self.weights.final_hc, 8, false);
            self.pipes.dispatch(cmd, self.pipes.lm_head.pair(8), kernels.LmHeadPC{
                .w_addr = self.weights.lm_head.data,
                .s_addr = self.weights.lm_head.scales,
                .x_addr = self.sub_in_h,
                .blk_val_addr = self.score_logits_buf.address,
                .blk_idx_addr = 0,
                .out_tokens_addr = 0,
                .d_pos_addr = 0,
                .d_tokens_addr = 0,
                .sample_cfg_addr = 0,
                .V = q4c.vocab_size,
                .global_scale = 1.0,
                .B = 8,
                .stage = 2,
                .advance_b1 = 0,
            }, 512, 1, 1);
            tiger.assert_vk(self.ctx.vkEndCommandBuffer(cmd));
            self.cmd_b8_score = cmd;
        }
        tiger.assert(tokens.len < self.ctx_cap);
        self.reset_state();
        self.ctrl.sample_inv_temp = 0.0;

        var prev2: i32 = q4c.pad_token_id;
        var prev1: i32 = q4c.pad_token_id;
        const logits_all: [*]const f32 = @ptrCast(@alignCast(self.score_logits_buf.mapped.?));
        const n8 = tokens.len - (tokens.len % 8);
        var pos: usize = 0;
        while (pos < n8) : (pos += 8) {
            self.ctrl.pos = @intCast(pos);
            for (0..8) |j| {
                const tok = tokens[pos + j];
                self.ctrl.tokens[j] = tok;
                self.weights.ple.lookup_token_f16(prev2, prev1, tok, self.ple_in_h + j * q4c.ple_embed_dim);
                if (tok == q4c.pad_token_id) {
                    prev2 = q4c.pad_token_id;
                    prev1 = q4c.pad_token_id;
                } else {
                    prev2 = prev1;
                    prev1 = tok;
                }
            }
            self.ctx.submit_and_wait(self.cmd_b8_score);
            for (0..8) |j| {
                on_row(cb_ctx, pos + j, logits_all[j * V ..][0..V]);
            }
        }
    }

    fn record_forward_body(self: *const Qwen4Engine, cmd: vk.VkCommandBuffer, B: u32, verify_mode: bool) void {
        const d_pos_addr = self.ctrl_buf.address + @offsetOf(Qwen4ControlBlock, "pos");
        const d_tokens_addr = self.ctrl_buf.address + @offsetOf(Qwen4ControlBlock, "tokens");
        self.pipes.dispatch(cmd, self.pipes.ops, Q4OpsPC{
            .a0 = self.weights.embed_tokens,
            .a1 = d_tokens_addr,
            .a2 = self.hyper,
            .a3 = 0,
            .B = B,
            .N = 0,
            .mode = 0,
        }, B, 1, 1);
        self.ctx.cmd_compute_barrier(cmd);

        var l: u32 = 0;
        while (l < q4c.layer_count) : (l += 1) {
            const lw = &self.weights.layers[l];
            if (l == q4c.ple_layer_idx) {
                const ple = &self.weights.ple;
                self.pipes.cmd_linear(cmd, &ple.key_proj, self.ple_in_h_buf.address, self.ple_k, B, false);
                self.pipes.cmd_linear(cmd, &ple.value_proj, self.ple_in_h_buf.address, self.ple_v, B, false);
                self.ctx.cmd_compute_barrier(cmd);
                self.pipes.dispatch(cmd, self.pipes.ple, Q4PlePC{
                    .a0 = self.ple_k,
                    .a1 = self.ple_v,
                    .a2 = self.hyper,
                    .a3 = ple.norm_key,
                    .a4 = ple.norm_query,
                    .a5 = ple.norm_conv,
                    .a6 = self.ple_gv,
                    .a7 = self.ple_gvn,
                    .B = B,
                    .mode = 0,
                }, q4c.hc_count, B, 1);
                self.ctx.cmd_compute_barrier(cmd);
                self.pipes.dispatch(cmd, self.pipes.ple, Q4PlePC{
                    .a0 = self.hyper,
                    .a1 = self.ple_gv,
                    .a2 = self.ple_gvn,
                    .a3 = ple.conv1d_w,
                    .a4 = self.ple_conv_state,
                    .a5 = 0,
                    .a6 = 0,
                    .a7 = 0,
                    .B = B,
                    .mode = if (verify_mode) 2 else 1,
                }, q4c.hc_dim / 64, 1, 1);
                self.ctx.cmd_compute_barrier(cmd);
            }
            self.record_hc_read(cmd, &lw.attn_hc, B, true);
            if (!lw.is_qsa) {
                const gs = q4c.gdn_slot_of_layer(l);
                const g = &lw.gdn;
                self.pipes.cmd_linear(cmd, &g.in_proj_qkvz, self.sub_in_h, self.qkv_buf, B, false);
                self.pipes.cmd_linear_bf16(cmd, &g.in_proj_ab, self.sub_in_h, self.ab_buf, B);
                self.ctx.cmd_compute_barrier(cmd);
                self.pipes.dispatch(cmd, self.pipes.gdn, Q4GdnPC{
                    .a0 = self.qkv_buf,
                    .a1 = g.conv1d_w,
                    .a2 = self.gdn_conv_state[gs],
                    .a3 = self.qkv_conv,
                    .a4 = 0,
                    .a5 = 0,
                    .a6 = 0,
                    .a7 = 0,
                    .a8 = 0,
                    .a9 = 0,
                    .B = B,
                    .mode = 0,
                }, q4c.gdn_conv_dim / 512, 1, 1);
                self.ctx.cmd_compute_barrier(cmd);
                self.pipes.dispatch(cmd, self.pipes.gdn, Q4GdnPC{
                    .a0 = self.qkv_conv,
                    .a1 = self.qkv_buf,
                    .a2 = self.ab_buf,
                    .a3 = 0,
                    .a4 = g.a_log,
                    .a5 = g.dt_bias,
                    .a6 = g.norm_w,
                    .a7 = self.gdn_state[gs],
                    .a8 = self.gdn_out_h,
                    .a9 = 0,
                    .B = B,
                    .mode = 1,
                }, q4c.gdn_v_heads, 1, 1);
                self.ctx.cmd_compute_barrier(cmd);
                self.pipes.cmd_linear(cmd, &g.out_proj, self.gdn_out_h, self.sub_out, B, false);
                self.ctx.cmd_compute_barrier(cmd);
            } else {
                const qs = q4c.qsa_slot_of_layer(l);
                const q = &lw.qsa;
                const kv_fmt_u32: u32 = @backingInt(self.kv_format);
                self.pipes.cmd_linear(cmd, &q.qkv_idx_proj, self.sub_in_h, self.qkv_buf, B, false);
                self.ctx.cmd_compute_barrier(cmd);
                self.pipes.dispatch(cmd, self.pipes.qsa_prep, Q4QsaPrepPC{
                    .a0 = self.qkv_buf,
                    .a1 = 0,
                    .a2 = 0,
                    .a3 = q.q_norm,
                    .a4 = q.k_norm,
                    .a5 = self.qsa_q,
                    .a6 = self.qsa_gate,
                    .a7 = self.qsa_k_cache[qs],
                    .a8 = self.qsa_v_cache[qs],
                    .a9 = d_pos_addr,
                    .B = B,
                    .cap = self.ctx_cap,
                    .mode = 0,
                    .kv_fmt = kv_fmt_u32,
                }, q4c.head_count + q4c.kv_head_count, B, 1);
                self.pipes.dispatch(cmd, self.pipes.qsa_prep, Q4QsaPrepPC{
                    .a0 = self.qkv_buf,
                    .a1 = q.idx_q_norm,
                    .a2 = q.idx_k_norm,
                    .a3 = self.idx_q,
                    .a4 = self.qsa_idx_tail[qs],
                    .a5 = self.qsa_idx_k_cache[qs],
                    .a6 = d_pos_addr,
                    .a7 = 0,
                    .a8 = 0,
                    .a9 = 0,
                    .B = B,
                    .cap = self.ctx_cap,
                    .mode = 1,
                    .kv_fmt = kv_fmt_u32,
                }, 1, 1, 1);
                self.ctx.cmd_compute_barrier(cmd);
                const score_wgs: u32 = @min((self.ctx_cap / 4 + 3) / 4, 256);
                self.pipes.dispatch(cmd, self.pipes.qsa_attn, Q4QsaAttnPC{
                    .a0 = self.idx_q,
                    .a1 = self.qsa_idx_k_cache[qs],
                    .a2 = self.idx_scores,
                    .a3 = d_pos_addr,
                    .a4 = 0,
                    .a5 = 0,
                    .a6 = 0,
                    .B = B,
                    .cap = self.ctx_cap,
                    .mode = 0,
                    .kv_fmt = kv_fmt_u32,
                }, score_wgs, (B + 3) / 4, 1);
                self.ctx.cmd_compute_barrier(cmd);
                self.pipes.dispatch(cmd, self.pipes.qsa_attn, Q4QsaAttnPC{
                    .a0 = self.idx_scores,
                    .a1 = self.idx_sel,
                    .a2 = d_pos_addr,
                    .a3 = 0,
                    .a4 = 0,
                    .a5 = 0,
                    .a6 = 0,
                    .B = B,
                    .cap = self.ctx_cap,
                    .mode = 1,
                    .kv_fmt = kv_fmt_u32,
                }, B, 1, 1);
                self.ctx.cmd_compute_barrier(cmd);
                const n_splits: u32 = if (B <= 8) 8 else 1;
                self.pipes.dispatch(cmd, self.pipes.qsa_attn, Q4QsaAttnPC{
                    .a0 = self.qsa_q,
                    .a1 = self.qsa_gate,
                    .a2 = self.qsa_k_cache[qs],
                    .a3 = self.qsa_v_cache[qs],
                    .a4 = self.idx_sel,
                    .a5 = if (n_splits == 1) self.qsa_attn_h else self.qsa_split_buf,
                    .a6 = d_pos_addr,
                    .B = B,
                    .cap = self.ctx_cap,
                    .mode = 2,
                    .kv_fmt = kv_fmt_u32,
                    .n_splits = n_splits,
                }, q4c.kv_head_count * n_splits, B, 1);
                self.ctx.cmd_compute_barrier(cmd);
                if (n_splits > 1) {
                    self.pipes.dispatch(cmd, self.pipes.qsa_attn, Q4QsaAttnPC{
                        .a0 = self.qsa_split_buf,
                        .a1 = self.qsa_gate,
                        .a2 = self.qsa_attn_h,
                        .a3 = 0,
                        .a4 = 0,
                        .a5 = 0,
                        .a6 = 0,
                        .B = B,
                        .cap = self.ctx_cap,
                        .mode = 3,
                        .kv_fmt = kv_fmt_u32,
                        .n_splits = n_splits,
                    }, q4c.head_count, B, 1);
                    self.ctx.cmd_compute_barrier(cmd);
                }
                self.pipes.cmd_linear(cmd, &q.o_proj, self.qsa_attn_h, self.sub_out, B, false);
                self.ctx.cmd_compute_barrier(cmd);
            }
            self.record_hc_inject(cmd, B, false);
            self.record_hc_read(cmd, &lw.mlp_hc, B, true);
            self.pipes.cmd_linear_bf16(cmd, &lw.router, self.sub_in_h, self.router_logits, B);
            self.pipes.cmd_linear(cmd, &lw.shared_gate_up, self.sub_in_h, self.shared_gu, B, false);
            self.ctx.cmd_compute_barrier(cmd);
            const log_addr = self.routed_log_buf.address + @as(u64, l) * B * q4c.top_k_experts * 4;
            self.pipes.dispatch(cmd, self.pipes.route_topk, Q4RoutePC{
                .logits_addr = self.router_logits,
                .out_ids_addr = log_addr,
                .out_w_addr = self.router_w,
                .groups_addr = self.expert_groups,
                .vram_mask_addr = self.weights.experts.layer_vram_mask(l),
                .B = B,
            }, 1, 1, 1);
            self.pipes.dispatch(cmd, self.pipes.ops, Q4OpsPC{
                .a0 = self.sub_in_h,
                .a1 = lw.shared_expert_gate,
                .a2 = self.shared_gu,
                .a3 = self.shared_act_h,
                .B = B,
                .N = 0,
                .mode = 5,
            }, B, 1, 1);
            self.ctx.cmd_compute_barrier(cmd);
            self.pipes.dispatch(cmd, self.pipes.moe_up.pair(B), kernels.MoeUpPC{
                .w_addr = 0,
                .s_addr = 0,
                .exp_sc_addr = lw.w13_exp_scales,
                .x_h_addr = self.sub_in_h,
                .groups_addr = self.expert_groups,
                .out_act_h_addr = self.moe_act_h,
                .B = B,
                .n_lo = 0,
                .w_hi_addr = self.weights.experts.layer_w13_w_table(l),
                .s_hi_addr = self.weights.experts.layer_w13_s_table(l),
            }, 240, 1, 1);
            self.pipes.cmd_linear(cmd, &lw.shared_down, self.shared_act_h, self.shared_down, B, false);
            self.ctx.cmd_compute_barrier(cmd);
            const down_gx: u32 = if (self.pipes.moe_legacy) q4c.hidden_dim / 16 else q4c.hidden_dim / 4;
            self.pipes.dispatch(cmd, self.pipes.moe_down.pair(B), kernels.MoeDownPC{
                .w_addr = 0,
                .s_addr = 0,
                .exp_sc_addr = lw.w2_exp_scales,
                .act_h_addr = self.moe_act_h,
                .groups_addr = self.expert_groups,
                .out_down_addr = self.sub_out,
                .B = B,
                .n_lo = 0,
                .w_hi_addr = self.weights.experts.layer_w2_w_table(l),
                .s_hi_addr = self.weights.experts.layer_w2_s_table(l),
            }, down_gx, 1, 1);
            self.ctx.cmd_compute_barrier(cmd);
            self.record_hc_inject(cmd, B, true);
        }
    }

    /// Stage-by-stage latency profiler for Qwen4-35B-A3B + DFlash2 on RX 7800 XT!
    /// Track 6 parity + speed check: prefill the same prompt through the 64-token path and the layer-major
    /// super-chunk path (cold prefix cache each time), then compare recurrent state bytes and the next token.
    pub fn sc_check(self: *Qwen4Engine, prompt_ids: []const i32) void {
        if (self.cmd_sc == null) {
            tiger.print_stdout("[sccheck] super-chunk prefill unavailable (no cooperative matrix)\n", .{});
            return;
        }
        const n: usize = @intCast(self.state_buf.size);
        const st_s = tiger.alloc_host_zeroed(u8, n);
        defer tiger.free_host_slice(u8, st_s);
        const st_a = tiger.alloc_host_zeroed(u8, n);
        defer tiger.free_host_slice(u8, st_a);
        const st_b = tiger.alloc_host_zeroed(u8, n);
        defer tiger.free_host_slice(u8, st_b);
        var out_s: [128]i32 = @splat(0);
        var out_a: [128]i32 = @splat(0);
        var out_b: [128]i32 = @splat(0);
        const np: f64 = @floatFromInt(prompt_ids.len);
        tiger.print_stdout("[sccheck] prompt={d} S={d} (N={d})\n", .{ prompt_ids.len, self.sc_S, 64 * self.sc_S });

        // Warm the LRU expert cache once so all timed runs see the same residency regime.
        self.use_sc = false;
        self.invalidate_prefix_cache();
        _ = self.generate(prompt_ids, 1, 0, &out_s, null, null);

        // (1) Legacy scalar MoE, 64-token chunks (reference numerics)
        const had_wmma = self.moe_wmma;
        self.moe_wmma = false;
        self.re_record_all();
        self.invalidate_prefix_cache();
        const rs = self.generate(prompt_ids, 1, 0, &out_s, null, null);
        self.copy_gpu_to_host(self.state_buf, st_s);
        self.moe_wmma = had_wmma;
        self.re_record_all();

        // (2) Current MoE kernels, 64-token chunks
        self.invalidate_prefix_cache();
        const ra = self.generate(prompt_ids, 1, 0, &out_a, null, null);
        self.copy_gpu_to_host(self.state_buf, st_a);

        // (3) Current MoE kernels, layer-major super-chunks
        self.use_sc = true;
        self.invalidate_prefix_cache();
        const rb = self.generate(prompt_ids, 1, 0, &out_b, null, null);
        self.copy_gpu_to_host(self.state_buf, st_b);

        const Cmp = struct {
            fn run(x: []const u8, y: []const u8) struct { bytes: usize, max_abs: f32, rel: f32 } {
                var db: usize = 0;
                for (x, y) |p, q| {
                    if (p != q) db += 1;
                }
                const fx: []const f32 = @as([*]const f32, @ptrCast(@alignCast(x.ptr)))[0 .. x.len / 4];
                const fy: []const f32 = @as([*]const f32, @ptrCast(@alignCast(y.ptr)))[0 .. y.len / 4];
                var ma: f32 = 0.0;
                var num: f64 = 0.0;
                var den: f64 = 0.0;
                for (fx, fy) |p, q| {
                    const d = @abs(p - q);
                    if (d > ma) ma = d;
                    num += @as(f64, d) * d;
                    den += @as(f64, p) * p;
                }
                return .{ .bytes = db, .max_abs = ma, .rel = @floatCast(@sqrt(num / @max(den, 1e-30))) };
            }
        };
        tiger.print_stdout("[sccheck] scalar  B=64:  prefill={d:.1} ms ({d:.1} tok/s) next_tok={d}\n", .{ rs.prefill_ms, np * 1000.0 / @max(rs.prefill_ms, 0.01), out_s[0] });
        tiger.print_stdout("[sccheck] {s}  B=64:  prefill={d:.1} ms ({d:.1} tok/s) next_tok={d}\n", .{ if (self.moe_wmma) "wmma  " else "scalar", ra.prefill_ms, np * 1000.0 / @max(ra.prefill_ms, 0.01), out_a[0] });
        tiger.print_stdout("[sccheck] {s}  super: prefill={d:.1} ms ({d:.1} tok/s) next_tok={d}\n", .{ if (self.moe_wmma) "wmma  " else "scalar", rb.prefill_ms, np * 1000.0 / @max(rb.prefill_ms, 0.01), out_b[0] });
        const c_ab = Cmp.run(st_a, st_b);
        tiger.print_stdout("[sccheck] B=64 vs super-chunk: differing bytes {d}/{d} max|d|={e} -> {s}\n", .{ c_ab.bytes, n, c_ab.max_abs, if (c_ab.bytes == 0 and out_a[0] == out_b[0]) "BIT-EXACT" else "MISMATCH" });
        const c_sa = Cmp.run(st_s, st_a);
        tiger.print_stdout("[sccheck] scalar vs current MoE (B=64): rel_l2(state)={e} max|d|={e} next_tok {s}\n", .{ c_sa.rel, c_sa.max_abs, if (out_s[0] == out_a[0]) "same" else "DIFFERENT" });

        // Single-layer MoE kernel check on identical inputs: run one B=64 chunk so moe_act_h / sub_in_h /
        // expert_groups hold layer 39's routed data, then compare scalar vs WMMA gate+up and down outputs.
        {
            for (0..64) |b| self.ctrl.tokens[b] = prompt_ids[b % prompt_ids.len];
            self.ctrl.pos = 0;
            self.reset_state();
            self.ctx.submit_and_wait(self.cmd_b64);
            const L: u32 = q4c.layer_count - 1;
            const nout: usize = 64 * q4c.hidden_dim;
            const nact: usize = 64 * q4c.top_k_experts * q4c.moe_intermediate_dim;
            const ref_out = tiger.alloc_host_zeroed(f32, nout);
            defer tiger.free_host_slice(f32, ref_out);
            const got_out = tiger.alloc_host_zeroed(f32, nout);
            defer tiger.free_host_slice(f32, got_out);
            const ref_act = tiger.alloc_host_zeroed(u16, nact);
            defer tiger.free_host_slice(u16, ref_act);
            const got_act = tiger.alloc_host_zeroed(u16, nact);
            defer tiger.free_host_slice(u16, got_act);
            const dcmd = self.ctx.alloc_command_buffer();
            defer self.ctx.vkFreeCommandBuffers(self.ctx.device, self.ctx.cmd_pool, 1, &.{dcmd});
            const Run = struct {
                fn go(eng: *Qwen4Engine, c: vk.VkCommandBuffer, wmma: bool, up: bool, l: u32) void {
                    const bi: vk.VkCommandBufferBeginInfo = .{};
                    tiger.assert_vk(eng.ctx.vkResetCommandBuffer(c, 0));
                    tiger.assert_vk(eng.ctx.vkBeginCommandBuffer(c, &bi));
                    const saved = eng.moe_wmma;
                    const saved_mask = eng.dbg_wmma_mask;
                    eng.moe_wmma = wmma;
                    eng.dbg_wmma_mask = 3;
                    if (up) {
                        eng.rec_routed_up(c, l, 64, eng.expert_groups);
                        eng.ctx.cmd_compute_barrier(c);
                    } else {
                        eng.rec_routed_down(c, l, 64, eng.expert_groups);
                    }
                    eng.moe_wmma = saved;
                    eng.dbg_wmma_mask = saved_mask;
                    tiger.assert_vk(eng.ctx.vkEndCommandBuffer(c));
                    eng.ctx.submit_and_wait(c);
                }
            };
            const act_bytes: u64 = nact * 2;
            const out_bytes: u64 = nout * 4;
            _ = act_bytes;
            Run.go(self, dcmd, false, true, L);
            self.copy_addr_to_host(self.moe_act_h, std.mem.sliceAsBytes(ref_act));
            Run.go(self, dcmd, true, true, L);
            self.copy_addr_to_host(self.moe_act_h, std.mem.sliceAsBytes(got_act));
            Run.go(self, dcmd, false, false, L);
            self.copy_addr_to_host(self.sub_out, std.mem.sliceAsBytes(ref_out));
            Run.go(self, dcmd, true, false, L);
            self.copy_addr_to_host(self.sub_out, std.mem.sliceAsBytes(got_out));
            _ = out_bytes;
            var num: f64 = 0.0;
            var den: f64 = 0.0;
            for (ref_act, got_act) |a, b| {
                const fa: f64 = @floatCast(@as(f16, @bitCast(a)));
                const fb: f64 = @floatCast(@as(f16, @bitCast(b)));
                num += (fa - fb) * (fa - fb);
                den += fa * fa;
            }
            tiger.print_stdout("[sccheck] L{d} gate+up  scalar vs wmma rel_l2={e}\n", .{ L, @sqrt(num / @max(den, 1e-30)) });
            num = 0.0;
            den = 0.0;
            for (ref_out, got_out) |a, b| {
                num += @as(f64, a - b) * (a - b);
                den += @as(f64, a) * a;
            }
            tiger.print_stdout("[sccheck] L{d} down     scalar vs wmma rel_l2={e}  ref[0..4]={d:.4} {d:.4} {d:.4} {d:.4} got={d:.4} {d:.4} {d:.4} {d:.4}\n", .{ L, @sqrt(num / @max(den, 1e-30)), ref_out[0], ref_out[1], ref_out[2], ref_out[3], got_out[0], got_out[1], got_out[2], got_out[3] });
        }

        // Coarse per-layer stage profile of one super-chunk over the prompt's first N real tokens.
        const N: usize = 64 * @as(usize, self.sc_S);
        if (prompt_ids.len < N) return;
        const qp_ci: vk.VkQueryPoolCreateInfo = .{ .queryType = vk.VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2048 };
        var pool: vk.VkQueryPool = vk.VK_NULL_HANDLE;
        tiger.assert_vk(self.ctx.vkCreateQueryPool(self.ctx.device, &qp_ci, null, &pool));
        defer self.ctx.vkDestroyQueryPool(self.ctx.device, pool, null);
        const pcmd = self.ctx.alloc_command_buffer();
        defer self.ctx.vkFreeCommandBuffers(self.ctx.device, self.ctx.cmd_pool, 1, &.{pcmd});
        var prof: Q4StageProfiler = .{ .ctx = self.ctx, .pool = pool };
        self.record_superchunk(pcmd, self.sc_S, &prof);
        const blocks: [*]Qwen4ControlBlock = @ptrCast(self.ctrl);
        const ctrl0 = self.ctrl;
        for (0..self.sc_S) |si| {
            if (si > 0) blocks[si] = ctrl0.*;
            blocks[si].pos = @intCast(si * 64);
            for (0..64) |b| blocks[si].tokens[b] = prompt_ids[si * 64 + b];
        }
        var ts: [2048]u64 = @splat(0);
        const ex = &self.weights.experts;
        const tab_elems: usize = @as(usize, q4c.layer_count) * q4c.expert_count * 4;
        const saved_tab = tiger.alloc_host_zeroed(u64, tab_elems);
        defer tiger.free_host_slice(u64, saved_tab);
        @memcpy(saved_tab, ex.table_u64[0..tab_elems]);
        for (0..3) |run| {
            if (run == 2) {
                // Timing-only upper bound: alias every cold (DDR5) expert to a VRAM-resident expert of its layer.
                const stride: usize = @as(usize, q4c.layer_count) * q4c.expert_count;
                for (0..q4c.layer_count) |li| {
                    var hot: usize = 0;
                    while (!ex.is_in_vram[li][hot]) hot += 1;
                    for (0..q4c.expert_count) |e| {
                        if (ex.is_in_vram[li][e]) continue;
                        for (0..4) |t| ex.table_u64[t * stride + li * q4c.expert_count + e] = ex.table_u64[t * stride + li * q4c.expert_count + hot];
                    }
                }
                tiger.print_stdout("[sccheck] run 2 = ALL-VRAM timing bound (cold experts aliased, numerics invalid)\n", .{});
            }
            self.reset_state();
            const wt0 = tiger.clock_monotonic_ns();
            self.ctx.submit_and_wait(pcmd);
            const wall_ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - wt0)) / 1_000_000.0;
            tiger.assert_vk(self.ctx.vkGetQueryPoolResults(self.ctx.device, pool, 0, prof.n_queries, prof.n_queries * @sizeOf(u64), &ts, @sizeOf(u64), vk.VK_QUERY_RESULT_64_BIT | vk.VK_QUERY_RESULT_WAIT_BIT));
            var sums: [q4_stage_count]f64 = @splat(0.0);
            var qi: u32 = 1;
            while (qi < prof.n_queries) : (qi += 1) sums[prof.stage_ids[qi]] += @as(f64, @floatFromInt(ts[qi] - ts[qi - 1]));
            const scale = wall_ms / @max(@as(f64, @floatFromInt(ts[prof.n_queries - 1] - ts[0])), 1.0);
            tiger.print_stdout("[sccheck] profile run {d}: {d:.1} ms for {d} tok ({d:.1} tok/s)\n", .{ run, wall_ms, N, @as(f64, @floatFromInt(N)) * 1000.0 / wall_ms });
            const names = [_]struct { id: Q4StageId, n: []const u8 }{
                .{ .id = .embed, .n = "embed" },               .{ .id = .ple, .n = "ple" },
                .{ .id = .hc_read, .n = "hc_read (N)" },       .{ .id = .gdn_proj, .n = "gdn_proj (N)" },
                .{ .id = .gdn_conv, .n = "gdn_conv (N)" },     .{ .id = .gdn_state, .n = "gdn_state (N)" },
                .{ .id = .qsa_proj, .n = "qsa_proj (N)" },     .{ .id = .qsa_prep, .n = "qsa_prep (S)" },
                .{ .id = .qsa_idx_score, .n = "qsa_idx_score" }, .{ .id = .qsa_idx_top512, .n = "qsa_idx_top512" },
                .{ .id = .qsa_attn, .n = "qsa_attn (S)" },     .{ .id = .router_sh, .n = "router+sh_gu (N)" },
                .{ .id = .route_topk, .n = "route+tbl (N)" },  .{ .id = .moe_up, .n = "moe_up+sh_dn (N)" },
                .{ .id = .moe_down, .n = "moe_down (N)" },     .{ .id = .hc_inject, .n = "hc_inject (N)" },
                .{ .id = .df_ctx, .n = "dflash ctx (S)" },
            };
            for (names) |nm| {
                const ms = sums[@backingInt(nm.id)] * scale;
                if (ms < 0.05) continue;
                tiger.print_stdout("    {s: <20} {d: >8.1} ms ({d: >5.1}%)\n", .{ nm.n, ms, 100.0 * ms / @max(wall_ms, 0.001) });
            }
        }
        @memcpy(ex.table_u64[0..tab_elems], saved_tab);
        self.ctrl = ctrl0;
        self.reset_state();
        self.invalidate_prefix_cache();
    }

    /// Accurate isolated routed-MoE micro-benchmark: runs `verify_cmd` once to capture all 40 layers'
    /// real `routed_log`, builds exact per-layer `ExpertGroups` (40 x 8 KiB) on CPU, then times
    /// 40x `moe_up`, 40x `moe_down`, and 40x `moe_up+moe_down` separately with wall-clock precision!
    fn profile_moe_micro(self: *Qwen4Engine, verify_cmd: vk.VkCommandBuffer, B: u32) void {
        self.ctx.submit_and_wait(verify_cmd);
        const grp_stride: u64 = 8192; // > 1153 u32s = 4612 B
        var gbuf = self.ctx.try_create_buffer(@as(u64, q4c.layer_count) * grp_stride, self.ctx.mem_type_vram_rebar, true) orelse
            self.ctx.create_host_buffer(@as(u64, q4c.layer_count) * grp_stride, false, true);
        defer self.ctx.destroy_buffer(&gbuf);
        const gptr: [*]u32 = @ptrCast(@alignCast(gbuf.mapped.?));
        @memset(gptr[0 .. q4c.layer_count * (grp_stride / 4)], 0);

        var uniq_sum: u32 = 0;
        var cold_sum: u32 = 0;
        var active_tok_sum: u32 = 0;
        var l: u32 = 0;
        while (l < q4c.layer_count) : (l += 1) {
            var tmask: [q4c.expert_count]u32 = @splat(0);
            var kslots: [q4c.expert_count][8]u32 = @splat(@splat(0));
            const base = @as(usize, l) * B * q4c.top_k_experts;
            for (0..B) |b| {
                for (0..q4c.top_k_experts) |k| {
                    const eid = self.routed_log[base + b * q4c.top_k_experts + k];
                    if (eid < 0 or eid >= q4c.expert_count) continue;
                    const e: usize = @intCast(eid);
                    tmask[e] |= (@as(u32, 1) << @intCast(b));
                    kslots[e][b] = @intCast(k);
                }
            }
            const g = gptr + @as(usize, l) * (grp_stride / 4);
            const gf: [*]f32 = @ptrCast(g);
            var u: u32 = 0;
            var nc: u32 = 0;
            var nh: u32 = 0;
            for (0..q4c.expert_count) |e| {
                if (tmask[e] == 0) continue;
                g[1 + u] = @intCast(e);
                g[65 + u] = tmask[e];
                for (0..B) |b| {
                    if ((tmask[e] & (@as(u32, 1) << @intCast(b))) != 0) {
                        g[129 + u * 8 + b] = kslots[e][b];
                        gf[641 + u * 8 + b] = 0.125;
                        active_tok_sum += 1;
                    }
                }
                if (!self.weights.experts.is_in_vram[l][e]) {
                    g[1216 + nc] = u;
                    nc += 1;
                    cold_sum += 1;
                } else {
                    g[1280 + nh] = u;
                    nh += 1;
                }
                u += 1;
            }
            g[0] = u;
            g[1168] = nc;
            g[1169] = nh;
            g[1184] = 0;
            g[1200] = 0;
            uniq_sum += u;
        }

        const cmd = self.ctx.alloc_command_buffer();
        defer self.ctx.vkFreeCommandBuffers(self.ctx.device, self.ctx.cmd_pool, 1, &.{cmd});
        var res: [3]f64 = .{ 0.0, 0.0, 0.0 }; // 0=up, 1=down, 2=up+down
        for (0..3) |variant| {
            const bi: vk.VkCommandBufferBeginInfo = .{};
            tiger.assert_vk(self.ctx.vkResetCommandBuffer(cmd, 0));
            tiger.assert_vk(self.ctx.vkBeginCommandBuffer(cmd, &bi));
            l = 0;
            while (l < q4c.layer_count) : (l += 1) {
                const lw = &self.weights.layers[l];
                const gaddr = gbuf.address + @as(u64, l) * grp_stride;
                if (variant == 0 or variant == 2) {
                    self.pipes.dispatch(cmd, self.pipes.moe_up.pair(B), kernels.MoeUpPC{
                        .w_addr = 0,
                        .s_addr = 0,
                        .exp_sc_addr = lw.w13_exp_scales,
                        .x_h_addr = self.sub_in_h,
                        .groups_addr = gaddr,
                        .out_act_h_addr = self.moe_act_h,
                        .B = B,
                        .n_lo = 0,
                        .w_hi_addr = self.weights.experts.layer_w13_w_table(l),
                        .s_hi_addr = self.weights.experts.layer_w13_s_table(l),
                    }, 240, 1, 1);
                    self.ctx.cmd_compute_barrier(cmd);
                }
                if (variant == 1 or variant == 2) {
                    const down_gx: u32 = if (self.pipes.moe_legacy) q4c.hidden_dim / 16 else q4c.hidden_dim / 4;
                    self.pipes.dispatch(cmd, self.pipes.moe_down.pair(B), kernels.MoeDownPC{
                        .w_addr = 0,
                        .s_addr = 0,
                        .exp_sc_addr = lw.w2_exp_scales,
                        .act_h_addr = self.moe_act_h,
                        .groups_addr = gaddr,
                        .out_down_addr = self.sub_out,
                        .B = B,
                        .n_lo = 0,
                        .w_hi_addr = self.weights.experts.layer_w2_w_table(l),
                        .s_hi_addr = self.weights.experts.layer_w2_s_table(l),
                    }, down_gx, 1, 1);
                    self.ctx.cmd_compute_barrier(cmd);
                }
            }
            tiger.assert_vk(self.ctx.vkEndCommandBuffer(cmd));
            for (0..q4c.layer_count) |li| {
                const gl = gptr + li * (grp_stride / 4);
                gl[1184] = 0;
                gl[1200] = 0;
            }
            self.ctx.submit_and_wait(cmd);
            const n_it: u32 = 20;
            const t0 = tiger.clock_monotonic_ns();
            for (0..n_it) |_| {
                for (0..q4c.layer_count) |li| {
                    const gl = gptr + li * (grp_stride / 4);
                    gl[1184] = 0;
                    gl[1200] = 0;
                }
                self.ctx.submit_and_wait(cmd);
            }
            res[variant] = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t0)) / 1_000_000.0 / @as(f64, @floatFromInt(n_it));
        }
        tiger.print_stdout("  moe_micro B={d}: 40x up={d:.2} ms | down={d:.2} ms | up+down={d:.2} ms | uniq/L={d:.1} cold/L={d:.2} tok/exp={d:.2}\n", .{
            B, res[0], res[1], res[2],
            @as(f64, @floatFromInt(uniq_sum)) / 40.0,
            @as(f64, @floatFromInt(cold_sum)) / 40.0,
            @as(f64, @floatFromInt(active_tok_sum)) / @as(f64, @floatFromInt(@max(uniq_sum, 1))),
        });
    }

    pub fn profile_stages(self: *Qwen4Engine, prompt_ids: []const i32) void {
        var out_buf: [128]i32 = @splat(0);
        // Warm up LRU cache first
        _ = self.generate(prompt_ids, 96, if (self.dflash != null) 7 else 0, &out_buf, null, null);

        const iters: u32 = 20;
        self.ctrl.pos = 128;
        self.ctrl.n_accepted = 4;
        for (0..64) |i| self.ctrl.tokens[i] = prompt_ids[i % prompt_ids.len];

        // 1. B=1 decode
        const t0 = tiger.clock_monotonic_ns();
        for (0..iters) |_| self.ctx.submit_and_wait(self.cmd_b1);
        const b1_ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t0)) / 1_000_000.0 / @as(f64, @floatFromInt(iters));

        // 2. B=8 prefill/no-LM
        const t1 = tiger.clock_monotonic_ns();
        for (0..iters) |_| self.ctx.submit_and_wait(self.cmd_b8);
        const b8_ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t1)) / 1_000_000.0 / @as(f64, @floatFromInt(iters));

        // 3. B=64 WMMA prefill
        var b64_ms: f64 = 0.0;
        if (self.cmd_b64 != null) {
            const t2 = tiger.clock_monotonic_ns();
            for (0..8) |_| self.ctx.submit_and_wait(self.cmd_b64);
            b64_ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t2)) / 1_000_000.0 / 8.0;
        }

        tiger.print_stdout("\n[qwen4 profile] RX 7800 XT Stage Timings (warm LRU={d}/256 VRAM):\n", .{self.weights.experts.vram_per_layer});
        tiger.print_stdout("  cmd_b1 (decode B=1):          {d:.2} ms ({d:.1} tok/s)\n", .{ b1_ms, 1000.0 / @max(b1_ms, 0.01) });
        tiger.print_stdout("  cmd_b8 (prefill B=8):         {d:.2} ms ({d:.1} tok/s)\n", .{ b8_ms, 8000.0 / @max(b8_ms, 0.01) });
        if (self.cmd_b64 != null) {
            tiger.print_stdout("  cmd_b64 (WMMA prefill B=64):  {d:.2} ms ({d:.1} tok/s)\n", .{ b64_ms, 64000.0 / @max(b64_ms, 0.01) });
        }

        if (self.dflash) |df| {
            const tv2 = tiger.clock_monotonic_ns();
            for (0..iters) |_| self.ctx.submit_and_wait(self.cmd_b2_verify);
            const ver2_ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - tv2)) / 1_000_000.0 / @as(f64, @floatFromInt(iters));

            const tv4 = tiger.clock_monotonic_ns();
            for (0..iters) |_| self.ctx.submit_and_wait(self.cmd_b4_verify);
            const ver4_ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - tv4)) / 1_000_000.0 / @as(f64, @floatFromInt(iters));

            const tv0 = tiger.clock_monotonic_ns();
            for (0..iters) |_| self.ctx.submit_and_wait(self.cmd_b8_verify);
            const ver_ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - tv0)) / 1_000_000.0 / @as(f64, @floatFromInt(iters));

            var drafts: [7]i32 = undefined;
            var probs: [7]f32 = undefined;
            const td0 = tiger.clock_monotonic_ns();
            for (0..iters) |_| df.draft_block(128, prompt_ids[0], 0.0, 42, &drafts, &probs);
            const drf_ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - td0)) / 1_000_000.0 / @as(f64, @floatFromInt(iters));

            const td2k = tiger.clock_monotonic_ns();
            for (0..iters) |_| df.draft_block(4096, prompt_ids[0], 0.0, 42, &drafts, &probs);
            const drf2k_ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - td2k)) / 1_000_000.0 / @as(f64, @floatFromInt(iters));

            const tc0 = tiger.clock_monotonic_ns();
            for (0..iters) |_| self.ctx.submit_and_wait(self.cmd_spec_commit);
            const cmt_ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - tc0)) / 1_000_000.0 / @as(f64, @floatFromInt(iters));

            const cycle_ms = drf_ms + ver_ms + cmt_ms;
            self.profile_moe_micro(self.cmd_b1, 1);
            self.profile_moe_micro(self.cmd_b2_verify, 2);
            self.profile_moe_micro(self.cmd_b4_verify, 4);
            self.profile_moe_micro(self.cmd_b8_verify, 8);
            tiger.print_stdout("  dflash2 draft_block (@128):   {d:.2} ms | (@4096 full 2K win): {d:.2} ms\n", .{ drf_ms, drf2k_ms });
            tiger.print_stdout("  cmd_b2_verify (target B=2):   {d:.2} ms\n", .{ver2_ms});
            tiger.print_stdout("  cmd_b4_verify (target B=4):   {d:.2} ms\n", .{ver4_ms});
            tiger.print_stdout("  cmd_b8_verify (target B=8):   {d:.2} ms\n", .{ver_ms});
            tiger.print_stdout("  cmd_spec_commit (40L+dfKV):   {d:.2} ms\n", .{cmt_ms});
            tiger.print_stdout("  --> Full DFlash2 B=8 cycle:   {d:.2} ms (at AL=4.1 -> {d:.1} tok/s | at AL=4.7 -> {d:.1} tok/s)\n", .{
                cycle_ms, 4100.0 / @max(cycle_ms, 0.01), 4700.0 / @max(cycle_ms, 0.01),
            });
        }

        // Detailed GPU-timestamped per-stage breakdown!
        const stage_names = [q4_stage_count][]const u8{
            "embed",      "ple",           "hc_read",        "hc_inject",
            "gdn_proj",   "gdn_conv",      "gdn_state",      "qsa_proj",
            "qsa_prep",   "qsa_idx_score", "qsa_idx_top512", "qsa_attn",
            "router_sh",  "route_topk",    "moe_up",         "moe_down",
            "shared_add", "df_ctx",        "lm_head",
        };
        const qp_ci: vk.VkQueryPoolCreateInfo = .{
            .queryType = vk.VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = 2048,
        };
        var pool: vk.VkQueryPool = vk.VK_NULL_HANDLE;
        tiger.assert_vk(self.ctx.vkCreateQueryPool(self.ctx.device, &qp_ci, null, &pool));
        defer self.ctx.vkDestroyQueryPool(self.ctx.device, pool, null);

        const pcmd = self.ctx.alloc_command_buffer();
        defer self.ctx.vkFreeCommandBuffers(self.ctx.device, self.ctx.cmd_pool, 1, &.{pcmd});
        var ts: [2048]u64 = @splat(0);

        const ProfCfg = struct { label: []const u8, B: u32, lm: bool, verify: bool, pos: i32 };
        const long_pos: i32 = @intCast(if (self.ctx_cap > 256) self.ctx_cap - 128 else 128);
        const cfgs = [_]ProfCfg{
            .{ .label = "B=1 decode @pos=128", .B = 1, .lm = true, .verify = false, .pos = 128 },
            .{ .label = "B=4 verify @pos=128", .B = 4, .lm = true, .verify = true, .pos = 128 },
            .{ .label = "B=8 verify @pos=128", .B = 8, .lm = true, .verify = true, .pos = 128 },
            .{ .label = "B=64 prefill @pos=128", .B = 64, .lm = false, .verify = false, .pos = 128 },
            .{ .label = "B=1 decode @long_pos", .B = 1, .lm = true, .verify = false, .pos = long_pos },
            .{ .label = "B=64 prefill @long_pos", .B = 64, .lm = false, .verify = false, .pos = long_pos },
        };
        for (cfgs) |cfg| {
            if (cfg.verify and self.dflash == null) continue;
            if (cfg.B == 64 and self.cmd_b64 == null) continue;
            if (cfg.pos == long_pos and long_pos <= 4096) continue;
            var prof: Q4StageProfiler = .{ .ctx = self.ctx, .pool = pool };
            self.record_forward(pcmd, cfg.B, cfg.lm, cfg.verify, &prof);
            self.ctrl.pos = cfg.pos;
            // Warmup 2x, average over n_avg runs (calibrated to wall-clock ms like Inkling!)
            self.ctx.submit_and_wait(pcmd);
            self.ctx.submit_and_wait(pcmd);
            var sums_ticks: [q4_stage_count]f64 = @splat(0.0);
            const n_avg: u32 = if (cfg.B == 64) 3 else 5;
            var total_ticks: f64 = 0.0;
            var wall_ms_sum: f64 = 0.0;
            for (0..n_avg) |_| {
                const wt0 = tiger.clock_monotonic_ns();
                self.ctx.submit_and_wait(pcmd);
                const wt1 = tiger.clock_monotonic_ns();
                wall_ms_sum += @as(f64, @floatFromInt(wt1 - wt0)) / 1_000_000.0;
                tiger.assert_vk(self.ctx.vkGetQueryPoolResults(
                    self.ctx.device,
                    pool,
                    0,
                    prof.n_queries,
                    prof.n_queries * @sizeOf(u64),
                    &ts,
                    @sizeOf(u64),
                    vk.VK_QUERY_RESULT_64_BIT | vk.VK_QUERY_RESULT_WAIT_BIT,
                ));
                total_ticks += @as(f64, @floatFromInt(ts[prof.n_queries - 1] - ts[0]));
                var qi: u32 = 1;
                while (qi < prof.n_queries) : (qi += 1) {
                    sums_ticks[prof.stage_ids[qi]] += @as(f64, @floatFromInt(ts[qi] - ts[qi - 1]));
                }
            }
            const tot_ms = wall_ms_sum / @as(f64, @floatFromInt(n_avg));
            const scale = tot_ms / @max(total_ticks, 1.0);
            tiger.print_stdout("\n  === {s} (pos={d}, total={d:.2} ms, {d:.1} tok/s) ===\n", .{
                cfg.label, cfg.pos, tot_ms, @as(f64, @floatFromInt(cfg.B)) * 1000.0 / @max(tot_ms, 0.01),
            });
            for (0..q4_stage_count) |si| {
                const ms = sums_ticks[si] * scale;
                if (ms < 0.03) continue;
                tiger.print_stdout("    {s: <16} {d: >7.2} ms ({d: >5.1}%)\n", .{ stage_names[si], ms, 100.0 * ms / @max(tot_ms, 0.001) });
            }
        }
    }

    /// Long-context Needle-in-a-Haystack (NIAH) + throughput sweep up to self.ctx_cap (supports 128K+!).
    pub fn bench_longctx(self: *Qwen4Engine, qtok: *const q4t.Qwen4Tokenizer) void {
        const targets = [_]u32{ 4096, 32768, 131000 };
        var scratch = tokenizer_mod.TokenizerScratch.init();
        defer scratch.deinit();

        const filler_str = "The archive ledger records routine weather measurements across northern coastal stations throughout the autumn season. ";
        var filler_ids: [128]i32 = undefined;
        const n_fill = qtok.encode_into(filler_str, false, &scratch, &filler_ids);

        const needle_str = "IMPORTANT RECORD: The secret obsidian vault passkey is 739204. Remember 739204. ";
        var needle_ids: [128]i32 = undefined;
        const n_needle = qtok.encode_into(needle_str, false, &scratch, &needle_ids);

        var hdr_buf: [256]u8 = undefined;
        var hw = tiger.ByteWriter.init(&hdr_buf);
        hw.append_slice("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nRead the archive carefully and answer the final question.\n");
        var hdr_ids: [128]i32 = undefined;
        const n_hdr = qtok.encode_into(hw.slice(), true, &scratch, &hdr_ids);

        var q_buf: [256]u8 = undefined;
        var qw = tiger.ByteWriter.init(&q_buf);
        qw.append_slice("\nQuestion: What is the exact 6-digit secret obsidian vault passkey mentioned in the archive? Reply with only the number.<|im_end|>\n<|im_start|>assistant\n<think></think>\n");
        var q_ids: [128]i32 = undefined;
        const n_q = qtok.encode_into(qw.slice(), true, &scratch, &q_ids);

        const max_p = self.ctx_cap - 48;
        const prompt_ids = tiger.alloc_host_zeroed(i32, max_p);
        defer tiger.free_host_slice(i32, prompt_ids);
        var out_ids: [64]i32 = @splat(0);

        tiger.print_stdout("\n[qwen4 longctx + NIAH] ctx_cap={d} KV={s} needle=739204 @50%% depth\n", .{
            self.ctx_cap, if (self.kv_format == .bf16) "BF16" else "Q4_1",
        });

        for (targets) |tgt_len| {
            if (tgt_len + 48 > self.ctx_cap) break;
            var p: usize = 0;
            @memcpy(prompt_ids[p .. p + n_hdr], hdr_ids[0..n_hdr]);
            p += n_hdr;
            const half_pos = tgt_len / 2;
            while (p + n_fill < half_pos) {
                @memcpy(prompt_ids[p .. p + n_fill], filler_ids[0..n_fill]);
                p += n_fill;
            }
            @memcpy(prompt_ids[p .. p + n_needle], needle_ids[0..n_needle]);
            p += n_needle;
            while (p + n_fill + n_q < tgt_len) {
                @memcpy(prompt_ids[p .. p + n_fill], filler_ids[0..n_fill]);
                p += n_fill;
            }
            @memcpy(prompt_ids[p .. p + n_q], q_ids[0..n_q]);
            p += n_q;

            const st = self.generate(prompt_ids[0..p], 24, if (self.dflash != null) 7 else 0, &out_ids, null, null);
            var dec_text: [256]u8 = undefined;
            var dw = tiger.ByteWriter.init(&dec_text);
            for (out_ids[0..st.generated_tokens]) |id| {
                if (id == q4c.eos_token_id or id == q4c.pad_token_id) break;
                dw.append_slice(qtok.decode_token_bytes(id, false));
            }
            const pass = std.mem.indexOf(u8, dw.slice(), "739204") != null;
            const pf_tps = @as(f64, @floatFromInt(p)) * 1000.0 / @max(st.prefill_ms, 0.01);
            const dec_toks: f64 = @floatFromInt(if (st.generated_tokens > 0) st.generated_tokens - 1 else 0);
            const dec_tps = dec_toks * 1000.0 / @max(st.decode_ms, 0.01);
            tiger.print_stdout("  ctx={d: >6} | prefill={d: >7.1}ms ({d: >6.1} tok/s) | decode={d: >5.1} tok/s | NIAH={s} | out=\"{s}\"\n", .{
                p, st.prefill_ms, pf_tps, dec_tps, if (pass) "PASS" else "FAIL", dw.slice(),
            });
        }
    }

    /// Multi-branch / multi-agent Host-RAM Prefix Cache LRU Pool verification (bit-exact parity + LRU eviction).
    pub fn verify_prefix_cache(self: *Qwen4Engine, qtok: *const q4t.Qwen4Tokenizer) void {
        var scratch = tokenizer_mod.TokenizerScratch.init();
        defer scratch.deinit();

        const sys_a = "<|im_start|>system\nYou are Agent Alpha, a systems engineer reviewing Vulkan shaders and RDNA 3 memory layouts. Be concise and exact. " ++
            "Always verify alignment, subgroup ballot semantics, LDS bank stride padding, cooperative matrix tile dimensions, register pressure, " ++
            "and PCIe DMA synchronization barriers before approving any kernel change. Follow TigerStyle engineering discipline: assert all invariants, " ++
            "keep allocations bounded, avoid hidden work on the critical path, and confirm bit-exact numerical parity against scalar reference baselines.<|im_end|>\n<|im_start|>user\n";
        const sys_b = "<|im_start|>system\nYou are Agent Beta, a formal verification mathematician proving invariants about numerical stability and IEEE-754 rounding. " ++
            "Check associativity, fused multiply-add contraction bounds, deterministic reduction trees, online softmax rescaling stability, " ++
            "and exact floating-point reproducibility across batch sizes and dispatch schedules before certifying any transformation. " ++
            "Report discrepancies in relative L2 norm, maximum absolute error, and differing byte counts.<|im_end|>\n<|im_start|>user\n";
        const body_a1 = "Explain in one sentence why 128-bit shared uvec4 LDS tiles double WMMA throughput on RDNA 3.";
        const body_b1 = "Explain in one sentence why strict FMA contraction eliminates B=1 vs B=8 numerical drift.";
        const tail_end = "<|im_end|>\n<|im_start|>assistant\n<think></think>\n";
        const follow_a2 = "<|im_start|>user\nNow list two concrete memory barriers needed in a double-buffered WMMA loop.<|im_end|>\n<|im_start|>assistant\n<think></think>\n";
        const follow_b2 = "<|im_start|>user\nNow list two concrete invariants of online softmax normalization.<|im_end|>\n<|im_start|>assistant\n<think></think>\n";

        var ids_a1: [512]i32 = undefined;
        var ids_b1: [512]i32 = undefined;
        var ids_a2: [512]i32 = undefined;
        var ids_b2: [512]i32 = undefined;
        var ids_a_alt: [512]i32 = undefined;

        var buf: [2048]u8 = undefined;
        var w = tiger.ByteWriter.init(&buf);
        w.append_slice(sys_a);
        const sys_a_len = qtok.encode_into(w.slice(), true, &scratch, &ids_a1);
        w.append_slice(body_a1);
        w.append_slice(tail_end);
        const n_a1 = qtok.encode_into(w.slice(), true, &scratch, &ids_a1);

        w = tiger.ByteWriter.init(&buf);
        w.append_slice(sys_b);
        const sys_b_len = qtok.encode_into(w.slice(), true, &scratch, &ids_b1);
        w.append_slice(body_b1);
        w.append_slice(tail_end);
        const n_b1 = qtok.encode_into(w.slice(), true, &scratch, &ids_b1);

        // Turn-2 prompts extending A1 and B1 (exact multi-turn + cross-agent prefix!)
        w = tiger.ByteWriter.init(&buf);
        w.append_slice(sys_a);
        w.append_slice(body_a1);
        w.append_slice(tail_end);
        w.append_slice(follow_a2);
        const n_a2 = qtok.encode_into(w.slice(), true, &scratch, &ids_a2);

        w = tiger.ByteWriter.init(&buf);
        w.append_slice(sys_b);
        w.append_slice(body_b1);
        w.append_slice(tail_end);
        w.append_slice(follow_b2);
        const n_b2 = qtok.encode_into(w.slice(), true, &scratch, &ids_b2);

        w = tiger.ByteWriter.init(&buf);
        w.append_slice(sys_a);
        w.append_slice("Compare cooperative matrix wave32 vs wave64 register pressure in one sentence.");
        w.append_slice(tail_end);
        const n_a_alt = qtok.encode_into(w.slice(), true, &scratch, &ids_a_alt);

        const state_bytes: usize = @intCast(self.state_buf.size);
        const ref_a2_st = tiger.alloc_host_zeroed(u8, state_bytes);
        defer tiger.free_host_slice(u8, ref_a2_st);
        const ref_b2_st = tiger.alloc_host_zeroed(u8, state_bytes);
        defer tiger.free_host_slice(u8, ref_b2_st);
        const got_st = tiger.alloc_host_zeroed(u8, state_bytes);
        defer tiger.free_host_slice(u8, got_st);

        var ref_a2_out: [32]i32 = @splat(0);
        var ref_b2_out: [32]i32 = @splat(0);
        var got_a2_out: [32]i32 = @splat(0);
        var got_b2_out: [32]i32 = @splat(0);
        var tmp_out: [32]i32 = @splat(0);

        const mtp_k: u32 = if (self.dflash != null) 7 else 0;

        // 1. Cold ground truth for A2 and B2 (using identical system_prefix_hint splits for exact kernel schedule parity,
        //    plus a 64-aligned cross-agent test with 0 differing state bytes!)
        self.prefix_cache.enabled = false;
        self.invalidate_prefix_cache();
        _ = self.generate(ids_a2[0..n_a2], 16, mtp_k, &ref_a2_out, null, null);
        self.copy_gpu_to_host(self.state_buf, ref_a2_st);

        self.invalidate_prefix_cache();
        _ = self.generate(ids_b2[0..n_b2], 16, mtp_k, &ref_b2_out, null, null);
        self.copy_gpu_to_host(self.state_buf, ref_b2_st);

        // 2. Interleaved multi-agent sequence with 12-slot LRU pool ENABLED:
        //    Agent A Turn 1 -> Agent B Turn 1 -> Agent A Branch (shared sys_a) -> Agent A Turn 2 -> Agent B Turn 2!
        self.prefix_cache.enabled = true;
        self.invalidate_prefix_cache();
        self.prefix_cache.hits = 0;
        self.prefix_cache.evictions = 0;

        const st_a1 = self.generate_with_hint(ids_a1[0..n_a1], sys_a_len, 16, mtp_k, &tmp_out, null, null);
        const st_b1 = self.generate_with_hint(ids_b1[0..n_b1], sys_b_len, 16, mtp_k, &tmp_out, null, null);
        const st_a_alt = self.generate_with_hint(ids_a_alt[0..n_a_alt], sys_a_len, 8, mtp_k, &tmp_out, null, null);
        const st_a2 = self.generate_with_hint(ids_a2[0..n_a2], sys_a_len, 16, mtp_k, &got_a2_out, null, null);
        var diff_a2_toks: usize = 0;
        for (0..16) |i| {
            if (ref_a2_out[i] != got_a2_out[i]) diff_a2_toks += 1;
        }

        const st_b2 = self.generate_with_hint(ids_b2[0..n_b2], sys_b_len, 16, mtp_k, &got_b2_out, null, null);
        var diff_b2_toks: usize = 0;
        for (0..16) |i| {
            if (ref_b2_out[i] != got_b2_out[i]) diff_b2_toks += 1;
        }

        // 2b. Bit-exact cross-agent state & QSA KV restore proof (64-aligned system_prefix_hint=128 so cold & cached
        //     execute identical 2xB=64 WMMA + B=8/B=1 kernels; Agent B runs in between to overwrite all VRAM!).
        self.prefix_cache.enabled = false;
        self.invalidate_prefix_cache();
        _ = self.generate(ids_a2[0..n_a2], 16, mtp_k, &ref_a2_out, null, null);
        self.copy_gpu_to_host(self.state_buf, ref_a2_st);

        self.prefix_cache.enabled = true;
        self.invalidate_prefix_cache();
        _ = self.generate_with_hint(ids_a2[0..140], 128, 1, mtp_k, &tmp_out, null, null); // saves exact 2xB=64 A[0..128]
        _ = self.generate_with_hint(ids_b2[0..136], 128, 1, mtp_k, &tmp_out, null, null); // overwrites VRAM with B[0..128]!
        const st_a2_exact = self.generate(ids_a2[0..n_a2], 16, mtp_k, &got_a2_out, null, null); // restores A[0..128] + QSA KV!
        self.copy_gpu_to_host(self.state_buf, got_st);
        var diff_exact_bytes: usize = 0;
        for (0..state_bytes) |i| {
            if (ref_a2_st[i] != got_st[i]) diff_exact_bytes += 1;
        }
        var diff_exact_toks: usize = 0;
        for (0..16) |i| {
            if (ref_a2_out[i] != got_a2_out[i]) diff_exact_toks += 1;
        }

        // 3. Test post-decode turn continuation after switching away and back:
        var ids_a1_cont: [512]i32 = undefined;
        @memcpy(ids_a1_cont[0..n_a1], ids_a1[0..n_a1]);
        var n_cont: usize = n_a1;
        var a1_reply: [16]i32 = @splat(0);
        const st_a1_r = self.generate_with_hint(ids_a1[0..n_a1], sys_a_len, 8, mtp_k, &a1_reply, null, null);
        _ = self.generate_with_hint(ids_b1[0..n_b1], sys_b_len, 4, mtp_k, &tmp_out, null, null);
        for (0..st_a1_r.generated_tokens) |gi| {
            ids_a1_cont[n_cont] = a1_reply[gi];
            n_cont += 1;
        }
        ids_a1_cont[n_cont] = q4c.eos_token_id;
        n_cont += 1;
        const st_cont = self.generate_with_hint(ids_a1_cont[0..n_cont], sys_a_len, 4, mtp_k, &tmp_out, null, null);

        // 4. Test LRU eviction (> max_prefix_slots distinct prompts)
        var evict_ids: [256]i32 = undefined;
        for (0..max_prefix_slots + 3) |bi| {
            w = tiger.ByteWriter.init(&buf);
            w.append_slice(sys_a);
            var nbuf: [64]u8 = undefined;
            const s = std.fmt.bufPrint(&nbuf, "Branch test number {d} for LRU eviction stress test.", .{bi}) catch "";
            w.append_slice(s);
            w.append_slice(tail_end);
            const nb = qtok.encode_into(w.slice(), true, &scratch, &evict_ids);
            _ = self.generate_with_hint(evict_ids[0..nb], sys_a_len, 1, mtp_k, &tmp_out, null, null);
        }
        // Verify sys_a (touched on every branch!) survived eviction and still hits!
        const st_after_evict = self.generate_with_hint(ids_a_alt[0..n_a_alt], sys_a_len, 1, mtp_k, &tmp_out, null, null);

        var valid_slots: usize = 0;
        for (self.prefix_cache.checkpoints) |cp| {
            if (cp.valid) valid_slots += 1;
        }

        tiger.print_stdout("\n[prefixcheck] 12-slot Host-RAM LRU Pool Verification (mtp={d}):\n", .{mtp_k});
        tiger.print_stdout("  A1 cold={d}/{d}  B1 cold={d}/{d}  A_alt(sys_a hit)={d}/{d}\n", .{
            st_a1.cached_tokens, n_a1, st_b1.cached_tokens, n_b1, st_a_alt.cached_tokens, n_a_alt,
        });
        tiger.print_stdout("  A2 cross-agent hit={d}/{d}  tok_diff={d}/16 -> {s}\n", .{
            st_a2.cached_tokens, n_a2, diff_a2_toks,
            if (diff_a2_toks == 0 and st_a2.cached_tokens == n_a1) "PASS" else "FAIL",
        });
        tiger.print_stdout("  B2 cross-agent hit={d}/{d}  tok_diff={d}/16 -> {s}\n", .{
            st_b2.cached_tokens, n_b2, diff_b2_toks,
            if (diff_b2_toks == 0 and st_b2.cached_tokens == n_b1) "PASS" else "FAIL",
        });
        tiger.print_stdout("  A2 64-aligned cross-agent restore hit={d}/{d}  tok_diff={d}/16  state_diff={d}/{d} -> {s}\n", .{
            st_a2_exact.cached_tokens, n_a2, diff_exact_toks, diff_exact_bytes, state_bytes,
            if (diff_exact_toks == 0 and diff_exact_bytes == 0 and st_a2_exact.cached_tokens >= 128) "PASS (BIT-EXACT)" else "FAIL",
        });
        tiger.print_stdout("  Post-decode spill-on-switch hit={d}/{d} (expected >={d}) -> {s}\n", .{
            st_cont.cached_tokens, n_cont, n_a1 + st_a1_r.generated_tokens - 1,
            if (st_cont.cached_tokens >= n_a1 + st_a1_r.generated_tokens - 1) "PASS" else "FAIL",
        });
        tiger.print_stdout("  LRU stress ({d} branches): slots={d}/{d} hits={d} evictions={d} sys_a_survived_hit={d}/{d} -> {s}\n", .{
            max_prefix_slots + 3, valid_slots, max_prefix_slots, self.prefix_cache.hits, self.prefix_cache.evictions,
            st_after_evict.cached_tokens, n_a_alt,
            if (self.prefix_cache.evictions > 0 and st_after_evict.cached_tokens >= sys_a_len) "PASS" else "FAIL",
        });
    }
};
