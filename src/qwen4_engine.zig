// TigerStyle Qwen4-35B-A3B Vulkan 1.4 Inference Engine for AMD Radeon RX 7800 XT.
// Pre-records reusable VkCommandBuffers for B=1 (decode) and B=8 (batched prefill),
// feeding Layer-1 PLE n-grams from mmap'd SSD shards 1..5 and dynamically promoting
// hot MoE experts into the VRAM LRU cache between steps!

const std = @import("std");
const engine_mod = @import("engine.zig");
const kernels = @import("kernels.zig");
const q4c = @import("qwen4_constants.zig");
const q4w = @import("qwen4_weights.zig");
const tiger = @import("tiger.zig");
const vk = @import("vulkan.zig");
const vram_arena = @import("vram_arena.zig");
const weights_mod = @import("weights.zig");

const spv_linear_nvfp4 align(4) = @embedFile("spv_linear_nvfp4");
const spv_linear_bf16 align(4) = @embedFile("spv_linear_bf16");
const spv_moe_up align(4) = @embedFile("spv_moe_up");
const spv_moe_down align(4) = @embedFile("spv_moe_down");
const spv_lm_head_argmax align(4) = @embedFile("spv_lm_head_argmax");

const spv_qwen4_ops align(4) = @embedFile("spv_qwen4_ops");
const spv_qwen4_ple align(4) = @embedFile("spv_qwen4_ple");
const spv_qwen4_gdn align(4) = @embedFile("spv_qwen4_gdn");
const spv_qwen4_route_topk align(4) = @embedFile("spv_qwen4_route_topk");
const spv_qwen4_qsa_prep align(4) = @embedFile("spv_qwen4_qsa_prep");
const spv_qwen4_qsa_attn align(4) = @embedFile("spv_qwen4_qsa_attn");

const Q4OpsPC = extern struct {
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    B: u32,
    N: u32,
    mode: u32,
    pad: u32 = 0,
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
    B: u32,
    mode: u32,
};

const Q4RoutePC = extern struct {
    logits_addr: u64,
    out_ids_addr: u64,
    out_w_addr: u64,
    groups_addr: u64,
    B: u32,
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
};

const Qwen4ControlBlock = extern struct {
    pos: i32 = 0,
    pad0: i32 = 0,
    tokens: [8]i32 = @splat(0),
    out_tokens: [8]i32 = @splat(0),
    sample_inv_temp: f32 = 0.0,
    sample_seed: u32 = 42,
    sample_pad0: u32 = 0,
    sample_pad1: u32 = 0,
};

const Qwen4Pipelines = struct {
    ctx: *const vk.Context = undefined,
    linear: kernels.SpecPipeSet = .{},
    linear_bf16: kernels.PipePair = .{},
    moe_up: kernels.SpecPipeSet = .{},
    moe_down: kernels.SpecPipeSet = .{},
    lm_head: kernels.SpecPipeSet = .{},

    ops: kernels.PipePair = .{},
    ple: kernels.PipePair = .{},
    gdn: kernels.PipePair = .{},
    route_topk: kernels.PipePair = .{},
    qsa_prep: kernels.PipePair = .{},
    qsa_attn: kernels.PipePair = .{},

    fn init(ctx: *const vk.Context) Qwen4Pipelines {
        const bs = [_]u32{ 1, 8 };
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
        return .{
            .ctx = ctx,
            .linear = kernels.SpecPipeSet.create(ctx, @sizeOf(kernels.LinearPC), spv_linear_nvfp4, 64, &bs),
            .linear_bf16 = kernels.PipePair.create(ctx, @sizeOf(kernels.LinearBf16PC), spv_linear_bf16, 64),
            .moe_up = kernels.SpecPipeSet.create_multi(ctx, @sizeOf(kernels.MoeUpPC), spv_moe_up, 64, &bs, &moe_tail),
            .moe_down = kernels.SpecPipeSet.create_multi(ctx, @sizeOf(kernels.MoeDownPC), spv_moe_down, 64, &bs, &moe_tail),
            .lm_head = kernels.SpecPipeSet.create_multi(ctx, @sizeOf(kernels.LmHeadPC), spv_lm_head_argmax, 64, &bs, &lm_tail),
            .ops = kernels.PipePair.create(ctx, @sizeOf(Q4OpsPC), spv_qwen4_ops, 64),
            .ple = kernels.PipePair.create(ctx, @sizeOf(Q4PlePC), spv_qwen4_ple, 64),
            .gdn = kernels.PipePair.create(ctx, @sizeOf(Q4GdnPC), spv_qwen4_gdn, 64),
            .route_topk = kernels.PipePair.create(ctx, @sizeOf(Q4RoutePC), spv_qwen4_route_topk, 64),
            .qsa_prep = kernels.PipePair.create(ctx, @sizeOf(Q4QsaPrepPC), spv_qwen4_qsa_prep, 64),
            .qsa_attn = kernels.PipePair.create(ctx, @sizeOf(Q4QsaAttnPC), spv_qwen4_qsa_attn, 64),
        };
    }

    fn deinit(self: *Qwen4Pipelines) void {
        self.linear.destroy(self.ctx);
        self.linear_bf16.destroy(self.ctx);
        self.moe_up.destroy(self.ctx);
        self.moe_down.destroy(self.ctx);
        self.lm_head.destroy(self.ctx);
        self.ops.destroy(self.ctx);
        self.ple.destroy(self.ctx);
        self.gdn.destroy(self.ctx);
        self.route_topk.destroy(self.ctx);
        self.qsa_prep.destroy(self.ctx);
        self.qsa_attn.destroy(self.ctx);
    }

    inline fn dispatch(self: *const Qwen4Pipelines, cmd: vk.VkCommandBuffer, pair: kernels.PipePair, pc: anytype, gx: u32, gy: u32, gz: u32) void {
        self.ctx.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pair.pipe);
        self.ctx.vkCmdPushConstants(cmd, pair.layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, @sizeOf(@TypeOf(pc)), &pc);
        self.ctx.vkCmdDispatch(cmd, gx, gy, gz);
    }

    inline fn cmd_linear(self: *const Qwen4Pipelines, cmd: vk.VkCommandBuffer, lw: *const weights_mod.LinearWeight, x_h: u64, y: u64, B: u32, add_res: bool) void {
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
        self.dispatch(cmd, self.linear.pair(B), pc, (lw.rows + 15) / 16, 1, 1);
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
        self.dispatch(cmd, self.linear_bf16, pc, lw.rows, 1, 1);
    }
};

pub const Qwen4Engine = struct {
    ctx: *const vk.Context = undefined,
    weights: *q4w.Qwen4ModelWeights = undefined,
    pipes: Qwen4Pipelines = .{},
    rt_arena: vram_arena.VRAMArena = .{},
    ctx_cap: u32 = 8192,
    sample_params: engine_mod.SampleParams = .{},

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

    // QSA KV & Indexer K caches
    qsa_k_cache: [q4c.qsa_layer_count]u64 = @splat(0),
    qsa_v_cache: [q4c.qsa_layer_count]u64 = @splat(0),
    qsa_idx_k_cache: [q4c.qsa_layer_count]u64 = @splat(0),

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
    qkv_buf: u64 = 0,
    qkv_conv: u64 = 0,
    z_buf: u64 = 0,
    a_buf: u64 = 0,
    b_buf: u64 = 0,
    gdn_out_h: u64 = 0,
    qsa_q: u64 = 0,
    qsa_gate: u64 = 0,
    qsa_k: u64 = 0,
    qsa_v: u64 = 0,
    qsa_attn_h: u64 = 0,
    idx_qk: u64 = 0,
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

    // Pre-recorded command buffers
    cmd_b1: vk.VkCommandBuffer = null,
    cmd_b8: vk.VkCommandBuffer = null,
    cmd_reset: vk.VkCommandBuffer = null,

    pub fn estimate_runtime_vram_bytes(ctx_tokens: u32) u64 {
        const cap: u64 = tiger.align_up_u64(@max(ctx_tokens, 256), 256);
        // Fixed GDN S (60 MiB) + conv (3 MiB) + scratch (~16 MiB) + QSA BF16 KV (20 KiB/tok) + idx K (0.64 KiB/tok)
        const kv_bytes = @as(u64, q4c.qsa_layer_count) * 2 * (@as(u64, q4c.kv_head_count) * cap * q4c.head_dim * 2);
        const idx_bytes = @as(u64, q4c.qsa_layer_count) * ((cap / 4) * q4c.idx_head_dim * 2);
        return 128 * 1024 * 1024 + kv_bytes + idx_bytes;
    }

    pub fn init(self: *Qwen4Engine, ctx: *const vk.Context, weights: *q4w.Qwen4ModelWeights, ctx_tokens: u32) void {
        self.ctx = ctx;
        self.weights = weights;
        self.ctx_cap = @intCast(tiger.align_up_u64(@max(ctx_tokens, 256), 256));
        self.pipes = Qwen4Pipelines.init(ctx);

        self.rt_arena = vram_arena.VRAMArena.init(ctx, ctx.mem_type_vram_only, false);
        self.rt_arena.fallback_mem_type_idx = if (ctx.mem_type_host_wc != std.math.maxInt(u32)) ctx.mem_type_host_wc else ctx.mem_type_host_cached;
        self.rt_arena.slab_size_max = 512 * 1024 * 1024;

        // Coherent host-visible buffers
        self.ctrl_buf = ctx.create_host_buffer(@sizeOf(Qwen4ControlBlock), true, true);
        self.ctrl = @ptrCast(@alignCast(self.ctrl_buf.mapped.?));
        self.ctrl.* = .{};

        self.ple_in_h_buf = ctx.create_host_buffer(8 * q4c.ple_embed_dim * 2, false, true);
        self.ple_in_h = @ptrCast(@alignCast(self.ple_in_h_buf.mapped.?));

        self.routed_log_buf = ctx.create_host_buffer(@as(u64, q4c.layer_count) * 8 * q4c.top_k_experts * 4, true, true);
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

        // QSA KV & Indexer K caches
        const kv_pair_bytes: u64 = @as(u64, q4c.kv_head_count) * self.ctx_cap * q4c.head_dim * 2;
        const idx_k_bytes: u64 = @as(u64, self.ctx_cap / 4) * q4c.idx_head_dim * 2;
        for (0..q4c.qsa_layer_count) |q| {
            self.qsa_k_cache[q] = self.rt_arena.alloc_addr(kv_pair_bytes);
            self.qsa_v_cache[q] = self.rt_arena.alloc_addr(kv_pair_bytes);
            self.qsa_idx_k_cache[q] = self.rt_arena.alloc_addr(idx_k_bytes);
        }

        // Scratch buffers (B_max = 8)
        const B: u64 = 8;
        self.hyper = self.rt_arena.alloc_addr(B * q4c.hc_dim * 4);
        self.h_norm_h = self.rt_arena.alloc_addr(B * q4c.hc_dim * 2);
        self.h_norm_f = self.rt_arena.alloc_addr(B * q4c.hc_dim * 4);
        self.hc_mid = self.rt_arena.alloc_addr(B * q4c.hc_lowrank * 4);
        self.hc_mid_h = self.rt_arena.alloc_addr(B * q4c.hc_lowrank * 2);
        self.hc_up = self.rt_arena.alloc_addr(B * q4c.hc_dim * 4);
        self.hc_inj = self.rt_arena.alloc_addr(B * q4c.hc_count * 4);
        self.sub_in_h = self.rt_arena.alloc_addr(B * q4c.hidden_dim * 2);
        self.sub_out = self.rt_arena.alloc_addr(B * q4c.hidden_dim * 4);

        self.ple_k = self.rt_arena.alloc_addr(B * q4c.hc_dim * 4);
        self.ple_v = self.rt_arena.alloc_addr(B * q4c.hidden_dim * 4);
        self.ple_gv = self.rt_arena.alloc_addr(B * q4c.hc_dim * 4);
        self.ple_gvn = self.rt_arena.alloc_addr(B * q4c.hc_dim * 4);

        self.qkv_buf = self.rt_arena.alloc_addr(B * q4c.gdn_conv_dim * 4);
        self.qkv_conv = self.rt_arena.alloc_addr(B * q4c.gdn_conv_dim * 4);
        self.z_buf = self.rt_arena.alloc_addr(B * q4c.gdn_val_width * 4);
        self.a_buf = self.rt_arena.alloc_addr(B * q4c.gdn_v_heads * 4);
        self.b_buf = self.rt_arena.alloc_addr(B * q4c.gdn_v_heads * 4);
        self.gdn_out_h = self.rt_arena.alloc_addr(B * q4c.gdn_val_width * 2);

        self.qsa_q = self.rt_arena.alloc_addr(B * q4c.q_dim * 4);
        self.qsa_gate = self.rt_arena.alloc_addr(B * q4c.q_dim * 4);
        self.qsa_k = self.rt_arena.alloc_addr(B * q4c.kv_dim * 4);
        self.qsa_v = self.rt_arena.alloc_addr(B * q4c.kv_dim * 4);
        self.qsa_attn_h = self.rt_arena.alloc_addr(B * q4c.q_dim * 2);

        self.idx_qk = self.rt_arena.alloc_addr(B * q4c.idx_qk_out_dim * 4);
        self.idx_q = self.rt_arena.alloc_addr(B * q4c.idx_heads * q4c.idx_head_dim * 4);
        self.idx_scores = self.rt_arena.alloc_addr(B * (self.ctx_cap / 4) * 4);
        self.idx_sel = self.rt_arena.alloc_addr(B * q4c.idx_block_budget * 4);

        self.router_logits = self.rt_arena.alloc_addr(B * q4c.expert_count * 4);
        self.router_w = self.rt_arena.alloc_addr(B * q4c.top_k_experts * 4);
        self.expert_groups = self.rt_arena.alloc_addr(16384);
        self.moe_act_h = self.rt_arena.alloc_addr(B * q4c.top_k_experts * q4c.moe_intermediate_dim * 2);
        self.shared_gu = self.rt_arena.alloc_addr((B * 2 * q4c.shared_intermediate_dim + B) * 4);
        self.shared_act_h = self.rt_arena.alloc_addr(B * q4c.shared_intermediate_dim * 2);
        self.shared_down = self.rt_arena.alloc_addr(B * q4c.hidden_dim * 4);

        self.lm_blk_val = self.rt_arena.alloc_addr(B * 512 * 4);
        self.lm_blk_idx = self.rt_arena.alloc_addr(B * 512 * 4);

        // Pre-record reset + B=1 + B=8 command buffers!
        self.cmd_reset = ctx.alloc_command_buffer();
        self.record_reset();

        self.cmd_b1 = ctx.alloc_command_buffer();
        self.record_forward(self.cmd_b1, 1, true);

        self.cmd_b8 = ctx.alloc_command_buffer();
        self.record_forward(self.cmd_b8, 8, false);

        tiger.print_stdout("[qwen4_eng] Runtime VRAM={d:.2} GiB (state={d:.1} MiB, ctx={d}, QSA=BF16 KV + Top512 Indexer)\n", .{
            @as(f64, @floatFromInt(self.rt_arena.total_reserved_bytes + self.state_buf.size)) / (1024.0 * 1024.0 * 1024.0),
            @as(f64, @floatFromInt(self.state_buf.size)) / (1024.0 * 1024.0),
            self.ctx_cap,
        });
    }

    pub fn deinit(self: *Qwen4Engine) void {
        self.pipes.deinit();
        self.rt_arena.deinit();
        self.ctx.destroy_buffer(&self.state_buf);
        self.ctx.destroy_buffer(&self.ctrl_buf);
        self.ctx.destroy_buffer(&self.ple_in_h_buf);
        self.ctx.destroy_buffer(&self.routed_log_buf);
        self.* = .{};
    }

    fn record_reset(self: *const Qwen4Engine) void {
        const bi: vk.VkCommandBufferBeginInfo = .{};
        tiger.assert_vk(self.ctx.vkBeginCommandBuffer(self.cmd_reset, &bi));
        self.ctx.vkCmdFillBuffer(self.cmd_reset, self.state_buf.buffer, 0, self.state_buf.size, 0);
        self.ctx.cmd_full_barrier(self.cmd_reset);
        tiger.assert_vk(self.ctx.vkEndCommandBuffer(self.cmd_reset));
    }

    fn reset_state(self: *Qwen4Engine) void {
        self.ctx.submit_and_wait(self.cmd_reset);
        self.ctrl.pos = 0;
    }

    fn record_hc_read(self: *const Qwen4Engine, cmd: vk.VkCommandBuffer, hc: *const q4w.HyperConnWeights, B: u32, want_inject: bool) void {
        // 1. Grouped Gemma (1+w) RMSNorm on hyper -> h_norm_h (F16) + h_norm_f (F32)
        self.pipes.dispatch(cmd, self.pipes.ops, Q4OpsPC{
            .a0 = self.hyper,
            .a1 = hc.hc_norm,
            .a2 = self.h_norm_h,
            .a3 = self.h_norm_f,
            .B = B,
            .N = 0,
            .mode = 1,
        }, q4c.hc_count, B, 1);
        self.ctx.cmd_compute_barrier(cmd);

        // 2. Low-rank mix_down + block_inject (both read h_norm_h -> can run in parallel!)
        self.pipes.cmd_linear(cmd, &hc.down, self.h_norm_h, self.hc_mid, B, false);
        if (want_inject) {
            self.pipes.cmd_linear_bf16(cmd, &hc.block_inject, self.h_norm_h, self.hc_inj, B);
        }
        self.ctx.cmd_compute_barrier(cmd);

        // 3. silu(hc_mid / 4.0) -> hc_mid_h
        self.pipes.dispatch(cmd, self.pipes.ops, Q4OpsPC{
            .a0 = self.hc_mid,
            .a1 = self.hc_mid_h,
            .a2 = 0,
            .a3 = 0,
            .B = B,
            .N = 0,
            .mode = 2,
        }, B, 1, 1);
        self.ctx.cmd_compute_barrier(cmd);

        // 4. mix_up -> hc_up [B, 8192]
        self.pipes.cmd_linear(cmd, &hc.up, self.hc_mid_h, self.hc_up, B, false);
        self.ctx.cmd_compute_barrier(cmd);

        // 5. Stream mix -> sub_in_h [B, 2048] F16
        self.pipes.dispatch(cmd, self.pipes.ops, Q4OpsPC{
            .a0 = self.hc_up,
            .a1 = self.h_norm_f,
            .a2 = self.sub_in_h,
            .a3 = 0,
            .B = B,
            .N = 0,
            .mode = 3,
        }, q4c.hidden_dim / 64, B, 1);
        self.ctx.cmd_compute_barrier(cmd);
    }

    fn record_hc_inject(self: *const Qwen4Engine, cmd: vk.VkCommandBuffer, B: u32) void {
        self.pipes.dispatch(cmd, self.pipes.ops, Q4OpsPC{
            .a0 = self.hyper,
            .a1 = self.sub_out,
            .a2 = self.hc_inj,
            .a3 = 0,
            .B = B,
            .N = 0,
            .mode = 4,
        }, q4c.hidden_dim / 64, B, 1);
        self.ctx.cmd_compute_barrier(cmd);
    }

    fn record_forward(self: *const Qwen4Engine, cmd: vk.VkCommandBuffer, B: u32, run_lm_head: bool) void {
        const bi: vk.VkCommandBufferBeginInfo = .{};
        tiger.assert_vk(self.ctx.vkBeginCommandBuffer(cmd, &bi));

        const d_pos_addr = self.ctrl_buf.address + @offsetOf(Qwen4ControlBlock, "pos");
        const d_tokens_addr = self.ctrl_buf.address + @offsetOf(Qwen4ControlBlock, "tokens");
        const d_out_tok_addr = self.ctrl_buf.address + @offsetOf(Qwen4ControlBlock, "out_tokens");
        const d_sample_addr = self.ctrl_buf.address + @offsetOf(Qwen4ControlBlock, "sample_inv_temp");

        // 0. Embed lookup + 4x stream repeat -> hyper [B, 4, 2048] F32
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
                    .mode = 1,
                }, q4c.hc_dim / 64, 1, 1);
                self.ctx.cmd_compute_barrier(cmd);
            }

            // ---- Attention / GDN Block ----
            self.record_hc_read(cmd, &lw.attn_hc, B, true);

            if (!lw.is_qsa) {
                const gs = q4c.gdn_slot_of_layer(l);
                const g = &lw.gdn;
                // All 4 input projections read sub_in_h -> issue together before barrier!
                self.pipes.cmd_linear(cmd, &g.in_proj_qkv, self.sub_in_h, self.qkv_buf, B, false);
                self.pipes.cmd_linear(cmd, &g.in_proj_z, self.sub_in_h, self.z_buf, B, false);
                self.pipes.cmd_linear_bf16(cmd, &g.in_proj_a, self.sub_in_h, self.a_buf, B);
                self.pipes.cmd_linear_bf16(cmd, &g.in_proj_b, self.sub_in_h, self.b_buf, B);
                self.ctx.cmd_compute_barrier(cmd);

                // Causal conv1d (k=4) + SiLU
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
                    .B = B,
                    .mode = 0,
                }, q4c.gdn_conv_dim / 128, 1, 1);
                self.ctx.cmd_compute_barrier(cmd);

                // Gated Delta Rule state update + RMSNormGated -> gdn_out_h
                self.pipes.dispatch(cmd, self.pipes.gdn, Q4GdnPC{
                    .a0 = self.qkv_conv,
                    .a1 = self.z_buf,
                    .a2 = self.a_buf,
                    .a3 = self.b_buf,
                    .a4 = g.a_log,
                    .a5 = g.dt_bias,
                    .a6 = g.norm_w,
                    .a7 = self.gdn_state[gs],
                    .a8 = self.gdn_out_h,
                    .B = B,
                    .mode = 1,
                }, q4c.gdn_v_heads, 1, 1);
                self.ctx.cmd_compute_barrier(cmd);

                // out_proj -> sub_out
                self.pipes.cmd_linear(cmd, &g.out_proj, self.gdn_out_h, self.sub_out, B, false);
                self.ctx.cmd_compute_barrier(cmd);
            } else {
                const qs = q4c.qsa_slot_of_layer(l);
                const q = &lw.qsa;
                // Q/K/V + Indexer QK projections in parallel!
                self.pipes.cmd_linear(cmd, &q.q_proj, self.sub_in_h, self.qkv_buf, B, false);
                self.pipes.cmd_linear(cmd, &q.k_proj, self.sub_in_h, self.qsa_k, B, false);
                self.pipes.cmd_linear(cmd, &q.v_proj, self.sub_in_h, self.qsa_v, B, false);
                self.pipes.cmd_linear(cmd, &q.idx_qk_proj, self.sub_in_h, self.idx_qk, B, false);
                self.ctx.cmd_compute_barrier(cmd);

                // Main QSA prep (split Q/gate, norm, RoPE, KV store) + Indexer prep (4-tok block compress)
                self.pipes.dispatch(cmd, self.pipes.qsa_prep, Q4QsaPrepPC{
                    .a0 = self.qkv_buf,
                    .a1 = self.qsa_k,
                    .a2 = self.qsa_v,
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
                }, q4c.head_count + q4c.kv_head_count, B, 1);

                self.pipes.dispatch(cmd, self.pipes.qsa_prep, Q4QsaPrepPC{
                    .a0 = self.idx_qk,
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
                }, 1, 1, 1);
                self.ctx.cmd_compute_barrier(cmd);

                // QSA Indexer scoring (no-op when n_complete <= 512) + Top-512 block selection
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
                }, score_wgs, B, 1);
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
                }, B, 1, 1);
                self.ctx.cmd_compute_barrier(cmd);

                // Sparse FlashAttention + sigmoid output gate -> qsa_attn_h
                self.pipes.dispatch(cmd, self.pipes.qsa_attn, Q4QsaAttnPC{
                    .a0 = self.qsa_q,
                    .a1 = self.qsa_gate,
                    .a2 = self.qsa_k_cache[qs],
                    .a3 = self.qsa_v_cache[qs],
                    .a4 = self.idx_sel,
                    .a5 = self.qsa_attn_h,
                    .a6 = d_pos_addr,
                    .B = B,
                    .cap = self.ctx_cap,
                    .mode = 2,
                }, q4c.head_count, B, 1);
                self.ctx.cmd_compute_barrier(cmd);

                // o_proj -> sub_out
                self.pipes.cmd_linear(cmd, &q.o_proj, self.qsa_attn_h, self.sub_out, B, false);
                self.ctx.cmd_compute_barrier(cmd);
            }

            self.record_hc_inject(cmd, B);

            // ---- MoE + Shared Expert Block ----
            self.record_hc_read(cmd, &lw.mlp_hc, B, true);

            // Router (BF16 exact) + Shared expert gate_up (NVFP4) in parallel!
            self.pipes.cmd_linear_bf16(cmd, &lw.router, self.sub_in_h, self.router_logits, B);
            self.pipes.cmd_linear(cmd, &lw.shared_gate_up, self.sub_in_h, self.shared_gu, B, false);
            self.ctx.cmd_compute_barrier(cmd);

            // 256-expert softmax top-8 routing (logs routed IDs for CPU LRU cache!) + shared SwiGLU/gate
            const log_addr = self.routed_log_buf.address + @as(u64, l) * B * q4c.top_k_experts * 4;
            self.pipes.dispatch(cmd, self.pipes.route_topk, Q4RoutePC{
                .logits_addr = self.router_logits,
                .out_ids_addr = log_addr,
                .out_w_addr = self.router_w,
                .groups_addr = self.expert_groups,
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

            // Routed MoE gate+up (indirect LRU table!) + shared expert down_proj in parallel!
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

            // Routed MoE down_proj (indirect LRU table!) -> sub_out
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
            }, q4c.hidden_dim / 16, 1, 1);
            self.ctx.cmd_compute_barrier(cmd);

            // Add gated shared expert output into sub_out
            self.pipes.dispatch(cmd, self.pipes.ops, Q4OpsPC{
                .a0 = self.sub_out,
                .a1 = self.shared_down,
                .a2 = self.shared_gu,
                .a3 = 0,
                .B = B,
                .N = 0,
                .mode = 6,
            }, q4c.hidden_dim / 64, B, 1);
            self.ctx.cmd_compute_barrier(cmd);

            self.record_hc_inject(cmd, B);
        }

        if (run_lm_head) {
            // Final hyper_connection_mixer -> sub_in_h [B, 2048] F16 -> FP8 LM head + Argmax/Gumbel-Max!
            self.record_hc_read(cmd, &self.weights.final_hc, B, false);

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
        }

        tiger.assert_vk(self.ctx.vkEndCommandBuffer(cmd));
    }

    pub fn generate(
        self: *Qwen4Engine,
        prompt_ids: []const i32,
        max_new_tokens: u32,
        out_ids: []i32,
        cb: ?engine_mod.TokenCallbackFn,
        cb_ctx: ?*anyopaque,
    ) engine_mod.GenerateStats {
        tiger.assert(prompt_ids.len > 0 and prompt_ids.len + max_new_tokens <= self.ctx_cap);
        var stats: engine_mod.GenerateStats = .{ .prompt_tokens = @intCast(prompt_ids.len) };

        self.reset_state();
        self.ctrl.sample_inv_temp = if (self.sample_params.temperature > 1e-6) (1.0 / self.sample_params.temperature) else 0.0;
        self.ctrl.sample_seed = self.sample_params.seed;

        var prev2: i32 = q4c.pad_token_id;
        var prev1: i32 = q4c.pad_token_id;
        var pos: i32 = 0;

        // ---- Prefill ----
        const t_pf0 = tiger.clock_monotonic_ns();
        var pi: usize = 0;
        // Process all but the last token in fast B=8 chunks (and B=1 remainder), then run the last token with LM head!
        while (pi + 8 < prompt_ids.len) : (pi += 8) {
            self.ctrl.pos = pos;
            for (0..8) |b| {
                const tok = prompt_ids[pi + b];
                self.ctrl.tokens[b] = tok;
                self.weights.ple.lookup_token_f16(prev2, prev1, tok, self.ple_in_h + b * q4c.ple_embed_dim);
                if (tok == q4c.pad_token_id) {
                    prev2 = q4c.pad_token_id;
                    prev1 = q4c.pad_token_id;
                } else {
                    prev2 = prev1;
                    prev1 = tok;
                }
            }
            self.ctx.submit_and_wait(self.cmd_b8);
            self.weights.experts.record_and_promote(self.ctx, self.routed_log[0 .. q4c.layer_count * 8 * q4c.top_k_experts], 8, 24);
            pos += 8;
        }
        while (pi < prompt_ids.len) : (pi += 1) {
            const tok = prompt_ids[pi];
            self.ctrl.pos = pos;
            self.ctrl.tokens[0] = tok;
            self.weights.ple.lookup_token_f16(prev2, prev1, tok, self.ple_in_h);
            if (tok == q4c.pad_token_id) {
                prev2 = q4c.pad_token_id;
                prev1 = q4c.pad_token_id;
            } else {
                prev2 = prev1;
                prev1 = tok;
            }
            self.ctx.submit_and_wait(self.cmd_b1);
            self.weights.experts.record_and_promote(self.ctx, self.routed_log[0 .. q4c.layer_count * q4c.top_k_experts], 1, 16);
            pos += 1;
        }
        stats.prefill_ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t_pf0)) / 1_000_000.0;

        // First sampled token came out of the last prefill step!
        var next_tok: i32 = self.ctrl.out_tokens[0];
        var gen: u32 = 0;
        const t_dec0 = tiger.clock_monotonic_ns();
        while (gen < max_new_tokens) {
            out_ids[gen] = next_tok;
            gen += 1;
            stats.last_token_id = next_tok;
            if (next_tok == q4c.eos_token_id or next_tok == q4c.pad_token_id) break;
            if (cb) |f| {
                if (!f(cb_ctx.?, next_tok)) break;
            }
            if (gen >= max_new_tokens) break;

            self.ctrl.pos = pos;
            self.ctrl.tokens[0] = next_tok;
            self.weights.ple.lookup_token_f16(prev2, prev1, next_tok, self.ple_in_h);
            prev2 = prev1;
            prev1 = next_tok;

            self.ctx.submit_and_wait(self.cmd_b1);
            next_tok = self.ctrl.out_tokens[0];
            self.weights.experts.record_and_promote(self.ctx, self.routed_log[0 .. q4c.layer_count * q4c.top_k_experts], 1, 8);
            pos += 1;
        }
        stats.decode_ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t_dec0)) / 1_000_000.0;
        stats.generated_tokens = gen;
        return stats;
    }
};
