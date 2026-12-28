// TigerStyle Muse Glimmer 1.5 (30B Dense NVFP4) Vulkan 1.4 Compute Inference Engine
// - 52 dense layers (39 SWA-2048 BF16 + 13 Global NoPE QAT-native NVFP4 16K-chunk tiered KV up to 256K+)
// - RDNA 3 WMMA B=16 speculative verify + B=64 WMMA prefill + Wave64 LDS-LUT256 B=1/4/8 GEMV
// - Integrated DFlash-2 (block_size=16) + O(1) prompt n-gram lookup speculative decoding
// - Coupled Gumbel-Max sampling (T >= 0) with bit-exact mtp=0 / mtp=15 parity
// - Optional zero-weight-edit --abliterate runtime refusal-direction orthogonalization

const std = @import("std");
const kernels = @import("kernels.zig");
const mc = @import("muse_constants.zig");
const muse_dflash = @import("muse_dflash.zig");
const muse_tokenizer = @import("muse_tokenizer.zig");
const muse_weights = @import("muse_weights.zig");
const tiger = @import("tiger.zig");
const vk = @import("vulkan.zig");
const vram_arena = @import("vram_arena.zig");

const spv_linear_nvfp4 align(4) = @embedFile("spv_linear_nvfp4");
const spv_linear_bf16 align(4) = @embedFile("spv_linear_bf16");
const spv_linear_wmma_nvfp4 align(4) = @embedFile("spv_linear_wmma_nvfp4");
const spv_muse_linear_wmma_nvfp4_b16 align(4) = @embedFile("spv_muse_linear_wmma_nvfp4_b16");
const spv_muse_linear_wmma_nvfp4_b16_n32 align(4) = @embedFile("spv_muse_linear_wmma_nvfp4_b16_n32");
const spv_muse_linear_wmma_nvfp4_b16_k128 align(4) = @embedFile("spv_muse_linear_wmma_nvfp4_b16_k128");
const spv_muse_ops align(4) = @embedFile("spv_muse_ops");
const spv_muse_attn align(4) = @embedFile("spv_muse_attn");
const spv_muse_lm_head_nvfp4 align(4) = @embedFile("spv_muse_lm_head_nvfp4");

pub const MuseOpsPC = extern struct {
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    a6: u64,
    p0: u32,
    p1: u32,
    f0: f32,
    mode: u32,
};

pub const MuseAttnPC = extern struct {
    q_addr: u64,
    k_or_tbl_addr: u64,
    v_ring_addr: u64,
    split_buf_addr: u64,
    qkvg_addr: u64,
    out_h_addr: u64,
    d_pos_addr: u64,
    B: u32,
    n_splits: u32,
    is_global: u32,
    stage: u32,
};

pub const SampleParams = struct {
    temperature: f32 = 0.0,
    seed: u32 = 42,
};

pub const GenerateStats = struct {
    prompt_tokens: u32 = 0,
    cached_tokens: u32 = 0,
    generated_tokens: u32 = 0,
    prefill_ms: f64 = 0.0,
    decode_ms: f64 = 0.0,
    total_drafts: u32 = 0,
    total_accepted: u32 = 0,
    spec_steps: u32 = 0,
    b1_steps: u32 = 0,
    lookup_steps: u32 = 0,
};

const MuseControl = extern struct {
    pos: i32 = 0,
    ctx_pos: i32 = 0,
    ctx_count: i32 = 0,
    aux_row: i32 = 0,
    tokens: [64]i32 = @splat(0),
    out_tokens: [16]i32 = @splat(0),
    inv_temp: f32 = 0.0,
    seed_lo: u32 = 42,
    seed_hi: u32 = 0,
    pad1: u32 = 0,
};

pub const TokenCallback = *const fn (ctx_raw: *anyopaque, token_id: i32) bool;

pub const MuseEngine = struct {
    ctx: *const vk.Context = undefined,
    weights: *muse_weights.MuseModelWeights = undefined,
    dflash: ?*muse_dflash.MuseDFlash2 = null,
    ctx_len: u32 = 262144,
    n_chunks: u32 = 16,
    vram_chunks: u32 = 0,
    ddr5_chunks: u32 = 0,

    rt_arena: vram_arena.VRAMArena = .{},
    kv_arena: vram_arena.VRAMArena = .{},

    // SWA-2048 (+64 guard) BF16 ring caches for 39 sliding layers (80.4 MiB)
    swa_k: [mc.swa_layer_count]u64 = @splat(0),
    swa_v: [mc.swa_layer_count]u64 = @splat(0),
    swa_k_alloc: [mc.swa_layer_count]vram_arena.Allocation = @splat(.{}),
    swa_v_alloc: [mc.swa_layer_count]vram_arena.Allocation = @splat(.{}),

    // Plain CPU-RAM prefill-end snapshots of SWA-2048 rings (80.4 MiB) + DFlash-2 ring (41.25 MiB)
    // (0 Vulkan / 0 GPUVM memory! Transferred via a tiny 8.5 MiB staging buffer in ~4 ms!)
    swa_snap_host: []u8 = &.{},
    dflash_snap_host: []u8 = &.{},
    snap_stage_buf: vk.GpuBuffer = .{},

    // Tiered 16K-chunk Global NVFP4 KV page tables for 13 global layers
    chunk_tables_buf: vk.GpuBuffer = .{}, // [13][64] u64 in ReBAR VRAM
    global_chunk_tbl_addr: [mc.global_layer_count]u64 = @splat(0),

    // Runtime activations (sized for B_max = 64 prefill)
    x_buf: u64 = 0, // [64, 6656] F32 residual stream
    norm_h: u64 = 0, // [64, 6656] F16
    qkvg_buf: u64 = 0, // [64, 8704] F32
    q_buf: u64 = 0, // [64, 32, 128] F32
    split_buf: u64 = 0, // [64, 32, 16, 132] F32 (~16.5 MiB -> supports up to 16 splits @ B=64, 64 splits @ B=16!)
    attn_gated_h: u64 = 0, // [64, 4096] F16
    sub_out: u64 = 0, // [64, 6656] F32
    mlp_gu: u64 = 0, // [64, 39936] F32
    act_h: u64 = 0, // [64, 19968] F16
    aux_h: u64 = 0, // [64, 5 * 6656] F16 (~4.1 MiB for DFlash-2 feature taps!)
    lm_blk_val: u64 = 0, // [16, 512] F32
    lm_blk_idx: u64 = 0, // [16, 512] I32

    // Host-coherent control & prompt history
    ctrl_buf: vk.GpuBuffer = .{},
    ctrl: *MuseControl = undefined,
    sample_params: SampleParams = .{},

    // Compute pipelines
    linear_nvfp4: kernels.SpecPipeSet = .{},
    linear_bf16: kernels.PipePair = .{},
    linear_wmma_b16: kernels.PipePair = .{},
    linear_wmma_b16_n32: kernels.PipePair = .{},
    linear_wmma_b16_k128: kernels.PipePair = .{},
    linear_wmma_b64: kernels.PipePair = .{},
    pipe_ops: kernels.PipePair = .{},
    pipe_attn: kernels.PipePair = .{},
    lm_head_b1: kernels.PipePair = .{},
    lm_head_b4: kernels.PipePair = .{},
    lm_head_b8: kernels.PipePair = .{}, // also used with Grid.y=2 for B=16 & stage 3/4!

    // Pre-recorded command buffers
    cmd_b1: vk.VkCommandBuffer = null,
    cmd_b4: vk.VkCommandBuffer = null,
    cmd_b8: vk.VkCommandBuffer = null,
    cmd_b16: vk.VkCommandBuffer = null,
    cmd_b64: vk.VkCommandBuffer = null,
    cmd_ctx_b1: vk.VkCommandBuffer = null,
    cmd_ctx_b4: vk.VkCommandBuffer = null,
    cmd_ctx_b8: vk.VkCommandBuffer = null,
    cmd_ctx_b16: vk.VkCommandBuffer = null,
    cmd_ctx_b64: vk.VkCommandBuffer = null,

    // Rolling token history + Live KV Prefix Cache + Prefill Snapshot metadata
    history: []i32 = &.{},
    history_len: usize = 0,
    live_tokens: []i32 = &.{},
    live_len: usize = 0,
    max_written_pos: usize = 0,
    snap_tokens: []i32 = &.{},
    snap_len: usize = 0,
    global_valid_from_snap: usize = 0,
    prefix_cache_enabled: bool = true,
    adaptive_spec: bool = true,
    pos: i32 = 0,
    dflash_ctx_pos: i32 = 0,
    tap_after_layer: bool = false,

    // Optional full-vocab logit buffer (allocated lazily only for `score`)
    score_logits_buf: vk.GpuBuffer = .{},

    pub fn init(
        self: *MuseEngine,
        ctx: *const vk.Context,
        weights: *muse_weights.MuseModelWeights,
        dflash: ?*muse_dflash.MuseDFlash2,
        ctx_len_in: u32,
    ) void {
        self.ctx = ctx;
        self.weights = weights;
        self.dflash = dflash;
        self.ctx_len = @min(@max(ctx_len_in, 4096), mc.kv_max_chunks * mc.kv_chunk_tokens);
        // Add +64 guard slots so B=16/B=64 never overflows chunk boundary at ctx_len
        const cap_with_guard = self.ctx_len + 64;
        self.n_chunks = @min((cap_with_guard + mc.kv_chunk_tokens - 1) / mc.kv_chunk_tokens, mc.kv_max_chunks);

        // Allocate tiny control + snapshot staging buffers FIRST (before arenas fill VRAM/GPUVM)!
        self.ctrl_buf = ctx.create_host_buffer(@sizeOf(MuseControl), true, true);
        self.ctrl = @ptrCast(@alignCast(self.ctrl_buf.mapped.?));
        self.ctrl.* = .{};

        const total_swa_snap_bytes: usize = @intCast(@as(u64, mc.swa_layer_count) * 2 * mc.swa_kv_layer_half_bytes);
        self.swa_snap_host = tiger.alloc_host_zeroed(u8, total_swa_snap_bytes);
        if (self.dflash) |df| {
            self.dflash_snap_host = tiger.alloc_host_zeroed(u8, @intCast(df.kv_buf.size));
        }
        // 4 layers (8 halves = 8.25 MiB) staging buffer for ~4 ms GPU<->CPU SWA snapshot transfers!
        self.snap_stage_buf = ctx.create_host_buffer(8 * mc.swa_kv_layer_half_bytes, true, true);

        // 1. Runtime activations (22 MiB) FIRST, then SWA-2048 BF16 ring per-layer (39 x 2.06 MiB = 80.4 MiB)
        // so hot activations ALWAYS stay 100% in VRAM even when WDDM dynamically tightens VRAM budget!
        self.rt_arena = vram_arena.VRAMArena.init(ctx, ctx.mem_type_vram_only, false);
        self.rt_arena.fallback_mem_type_idx = ctx.mem_type_host_wc;
        self.rt_arena.vram_headroom_bytes = weights.arena.vram_headroom_bytes;
        self.rt_arena.max_vram_usage_bytes = weights.vram_safe_cap;
        self.rt_arena.slab_size_max = 32 * 1024 * 1024;
        self.rt_arena.donor = &weights.arena;

        const B_pre: u64 = 64;
        self.x_buf = self.rt_arena.alloc_addr(B_pre * mc.hidden_dim * 4);
        self.norm_h = self.rt_arena.alloc_addr(B_pre * mc.hidden_dim * 2);
        self.qkvg_buf = self.rt_arena.alloc_addr(B_pre * mc.qkvg_dim * 4);
        self.q_buf = self.rt_arena.alloc_addr(B_pre * mc.q_dim * 4);
        self.split_buf = self.rt_arena.alloc_addr(B_pre * mc.mlp_gu_dim * 4 + B_pre * mc.intermediate_dim * 2 + 256); // 12.2 MiB (covers 8-split B=64 / 16-split B=16 / 32-split B=1 AND aliased mlp_gu + act_h!)
        self.attn_gated_h = self.rt_arena.alloc_addr(B_pre * mc.q_dim * 2);
        self.sub_out = self.rt_arena.alloc_addr(B_pre * mc.hidden_dim * 4);
        // Attention scratch (split_buf <= 8.65 MiB) and MLP scratch (mlp_gu=9.75 MiB + act_h=2.44 MiB = 12.2 MiB)
        // are never live simultaneously -> alias directly onto split_buf to save 17 MiB of fast VRAM!
        self.mlp_gu = self.split_buf;
        self.act_h = self.split_buf + B_pre * mc.mlp_gu_dim * 4;
        self.aux_h = self.rt_arena.alloc_addr(B_pre * 5 * mc.hidden_dim * 2);
        self.lm_blk_val = self.rt_arena.alloc_addr(16 * 512 * 4);
        self.lm_blk_idx = self.rt_arena.alloc_addr(16 * 512 * 4);

        for (0..mc.swa_layer_count) |si| {
            self.swa_k_alloc[si] = self.rt_arena.alloc(mc.swa_kv_layer_half_bytes);
            self.swa_v_alloc[si] = self.rt_arena.alloc(mc.swa_kv_layer_half_bytes);
            self.swa_k[si] = self.swa_k_alloc[si].addr;
            self.swa_v[si] = self.swa_v_alloc[si].addr;
        }

        // 2. Tiered 16K-chunk Global NVFP4 KV Cache:
        //    Allocate chunk-major (chunk 0 across all 13 layers, then chunk 1, ...) so EVERY remaining
        //    58.5 MiB of free VRAM holds hot low-position context (0..64K+ at 603 GB/s!), while overflow
        //    chunks up to 256K seamlessly land in zero-copy pinned DDR5 (28.6 GB/s)!
        self.kv_arena = vram_arena.VRAMArena.init(ctx, ctx.mem_type_vram_only, false);
        self.kv_arena.fallback_mem_type_idx = ctx.mem_type_host_wc;
        self.kv_arena.vram_headroom_bytes = weights.arena.vram_headroom_bytes;
        self.kv_arena.max_vram_usage_bytes = weights.vram_safe_cap;
        self.kv_arena.slab_size_max = 64 * 1024 * 1024; // tight 64 MiB slabs to pack every drop of VRAM!
        self.kv_arena.donor = &self.rt_arena;

        const tbl_bytes: u64 = @as(u64, mc.global_layer_count) * mc.kv_max_chunks * 8;
        self.chunk_tables_buf = ctx.create_buffer(tbl_bytes, ctx.mem_type_vram_rebar, true);
        @memset(self.chunk_tables_buf.mapped.?[0..@intCast(tbl_bytes)], 0);
        const tbl_u64: [*]u64 = @ptrCast(@alignCast(self.chunk_tables_buf.mapped.?));
        for (0..mc.global_layer_count) |gi| {
            self.global_chunk_tbl_addr[gi] = self.chunk_tables_buf.address + @as(u64, gi) * mc.kv_max_chunks * 8;
        }

        self.vram_chunks = 0;
        self.ddr5_chunks = 0;
        var c: u32 = 0;
        while (c < self.n_chunks) : (c += 1) {
            var any_ddr5 = false;
            for (0..mc.global_layer_count) |gi| {
                const a = self.kv_arena.alloc(mc.kv_chunk_layer_total_bytes);
                tbl_u64[gi * mc.kv_max_chunks + c] = a.addr;
                if (a.slab_idx != std.math.maxInt(u32) and self.kv_arena.slab_is_fallback[a.slab_idx]) {
                    any_ddr5 = true;
                }
            }
            if (any_ddr5) {
                self.ddr5_chunks += 1;
            } else {
                self.vram_chunks += 1;
            }
        }

        self.history = tiger.alloc_host_zeroed(i32, self.ctx_len + 256);
        self.live_tokens = tiger.alloc_host_zeroed(i32, self.ctx_len + 256);
        self.snap_tokens = tiger.alloc_host_zeroed(i32, self.ctx_len + 256);

        // 3. Create Compute Pipelines
        self.linear_nvfp4 = kernels.SpecPipeSet.create(ctx, @sizeOf(kernels.LinearPC), spv_linear_nvfp4, 64, &.{ 1, 2, 4, 8 });
        self.linear_bf16 = kernels.PipePair.create(ctx, @sizeOf(kernels.LinearBf16PC), spv_linear_bf16, 64);
        self.linear_wmma_b16 = kernels.PipePair.create(ctx, @sizeOf(muse_dflash.MuseWmmaB16PC), spv_muse_linear_wmma_nvfp4_b16, 32);
        self.linear_wmma_b16_n32 = kernels.PipePair.create(ctx, @sizeOf(muse_dflash.MuseWmmaB16PC), spv_muse_linear_wmma_nvfp4_b16_n32, 32);
        self.linear_wmma_b16_k128 = kernels.PipePair.create(ctx, @sizeOf(muse_dflash.MuseWmmaB16PC), spv_muse_linear_wmma_nvfp4_b16_k128, 32);
        self.linear_wmma_b64 = kernels.PipePair.create(ctx, @sizeOf(kernels.LinearWmmaPC), spv_linear_wmma_nvfp4, 32);
        self.pipe_ops = kernels.PipePair.create(ctx, @sizeOf(MuseOpsPC), spv_muse_ops, 64);
        self.pipe_attn = kernels.PipePair.create(ctx, @sizeOf(MuseAttnPC), spv_muse_attn, 64);

        const lm_layout = ctx.create_pipeline_layout(@sizeOf(muse_dflash.MuseLmHeadPC));
        self.lm_head_b1 = .{ .layout = lm_layout, .pipe = ctx.create_compute_pipeline_specs(lm_layout, spv_muse_lm_head_nvfp4, 64, &.{1}) };
        self.lm_head_b4 = .{ .layout = lm_layout, .pipe = ctx.create_compute_pipeline_specs(lm_layout, spv_muse_lm_head_nvfp4, 64, &.{4}) };
        self.lm_head_b8 = .{ .layout = lm_layout, .pipe = ctx.create_compute_pipeline_specs(lm_layout, spv_muse_lm_head_nvfp4, 64, &.{8}) };

        // 4. Pre-record Command Buffers
        self.record_all_commands();

        if (self.dflash) |df| {
            // DFlash-2 weights live in zero-copy pinned DDR5 -> use PCIe-coalesced K_TILE=128 pipelined WMMA!
            df.record_draft_b16(
                &self.linear_nvfp4,
                self.linear_wmma_b16_k128,
                self.linear_wmma_b64,
                self.linear_bf16,
                self.lm_head_b8,
                weights.embed_w_buf.address,
                weights.embed_s_buf.address,
                weights.embed_global_scale,
                &weights.lm_head,
            );
        }

        tiger.print_stdout(
            "[muse_engine] Ready | ctx={d} ({d}x16K chunks: {d} VRAM [0..{d}K] + {d} DDR5) | RT VRAM={d:.1} MiB | KV VRAM={d:.1} MiB + DDR5={d:.1} MiB | DFlash2={s} | Abliterate={s}\n",
            .{
                self.ctx_len,
                self.n_chunks,
                self.vram_chunks,
                self.vram_chunks * 16,
                self.ddr5_chunks,
                @as(f64, @floatFromInt(self.rt_arena.total_reserved_bytes)) / (1024.0 * 1024.0),
                @as(f64, @floatFromInt(self.kv_arena.total_reserved_bytes)) / (1024.0 * 1024.0),
                @as(f64, @floatFromInt(self.kv_arena.total_fallback_bytes)) / (1024.0 * 1024.0),
                if (self.dflash != null) "on (B=16 WMMA)" else "off",
                if (weights.ablation.loaded) "on" else "off",
            },
        );
    }

    pub fn deinit(self: *MuseEngine) void {
        if (self.score_logits_buf.buffer != vk.VK_NULL_HANDLE) self.ctx.destroy_buffer(&self.score_logits_buf);
        self.linear_nvfp4.destroy(self.ctx);
        self.linear_bf16.destroy(self.ctx);
        self.linear_wmma_b16.destroy(self.ctx);
        self.linear_wmma_b16_n32.destroy(self.ctx);
        self.linear_wmma_b16_k128.destroy(self.ctx);
        self.linear_wmma_b64.destroy(self.ctx);
        self.pipe_ops.destroy(self.ctx);
        self.pipe_attn.destroy(self.ctx);
        if (self.lm_head_b1.pipe != vk.VK_NULL_HANDLE) self.ctx.vkDestroyPipeline(self.ctx.device, self.lm_head_b1.pipe, null);
        if (self.lm_head_b4.pipe != vk.VK_NULL_HANDLE) self.ctx.vkDestroyPipeline(self.ctx.device, self.lm_head_b4.pipe, null);
        if (self.lm_head_b8.pipe != vk.VK_NULL_HANDLE) self.ctx.vkDestroyPipeline(self.ctx.device, self.lm_head_b8.pipe, null);
        if (self.lm_head_b1.layout != vk.VK_NULL_HANDLE) self.ctx.vkDestroyPipelineLayout(self.ctx.device, self.lm_head_b1.layout, null);
        if (self.snap_stage_buf.buffer != vk.VK_NULL_HANDLE) self.ctx.destroy_buffer(&self.snap_stage_buf);
        if (self.swa_snap_host.len > 0) tiger.free_host_slice(u8, self.swa_snap_host);
        if (self.dflash_snap_host.len > 0) tiger.free_host_slice(u8, self.dflash_snap_host);
        self.ctx.destroy_buffer(&self.chunk_tables_buf);
        self.ctx.destroy_buffer(&self.ctrl_buf);
        self.kv_arena.deinit();
        self.rt_arena.deinit();
        if (self.history.len > 0) tiger.free_host_slice(i32, self.history);
        if (self.live_tokens.len > 0) tiger.free_host_slice(i32, self.live_tokens);
        if (self.snap_tokens.len > 0) tiger.free_host_slice(i32, self.snap_tokens);
        self.* = .{};
    }

    inline fn dispatch(self: *const MuseEngine, cmd: vk.VkCommandBuffer, pair: kernels.PipePair, pc: anytype, gx: u32, gy: u32, gz: u32) void {
        self.ctx.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pair.pipe);
        self.ctx.vkCmdPushConstants(cmd, pair.layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, @sizeOf(@TypeOf(pc)), &pc);
        self.ctx.vkCmdDispatch(cmd, gx, gy, gz);
    }

    fn emit_linear(self: *const MuseEngine, cmd: vk.VkCommandBuffer, lw: *const muse_weights.LinearWeight, x_h: u64, y: u64, B: u32) void {
        if (B == 64) {
            self.dispatch(cmd, self.linear_wmma_b64, kernels.LinearWmmaPC{
                .w_addr = lw.data,
                .s_addr = lw.scales,
                .x_h_addr = x_h,
                .y_addr = y,
                .N = lw.rows,
                .K = lw.cols,
                .global_scale = lw.global_scale,
                .add_residual = 0,
            }, (lw.rows + 63) / 64, 1, 1);
            return;
        }
        if (B == 16) {
            const pc: muse_dflash.MuseWmmaB16PC = .{
                .w_addr = lw.data,
                .s_addr = lw.scales,
                .x_h_addr = x_h,
                .y_addr = y,
                .N = lw.rows,
                .K = lw.cols,
                .global_scale = lw.global_scale,
                .B = 16,
                .add_residual = 0,
            };
            if (self.weights.arena.is_fallback_addr(lw.data)) {
                // Spilled DDR5 weight -> PCIe 64 B/row coalesced K_TILE=128 pipelined WMMA!
                self.dispatch(cmd, self.linear_wmma_b16_k128, pc, (lw.rows + 63) / 64, 1, 1);
            } else if (lw.rows <= 8704) {
                // Narrow-N VRAM weight (qkvg, o_proj, mlp_down) -> 6-WG/CU 16x32x64 pipelined WMMA!
                self.dispatch(cmd, self.linear_wmma_b16_n32, pc, (lw.rows + 31) / 32, 1, 1);
            } else {
                // Wide-N VRAM weight (mlp_gu, 624 WGs) -> 3-WG/CU 16x64x64 pipelined WMMA!
                self.dispatch(cmd, self.linear_wmma_b16, pc, (lw.rows + 63) / 64, 1, 1);
            }
            return;
        }
        self.dispatch(cmd, self.linear_nvfp4.pair(B), kernels.LinearPC{
            .w_addr = lw.data,
            .s_addr = lw.scales,
            .x_h_addr = x_h,
            .y_addr = y,
            .rows = lw.rows,
            .cols = lw.cols,
            .global_scale = lw.global_scale,
            .B = B,
            .add_residual = 0,
        }, (lw.rows + 15) / 16, 1, 1);
    }

    pub fn record_all_commands(self: *MuseEngine) void {
        if (self.cmd_b1 == null) self.cmd_b1 = self.ctx.alloc_command_buffer();
        if (self.cmd_b4 == null) self.cmd_b4 = self.ctx.alloc_command_buffer();
        if (self.cmd_b8 == null) self.cmd_b8 = self.ctx.alloc_command_buffer();
        if (self.cmd_b16 == null) self.cmd_b16 = self.ctx.alloc_command_buffer();
        if (self.cmd_b64 == null) self.cmd_b64 = self.ctx.alloc_command_buffer();

        self.record_step(self.cmd_b1, 1, true, true);
        self.record_step(self.cmd_b4, 4, true, false);
        self.record_step(self.cmd_b8, 8, true, false);
        self.record_step(self.cmd_b16, 16, true, false);
        self.record_step(self.cmd_b64, 64, false, false);

        if (self.dflash) |df| {
            if (self.cmd_ctx_b1 == null) self.cmd_ctx_b1 = self.ctx.alloc_command_buffer();
            if (self.cmd_ctx_b4 == null) self.cmd_ctx_b4 = self.ctx.alloc_command_buffer();
            if (self.cmd_ctx_b8 == null) self.cmd_ctx_b8 = self.ctx.alloc_command_buffer();
            if (self.cmd_ctx_b16 == null) self.cmd_ctx_b16 = self.ctx.alloc_command_buffer();
            if (self.cmd_ctx_b64 == null) self.cmd_ctx_b64 = self.ctx.alloc_command_buffer();

            self.record_ctx_append(df, self.cmd_ctx_b1, 1);
            self.record_ctx_append(df, self.cmd_ctx_b4, 4);
            self.record_ctx_append(df, self.cmd_ctx_b8, 8);
            self.record_ctx_append(df, self.cmd_ctx_b16, 16);
            self.record_ctx_append(df, self.cmd_ctx_b64, 64);
        }
    }

    fn transfer_swa_snapshot(self: *const MuseEngine, is_save: bool) void {
        const half_sz: usize = @intCast(mc.swa_kv_layer_half_bytes);
        const stage_ptr = self.snap_stage_buf.mapped.?;
        const bi: vk.VkCommandBufferBeginInfo = .{ .flags = vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };

        var si: usize = 0;
        while (si < mc.swa_layer_count) {
            const batch_end = @min(si + 4, mc.swa_layer_count);
            const batch_layers = batch_end - si;
            const host_off = si * 2 * half_sz;
            const batch_bytes = batch_layers * 2 * half_sz;

            if (!is_save) {
                @memcpy(stage_ptr[0..batch_bytes], self.swa_snap_host[host_off .. host_off + batch_bytes]);
            }

            tiger.assert_vk(self.ctx.vkResetCommandBuffer(self.ctx.imm_cmd, 0));
            tiger.assert_vk(self.ctx.vkBeginCommandBuffer(self.ctx.imm_cmd, &bi));
            var st_off: u64 = 0;
            var li = si;
            while (li < batch_end) : (li += 1) {
                const ka = self.swa_k_alloc[li];
                const va = self.swa_v_alloc[li];
                if (is_save) {
                    const rk = [_]vk.VkBufferCopy{.{ .srcOffset = ka.offset, .dstOffset = st_off, .size = mc.swa_kv_layer_half_bytes }};
                    self.ctx.vkCmdCopyBuffer(self.ctx.imm_cmd, ka.buffer, self.snap_stage_buf.buffer, 1, &rk);
                    st_off += mc.swa_kv_layer_half_bytes;
                    const rv = [_]vk.VkBufferCopy{.{ .srcOffset = va.offset, .dstOffset = st_off, .size = mc.swa_kv_layer_half_bytes }};
                    self.ctx.vkCmdCopyBuffer(self.ctx.imm_cmd, va.buffer, self.snap_stage_buf.buffer, 1, &rv);
                    st_off += mc.swa_kv_layer_half_bytes;
                } else {
                    const rk = [_]vk.VkBufferCopy{.{ .srcOffset = st_off, .dstOffset = ka.offset, .size = mc.swa_kv_layer_half_bytes }};
                    self.ctx.vkCmdCopyBuffer(self.ctx.imm_cmd, self.snap_stage_buf.buffer, ka.buffer, 1, &rk);
                    st_off += mc.swa_kv_layer_half_bytes;
                    const rv = [_]vk.VkBufferCopy{.{ .srcOffset = st_off, .dstOffset = va.offset, .size = mc.swa_kv_layer_half_bytes }};
                    self.ctx.vkCmdCopyBuffer(self.ctx.imm_cmd, self.snap_stage_buf.buffer, va.buffer, 1, &rv);
                    st_off += mc.swa_kv_layer_half_bytes;
                }
            }
            tiger.assert_vk(self.ctx.vkEndCommandBuffer(self.ctx.imm_cmd));
            self.ctx.submit_and_wait(self.ctx.imm_cmd);

            if (is_save) {
                @memcpy(self.swa_snap_host[host_off .. host_off + batch_bytes], stage_ptr[0..batch_bytes]);
            }
            si = batch_end;
        }

        if (self.dflash) |df| {
            const df_bytes: usize = @intCast(df.kv_buf.size);
            if (is_save) {
                @memcpy(self.dflash_snap_host[0..df_bytes], df.kv_buf.mapped.?[0..df_bytes]);
            } else {
                @memcpy(df.kv_buf.mapped.?[0..df_bytes], self.dflash_snap_host[0..df_bytes]);
            }
        }
    }

    fn record_ctx_append(self: *const MuseEngine, df: *const muse_dflash.MuseDFlash2, cmd: vk.VkCommandBuffer, B: u32) void {
        const bi: vk.VkCommandBufferBeginInfo = .{};
        tiger.assert_vk(self.ctx.vkResetCommandBuffer(cmd, 0));
        tiger.assert_vk(self.ctx.vkBeginCommandBuffer(cmd, &bi));
        const d_ctx_pos = self.ctrl_buf.address + @offsetOf(MuseControl, "ctx_pos");
        const d_ctx_cnt = self.ctrl_buf.address + @offsetOf(MuseControl, "ctx_count");
        df.emit_ctx_append(cmd, B, &self.linear_nvfp4, self.linear_wmma_b16_k128, self.linear_wmma_b64, self.aux_h, d_ctx_pos, d_ctx_cnt);
        tiger.assert_vk(self.ctx.vkEndCommandBuffer(cmd));
    }

    fn record_step(self: *const MuseEngine, cmd: vk.VkCommandBuffer, B: u32, run_lm_head: bool, advance_b1: bool) void {
        const bi: vk.VkCommandBufferBeginInfo = .{};
        tiger.assert_vk(self.ctx.vkResetCommandBuffer(cmd, 0));
        tiger.assert_vk(self.ctx.vkBeginCommandBuffer(cmd, &bi));

        const d_pos = self.ctrl_buf.address + @offsetOf(MuseControl, "pos");
        const d_aux_row = self.ctrl_buf.address + @offsetOf(MuseControl, "aux_row");
        const d_toks = self.ctrl_buf.address + @offsetOf(MuseControl, "tokens");
        const d_out_toks = self.ctrl_buf.address + @offsetOf(MuseControl, "out_tokens");
        const d_sample = self.ctrl_buf.address + @offsetOf(MuseControl, "inv_temp");

        // 0. NVFP4 Embedding Lookup (pinned DDR5) + weightless RMSNorm (eps=1e-5) -> x_buf [B, 6656] F32
        self.dispatch(cmd, self.pipe_ops, MuseOpsPC{
            .a0 = self.weights.embed_w_buf.address,
            .a1 = self.weights.embed_s_buf.address,
            .a2 = d_toks,
            .a3 = self.x_buf,
            .a4 = 0,
            .a5 = 0,
            .a6 = 0,
            .p0 = B,
            .p1 = 0,
            .f0 = self.weights.embed_global_scale,
            .mode = 0,
        }, B, 1, 1);
        self.ctx.cmd_compute_barrier(cmd);

        // Split-K counts sized for split_buf capacity [64, 32, 16, 132]:
        //   B=1: 32 splits (64 WGs -> saturates all 60 CUs even at B=1!), B=4/8/16: 16 splits, B=64: 8 splits!
        const swa_splits: u32 = if (B == 1) 16 else if (B <= 16) 8 else 4;
        const glob_splits: u32 = if (B == 1) 32 else if (B <= 16) 16 else 8;

        // 1. All 52 Dense Decoder Layers
        var l: u32 = 0;
        while (l < mc.layer_count) : (l += 1) {
            const lw = &self.weights.layers[l];

            // ---- Self-Attention Block ----
            // input_layernorm (pre-folded 1+w, eps=1e-5) -> norm_h [B, 6656] F16
            self.dispatch(cmd, self.pipe_ops, MuseOpsPC{
                .a0 = self.x_buf,
                .a1 = lw.input_ln,
                .a2 = self.norm_h,
                .a3 = 0,
                .a4 = 0,
                .a5 = 0,
                .a6 = 0,
                .p0 = B,
                .p1 = 0,
                .f0 = 0.0,
                .mode = 1,
            }, B, 1, 1);
            self.ctx.cmd_compute_barrier(cmd);

            // Concatenated QKVG projection [8704, 6656] NVFP4 -> qkvg_buf [B, 8704] F32
            self.emit_linear(cmd, &lw.qkvg, self.norm_h, self.qkvg_buf, B);
            self.ctx.cmd_compute_barrier(cmd);

            // QK-Norm + qk_scale + NeoX RoPE (SWA only) + KV Store (BF16 ring or Global Tiered NVFP4)
            const k_dst: u64 = if (lw.is_global)
                self.global_chunk_tbl_addr[mc.global_slot_of_layer(l)]
            else
                self.swa_k[mc.swa_slot_of_layer(l)];
            const v_dst: u64 = if (lw.is_global) 0 else self.swa_v[mc.swa_slot_of_layer(l)];

            self.dispatch(cmd, self.pipe_ops, MuseOpsPC{
                .a0 = self.qkvg_buf,
                .a1 = self.q_buf,
                .a2 = k_dst,
                .a3 = v_dst,
                .a4 = d_pos,
                .a5 = 0,
                .a6 = 0,
                .p0 = B,
                .p1 = if (lw.is_global) 1 else 0,
                .f0 = 0.0,
                .mode = 4,
            }, mc.head_count + mc.kv_head_count, B, 1);
            self.ctx.cmd_compute_barrier(cmd);

            // Split-K Batch-Shared GQA-16 FlashAttention (Stage 0):
            // Grid.y = 2 * ((B + 7) / 8) shares 8-token KV tile loads across 8 tokens/WG in pure VGPRs (zero scratch spill)!
            const n_sp: u32 = if (lw.is_global) glob_splits else swa_splits;
            const attn_gy: u32 = 2 * ((B + 7) / 8);
            self.dispatch(cmd, self.pipe_attn, MuseAttnPC{
                .q_addr = self.q_buf,
                .k_or_tbl_addr = k_dst,
                .v_ring_addr = v_dst,
                .split_buf_addr = self.split_buf,
                .qkvg_addr = self.qkvg_buf,
                .out_h_addr = self.attn_gated_h,
                .d_pos_addr = d_pos,
                .B = B,
                .n_splits = n_sp,
                .is_global = if (lw.is_global) 1 else 0,
                .stage = 0,
            }, mc.kv_head_count, attn_gy, n_sp);
            self.ctx.cmd_compute_barrier(cmd);

            // Merge splits + fused `* sigmoid(gate_proj)` -> attn_gated_h [B, 4096] F16 (Stage 1)
            self.dispatch(cmd, self.pipe_attn, MuseAttnPC{
                .q_addr = self.q_buf,
                .k_or_tbl_addr = k_dst,
                .v_ring_addr = v_dst,
                .split_buf_addr = self.split_buf,
                .qkvg_addr = self.qkvg_buf,
                .out_h_addr = self.attn_gated_h,
                .d_pos_addr = d_pos,
                .B = B,
                .n_splits = n_sp,
                .is_global = if (lw.is_global) 1 else 0,
                .stage = 1,
            }, mc.head_count, B, 1);
            self.ctx.cmd_compute_barrier(cmd);

            // O projection [6656, 4096] NVFP4 -> sub_out [B, 6656] F32
            self.emit_linear(cmd, &lw.o_proj, self.attn_gated_h, self.sub_out, B);
            self.ctx.cmd_compute_barrier(cmd);

            // post_attention_layernorm (eps=1e-8, 1+w) + residual add into x_buf
            self.dispatch(cmd, self.pipe_ops, MuseOpsPC{
                .a0 = self.sub_out,
                .a1 = lw.post_attn_ln,
                .a2 = self.x_buf,
                .a3 = 0,
                .a4 = 0,
                .a5 = 0,
                .a6 = 0,
                .p0 = B,
                .p1 = 0,
                .f0 = 0.0,
                .mode = 2,
            }, B, 1, 1);
            self.ctx.cmd_compute_barrier(cmd);

            // ---- Dense SwiGLU MLP Block ----
            // pre_feedforward_layernorm (eps=1e-5, 1+w) -> norm_h [B, 6656] F16
            self.dispatch(cmd, self.pipe_ops, MuseOpsPC{
                .a0 = self.x_buf,
                .a1 = lw.pre_ffn_ln,
                .a2 = self.norm_h,
                .a3 = 0,
                .a4 = 0,
                .a5 = 0,
                .a6 = 0,
                .p0 = B,
                .p1 = 0,
                .f0 = 0.0,
                .mode = 1,
            }, B, 1, 1);
            self.ctx.cmd_compute_barrier(cmd);

            // Concatenated MLP Gate+Up [39936, 6656] NVFP4 -> mlp_gu [B, 39936] F32
            self.emit_linear(cmd, &lw.mlp_gu, self.norm_h, self.mlp_gu, B);
            self.ctx.cmd_compute_barrier(cmd);

            // Fused SwiGLU -> act_h [B, 19968] F16
            self.dispatch(cmd, self.pipe_ops, MuseOpsPC{
                .a0 = self.mlp_gu,
                .a1 = self.act_h,
                .a2 = 0,
                .a3 = 0,
                .a4 = 0,
                .a5 = 0,
                .a6 = 0,
                .p0 = B,
                .p1 = 0,
                .f0 = 0.0,
                .mode = 3,
            }, (mc.intermediate_dim + 255) / 256, B, 1);
            self.ctx.cmd_compute_barrier(cmd);

            // MLP Down [6656, 19968] NVFP4 -> sub_out [B, 6656] F32
            self.emit_linear(cmd, &lw.mlp_down, self.act_h, self.sub_out, B);
            self.ctx.cmd_compute_barrier(cmd);

            // post_feedforward_layernorm (eps=1e-8, 1+w) + residual add
            // + OPTIONAL --abliterate control vector projection (layers 1..51)
            // + OPTIONAL DFlash-2 aux_h tap (layers 1, 13, 25, 37, 49)!
            const abl_addr: u64 = if (self.weights.ablation.loaded) self.weights.ablation.layer_addr[l] else 0;
            const abl_scale: f32 = if (abl_addr != 0) self.weights.ablation.scale else 0.0;
            const tap_slot: ?u32 = if (self.dflash != null) blk: {
                for (mc.dflash_target_layers, 0..) |tl, idx| {
                    const match = if (self.tap_after_layer) (l == tl) else (l + 1 == tl);
                    if (match) break :blk @as(u32, @intCast(idx));
                }
                break :blk null;
            } else null;
            const aux_dst: u64 = if (tap_slot != null) self.aux_h else 0;
            const flags: u32 = (tap_slot orelse 0) | (if (self.weights.ablation.clamped) @as(u32, 8) else 0);

            self.dispatch(cmd, self.pipe_ops, MuseOpsPC{
                .a0 = self.sub_out,
                .a1 = lw.post_ffn_ln,
                .a2 = self.x_buf,
                .a3 = 0,
                .a4 = abl_addr,
                .a5 = aux_dst,
                .a6 = if (B == 1 and aux_dst != 0) d_aux_row else 0,
                .p0 = B,
                .p1 = flags,
                .f0 = abl_scale,
                .mode = 2,
            }, B, 1, 1);
            self.ctx.cmd_compute_barrier(cmd);
        }

        if (run_lm_head) {
            // 2. Final RMSNorm (plain weight, eps=1e-5) -> norm_h [B, 6656] F16
            self.dispatch(cmd, self.pipe_ops, MuseOpsPC{
                .a0 = self.x_buf,
                .a1 = self.weights.final_norm,
                .a2 = self.norm_h,
                .a3 = 0,
                .a4 = 0,
                .a5 = 0,
                .a6 = 0,
                .p0 = B,
                .p1 = 0,
                .f0 = 0.0,
                .mode = 1,
            }, B, 1, 1);
            self.ctx.cmd_compute_barrier(cmd);

            // 3. NVFP4 LM Head + output_multiplier + tanh softcap(20.0) + Argmax / Gumbel-Max!
            const lm_pipe = if (B == 1) self.lm_head_b1 else if (B == 4) self.lm_head_b4 else self.lm_head_b8;
            const gy: u32 = if (B == 16) 2 else 1;
            const lm_pc: muse_dflash.MuseLmHeadPC = .{
                .w_addr = self.weights.lm_head.data,
                .s_addr = self.weights.lm_head.scales,
                .x_h_addr = self.norm_h,
                .blk_val_addr = self.lm_blk_val,
                .blk_idx_addr = self.lm_blk_idx,
                .out_tokens_addr = d_out_toks,
                .d_pos_addr = d_pos,
                .d_tokens_addr = d_toks,
                .sample_cfg_addr = d_sample,
                .V = mc.vocab_size,
                .global_scale = self.weights.lm_head.global_scale,
                .B = B,
                .stage = 0,
                .advance_b1 = if (advance_b1) 1 else 0,
            };
            self.dispatch(cmd, lm_pipe, lm_pc, 512, gy, 1);
            self.ctx.cmd_compute_barrier(cmd);

            var lm_pc1 = lm_pc;
            lm_pc1.stage = 1;
            self.dispatch(cmd, lm_pipe, lm_pc1, B, 1, 1);
        }

        tiger.assert_vk(self.ctx.vkEndCommandBuffer(cmd));
    }

    pub fn reset_state(self: *MuseEngine) void {
        self.pos = 0;
        self.dflash_ctx_pos = 0;
        self.history_len = 0;
        self.live_len = 0;
        self.max_written_pos = 0;
    }

    pub fn invalidate_prefix_cache(self: *MuseEngine) void {
        self.reset_state();
        self.snap_len = 0;
        self.global_valid_from_snap = 0;
    }

    fn sync_sample_cfg(self: *MuseEngine) void {
        self.ctrl.inv_temp = if (self.sample_params.temperature > 1e-6) (1.0 / self.sample_params.temperature) else 0.0;
        self.ctrl.seed_lo = self.sample_params.seed;
        self.ctrl.seed_hi = 0;
        self.ctrl.aux_row = 0;
    }

    fn push_dflash_ctx(self: *MuseEngine, start_pos: i32, count: u32) void {
        if (self.dflash == null or count == 0) return;
        self.ctrl.ctx_pos = start_pos;
        self.ctrl.ctx_count = @intCast(count);
        // CRITICAL: DFlash-2 fc (125 MiB) + 5x(k_proj,v_proj) (38 MiB) live in DDR5!
        // Always use PCIe-coalesced K_TILE=128 WMMA (cmd_ctx_b16 / cmd_ctx_b64) instead of slow B=1/4/8 GEMV!
        // (muse_dflash.comp mode 0 & mode 2 mask writes to b < ctx_count so unused rows are harmless!)
        const cmd = if (count > 16) self.cmd_ctx_b64 else self.cmd_ctx_b16;
        self.ctx.submit_and_wait(cmd);
        self.dflash_ctx_pos = start_pos + @as(i32, @intCast(count));
    }

    fn record_history(self: *MuseEngine, tok: i32) void {
        if (self.history_len < self.history.len) {
            self.history[self.history_len] = tok;
            self.history_len += 1;
        }
    }

    fn record_live_token(self: *MuseEngine, pos_idx: usize, tok: i32) void {
        if (pos_idx < self.live_tokens.len) {
            self.live_tokens[pos_idx] = tok;
            if (pos_idx + 1 > self.live_len) self.live_len = pos_idx + 1;
        }
        if (pos_idx + 1 > self.max_written_pos) self.max_written_pos = pos_idx + 1;
        if (pos_idx < self.global_valid_from_snap and self.snap_tokens[pos_idx] != tok) {
            self.global_valid_from_snap = pos_idx;
        }
    }

    fn record_written_extent(self: *MuseEngine, end_pos: usize) void {
        if (end_pos > self.max_written_pos) self.max_written_pos = end_pos;
    }

    /// O(1)-style short-suffix prompt/output n-gram drafter (returns >0 draft tokens on exact 4-gram match).
    fn try_prompt_lookup(self: *const MuseEngine, n_draft: u32, out_tokens: *[mc.dflash_block_size]i32) u32 {
        const min_match: usize = 4;
        if (self.history_len < min_match + 2) return 0;
        const n = self.history_len;
        const anchor = self.history[n - 1];
        const m1 = self.history[n - 2];
        const m2 = self.history[n - 3];
        const m3 = self.history[n - 4];

        const search_lo: usize = if (n > 8192) (n - 8192) else min_match;
        var i: usize = n - 2;
        while (i >= search_lo) : (i -= 1) {
            if (self.history[i] == anchor and self.history[i - 1] == m1 and self.history[i - 2] == m2 and self.history[i - 3] == m3) {
                const avail = @min(@as(usize, n_draft), n - 1 - i);
                if (avail >= 3) {
                    out_tokens[0] = anchor;
                    for (0..avail) |k| out_tokens[k + 1] = self.history[i + 1 + k];
                    return @intCast(avail);
                }
            }
            if (i == search_lo) break;
        }
        return 0;
    }

    pub fn prefill_cached(self: *MuseEngine, prompt_ids: []const i32, out_cached: ?*u32) i32 {
        tiger.assert(prompt_ids.len > 0 and prompt_ids.len <= self.ctx_len);
        self.sync_sample_cfg();

        const guard_margin: usize = 48; // <= 64-slot SWA/DFlash guard ring margin
        var keep_len: usize = 0;
        var use_snap = false;

        if (self.prefix_cache_enabled and prompt_ids.len > 1) {
            const max_reuse = prompt_ids.len - 1; // always run final prompt token through LM head!

            // 1. Check live KV prefix match (exact continuation or small <=48-tok rollback)
            var lcp_live: usize = 0;
            const live_lim = @min(max_reuse, self.live_len);
            while (lcp_live < live_lim and self.live_tokens[lcp_live] == prompt_ids[lcp_live]) : (lcp_live += 1) {}
            const live_df_ok = (self.dflash == null) or (@as(usize, @intCast(@max(self.dflash_ctx_pos, 0))) >= lcp_live);
            const live_ok = (lcp_live > 0) and (self.max_written_pos <= lcp_live + guard_margin) and live_df_ok;
            const live_keep: usize = if (live_ok) lcp_live else 0;

            // 2. Check prefill-end SWA+DFlash snapshot (handles reasoning-stripped multi-turn OpenCode chats!)
            var lcp_snap: usize = 0;
            const snap_lim = @min(max_reuse, @min(self.snap_len, self.global_valid_from_snap));
            while (lcp_snap < snap_lim and self.snap_tokens[lcp_snap] == prompt_ids[lcp_snap]) : (lcp_snap += 1) {}
            const snap_ok = (lcp_snap > 0) and (self.snap_len <= lcp_snap + guard_margin);
            const snap_keep: usize = if (snap_ok) lcp_snap else 0;

            if (snap_keep > live_keep) {
                keep_len = snap_keep;
                use_snap = true;
            } else if (live_keep > 0) {
                keep_len = live_keep;
            }
        }

        if (use_snap) {
            self.transfer_swa_snapshot(false);
            self.pos = @intCast(keep_len);
            self.dflash_ctx_pos = @intCast(keep_len);
            self.live_len = keep_len;
            self.max_written_pos = self.snap_len;
            @memcpy(self.live_tokens[0..keep_len], self.snap_tokens[0..keep_len]);
            @memcpy(self.history[0..keep_len], self.snap_tokens[0..keep_len]);
            self.history_len = keep_len;
        } else if (keep_len > 0) {
            self.pos = @intCast(keep_len);
            self.live_len = keep_len;
            @memcpy(self.history[0..keep_len], self.live_tokens[0..keep_len]);
            self.history_len = keep_len;
        } else {
            self.reset_state();
        }
        if (out_cached) |c| c.* = @intCast(keep_len);

        // Only populate DFlash-2's 2048-token sliding ring for the last 2112 prompt tokens!
        const df_start_pos: usize = if (prompt_ids.len > mc.swa_ring_cap) (prompt_ids.len - mc.swa_ring_cap) else 0;

        var i: usize = keep_len;
        var next_tok: i32 = 0;
        var got_last = false;

        // 1. High-throughput B=64 RDNA 3 WMMA chunks (leaving >= 1 final token for LM head!)
        while (i + 64 < prompt_ids.len) {
            self.ctrl.pos = self.pos;
            for (0..64) |k| {
                const t = prompt_ids[i + k];
                self.ctrl.tokens[k] = t;
                self.record_history(t);
                self.record_live_token(i + k, t);
            }
            self.ctx.submit_and_wait(self.cmd_b64);
            if (i + 64 > df_start_pos) self.push_dflash_ctx(self.pos, 64);
            self.pos += 64;
            i += 64;
        }

        // 2. Remaining tail in B=16 WMMA / B=4 / B=1 chunks; final token yields first generated token!
        while (!got_last and i + 16 <= prompt_ids.len) {
            const is_last = (i + 16 == prompt_ids.len);
            self.ctrl.pos = self.pos;
            for (0..16) |k| {
                const t = prompt_ids[i + k];
                self.ctrl.tokens[k] = t;
                self.record_history(t);
                self.record_live_token(i + k, t);
            }
            self.ctx.submit_and_wait(self.cmd_b16);
            if (i + 16 > df_start_pos) self.push_dflash_ctx(self.pos, 16);
            self.pos += 16;
            i += 16;
            if (is_last) {
                next_tok = self.ctrl.out_tokens[15];
                got_last = true;
            }
        }

        while (!got_last and i + 4 <= prompt_ids.len) {
            const is_last = (i + 4 == prompt_ids.len);
            self.ctrl.pos = self.pos;
            for (0..4) |k| {
                const t = prompt_ids[i + k];
                self.ctrl.tokens[k] = t;
                self.record_history(t);
                self.record_live_token(i + k, t);
            }
            self.ctx.submit_and_wait(self.cmd_b4);
            if (i + 4 > df_start_pos) self.push_dflash_ctx(self.pos, 4);
            self.pos += 4;
            i += 4;
            if (is_last) {
                next_tok = self.ctrl.out_tokens[3];
                got_last = true;
            }
        }

        while (!got_last and i < prompt_ids.len) : (i += 1) {
            const t = prompt_ids[i];
            self.ctrl.pos = self.pos;
            self.ctrl.aux_row = 0;
            self.ctrl.tokens[0] = t;
            self.record_history(t);
            self.record_live_token(i, t);
            self.ctx.submit_and_wait(self.cmd_b1);
            // Note: cmd_b1 advances ctrl.pos on GPU; sync host pos & DFlash ctx!
            if (i + 1 > df_start_pos) self.push_dflash_ctx(self.pos, 1);
            self.pos += 1;
            next_tok = self.ctrl.out_tokens[0];
        }

        // Snapshot SWA-2048 + DFlash-2 rings at prompt_end (~3 ms GPU->Host DMA, 0 VRAM!)
        // so the next OpenCode turn reuses the full prefix even after stripping reasoning_content!
        if (self.prefix_cache_enabled and prompt_ids.len >= 64) {
            self.transfer_swa_snapshot(true);
            @memcpy(self.snap_tokens[0..prompt_ids.len], prompt_ids);
            self.snap_len = prompt_ids.len;
            self.global_valid_from_snap = prompt_ids.len;
        }
        return next_tok;
    }

    pub fn prefill(self: *MuseEngine, prompt_ids: []const i32) i32 {
        return self.prefill_cached(prompt_ids, null);
    }

    pub fn generate(
        self: *MuseEngine,
        prompt_ids: []const i32,
        max_tokens: u32,
        mtp: u32,
        out_buf: []i32,
        cb: ?TokenCallback,
        cb_ctx: ?*anyopaque,
    ) GenerateStats {
        var stats: GenerateStats = .{ .prompt_tokens = @intCast(prompt_ids.len) };
        if (max_tokens == 0) return stats;

        const t_pre0 = tiger.clock_monotonic_ns();
        var cur_tok = self.prefill_cached(prompt_ids, &stats.cached_tokens);
        const t_pre1 = tiger.clock_monotonic_ns();
        stats.prefill_ms = @as(f64, @floatFromInt(t_pre1 - t_pre0)) / 1_000_000.0;

        out_buf[0] = cur_tok;
        stats.generated_tokens = 1;
        if (cb) |f| {
            if (!f(cb_ctx.?, cur_tok)) return stats;
        }
        if (cur_tok == mc.eos_token_id or cur_tok == mc.eot_token_id or max_tokens == 1) return stats;

        const use_spec = (mtp > 0 and self.dflash != null);
        const draft_n: u32 = @min(mtp, mc.dflash_draft_tokens); // up to 15

        // Adaptive DFlash-2 state: measures live B=1 latency and pauses PCIe DFlash-2 whenever
        // rolling AL falls below break-even (e.g. temperature > 0 free-form reasoning or WDDM spill),
        // while keeping prompt n-gram lookup active at 0ms draft cost and re-probing cleanly!
        var b1_ms_ema: f64 = 0.0;
        var spec_ms_ema: f64 = 0.0;
        var spec_tok_ema: f64 = 0.0;
        var spec_probe_steps: u32 = 0;
        var b1_cooldown: u32 = if (use_spec and self.adaptive_spec and max_tokens >= 8) 1 else 0;
        var b1_cooldown_len: u32 = 32;
        var b1_aux_start_pos: i32 = self.pos;
        var b1_aux_count: u32 = 0;

        const t_dec0 = tiger.clock_monotonic_ns();
        while (stats.generated_tokens < max_tokens and @as(u32, @intCast(self.pos + 16)) < self.ctx_len) {
            // Check prompt n-gram lookup even during B=1 cooldown (0 ms draft cost, bit-exact at T >= 0!)
            var proposed: [mc.dflash_block_size]i32 = @splat(mc.dflash_mask_token_id);
            var n_prop: u32 = 0;
            const remaining = max_tokens - stats.generated_tokens;
            const want_draft: u32 = @min(draft_n, remaining);

            if (use_spec and want_draft >= 3) {
                // Temporarily peek lookup with cur_tok appended
                if (self.history_len < self.history.len) {
                    self.history[self.history_len] = cur_tok;
                    self.history_len += 1;
                    n_prop = self.try_prompt_lookup(want_draft, &proposed);
                    self.history_len -= 1;
                }
            }

            const run_b1 = (!use_spec) or (b1_cooldown > 0 and n_prop == 0);
            if (run_b1) {
                if (use_spec and b1_aux_count == 0) b1_aux_start_pos = self.pos;
                const ts0 = tiger.clock_monotonic_ns();
                self.ctrl.pos = self.pos;
                self.ctrl.aux_row = if (use_spec) @intCast(b1_aux_count) else 0;
                self.ctrl.tokens[0] = cur_tok;
                self.record_history(cur_tok);
                self.record_live_token(@intCast(self.pos), cur_tok);
                self.ctx.submit_and_wait(self.cmd_b1);
                const step_ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - ts0)) / 1_000_000.0;
                b1_ms_ema = if (b1_ms_ema == 0.0) step_ms else (0.75 * b1_ms_ema + 0.25 * step_ms);

                self.pos += 1;
                stats.b1_steps += 1;
                if (use_spec) {
                    b1_aux_count += 1;
                    if (b1_cooldown > 0) b1_cooldown -= 1;
                    // Flush accumulated B=1 aux_h rows in ONE PCIe-coalesced batch when full or exiting cooldown!
                    if (b1_aux_count >= 64 or b1_cooldown == 0) {
                        self.push_dflash_ctx(b1_aux_start_pos, b1_aux_count);
                        b1_aux_count = 0;
                        self.ctrl.aux_row = 0;
                    }
                }
                cur_tok = self.ctrl.out_tokens[0];

                out_buf[stats.generated_tokens] = cur_tok;
                stats.generated_tokens += 1;
                if (cb) |f| {
                    if (!f(cb_ctx.?, cur_tok)) break;
                }
                if (cur_tok == mc.eos_token_id or cur_tok == mc.eot_token_id) break;
                continue;
            }

            // Flush any pending B=1 aux_h rows before running DFlash-2 so its 2K ring is 100% bit-exact!
            if (b1_aux_count > 0) {
                self.push_dflash_ctx(b1_aux_start_pos, b1_aux_count);
                b1_aux_count = 0;
                self.ctrl.aux_row = 0;
            }

            // ---- Speculative Draft + Verify (B=16 WMMA / B=8 / B=4) ----
            const ts0 = tiger.clock_monotonic_ns();
            self.record_history(cur_tok);
            const from_lookup = (n_prop > 0);
            if (from_lookup) {
                stats.lookup_steps += 1;
            } else {
                self.dflash.?.draft_block(self.pos, cur_tok, want_draft, self.ctrl.inv_temp, self.ctrl.seed_lo, &proposed);
                n_prop = want_draft;
            }

            // Choose verify batch size (B=16 WMMA for n_prop >= 8, B=8 for 4..7, B=4 for 1..3)
            const verify_B: u32 = if (n_prop + 1 > 8) 16 else if (n_prop + 1 > 4) 8 else 4;
            const verify_cmd = if (verify_B == 16) self.cmd_b16 else if (verify_B == 8) self.cmd_b8 else self.cmd_b4;

            self.ctrl.pos = self.pos;
            for (0..verify_B) |k| {
                self.ctrl.tokens[k] = if (k <= n_prop) proposed[k] else mc.pad_token_id;
            }
            self.ctx.submit_and_wait(verify_cmd);
            self.record_written_extent(@as(usize, @intCast(self.pos)) + verify_B);

            // Count exact accepted prefix (bit-identical to B=1 greedy & Coupled Gumbel-Max!)
            var n_acc: u32 = 0;
            while (n_acc < n_prop) : (n_acc += 1) {
                if (self.ctrl.out_tokens[n_acc] != proposed[n_acc + 1]) break;
            }
            const bonus_tok = self.ctrl.out_tokens[n_acc];
            const committed: u32 = n_acc + 1; // anchor + n_acc accepted drafts verified!

            for (0..committed) |ck| {
                self.record_live_token(@as(usize, @intCast(self.pos)) + ck, proposed[ck]);
            }

            // Push ONLY the `committed` tokens' aux_h into DFlash-2 context ring (PCIe-coalesced cmd_ctx_b16!)
            self.push_dflash_ctx(self.pos, committed);
            self.pos += @intCast(committed);

            const spec_step_ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - ts0)) / 1_000_000.0;
            if (!from_lookup and self.adaptive_spec and b1_ms_ema > 0.0) {
                const c_f: f64 = @floatFromInt(committed);
                spec_ms_ema = if (spec_probe_steps == 0) spec_step_ms else (0.70 * spec_ms_ema + 0.30 * spec_step_ms);
                spec_tok_ema = if (spec_probe_steps == 0) c_f else (0.70 * spec_tok_ema + 0.30 * c_f);
                spec_probe_steps += 1;
                if (spec_probe_steps >= 4) {
                    const spec_tps = spec_tok_ema / @max(spec_ms_ema, 0.1);
                    const b1_tps = 1.0 / @max(b1_ms_ema, 0.1);
                    if (spec_tps < 0.92 * b1_tps) {
                        // DFlash-2 is slower than B=1 on this segment -> pause for cooldown & re-probe later!
                        b1_cooldown = b1_cooldown_len;
                        b1_cooldown_len = @min(b1_cooldown_len * 2, 64);
                        spec_probe_steps = 0;
                    } else {
                        b1_cooldown_len = 32;
                    }
                }
            }

            stats.total_drafts += n_prop;
            stats.total_accepted += n_acc;
            stats.spec_steps += 1;

            // Emit accepted draft tokens + 1 bonus token
            var stop_hit = false;
            var k: u32 = 0;
            while (k < n_acc and stats.generated_tokens < max_tokens) : (k += 1) {
                const tok = proposed[k + 1];
                self.record_history(tok);
                out_buf[stats.generated_tokens] = tok;
                stats.generated_tokens += 1;
                if (cb) |f| {
                    if (!f(cb_ctx.?, tok)) {
                        stop_hit = true;
                        break;
                    }
                }
                if (tok == mc.eos_token_id or tok == mc.eot_token_id) {
                    stop_hit = true;
                    break;
                }
            }
            if (stop_hit or stats.generated_tokens >= max_tokens) break;

            out_buf[stats.generated_tokens] = bonus_tok;
            stats.generated_tokens += 1;
            cur_tok = bonus_tok;
            if (cb) |f| {
                if (!f(cb_ctx.?, bonus_tok)) break;
            }
            if (bonus_tok == mc.eos_token_id or bonus_tok == mc.eot_token_id) break;
        }
        // Flush any remaining B=1 aux_h rows so live KV prefix cache stays 100% ready for next turn!
        if (b1_aux_count > 0) {
            self.push_dflash_ctx(b1_aux_start_pos, b1_aux_count);
            self.ctrl.aux_row = 0;
        }
        const t_dec1 = tiger.clock_monotonic_ns();
        stats.decode_ms = @as(f64, @floatFromInt(t_dec1 - t_dec0)) / 1_000_000.0;
        return stats;
    }

    /// Verifies bit-exact parity between autoregressive `mtp=0` and DFlash-2 `mtp=15`!
    pub fn verify_dflash_parity(self: *MuseEngine, prompt_ids: []const i32, n_tokens: u32) void {
        const ref_out = tiger.alloc_host_zeroed(i32, n_tokens);
        defer tiger.free_host_slice(i32, ref_out);
        const spec_out = tiger.alloc_host_zeroed(i32, n_tokens);
        defer tiger.free_host_slice(i32, spec_out);

        const prev_adapt = self.adaptive_spec;
        const prev_pc = self.prefix_cache_enabled;
        self.adaptive_spec = false;
        self.prefix_cache_enabled = false;
        defer {
            self.adaptive_spec = prev_adapt;
            self.prefix_cache_enabled = prev_pc;
        }

        self.invalidate_prefix_cache();
        const st0 = self.generate(prompt_ids, n_tokens, 0, ref_out, null, null);
        self.invalidate_prefix_cache();
        const st1 = self.generate(prompt_ids, n_tokens, mc.dflash_draft_tokens, spec_out, null, null);

        const n_cmp = @min(st0.generated_tokens, st1.generated_tokens);
        var matches: u32 = 0;
        var first_diff: ?u32 = null;
        for (0..n_cmp) |i| {
            if (ref_out[i] == spec_out[i]) {
                matches += 1;
            } else if (first_diff == null) {
                first_diff = @intCast(i);
            }
        }
        const tps0 = if (st0.decode_ms > 0.0) @as(f64, @floatFromInt(st0.generated_tokens -| 1)) * 1000.0 / st0.decode_ms else 0.0;
        const tps1 = if (st1.decode_ms > 0.0) @as(f64, @floatFromInt(st1.generated_tokens -| 1)) * 1000.0 / st1.decode_ms else 0.0;
        const al = if (st1.spec_steps > 0) @as(f64, @floatFromInt(st1.generated_tokens -| 1)) / @as(f64, @floatFromInt(st1.spec_steps)) else 1.0;

        tiger.print_stdout(
            "[dflashcheck] parity={d}/{d} (first_diff={?}) | mtp=0: {d:.2} tok/s | mtp=15: {d:.2} tok/s (AL={d:.2}, speedup={d:.2}x)\n",
            .{ matches, n_cmp, first_diff, tps0, tps1, al, if (tps0 > 0.0) tps1 / tps0 else 0.0 },
        );
    }

    /// Profiles single-step GPU latency across B=1, B=4, B=8, B=16 (WMMA), B=64 (WMMA), DFlash-2, AND per-op breakdown!
    pub fn profile_stages(self: *MuseEngine, prompt_ids: []const i32) void {
        _ = self.prefill(prompt_ids);

        const cmds = [_]struct { name: []const u8, cmd: vk.VkCommandBuffer, B: u32 }{
            .{ .name = "target B=1  (GEMV)", .cmd = self.cmd_b1, .B = 1 },
            .{ .name = "target B=4  (GEMV)", .cmd = self.cmd_b4, .B = 4 },
            .{ .name = "target B=8  (GEMV)", .cmd = self.cmd_b8, .B = 8 },
            .{ .name = "target B=16 (WMMA)", .cmd = self.cmd_b16, .B = 16 },
            .{ .name = "target B=64 (WMMA)", .cmd = self.cmd_b64, .B = 64 },
        };

        tiger.print_stdout("\n=== Muse Glimmer 1.5 GPU Step Profile (pos={d}) ===\n", .{self.pos});
        for (cmds) |item| {
            self.ctrl.pos = self.pos;
            self.ctx.submit_and_wait(item.cmd);
            const t0 = tiger.clock_monotonic_ns();
            const iters: u32 = 10;
            for (0..iters) |_| {
                self.ctrl.pos = self.pos;
                self.ctx.submit_and_wait(item.cmd);
            }
            const ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t0)) / (@as(f64, iters) * 1_000_000.0);
            const eff_tps = @as(f64, @floatFromInt(item.B)) * 1000.0 / ms;
            tiger.print_stdout("  {s}: {d:6.2} ms/step ({d:7.1} tok/s raw)\n", .{ item.name, ms, eff_tps });
        }

        // Per-layer / per-op breakdown on Layer 0 (100% VRAM) vs Layer 51 (spilled) for B=1 and B=16!
        const qpool_ci: vk.VkQueryPoolCreateInfo = .{
            .queryType = vk.VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = 16,
        };
        var qpool: vk.VkQueryPool = vk.VK_NULL_HANDLE;
        tiger.assert_vk(self.ctx.vkCreateQueryPool(self.ctx.device, &qpool_ci, null, &qpool));
        defer self.ctx.vkDestroyQueryPool(self.ctx.device, qpool, null);
        const tcmd = self.ctx.alloc_command_buffer();
        const tcmds = [_]vk.VkCommandBuffer{tcmd};
        defer self.ctx.vkFreeCommandBuffers(self.ctx.device, self.ctx.cmd_pool, 1, &tcmds);

        const test_Bs = [_]u32{ 1, 16 };
        const test_Ls = [_]u32{ 0, 51 };
        const bi: vk.VkCommandBufferBeginInfo = .{};
        const d_pos = self.ctrl_buf.address + @offsetOf(MuseControl, "pos");
        for (test_Bs) |tb| {
            for (test_Ls) |tl| {
                const lw = &self.weights.layers[tl];
                tiger.assert_vk(self.ctx.vkResetCommandBuffer(tcmd, 0));
                tiger.assert_vk(self.ctx.vkBeginCommandBuffer(tcmd, &bi));
                self.ctx.vkCmdResetQueryPool(tcmd, qpool, 0, 12);
                self.ctx.vkCmdWriteTimestamp(tcmd, vk.VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
                self.emit_linear(tcmd, &lw.qkvg, self.norm_h, self.qkvg_buf, tb);
                self.ctx.cmd_compute_barrier(tcmd);
                self.ctx.vkCmdWriteTimestamp(tcmd, vk.VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);

                self.emit_linear(tcmd, &lw.o_proj, self.attn_gated_h, self.sub_out, tb);
                self.ctx.cmd_compute_barrier(tcmd);
                self.ctx.vkCmdWriteTimestamp(tcmd, vk.VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 2);

                self.emit_linear(tcmd, &lw.mlp_gu, self.norm_h, self.mlp_gu, tb);
                self.ctx.cmd_compute_barrier(tcmd);
                self.ctx.vkCmdWriteTimestamp(tcmd, vk.VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 3);

                self.emit_linear(tcmd, &lw.mlp_down, self.act_h, self.sub_out, tb);
                self.ctx.cmd_compute_barrier(tcmd);
                self.ctx.vkCmdWriteTimestamp(tcmd, vk.VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 4);

                const k_dst: u64 = if (lw.is_global) self.global_chunk_tbl_addr[mc.global_slot_of_layer(tl)] else self.swa_k[mc.swa_slot_of_layer(tl)];
                const v_dst: u64 = if (lw.is_global) 0 else self.swa_v[mc.swa_slot_of_layer(tl)];
                self.dispatch(tcmd, self.pipe_attn, MuseAttnPC{
                    .q_addr = self.q_buf, .k_or_tbl_addr = k_dst, .v_ring_addr = v_dst,
                    .split_buf_addr = self.split_buf, .qkvg_addr = self.qkvg_buf, .out_h_addr = self.attn_gated_h,
                    .d_pos_addr = d_pos, .B = tb, .n_splits = 4, .is_global = if (lw.is_global) 1 else 0, .stage = 0,
                }, mc.kv_head_count, 2 * ((tb + 7) / 8), 4);
                self.ctx.cmd_compute_barrier(tcmd);
                self.ctx.vkCmdWriteTimestamp(tcmd, vk.VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 5);

                tiger.assert_vk(self.ctx.vkEndCommandBuffer(tcmd));
                self.ctx.submit_and_wait(tcmd); // warmup
                self.ctx.submit_and_wait(tcmd);
                var ts: [6]u64 = @splat(0);
                tiger.assert_vk(self.ctx.vkGetQueryPoolResults(self.ctx.device, qpool, 0, 6, @sizeOf(@TypeOf(ts)), &ts, @sizeOf(u64), vk.VK_QUERY_RESULT_64_BIT | vk.VK_QUERY_RESULT_WAIT_BIT));
                const ns = @as(f64, self.ctx.timestamp_period_ns);
                const t_qkvg = @as(f64, @floatFromInt(ts[1] - ts[0])) * ns / 1e6;
                const t_o = @as(f64, @floatFromInt(ts[2] - ts[1])) * ns / 1e6;
                const t_gu = @as(f64, @floatFromInt(ts[3] - ts[2])) * ns / 1e6;
                const t_dn = @as(f64, @floatFromInt(ts[4] - ts[3])) * ns / 1e6;
                const t_at = @as(f64, @floatFromInt(ts[5] - ts[4])) * ns / 1e6;
                const sum_lin = t_qkvg + t_o + t_gu + t_dn;
                tiger.print_stdout("  [L{d:2} B={d:2}] qkvg={d:.3}ms o={d:.3}ms mlp_gu={d:.3}ms mlp_dn={d:.3}ms (lin={d:.3}ms -> 52L={d:.1}ms, {d:.0} GB/s) attn={d:.3}ms\n", .{
                    tl, tb, t_qkvg, t_o, t_gu, t_dn, sum_lin, sum_lin * 52.0, 0.2535 / (sum_lin / 1000.0), t_at,
                });
            }
        }

        if (self.dflash) |df| {
            var tmp: [mc.dflash_block_size]i32 = undefined;
            const test_positions = [_]i32{ self.pos, 4096 };
            for (test_positions) |tp| {
                df.draft_block(tp, prompt_ids[prompt_ids.len - 1], mc.dflash_draft_tokens, 0.0, 0, &tmp);
                const t0 = tiger.clock_monotonic_ns();
                const iters: u32 = 10;
                for (0..iters) |_| {
                    df.draft_block(tp, prompt_ids[prompt_ids.len - 1], mc.dflash_draft_tokens, 0.0, 0, &tmp);
                }
                const ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t0)) / (@as(f64, iters) * 1_000_000.0);
                const t_gpu0 = tiger.clock_monotonic_ns();
                for (0..iters) |_| {
                    self.ctx.submit_and_wait(df.cmd_draft);
                }
                const gpu_ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t_gpu0)) / (@as(f64, iters) * 1_000_000.0);
                tiger.print_stdout("  dflash2 B=16 draft (pos={d:4}): {d:6.2} ms/draft (GPU={d:.2} ms, CPU sel={d:.2} ms)\n", .{ tp, ms, gpu_ms, ms - gpu_ms });
            }
            self.ctrl.ctx_pos = self.pos;
            self.ctrl.ctx_count = 4;
            self.ctx.submit_and_wait(self.cmd_ctx_b16);
            const tc0 = tiger.clock_monotonic_ns();
            for (0..10) |_| self.ctx.submit_and_wait(self.cmd_ctx_b16);
            const ctx16_ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - tc0)) / 10_000_000.0;
            self.ctx.submit_and_wait(self.cmd_ctx_b4);
            const tc4 = tiger.clock_monotonic_ns();
            for (0..10) |_| self.ctx.submit_and_wait(self.cmd_ctx_b4);
            const ctx4_ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - tc4)) / 10_000_000.0;
            tiger.print_stdout("  dflash2 push_ctx (WMMA B=16): {d:6.2} ms vs old GEMV B=4: {d:6.2} ms ({d:.2}x faster)\n", .{
                ctx16_ms, ctx4_ms, if (ctx16_ms > 0.0) ctx4_ms / ctx16_ms else 0.0,
            });
        }
    }

    /// Sweeps decode latency across long-context positions up to ctx_len (e.g. 256K!).
    pub fn bench_longctx(self: *MuseEngine) void {
        tiger.print_stdout("\n=== Muse Glimmer 1.5 Long-Context Latency Sweep (ctx={d}, VRAM chunks={d}/{d}) ===\n", .{
            self.ctx_len, self.vram_chunks, self.n_chunks,
        });
        const targets = [_]u32{ 1024, 16384, 32768, 65536, 131072, 196608, 260000 };
        for (targets) |pos_t| {
            if (pos_t + 32 >= self.ctx_len) continue;
            self.ctrl.pos = @intCast(pos_t);
            self.ctrl.tokens[0] = 100;
            self.ctx.submit_and_wait(self.cmd_b1);
            const t0 = tiger.clock_monotonic_ns();
            const iters: u32 = 8;
            for (0..iters) |_| {
                self.ctrl.pos = @intCast(pos_t);
                self.ctx.submit_and_wait(self.cmd_b1);
            }
            const ms1 = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t0)) / (@as(f64, iters) * 1_000_000.0);

            self.ctrl.pos = @intCast(pos_t);
            self.ctx.submit_and_wait(self.cmd_b16);
            const t1 = tiger.clock_monotonic_ns();
            for (0..iters) |_| {
                self.ctrl.pos = @intCast(pos_t);
                self.ctx.submit_and_wait(self.cmd_b16);
            }
            const ms16 = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t1)) / (@as(f64, iters) * 1_000_000.0);

            tiger.print_stdout("  pos={d:7}: B=1 {d:6.2} ms ({d:5.1} tok/s) | B=16 WMMA {d:6.2} ms (est. {d:5.1} tok/s @ AL=3.5)\n", .{
                pos_t, ms1, 1000.0 / ms1, ms16, 3.5 * 1000.0 / (ms16 + 6.0),
            });
        }
    }
};
