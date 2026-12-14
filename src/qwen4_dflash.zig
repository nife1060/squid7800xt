// TigerStyle Qwen4-35B-A3B DFlash2 Block-Diffusion Drafter (RadixArk/Qwen4-35B-A3B-Dflash2).
// - 5 causal GQA layers (hidden=2048, intermediate=6144, 16 Q / 2 KV, head_dim=128, window=2048)
// - Block-local dynamic grouped causal convolutions (k=2, group_size=16, block_size=8)
// - Bilinear Candidate Path Selector (rank=256, top_k=16) with zero-copy mmap'd BF16 codebooks
// - Target feature fusion from layers [19, 23, 27, 31, 35] -> fc [2048, 10240] -> hidden_norm

const std = @import("std");
const kernels = @import("kernels.zig");
const q4c = @import("qwen4_constants.zig");
const safetensors = @import("safetensors.zig");
const tiger = @import("tiger.zig");
const vk = @import("vulkan.zig");
const vram_arena = @import("vram_arena.zig");
const weights_mod = @import("weights.zig");

const LinearWeight = weights_mod.LinearWeight;
const spv_pack_bf16 align(4) = @embedFile("spv_pack_bf16_nvfp4");
const spv_qwen4_dflash align(4) = @embedFile("spv_qwen4_dflash");
const spv_qwen4_dflash_lm_top16 align(4) = @embedFile("spv_qwen4_dflash_lm_top16");

const PackBf16PC = extern struct {
    src_addr: u64,
    dst_w_addr: u64,
    dst_s_addr: u64,
    amax_addr: u64,
    total_elems: u32,
    mode: u32,
};

pub const Q4DFlashPC = extern struct {
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    a6: u64,
    p0: u32,
    p1: u32,
    mode: u32,
};

pub const Q4DFlashLmTop16PC = extern struct {
    w_addr: u64,
    s_addr: u64,
    x_h_addr: u64,
    blk_val_addr: u64,
    blk_idx_addr: u64,
    out_val_addr: u64,
    out_idx_addr: u64,
    V: u32,
    stage: u32,
};

pub const DFlashLayerWeights = struct {
    input_ln: u64 = 0, // [2048] F32
    post_attn_ln: u64 = 0, // [2048] F32
    attn_conv_base: u64 = 0, // [2, 2, 2048] F32
    attn_conv_proj: LinearWeight = .{}, // [512, 2048] NVFP4
    q_proj: LinearWeight = .{}, // [2048, 2048] NVFP4
    k_proj: LinearWeight = .{}, // [256, 2048] NVFP4
    v_proj: LinearWeight = .{}, // [256, 2048] NVFP4
    o_proj: LinearWeight = .{}, // [2048, 2048] NVFP4
    q_norm: u64 = 0, // [128] F32
    k_norm: u64 = 0, // [128] F32
    mlp_conv_base: u64 = 0, // [2, 2, 2048] F32
    mlp_conv_proj: LinearWeight = .{}, // [512, 2048] NVFP4
    gate_proj: LinearWeight = .{}, // [6144, 2048] NVFP4
    up_proj: LinearWeight = .{}, // [6144, 2048] NVFP4
    down_proj: LinearWeight = .{}, // [2048, 6144] NVFP4
};

pub const DFlashControl = extern struct {
    ctx_pos: i32 = 0, // starting position for target context KV append
    ctx_count: i32 = 0, // 1..64 tokens to append to draft KV
    anchor_pos: i32 = 0, // position of slot 0 (anchor token) in draft block
    pad0: i32 = 0,
    draft_tokens: [8]i32 = @splat(q4c.dflash_mask_token_id),
    cand_ids: [7][q4c.dflash_selector_top_k]i32 = @splat(@splat(0)),
    cand_vals: [7][q4c.dflash_selector_top_k]f32 = @splat(@splat(0.0)),
    h_proj: [7][q4c.dflash_selector_rank]f32 = @splat(@splat(0.0)),
};

pub const DFlash2 = struct {
    loaded: bool = false,
    ctx: *const vk.Context = undefined,
    sf: safetensors.SafetensorsFile = .{}, // kept mmap'd for zero-copy BF16 codebooks!
    arena: vram_arena.VRAMArena = .{},

    // Weights in VRAM (~152 MiB)
    fc: LinearWeight = .{}, // [2048, 10240] NVFP4
    hidden_norm: u64 = 0, // [2048] F32
    norm: u64 = 0, // [2048] F32
    sel_hproj: LinearWeight = .{}, // [256, 2048] BF16 (exact)
    layers: [q4c.dflash_layer_count]DFlashLayerWeights = @splat(.{}),

    // Zero-copy mmap'd BF16 codebooks on host (254.3 MB on disk, ~60 KB/step read!)
    pred_cb: [*]const u16 = undefined, // [248320, 256] BF16
    succ_cb: [*]const u16 = undefined, // [248320, 256] BF16

    // Runtime VRAM buffers (~16 MiB: dedicated 10 MiB BF16 draft KV + ~6 MiB scratch)
    kv_buf: vk.GpuBuffer = .{}, // contiguous [5, 2, 2, 2048, 128] BF16 (10 MiB) for 1-shot prefix checkpointing
    k_cache: [q4c.dflash_layer_count]u64 = @splat(0), // [2, 2048, 128] BF16
    v_cache: [q4c.dflash_layer_count]u64 = @splat(0), // [2, 2048, 128] BF16

    ctx_fc_out: u64 = 0, // [64, 2048] F32
    ctx_norm_h: u64 = 0, // [64, 2048] F16
    ctx_k_tmp: u64 = 0, // [64, 256] F32
    ctx_v_tmp: u64 = 0, // [64, 256] F32

    draft_x: u64 = 0, // [8, 2048] F32
    draft_u_f: u64 = 0, // [8, 2048] F32
    draft_u_h: u64 = 0, // [8, 2048] F16
    draft_delta: u64 = 0, // [8, 512] F32
    draft_conv_h: u64 = 0, // [8, 2048] F16
    draft_q_raw: u64 = 0, // [8, 2048] F32
    draft_k_raw: u64 = 0, // [8, 256] F32
    draft_v_blk: u64 = 0, // [8, 256] F32
    draft_q: u64 = 0, // [8, 16, 128] F32
    draft_k_blk: u64 = 0, // [8, 2, 128] F32
    draft_split_buf: u64 = 0, // [8, 16, 8, 132] F32 (528 KiB Split-K partials inside existing slab)
    draft_attn_h: u64 = 0, // [8, 2048] F16
    draft_sub_out: u64 = 0, // [8, 2048] F32
    draft_gate: u64 = 0, // [8, 6144] F32
    draft_up: u64 = 0, // [8, 6144] F32
    draft_act_h: u64 = 0, // [8, 6144] F16
    lm_blk_val: u64 = 0, // [7, 512, 16] F32
    lm_blk_idx: u64 = 0, // [7, 512, 16] I32

    // Coherent host-visible control & selector handoff
    ctrl_buf: vk.GpuBuffer = .{},
    ctrl: *DFlashControl = undefined,

    // Pipelines
    pipe_ops: kernels.PipePair = .{},
    pipe_lm_top16: kernels.PipePair = .{},

    // Pre-recorded command buffers
    cmd_ctx_b1: vk.VkCommandBuffer = null,
    cmd_ctx_b8: vk.VkCommandBuffer = null,
    cmd_ctx_b64: vk.VkCommandBuffer = null,
    cmd_draft: vk.VkCommandBuffer = null,

    // Configurable knobs (empirically verified against RadixArk/Qwen4-35B-A3B-Dflash2:
    // tapping layers [20,24,28,32,36] attn_hc sub_in_h = zero extra compute!)
    is_causal: bool = true,
    use_selector: bool = true,
    debug_selector: bool = false,
    tap_mode: u32 = 2, // 2 = sub_in_h of next layer's attn_hc
    tap_after_layer: bool = true,

    pub fn estimate_vram_bytes() u64 {
        return 192 * 1024 * 1024;
    }

    /// Probes default sibling directory `<parent>/qwen4-35b-a3b-dflash2` or explicit path.
    pub fn resolve_draft_path(model_dir: []const u8, explicit_dir: []const u8, out_buf: *[512]u8) ?[]const u8 {
        if (explicit_dir.len > 0) {
            const p = std.fmt.bufPrint(out_buf, "{s}/model.safetensors", .{explicit_dir}) catch return null;
            if (file_exists(p)) return explicit_dir;
            return null;
        }
        // Check sibling `models/qwen4-35b-a3b-dflash2`
        const fallback = "models/qwen4-35b-a3b-dflash2";
        const p0 = std.fmt.bufPrint(out_buf, "{s}/model.safetensors", .{fallback}) catch return null;
        if (file_exists(p0)) return fallback;
        // Also check relative to model_dir parent
        if (std.mem.lastIndexOfAny(u8, model_dir, "/\\")) |sep| {
            const parent = model_dir[0..sep];
            const cand = std.fmt.bufPrint(out_buf, "{s}/qwen4-35b-a3b-dflash2/model.safetensors", .{parent}) catch return null;
            if (file_exists(cand)) {
                return std.fmt.bufPrint(out_buf, "{s}/qwen4-35b-a3b-dflash2", .{parent}) catch return null;
            }
        }
        return null;
    }

    fn file_exists(path: []const u8) bool {
        var zbuf: [600]u8 = undefined;
        const pz = tiger.format_path_z(&zbuf, path, "");
        const fh = tiger.CreateFileA(pz, tiger.GENERIC_READ, tiger.FILE_SHARE_READ, null, tiger.OPEN_EXISTING, tiger.FILE_ATTRIBUTE_NORMAL, null);
        if (fh == null or fh == tiger.INVALID_HANDLE_VALUE) return false;
        _ = tiger.CloseHandle(fh);
        return true;
    }

    pub fn load(
        self: *DFlash2,
        ctx: *const vk.Context,
        draft_dir: []const u8,
    ) bool {
        const t0 = tiger.clock_monotonic_ns();
        self.ctx = ctx;

        var path_buf: [600]u8 = undefined;
        const st_path_z = tiger.format_path_z(&path_buf, draft_dir, "/model.safetensors");
        if (!self.sf.open_file(st_path_z)) {
            tiger.print_stderr("[dflash2] Failed to open {s}\n", .{std.mem.span(st_path_z)});
            return false;
        }

        // Verify zero-copy BF16 codebooks in mmap'd safetensors
        const pred_info = self.sf.lookup("candidate_selector.predecessor_codebook");
        const succ_info = self.sf.lookup("candidate_selector.successor_codebook");
        const cb_bytes: u64 = @as(u64, q4c.vocab_size) * q4c.dflash_selector_rank * 2;
        tiger.assert(pred_info.byte_length == cb_bytes and succ_info.byte_length == cb_bytes);
        self.pred_cb = @ptrCast(@alignCast(self.sf.data_slice(pred_info).ptr));
        self.succ_cb = @ptrCast(@alignCast(self.sf.data_slice(succ_info).ptr));

        // Allocate VRAM arena for DFlash2 weights + KV + scratch (~168 MiB actual)
        self.arena = vram_arena.VRAMArena.init(ctx, ctx.mem_type_vram_only, false);
        self.arena.slab_size_max = 184 * 1024 * 1024;

        // GPU packer for BF16 -> NVFP4
        const pk_layout = ctx.create_pipeline_layout(@sizeOf(PackBf16PC));
        const pk_pipe = ctx.create_compute_pipeline(pk_layout, spv_pack_bf16, 64);
        var stage = ctx.create_host_buffer(64 * 1024 * 1024, false, true);
        var amax_buf = ctx.create_host_buffer(256, true, true);
        defer {
            ctx.vkDestroyPipeline(ctx.device, pk_pipe, null);
            ctx.vkDestroyPipelineLayout(ctx.device, pk_layout, null);
            ctx.destroy_buffer(&stage);
            ctx.destroy_buffer(&amax_buf);
        }

        self.fc = self.pack_nvfp4(pk_layout, pk_pipe, &stage, &amax_buf, "fc.weight", q4c.hidden_dim, 5 * q4c.hidden_dim);
        self.hidden_norm = self.upload_f32(&stage, "hidden_norm.weight", q4c.hidden_dim);
        self.norm = self.upload_f32(&stage, "norm.weight", q4c.hidden_dim);
        self.sel_hproj = self.upload_bf16(&stage, "candidate_selector.hidden_projection.weight", q4c.dflash_selector_rank, q4c.hidden_dim);

        var nbuf: [160]u8 = undefined;
        var l: u32 = 0;
        while (l < q4c.dflash_layer_count) : (l += 1) {
            const lw = &self.layers[l];
            lw.input_ln = self.upload_f32(&stage, std.fmt.bufPrint(&nbuf, "layers.{d}.input_layernorm.weight", .{l}) catch unreachable, q4c.hidden_dim);
            lw.post_attn_ln = self.upload_f32(&stage, std.fmt.bufPrint(&nbuf, "layers.{d}.post_attention_layernorm.weight", .{l}) catch unreachable, q4c.hidden_dim);
            lw.attn_conv_base = self.upload_f32(&stage, std.fmt.bufPrint(&nbuf, "layers.{d}.attention_conv.base_kernel", .{l}) catch unreachable, 4 * q4c.hidden_dim);
            lw.attn_conv_proj = self.pack_nvfp4(pk_layout, pk_pipe, &stage, &amax_buf, std.fmt.bufPrint(&nbuf, "layers.{d}.attention_conv.kernel_projection.weight", .{l}) catch unreachable, 512, q4c.hidden_dim);
            lw.q_proj = self.pack_nvfp4(pk_layout, pk_pipe, &stage, &amax_buf, std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_proj.weight", .{l}) catch unreachable, q4c.hidden_dim, q4c.hidden_dim);
            lw.k_proj = self.pack_nvfp4(pk_layout, pk_pipe, &stage, &amax_buf, std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.k_proj.weight", .{l}) catch unreachable, 256, q4c.hidden_dim);
            lw.v_proj = self.pack_nvfp4(pk_layout, pk_pipe, &stage, &amax_buf, std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.v_proj.weight", .{l}) catch unreachable, 256, q4c.hidden_dim);
            lw.o_proj = self.pack_nvfp4(pk_layout, pk_pipe, &stage, &amax_buf, std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.o_proj.weight", .{l}) catch unreachable, q4c.hidden_dim, q4c.hidden_dim);
            lw.q_norm = self.upload_f32(&stage, std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_norm.weight", .{l}) catch unreachable, q4c.dflash_head_dim);
            lw.k_norm = self.upload_f32(&stage, std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.k_norm.weight", .{l}) catch unreachable, q4c.dflash_head_dim);
            lw.mlp_conv_base = self.upload_f32(&stage, std.fmt.bufPrint(&nbuf, "layers.{d}.mlp_conv.base_kernel", .{l}) catch unreachable, 4 * q4c.hidden_dim);
            lw.mlp_conv_proj = self.pack_nvfp4(pk_layout, pk_pipe, &stage, &amax_buf, std.fmt.bufPrint(&nbuf, "layers.{d}.mlp_conv.kernel_projection.weight", .{l}) catch unreachable, 512, q4c.hidden_dim);
            lw.gate_proj = self.pack_nvfp4(pk_layout, pk_pipe, &stage, &amax_buf, std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.gate_proj.weight", .{l}) catch unreachable, q4c.dflash_intermediate_dim, q4c.hidden_dim);
            lw.up_proj = self.pack_nvfp4(pk_layout, pk_pipe, &stage, &amax_buf, std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.up_proj.weight", .{l}) catch unreachable, q4c.dflash_intermediate_dim, q4c.hidden_dim);
            lw.down_proj = self.pack_nvfp4(pk_layout, pk_pipe, &stage, &amax_buf, std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.down_proj.weight", .{l}) catch unreachable, q4c.hidden_dim, q4c.dflash_intermediate_dim);
        }

        // Allocate contiguous runtime draft KV cache (10 MiB BF16) + scratch buffers (~6 MiB)
        const kv_bytes: u64 = @as(u64, q4c.dflash_kv_head_count) * q4c.dflash_sliding_window * q4c.dflash_head_dim * 2;
        self.kv_buf = ctx.create_buffer(@as(u64, q4c.dflash_layer_count) * 2 * kv_bytes, ctx.mem_type_vram_only, false);
        for (0..q4c.dflash_layer_count) |dl| {
            self.k_cache[dl] = self.kv_buf.address + @as(u64, dl) * 2 * kv_bytes;
            self.v_cache[dl] = self.kv_buf.address + (@as(u64, dl) * 2 + 1) * kv_bytes;
        }

        self.ctx_fc_out = self.arena.alloc_addr(64 * q4c.hidden_dim * 4);
        self.ctx_norm_h = self.arena.alloc_addr(64 * q4c.hidden_dim * 2);
        self.ctx_k_tmp = self.arena.alloc_addr(64 * 256 * 4);
        self.ctx_v_tmp = self.arena.alloc_addr(64 * 256 * 4);

        const B: u64 = q4c.dflash_block_size;
        self.draft_x = self.arena.alloc_addr(B * q4c.hidden_dim * 4);
        self.draft_u_f = self.arena.alloc_addr(B * q4c.hidden_dim * 4);
        self.draft_u_h = self.arena.alloc_addr(B * q4c.hidden_dim * 2);
        self.draft_delta = self.arena.alloc_addr(B * 512 * 4);
        self.draft_conv_h = self.arena.alloc_addr(B * q4c.hidden_dim * 2);
        self.draft_q_raw = self.arena.alloc_addr(B * q4c.hidden_dim * 4);
        self.draft_k_raw = self.arena.alloc_addr(B * 256 * 4);
        self.draft_v_blk = self.arena.alloc_addr(B * 256 * 4);
        self.draft_q = self.arena.alloc_addr(B * q4c.hidden_dim * 4);
        self.draft_k_blk = self.arena.alloc_addr(B * 256 * 4);
        self.draft_split_buf = self.arena.alloc_addr(B * q4c.dflash_head_count * 8 * 132 * 4);
        self.draft_attn_h = self.arena.alloc_addr(B * q4c.hidden_dim * 2);
        self.draft_sub_out = self.arena.alloc_addr(B * q4c.hidden_dim * 4);
        self.draft_gate = self.arena.alloc_addr(B * q4c.dflash_intermediate_dim * 4);
        self.draft_up = self.arena.alloc_addr(B * q4c.dflash_intermediate_dim * 4);
        self.draft_act_h = self.arena.alloc_addr(B * q4c.dflash_intermediate_dim * 2);
        self.lm_blk_val = self.arena.alloc_addr(7 * 512 * q4c.dflash_selector_top_k * 4);
        self.lm_blk_idx = self.arena.alloc_addr(7 * 512 * q4c.dflash_selector_top_k * 4);

        self.ctrl_buf = ctx.create_host_buffer(@sizeOf(DFlashControl), true, true);
        self.ctrl = @ptrCast(@alignCast(self.ctrl_buf.mapped.?));
        self.ctrl.* = .{};

        self.pipe_ops = kernels.PipePair.create(ctx, @sizeOf(Q4DFlashPC), spv_qwen4_dflash, 64);
        self.pipe_lm_top16 = kernels.PipePair.create(ctx, @sizeOf(Q4DFlashLmTop16PC), spv_qwen4_dflash_lm_top16, 64);

        self.loaded = true;
        const dt_ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t0)) / 1_000_000.0;
        tiger.print_stdout("[dflash2] Loaded in {d:.0}ms | VRAM={d:.1} MiB (5L NVFP4 + 10 MiB BF16 KV) | Codebooks=242.5 MiB mmap\n", .{
            dt_ms,
            @as(f64, @floatFromInt(self.arena.total_reserved_bytes + self.kv_buf.size)) / (1024.0 * 1024.0),
        });
        return true;
    }

    pub fn deinit(self: *DFlash2) void {
        if (!self.loaded) return;
        self.pipe_ops.destroy(self.ctx);
        self.pipe_lm_top16.destroy(self.ctx);
        self.ctx.destroy_buffer(&self.kv_buf);
        self.ctx.destroy_buffer(&self.ctrl_buf);
        self.arena.deinit();
        self.sf.close_file();
        self.* = .{};
    }

    inline fn dispatch(self: *const DFlash2, cmd: vk.VkCommandBuffer, pair: kernels.PipePair, pc: anytype, gx: u32, gy: u32, gz: u32) void {
        self.ctx.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pair.pipe);
        self.ctx.vkCmdPushConstants(cmd, pair.layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, @sizeOf(@TypeOf(pc)), &pc);
        self.ctx.vkCmdDispatch(cmd, gx, gy, gz);
    }

    pub fn record_commands(
        self: *DFlash2,
        linear: *const kernels.SpecPipeSet,
        linear_bf16: kernels.PipePair,
        linear_wmma: kernels.PipePair,
        target_embed_addr: u64,
        target_lm_head: *const LinearWeight,
        aux_h_addr: u64,
        d_ctx_pos_addr: u64,
        d_ctx_count_addr: u64,
    ) void {
        tiger.assert(self.loaded);
        if (self.cmd_ctx_b1 == null) self.cmd_ctx_b1 = self.ctx.alloc_command_buffer();
        if (self.cmd_ctx_b8 == null) self.cmd_ctx_b8 = self.ctx.alloc_command_buffer();
        if (self.cmd_draft == null) self.cmd_draft = self.ctx.alloc_command_buffer();

        self.record_ctx_append(self.cmd_ctx_b1, 1, linear, linear_wmma, aux_h_addr, d_ctx_pos_addr, 0);
        self.record_ctx_append(self.cmd_ctx_b8, 8, linear, linear_wmma, aux_h_addr, d_ctx_pos_addr, d_ctx_count_addr);
        if (linear_wmma.pipe != vk.VK_NULL_HANDLE) {
            if (self.cmd_ctx_b64 == null) self.cmd_ctx_b64 = self.ctx.alloc_command_buffer();
            self.record_ctx_append(self.cmd_ctx_b64, 64, linear, linear_wmma, aux_h_addr, d_ctx_pos_addr, 0);
        }
        self.record_draft_b8(self.cmd_draft, linear, linear_bf16, target_embed_addr, target_lm_head);
    }

    fn cmd_lin(self: *const DFlash2, cmd: vk.VkCommandBuffer, linear: *const kernels.SpecPipeSet, linear_wmma: kernels.PipePair, lw: *const LinearWeight, x_h: u64, y: u64, B: u32) void {
        if (B == 64) {
            const pc: kernels.LinearWmmaPC = .{
                .w_addr = lw.data,
                .s_addr = lw.scales,
                .x_h_addr = x_h,
                .y_addr = y,
                .N = lw.rows,
                .K = lw.cols,
                .global_scale = lw.global_scale,
                .add_residual = 0,
            };
            self.dispatch(cmd, linear_wmma, pc, (lw.rows + 63) / 64, 1, 1);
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
            .add_residual = 0,
        };
        self.dispatch(cmd, linear.pair(B), pc, (lw.rows + 15) / 16, 1, 1);
    }

    fn record_ctx_append(
        self: *const DFlash2,
        cmd: vk.VkCommandBuffer,
        B: u32,
        linear: *const kernels.SpecPipeSet,
        linear_wmma: kernels.PipePair,
        aux_h_addr: u64,
        d_pos_addr: u64,
        d_count_addr: u64,
    ) void {
        const bi: vk.VkCommandBufferBeginInfo = .{};
        tiger.assert_vk(self.ctx.vkResetCommandBuffer(cmd, 0));
        tiger.assert_vk(self.ctx.vkBeginCommandBuffer(cmd, &bi));
        self.emit_ctx_append(cmd, B, linear, linear_wmma, aux_h_addr, d_pos_addr, d_count_addr);
        tiger.assert_vk(self.ctx.vkEndCommandBuffer(cmd));
    }

    /// Emits target-context projection (fc -> hidden_norm -> 5x k_proj/v_proj -> KV ring store) into `cmd`.
    pub fn emit_ctx_append(
        self: *const DFlash2,
        cmd: vk.VkCommandBuffer,
        B: u32,
        linear: *const kernels.SpecPipeSet,
        linear_wmma: kernels.PipePair,
        aux_h_addr: u64,
        d_pos_addr: u64,
        d_count_addr: u64,
    ) void {
        // 1. fc [2048, 10240]: aux_h[B, 10240] F16 -> ctx_fc_out[B, 2048] F32
        self.cmd_lin(cmd, linear, linear_wmma, &self.fc, aux_h_addr, self.ctx_fc_out, B);
        self.ctx.cmd_compute_barrier(cmd);

        // 2. hidden_norm (plain RMSNorm) -> ctx_norm_h[B, 2048] F16
        self.dispatch(cmd, self.pipe_ops, Q4DFlashPC{
            .a0 = self.ctx_fc_out,
            .a1 = self.hidden_norm,
            .a2 = self.ctx_norm_h,
            .a3 = 0,
            .a4 = d_count_addr,
            .a5 = 0,
            .a6 = 0,
            .p0 = B,
            .p1 = 0,
            .mode = 0,
        }, B, 1, 1);
        self.ctx.cmd_compute_barrier(cmd);

        // 3. For each of the 5 draft layers: k_proj + v_proj -> k_norm + full RoPE + store BF16 KV ring!
        for (0..q4c.dflash_layer_count) |dl| {
            const lw = &self.layers[dl];
            self.cmd_lin(cmd, linear, linear_wmma, &lw.k_proj, self.ctx_norm_h, self.ctx_k_tmp, B);
            self.cmd_lin(cmd, linear, linear_wmma, &lw.v_proj, self.ctx_norm_h, self.ctx_v_tmp, B);
            self.ctx.cmd_compute_barrier(cmd);

            self.dispatch(cmd, self.pipe_ops, Q4DFlashPC{
                .a0 = self.ctx_k_tmp,
                .a1 = self.ctx_v_tmp,
                .a2 = lw.k_norm,
                .a3 = self.k_cache[dl],
                .a4 = self.v_cache[dl],
                .a5 = d_pos_addr,
                .a6 = d_count_addr,
                .p0 = B,
                .p1 = 0,
                .mode = 2,
            }, q4c.dflash_kv_head_count, B, 1);
            self.ctx.cmd_compute_barrier(cmd);
        }
    }

    fn record_draft_b8(
        self: *const DFlash2,
        cmd: vk.VkCommandBuffer,
        linear: *const kernels.SpecPipeSet,
        linear_bf16: kernels.PipePair,
        target_embed_addr: u64,
        target_lm_head: *const LinearWeight,
    ) void {
        const bi: vk.VkCommandBufferBeginInfo = .{};
        tiger.assert_vk(self.ctx.vkResetCommandBuffer(cmd, 0));
        tiger.assert_vk(self.ctx.vkBeginCommandBuffer(cmd, &bi));

        const d_anchor_pos = self.ctrl_buf.address + @offsetOf(DFlashControl, "anchor_pos");
        const d_draft_toks = self.ctrl_buf.address + @offsetOf(DFlashControl, "draft_tokens");
        const d_cand_ids = self.ctrl_buf.address + @offsetOf(DFlashControl, "cand_ids");
        const d_cand_vals = self.ctrl_buf.address + @offsetOf(DFlashControl, "cand_vals");
        const d_h_proj = self.ctrl_buf.address + @offsetOf(DFlashControl, "h_proj");
        const B: u32 = q4c.dflash_block_size; // 8

        // 0. Embed lookup for [anchor, MASK x 7] -> draft_x [8, 2048] F32
        self.dispatch(cmd, self.pipe_ops, Q4DFlashPC{
            .a0 = target_embed_addr,
            .a1 = d_draft_toks,
            .a2 = self.draft_x,
            .a3 = 0,
            .a4 = 0,
            .a5 = 0,
            .a6 = 0,
            .p0 = B,
            .p1 = 0,
            .mode = 6,
        }, B, 1, 1);
        self.ctx.cmd_compute_barrier(cmd);

        const dummy_wmma: kernels.PipePair = .{};

        // 1. 5 DFlash2 Decoder Layers
        for (0..q4c.dflash_layer_count) |dl| {
            const lw = &self.layers[dl];

            // ---- Attention Sublayer ----
            // input_layernorm -> draft_u_h (F16) + draft_u_f (F32)
            self.dispatch(cmd, self.pipe_ops, Q4DFlashPC{
                .a0 = self.draft_x,
                .a1 = lw.input_ln,
                .a2 = self.draft_u_h,
                .a3 = self.draft_u_f,
                .a4 = 0,
                .a5 = 0,
                .a6 = 0,
                .p0 = B,
                .p1 = 0,
                .mode = 0,
            }, B, 1, 1);
            self.ctx.cmd_compute_barrier(cmd);

            // attention_conv.kernel_projection(u) -> draft_delta [8, 512] F32
            self.cmd_lin(cmd, linear, dummy_wmma, &lw.attn_conv_proj, self.draft_u_h, self.draft_delta, B);
            self.ctx.cmd_compute_barrier(cmd);

            // attention_conv.prepare (side=0) -> draft_conv_h [8, 2048] F16
            self.dispatch(cmd, self.pipe_ops, Q4DFlashPC{
                .a0 = self.draft_u_f,
                .a1 = self.draft_delta,
                .a2 = lw.attn_conv_base,
                .a3 = self.draft_conv_h,
                .a4 = 0,
                .a5 = 0,
                .a6 = 0,
                .p0 = 0, // side 0
                .p1 = 0,
                .mode = 1,
            }, q4c.hidden_dim / 128, 1, 1);
            self.ctx.cmd_compute_barrier(cmd);

            // Q / K / V projections in parallel
            self.cmd_lin(cmd, linear, dummy_wmma, &lw.q_proj, self.draft_conv_h, self.draft_q_raw, B);
            self.cmd_lin(cmd, linear, dummy_wmma, &lw.k_proj, self.draft_conv_h, self.draft_k_raw, B);
            self.cmd_lin(cmd, linear, dummy_wmma, &lw.v_proj, self.draft_conv_h, self.draft_v_blk, B);
            self.ctx.cmd_compute_barrier(cmd);

            // Q/K norm + full RoPE 128 dims
            self.dispatch(cmd, self.pipe_ops, Q4DFlashPC{
                .a0 = self.draft_q_raw,
                .a1 = self.draft_k_raw,
                .a2 = lw.q_norm,
                .a3 = lw.k_norm,
                .a4 = self.draft_q,
                .a5 = self.draft_k_blk,
                .a6 = d_anchor_pos,
                .p0 = B,
                .p1 = 0,
                .mode = 3,
            }, q4c.dflash_head_count + q4c.dflash_kv_head_count, B, 1);
            self.ctx.cmd_compute_barrier(cmd);

            // 8-way Split-K GQA-4 Shared Sliding-Window Attention (256 WGs, 4-tok LDS tiles) + Merge!
            const df_splits: u32 = 8;
            self.dispatch(cmd, self.pipe_ops, Q4DFlashPC{
                .a0 = self.draft_q,
                .a1 = self.k_cache[dl],
                .a2 = self.v_cache[dl],
                .a3 = self.draft_k_blk,
                .a4 = self.draft_v_blk,
                .a5 = self.draft_split_buf,
                .a6 = d_anchor_pos,
                .p0 = if (self.is_causal) 1 else 0,
                .p1 = df_splits,
                .mode = 4,
            }, q4c.dflash_kv_head_count * 2, B, df_splits);
            self.ctx.cmd_compute_barrier(cmd);

            self.dispatch(cmd, self.pipe_ops, Q4DFlashPC{
                .a0 = self.draft_split_buf,
                .a1 = self.draft_attn_h,
                .a2 = 0,
                .a3 = 0,
                .a4 = 0,
                .a5 = 0,
                .a6 = 0,
                .p0 = df_splits,
                .p1 = 0,
                .mode = 8,
            }, q4c.dflash_head_count, B, 1);
            self.ctx.cmd_compute_barrier(cmd);

            // o_proj -> draft_sub_out [8, 2048] F32
            self.cmd_lin(cmd, linear, dummy_wmma, &lw.o_proj, self.draft_attn_h, self.draft_sub_out, B);
            self.ctx.cmd_compute_barrier(cmd);

            // attention_conv.finish (side=1) + residual add into draft_x!
            self.dispatch(cmd, self.pipe_ops, Q4DFlashPC{
                .a0 = self.draft_sub_out,
                .a1 = self.draft_delta,
                .a2 = lw.attn_conv_base,
                .a3 = self.draft_x,
                .a4 = 0,
                .a5 = 0,
                .a6 = 0,
                .p0 = 1, // side 1 + residual add
                .p1 = 0,
                .mode = 1,
            }, q4c.hidden_dim / 128, 1, 1);
            self.ctx.cmd_compute_barrier(cmd);

            // ---- MLP Sublayer ----
            self.dispatch(cmd, self.pipe_ops, Q4DFlashPC{
                .a0 = self.draft_x,
                .a1 = lw.post_attn_ln,
                .a2 = self.draft_u_h,
                .a3 = self.draft_u_f,
                .a4 = 0,
                .a5 = 0,
                .a6 = 0,
                .p0 = B,
                .p1 = 0,
                .mode = 0,
            }, B, 1, 1);
            self.ctx.cmd_compute_barrier(cmd);

            self.cmd_lin(cmd, linear, dummy_wmma, &lw.mlp_conv_proj, self.draft_u_h, self.draft_delta, B);
            self.ctx.cmd_compute_barrier(cmd);

            self.dispatch(cmd, self.pipe_ops, Q4DFlashPC{
                .a0 = self.draft_u_f,
                .a1 = self.draft_delta,
                .a2 = lw.mlp_conv_base,
                .a3 = self.draft_conv_h,
                .a4 = 0,
                .a5 = 0,
                .a6 = 0,
                .p0 = 0,
                .p1 = 0,
                .mode = 1,
            }, q4c.hidden_dim / 128, 1, 1);
            self.ctx.cmd_compute_barrier(cmd);

            self.cmd_lin(cmd, linear, dummy_wmma, &lw.gate_proj, self.draft_conv_h, self.draft_gate, B);
            self.cmd_lin(cmd, linear, dummy_wmma, &lw.up_proj, self.draft_conv_h, self.draft_up, B);
            self.ctx.cmd_compute_barrier(cmd);

            self.dispatch(cmd, self.pipe_ops, Q4DFlashPC{
                .a0 = self.draft_gate,
                .a1 = self.draft_up,
                .a2 = self.draft_act_h,
                .a3 = 0,
                .a4 = 0,
                .a5 = 0,
                .a6 = 0,
                .p0 = B,
                .p1 = 0,
                .mode = 5,
            }, q4c.dflash_intermediate_dim / 128, B, 1);
            self.ctx.cmd_compute_barrier(cmd);

            self.cmd_lin(cmd, linear, dummy_wmma, &lw.down_proj, self.draft_act_h, self.draft_sub_out, B);
            self.ctx.cmd_compute_barrier(cmd);

            self.dispatch(cmd, self.pipe_ops, Q4DFlashPC{
                .a0 = self.draft_sub_out,
                .a1 = self.draft_delta,
                .a2 = lw.mlp_conv_base,
                .a3 = self.draft_x,
                .a4 = 0,
                .a5 = 0,
                .a6 = 0,
                .p0 = 1,
                .p1 = 0,
                .mode = 1,
            }, q4c.hidden_dim / 128, 1, 1);
            self.ctx.cmd_compute_barrier(cmd);
        }

        // 2. Final RMSNorm -> draft_u_h [8, 2048] F16
        self.dispatch(cmd, self.pipe_ops, Q4DFlashPC{
            .a0 = self.draft_x,
            .a1 = self.norm,
            .a2 = self.draft_u_h,
            .a3 = 0,
            .a4 = 0,
            .a5 = 0,
            .a6 = 0,
            .p0 = B,
            .p1 = 0,
            .mode = 0,
        }, B, 1, 1);
        self.ctx.cmd_compute_barrier(cmd);

        // 3. In parallel:
        //    a) CandidateSelector hidden_projection on slots 1..7 -> ctrl.h_proj [7, 256] F32
        //    b) Target FP8 LM head Top-16 on slots 1..7 (stage 0)
        const slots1_7_h_addr = self.draft_u_h + @as(u64, q4c.hidden_dim) * 2;
        self.dispatch(cmd, linear_bf16, kernels.LinearBf16PC{
            .w_addr = self.sel_hproj.data,
            .x_h_addr = slots1_7_h_addr,
            .y_addr = d_h_proj,
            .rows = q4c.dflash_selector_rank,
            .cols = q4c.hidden_dim,
            .B = 7,
        }, q4c.dflash_selector_rank, 1, 1);

        self.dispatch(cmd, self.pipe_lm_top16, Q4DFlashLmTop16PC{
            .w_addr = target_lm_head.data,
            .s_addr = target_lm_head.scales,
            .x_h_addr = self.draft_u_h,
            .blk_val_addr = self.lm_blk_val,
            .blk_idx_addr = self.lm_blk_idx,
            .out_val_addr = d_cand_vals,
            .out_idx_addr = d_cand_ids,
            .V = q4c.vocab_size,
            .stage = 0,
        }, 512, 1, 1);
        self.ctx.cmd_compute_barrier(cmd);

        // 4. LM head Top-16 stage 1 -> ctrl.cand_ids [7, 16] + ctrl.cand_vals [7, 16]
        self.dispatch(cmd, self.pipe_lm_top16, Q4DFlashLmTop16PC{
            .w_addr = target_lm_head.data,
            .s_addr = target_lm_head.scales,
            .x_h_addr = self.draft_u_h,
            .blk_val_addr = self.lm_blk_val,
            .blk_idx_addr = self.lm_blk_idx,
            .out_val_addr = d_cand_vals,
            .out_idx_addr = d_cand_ids,
            .V = q4c.vocab_size,
            .stage = 1,
        }, 7, 1, 1);

        tiger.assert_vk(self.ctx.vkEndCommandBuffer(cmd));
    }

    /// Exact match to lm_head_argmax.comp gumbel_noise(seed, pos, 0, row) for Coupled Gumbel-Max Speculative Decoding!
    inline fn gumbel_noise_cpu(seed: u32, pos: u32, row: u32) f32 {
        var h: u32 = (row *% 0x9E3779B1) ^ (pos *% 0x85EBCA77) ^ seed;
        h ^= h >> 16;
        h *%= 0x7FEB352D;
        h ^= h >> 15;
        h *%= 0x846CA68B;
        h ^= h >> 16;
        const u: f32 = std.math.clamp((@as(f32, @floatFromInt(h >> 8)) + 0.5) * (1.0 / 16777216.0), 1e-7, 1.0 - 1e-7);
        return -@log(-@log(u));
    }

    /// Runs DFlash2 parallel block forward + bilinear CandidateSelector path walk.
    /// When `inv_temp > 0`, applies Coupled Gumbel-Max noise matching `lm_head_argmax.comp` bit-for-bit
    /// so speculative verification at T > 0 is bit-identical to B=1 Gumbel-Max sampling!
    pub fn draft_block(self: *DFlash2, anchor_pos: i32, anchor_tok: i32, inv_temp: f32, seed: u32, out_drafts: *[7]i32, out_probs: *[7]f32) void {
        self.ctrl.anchor_pos = anchor_pos;
        self.ctrl.draft_tokens[0] = anchor_tok;
        for (1..q4c.dflash_block_size) |i| self.ctrl.draft_tokens[i] = q4c.dflash_mask_token_id;

        self.ctx.submit_and_wait(self.cmd_draft);

        const do_gumbel = inv_temp > 0.0;

        if (!self.use_selector) {
            var sel_scores: [q4c.dflash_selector_top_k]f32 = undefined;
            const scale_p: f32 = if (do_gumbel) (1.0 / inv_temp) else 1.0;
            for (0..7) |s| {
                const pos_u: u32 = @intCast(anchor_pos + @as(i32, @intCast(s)));
                var best_k: usize = 0;
                var best_g: f32 = -std.math.inf(f32);
                for (0..q4c.dflash_selector_top_k) |k| {
                    const v = self.ctrl.cand_vals[s][k];
                    const g = if (do_gumbel) (v * inv_temp + gumbel_noise_cpu(seed, pos_u, @intCast(@max(self.ctrl.cand_ids[s][k], 0)))) else v;
                    sel_scores[k] = g;
                    if (g > best_g) {
                        best_g = g;
                        best_k = k;
                    }
                }
                var denom: f32 = 0.0;
                for (0..q4c.dflash_selector_top_k) |k| {
                    denom += @exp((sel_scores[k] - best_g) * scale_p);
                }
                out_drafts[s] = self.ctrl.cand_ids[s][best_k];
                out_probs[s] = 1.0 / @max(denom, 1.0);
            }
            return;
        }

        // Bilinear Candidate Path Selector (refs/qwen4/dflash2_candidate_selector.py greedy_path):
        //   S_t(a, b) = U_t(b) + <A(a) * H(h_t), B(b)>
        // Batch-prefetch all mmap'd BF16 codebook rows needed for this step at high NVMe QD!
        {
            var cb_entries: [1 + 7 * q4c.dflash_selector_top_k]tiger.Win32MemoryRangeEntry = undefined;
            var n_cb: usize = 0;
            const row_bytes: usize = q4c.dflash_selector_rank * 2;
            if (anchor_tok >= 0 and anchor_tok < q4c.vocab_size) {
                cb_entries[n_cb] = .{
                    .VirtualAddress = @ptrCast(self.pred_cb + @as(usize, @intCast(anchor_tok)) * q4c.dflash_selector_rank),
                    .NumberOfBytes = row_bytes,
                };
                n_cb += 1;
            }
            for (0..7) |s| {
                for (0..q4c.dflash_selector_top_k) |k| {
                    const cid = self.ctrl.cand_ids[s][k];
                    if (cid >= 0 and cid < q4c.vocab_size) {
                        cb_entries[n_cb] = .{
                            .VirtualAddress = @ptrCast(self.succ_cb + @as(usize, @intCast(cid)) * q4c.dflash_selector_rank),
                            .NumberOfBytes = row_bytes,
                        };
                        n_cb += 1;
                    }
                }
            }
            tiger.prefetch_virtual_memory(cb_entries[0..n_cb]);
        }

        var pred_id: i32 = anchor_tok;
        var ctx_vec: [q4c.dflash_selector_rank]f32 = undefined;
        var sel_scores: [q4c.dflash_selector_top_k]f32 = undefined;
        const scale_p: f32 = if (do_gumbel) (1.0 / inv_temp) else 1.0;
        for (0..7) |s| {
            const pos_u: u32 = @intCast(anchor_pos + @as(i32, @intCast(s)));
            const pred_row = self.pred_cb + @as(usize, @intCast(pred_id)) * q4c.dflash_selector_rank;
            const hp = &self.ctrl.h_proj[s];
            for (0..q4c.dflash_selector_rank) |r| {
                ctx_vec[r] = bf16_to_f32(pred_row[r]) * hp[r];
            }

            var best_k: usize = 0;
            var best_score: f32 = -std.math.inf(f32);
            for (0..q4c.dflash_selector_top_k) |k| {
                const cid = self.ctrl.cand_ids[s][k];
                if (cid < 0 or cid >= q4c.vocab_size) {
                    sel_scores[k] = -1e30;
                    continue;
                }
                const succ_row = self.succ_cb + @as(usize, @intCast(cid)) * q4c.dflash_selector_rank;
                var dot: f32 = 0.0;
                var r: usize = 0;
                while (r < q4c.dflash_selector_rank) : (r += 4) {
                    dot += ctx_vec[r + 0] * bf16_to_f32(succ_row[r + 0]) +
                        ctx_vec[r + 1] * bf16_to_f32(succ_row[r + 1]) +
                        ctx_vec[r + 2] * bf16_to_f32(succ_row[r + 2]) +
                        ctx_vec[r + 3] * bf16_to_f32(succ_row[r + 3]);
                }
                const sc = self.ctrl.cand_vals[s][k] + dot;
                const sel_sc = if (do_gumbel) (sc * inv_temp + gumbel_noise_cpu(seed, pos_u, @intCast(cid))) else sc;
                sel_scores[k] = sel_sc;
                if (sel_sc > best_score) {
                    best_score = sel_sc;
                    best_k = k;
                }
            }
            // Coupled Gumbel-Max acceptance probability:
            //   (sel_scores[k] - best_score) * T = (scores[k] - scores[best_k]) + T*(g[k] - g[best_k])
            // measures the exact raw-logit-unit safety margin of best_k against runner-ups under the
            // shared Gumbel draws (and reduces continuously to exact softmax(scores)[best_k] at T=0!).
            var denom: f32 = 0.0;
            for (0..q4c.dflash_selector_top_k) |k| {
                denom += @exp((sel_scores[k] - best_score) * scale_p);
            }
            out_probs[s] = 1.0 / @max(denom, 1.0);
            pred_id = self.ctrl.cand_ids[s][best_k];
            out_drafts[s] = pred_id;
            if (self.debug_selector and s < 3) {
                const v0 = self.ctrl.cand_vals[s][0];
                const v1 = self.ctrl.cand_vals[s][1];
                tiger.print_stdout("  [sel s={d}] best_k={d} p={d:.2} id0={d}(u={d:.2}) id1={d}(u={d:.2}) chosen={d}(sc={d:.2})\n", .{
                    s, best_k, out_probs[s], self.ctrl.cand_ids[s][0], v0, self.ctrl.cand_ids[s][1], v1, pred_id, best_score,
                });
            }
        }
    }

    inline fn bf16_to_f32(bits: u16) f32 {
        return @bitCast(@as(u32, bits) << 16);
    }

    fn upload_f32(self: *DFlash2, stage: *vk.GpuBuffer, name: []const u8, elems: u32) u64 {
        const info = self.sf.lookup(name);
        tiger.assert(info.byte_length == @as(u64, elems) * 2);
        const src = self.sf.data_slice(info);
        const tmp = tiger.alloc_host_zeroed(f32, elems);
        defer tiger.free_host_slice(f32, tmp);
        for (0..elems) |i| {
            const b = std.mem.readInt(u16, src[i * 2 ..][0..2], .little);
            tmp[i] = bf16_to_f32(b);
        }
        return self.arena.upload_bytes(std.mem.sliceAsBytes(tmp), stage).addr;
    }

    fn upload_bf16(self: *DFlash2, stage: *vk.GpuBuffer, name: []const u8, rows: u32, cols: u32) LinearWeight {
        const info = self.sf.lookup(name);
        const bytes: u64 = @as(u64, rows) * cols * 2;
        tiger.assert(info.byte_length == bytes);
        const alloc = self.arena.upload_bytes(self.sf.data_slice(info), stage);
        return .{ .kind = .bf16, .rows = rows, .cols = cols, .data = alloc.addr };
    }

    fn pack_nvfp4(
        self: *DFlash2,
        pk_layout: vk.VkPipelineLayout,
        pk_pipe: vk.VkPipeline,
        stage: *vk.GpuBuffer,
        amax_buf: *vk.GpuBuffer,
        name: []const u8,
        rows: u32,
        cols: u32,
    ) LinearWeight {
        const info = self.sf.lookup(name);
        const src_bytes: u64 = @as(u64, rows) * cols * 2;
        tiger.assert(info.byte_length == src_bytes);
        @memcpy(stage.mapped.?[0..@intCast(src_bytes)], self.sf.data_slice(info));

        const total_elems: u32 = rows * cols;
        const w_bytes: u64 = @as(u64, rows) * (cols / 2);
        const s_bytes: u64 = @as(u64, rows) * (cols / 16);
        const w_addr = self.arena.alloc_addr(w_bytes);
        const s_addr = self.arena.alloc_addr(s_bytes);

        const amax_u32: *volatile u32 = @ptrCast(@alignCast(amax_buf.mapped.?));
        amax_u32.* = 0;

        const cmd = self.ctx.imm_cmd;
        const bi: vk.VkCommandBufferBeginInfo = .{ .flags = vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
        tiger.assert_vk(self.ctx.vkResetCommandBuffer(cmd, 0));
        tiger.assert_vk(self.ctx.vkBeginCommandBuffer(cmd, &bi));
        self.ctx.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pk_pipe);

        var pc: PackBf16PC = .{
            .src_addr = stage.address,
            .dst_w_addr = w_addr,
            .dst_s_addr = s_addr,
            .amax_addr = amax_buf.address,
            .total_elems = total_elems,
            .mode = 0,
        };
        const gx0: u32 = @min((total_elems + 255) / 256, 2048);
        self.ctx.vkCmdPushConstants(cmd, pk_layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, @sizeOf(PackBf16PC), &pc);
        self.ctx.vkCmdDispatch(cmd, gx0, 1, 1);
        self.ctx.cmd_compute_barrier(cmd);

        pc.mode = 1;
        const n_blocks: u32 = total_elems / 16;
        pc.total_elems = n_blocks;
        const gx1: u32 = (n_blocks + 255) / 256;
        self.ctx.vkCmdPushConstants(cmd, pk_layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, @sizeOf(PackBf16PC), &pc);
        self.ctx.vkCmdDispatch(cmd, gx1, 1, 1);
        tiger.assert_vk(self.ctx.vkEndCommandBuffer(cmd));
        self.ctx.submit_and_wait(cmd);

        const amax: f32 = @bitCast(amax_u32.*);
        const global_scale: f32 = if (amax > 1e-12) (amax / (6.0 * 448.0)) else 1.0;
        return .{
            .kind = .nvfp4,
            .rows = rows,
            .cols = cols,
            .data = w_addr,
            .scales = s_addr,
            .global_scale = global_scale,
        };
    }
};
