// TigerStyle Muse Glimmer 1.5 DFlash-2 Block-Diffusion Drafter
// (meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant):
// - 5 sliding-window GQA layers (hidden=6656, inter=19968, 32 Q / 8 KV, head_dim=128, win=2048, is_causal=false)
// - block_size = 16 (1 anchor + 15 parallel draft positions!)
// - Grouped dynamic causal convolutions (k=2, group_size=16, num_groups=416; conv projections packed to NVFP4)
// - Native W4A16_NVFP4 weights streamed directly from model.safetensors + zero-copy mmap'd BF16 selector codebooks
// - Executes ALL 16 draft tokens simultaneously via muse_linear_wmma_nvfp4_b16 (RDNA 3 WMMA)!

const std = @import("std");
const kernels = @import("kernels.zig");
const mc = @import("muse_constants.zig");
const safetensors = @import("safetensors.zig");
const tiger = @import("tiger.zig");
const vk = @import("vulkan.zig");
const vram_arena = @import("vram_arena.zig");
const weights_mod = @import("weights.zig");

const LinearWeight = weights_mod.LinearWeight;
const spv_pack_bf16 align(4) = @embedFile("spv_pack_bf16_nvfp4");
const spv_muse_dflash align(4) = @embedFile("spv_muse_dflash");

const PackBf16PC = extern struct {
    src_addr: u64,
    dst_w_addr: u64,
    dst_s_addr: u64,
    amax_addr: u64,
    total_elems: u32,
    mode: u32,
};

pub const MuseDFlashPC = extern struct {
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

pub const MuseWmmaB16PC = extern struct {
    w_addr: u64,
    s_addr: u64,
    x_h_addr: u64,
    y_addr: u64,
    N: u32,
    K: u32,
    global_scale: f32,
    B: u32,
    add_residual: u32,
};

pub const MuseLmHeadPC = extern struct {
    w_addr: u64,
    s_addr: u64,
    x_h_addr: u64,
    blk_val_addr: u64,
    blk_idx_addr: u64,
    out_tokens_addr: u64,
    d_pos_addr: u64,
    d_tokens_addr: u64,
    sample_cfg_addr: u64,
    V: u32,
    global_scale: f32,
    B: u32,
    stage: u32,
    advance_b1: u32,
};

pub const MuseDFlashLayerWeights = struct {
    input_ln: u64 = 0, // [6656] F32
    post_attn_ln: u64 = 0, // [6656] F32
    attn_conv_base: u64 = 0, // [2, 2, 6656] F32
    attn_conv_proj: LinearWeight = .{}, // [1664, 6656] NVFP4
    q_proj: LinearWeight = .{}, // [4096, 6656] NVFP4
    k_proj: LinearWeight = .{}, // [1024, 6656] NVFP4
    v_proj: LinearWeight = .{}, // [1024, 6656] NVFP4
    o_proj: LinearWeight = .{}, // [6656, 4096] NVFP4
    q_norm: u64 = 0, // [128] F32
    k_norm: u64 = 0, // [128] F32
    mlp_conv_base: u64 = 0, // [2, 2, 6656] F32
    mlp_conv_proj: LinearWeight = .{}, // [1664, 6656] NVFP4
    gate_proj: LinearWeight = .{}, // [19968, 6656] NVFP4
    up_proj: LinearWeight = .{}, // [19968, 6656] NVFP4
    down_proj: LinearWeight = .{}, // [6656, 19968] NVFP4
};

pub const MuseDFlashControl = extern struct {
    ctx_pos: i32 = 0,
    ctx_count: i32 = 0,
    anchor_pos: i32 = 0,
    pad0: i32 = 0,
    draft_tokens: [mc.dflash_block_size]i32 = @splat(mc.dflash_mask_token_id),
    cand_ids: [mc.dflash_draft_tokens][mc.dflash_selector_top_k]i32 = @splat(@splat(0)),
    cand_vals: [mc.dflash_draft_tokens][mc.dflash_selector_top_k]f32 = @splat(@splat(0.0)),
    h_proj: [mc.dflash_draft_tokens][mc.dflash_selector_rank]f32 = @splat(@splat(0.0)),
};

pub const MuseDFlash2 = struct {
    loaded: bool = false,
    ctx: *const vk.Context = undefined,
    sf: safetensors.SafetensorsFile = .{}, // kept mmap'd for zero-copy BF16 codebooks!
    arena: vram_arena.VRAMArena = .{},

    fc: LinearWeight = .{}, // [6656, 33280] NVFP4
    hidden_norm: u64 = 0, // [6656] F32
    norm: u64 = 0, // [6656] F32
    sel_hproj: LinearWeight = .{}, // [256, 6656] BF16
    layers: [mc.dflash_layer_count]MuseDFlashLayerWeights = @splat(.{}),

    // Zero-copy mmap'd BF16 codebooks on host (~197 MiB, ~120 KB/step read)
    pred_cb: [*]const u16 = undefined, // [202048, 256] BF16
    succ_cb: [*]const u16 = undefined, // [202048, 256] BF16

    // Runtime draft KV cache (5L x 2 x 8 x 2112 x 128 x 2 B = 41.25 MiB BF16) + scratch
    kv_buf: vk.GpuBuffer = .{},
    k_cache: [mc.dflash_layer_count]u64 = @splat(0),
    v_cache: [mc.dflash_layer_count]u64 = @splat(0),

    ctx_fc_out: u64 = 0, // [64, 6656] F32
    ctx_norm_h: u64 = 0, // [64, 6656] F16
    ctx_k_tmp: u64 = 0, // [64, 1024] F32
    ctx_v_tmp: u64 = 0, // [64, 1024] F32

    draft_x: u64 = 0, // [16, 6656] F32
    draft_u_f: u64 = 0, // [16, 6656] F32
    draft_u_h: u64 = 0, // [16, 6656] F16
    draft_delta: u64 = 0, // [16, 1664] F32
    draft_conv_h: u64 = 0, // [16, 6656] F16
    draft_q_raw: u64 = 0, // [16, 4096] F32
    draft_k_raw: u64 = 0, // [16, 1024] F32
    draft_v_blk: u64 = 0, // [16, 1024] F32
    draft_q: u64 = 0, // [16, 32, 128] F32
    draft_k_blk: u64 = 0, // [16, 8, 128] F32
    draft_split_buf: u64 = 0, // [16, 32, 8, 132] F32 (~2.1 MiB)
    draft_attn_h: u64 = 0, // [16, 4096] F16
    draft_sub_out: u64 = 0, // [16, 6656] F32
    draft_gate: u64 = 0, // [16, 19968] F32
    draft_up: u64 = 0, // [16, 19968] F32
    draft_act_h: u64 = 0, // [16, 19968] F16
    lm_blk_val: u64 = 0, // [15, 512, 16] F32
    lm_blk_idx: u64 = 0, // [15, 512, 16] I32

    ctrl_buf: vk.GpuBuffer = .{},
    ctrl: *MuseDFlashControl = undefined,

    pipe_ops: kernels.PipePair = .{},
    cmd_draft: vk.VkCommandBuffer = null,

    is_causal: bool = false, // Muse Glimmer 1.5 assistant config.json: is_causal = false!
    normed_embed: bool = false,
    use_selector: bool = true,
    sel_scale: f32 = 1.0,
    debug_steps: u32 = 0,

    pub fn resolve_draft_path(model_dir: []const u8, explicit_dir: []const u8, out_buf: *[512]u8) ?[]const u8 {
        if (explicit_dir.len > 0) {
            const p = std.fmt.bufPrint(out_buf, "{s}/model.safetensors", .{explicit_dir}) catch return null;
            if (file_exists(p)) return explicit_dir;
            return null;
        }
        const candidates = [_][]const u8{
            "models/muse-glimmer-1.5-nvfp4-assistant",
            "models/muse-glimmer-1.5-30b-nvfp4-assistant",
        };
        for (candidates) |cand| {
            const p = std.fmt.bufPrint(out_buf, "{s}/model.safetensors", .{cand}) catch continue;
            if (file_exists(p)) return cand;
        }
        if (std.mem.lastIndexOfAny(u8, model_dir, "/\\")) |sep| {
            const parent = model_dir[0..sep];
            const cand = std.fmt.bufPrint(out_buf, "{s}/muse-glimmer-1.5-nvfp4-assistant/model.safetensors", .{parent}) catch return null;
            if (file_exists(cand)) {
                return std.fmt.bufPrint(out_buf, "{s}/muse-glimmer-1.5-nvfp4-assistant", .{parent}) catch return null;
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

    inline fn bf16_to_f32(b: u16) f32 {
        return @bitCast(@as(u32, b) << 16);
    }

    fn read_scalar_f32(self: *const MuseDFlash2, name: []const u8) f32 {
        const info = self.sf.lookup(name);
        const bytes = self.sf.data_slice(info);
        if (bytes.len == 4) return @bitCast(std.mem.readInt(u32, bytes[0..4], .little));
        if (bytes.len == 2) return bf16_to_f32(std.mem.readInt(u16, bytes[0..2], .little));
        @panic("Unexpected assistant scalar size");
    }

    fn upload_f32_from_bf16(self: *MuseDFlash2, stage: *vk.GpuBuffer, name: []const u8, elems: u64) u64 {
        const info = self.sf.lookup(name);
        const raw = self.sf.data_slice(info);
        if (raw.len == elems * 4) {
            return self.arena.upload_bytes(raw, stage).addr;
        }
        tiger.assert(raw.len == elems * 2);
        const tmp = tiger.alloc_host_zeroed(f32, @intCast(elems));
        defer tiger.free_host_slice(f32, tmp);
        for (0..@as(usize, @intCast(elems))) |i| tmp[i] = bf16_to_f32(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
        return self.arena.upload_bytes(std.mem.sliceAsBytes(tmp), stage).addr;
    }

    fn upload_bf16_linear(self: *MuseDFlash2, stage: *vk.GpuBuffer, name: []const u8, rows: u32, cols: u32) LinearWeight {
        const raw = self.sf.data_slice(self.sf.lookup(name));
        tiger.assert(raw.len == @as(u64, rows) * cols * 2);
        const a = self.arena.upload_bytes(raw, stage);
        return .{ .kind = .bf16, .rows = rows, .cols = cols, .data = a.addr, .scales = 0, .global_scale = 1.0 };
    }

    fn upload_nvfp4_native(self: *MuseDFlash2, stage: *vk.GpuBuffer, prefix: []const u8, rows: u32, cols: u32) LinearWeight {
        var nb: [256]u8 = undefined;
        const w_bytes = self.sf.data_slice(self.sf.lookup(std.fmt.bufPrint(&nb, "{s}.weight", .{prefix}) catch unreachable));
        const s_bytes = self.sf.data_slice(self.sf.lookup(std.fmt.bufPrint(&nb, "{s}.weight_scale", .{prefix}) catch unreachable));
        const gs = self.read_scalar_f32(std.fmt.bufPrint(&nb, "{s}.weight_scale_2", .{prefix}) catch unreachable);
        tiger.assert(w_bytes.len == @as(u64, rows) * (cols / 2));
        tiger.assert(s_bytes.len == @as(u64, rows) * (cols / 16));
        const wa = self.arena.upload_bytes(w_bytes, stage);
        const sa = self.arena.upload_bytes(s_bytes, stage);
        return .{ .kind = .nvfp4, .rows = rows, .cols = cols, .data = wa.addr, .scales = sa.addr, .global_scale = gs };
    }

    fn pack_bf16_to_nvfp4(
        self: *MuseDFlash2,
        pk_layout: vk.VkPipelineLayout,
        pk_pipe: vk.VkPipeline,
        stage: *vk.GpuBuffer,
        amax_buf: *vk.GpuBuffer,
        name: []const u8,
        rows: u32,
        cols: u32,
    ) LinearWeight {
        const raw = self.sf.data_slice(self.sf.lookup(name));
        const total_elems: u64 = @as(u64, rows) * cols;
        tiger.assert(raw.len == total_elems * 2 and cols % 16 == 0);
        tiger.assert(raw.len <= stage.size);

        @memcpy(stage.mapped.?[0..raw.len], raw);
        const w_alloc = self.arena.alloc(@as(u64, rows) * (cols / 2));
        const s_alloc = self.arena.alloc(@as(u64, rows) * (cols / 16));

        const amax_ptr: *u32 = @ptrCast(@alignCast(amax_buf.mapped.?));
        amax_ptr.* = 0;

        const bi: vk.VkCommandBufferBeginInfo = .{ .flags = vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
        tiger.assert_vk(self.ctx.vkResetCommandBuffer(self.ctx.imm_cmd, 0));
        tiger.assert_vk(self.ctx.vkBeginCommandBuffer(self.ctx.imm_cmd, &bi));
        self.ctx.vkCmdBindPipeline(self.ctx.imm_cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pk_pipe);

        // Pass 0: amax
        var pc: PackBf16PC = .{
            .src_addr = stage.address,
            .dst_w_addr = w_alloc.addr,
            .dst_s_addr = s_alloc.addr,
            .amax_addr = amax_buf.address,
            .total_elems = @intCast(total_elems),
            .mode = 0,
        };
        self.ctx.vkCmdPushConstants(self.ctx.imm_cmd, pk_layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, @sizeOf(PackBf16PC), &pc);
        self.ctx.vkCmdDispatch(self.ctx.imm_cmd, 512, 1, 1);
        self.ctx.cmd_compute_barrier(self.ctx.imm_cmd);

        // Pass 1: quantize to NVFP4 (total_elems = total_blocks16 in mode 1!)
        pc.total_elems = @intCast(total_elems / 16);
        pc.mode = 1;
        self.ctx.vkCmdPushConstants(self.ctx.imm_cmd, pk_layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, @sizeOf(PackBf16PC), &pc);
        self.ctx.vkCmdDispatch(self.ctx.imm_cmd, @intCast((total_elems / 16 + 255) / 256), 1, 1);
        tiger.assert_vk(self.ctx.vkEndCommandBuffer(self.ctx.imm_cmd));
        self.ctx.submit_and_wait(self.ctx.imm_cmd);

        const amax_f: f32 = @bitCast(amax_ptr.*);
        const gs: f32 = if (amax_f > 1e-12) (amax_f / 2688.0) else 1.0;
        return .{ .kind = .nvfp4, .rows = rows, .cols = cols, .data = w_alloc.addr, .scales = s_alloc.addr, .global_scale = gs };
    }

    pub fn load(
        self: *MuseDFlash2,
        ctx: *const vk.Context,
        draft_dir: []const u8,
        donor_arena: ?*vram_arena.VRAMArena,
    ) bool {
        const t0 = tiger.clock_monotonic_ns();
        self.ctx = ctx;

        var path_buf: [600]u8 = undefined;
        const st_path_z = tiger.format_path_z(&path_buf, draft_dir, "/model.safetensors");
        if (!self.sf.open_file(st_path_z)) {
            tiger.print_stderr("[muse_dflash2] Failed to open {s}\n", .{std.mem.span(st_path_z)});
            return false;
        }

        // Zero-copy BF16 codebooks on host mmap (~197 MiB, 0 VRAM!)
        const pred_info = self.sf.lookup("candidate_selector.predecessor_codebook");
        const succ_info = self.sf.lookup("candidate_selector.successor_codebook");
        const cb_bytes: u64 = @as(u64, mc.vocab_size) * mc.dflash_selector_rank * 2;
        tiger.assert(pred_info.byte_length == cb_bytes and succ_info.byte_length == cb_bytes);
        self.pred_cb = @ptrCast(@alignCast(self.sf.data_slice(pred_info).ptr));
        self.succ_cb = @ptrCast(@alignCast(self.sf.data_slice(succ_info).ptr));

        // Reuse leftover tail slack in target_weights.arena first, then 28 MiB VRAM for hot draft activations + sel_hproj,
        // then pinned DDR5 for DFlash KV (only 0.16..1.6 ms/draft in DDR5!) + 1.47 GiB weights -> maximizes Target VRAM!
        self.arena = vram_arena.VRAMArena.init(ctx, ctx.mem_type_vram_only, false);
        self.arena.fallback_mem_type_idx = ctx.mem_type_host_wc;
        self.arena.slab_size_max = 28 * 1024 * 1024;
        self.arena.donor = donor_arena;
        if (donor_arena) |da| {
            self.arena.vram_headroom_bytes = da.vram_headroom_bytes;
            self.arena.max_vram_usage_bytes = da.max_vram_usage_bytes + 28 * 1024 * 1024;
        }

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

        // Priority 1 (HOT VRAM ~24 MiB): sel_hproj (3.4 MiB BF16, read 15x!) + norms + draft activations
        self.sel_hproj = self.upload_bf16_linear(&stage, "candidate_selector.hidden_projection.weight", mc.dflash_selector_rank, mc.dflash_hidden_dim);
        self.hidden_norm = self.upload_f32_from_bf16(&stage, "hidden_norm.weight", mc.dflash_hidden_dim);
        self.norm = self.upload_f32_from_bf16(&stage, "norm.weight", mc.dflash_hidden_dim);

        self.ctx_fc_out = self.arena.alloc_addr(64 * mc.dflash_hidden_dim * 4);
        self.ctx_norm_h = self.arena.alloc_addr(64 * mc.dflash_hidden_dim * 2);
        self.ctx_k_tmp = self.arena.alloc_addr(64 * mc.dflash_kv_head_count * mc.dflash_head_dim * 4);
        self.ctx_v_tmp = self.arena.alloc_addr(64 * mc.dflash_kv_head_count * mc.dflash_head_dim * 4);

        const B: u64 = mc.dflash_block_size; // 16
        self.draft_x = self.arena.alloc_addr(B * mc.dflash_hidden_dim * 4);
        self.draft_u_f = self.arena.alloc_addr(B * mc.dflash_hidden_dim * 4);
        self.draft_u_h = self.arena.alloc_addr(B * mc.dflash_hidden_dim * 2);
        self.draft_delta = self.arena.alloc_addr(B * mc.dflash_conv_proj_dim * 4);
        self.draft_conv_h = self.arena.alloc_addr(B * mc.dflash_hidden_dim * 2);
        self.draft_q_raw = self.arena.alloc_addr(B * mc.q_dim * 4);
        self.draft_k_raw = self.arena.alloc_addr(B * mc.dflash_kv_head_count * mc.dflash_head_dim * 4);
        self.draft_v_blk = self.arena.alloc_addr(B * mc.dflash_kv_head_count * mc.dflash_head_dim * 4);
        self.draft_q = self.arena.alloc_addr(B * mc.q_dim * 4);
        self.draft_k_blk = self.arena.alloc_addr(B * mc.dflash_kv_head_count * mc.dflash_head_dim * 4);
        self.draft_split_buf = self.arena.alloc_addr(B * mc.dflash_head_count * 8 * 132 * 4);
        self.draft_attn_h = self.arena.alloc_addr(B * mc.q_dim * 2);
        self.draft_sub_out = self.arena.alloc_addr(B * mc.dflash_hidden_dim * 4);
        self.draft_gate = self.arena.alloc_addr(B * mc.dflash_intermediate_dim * 4);
        self.draft_up = self.arena.alloc_addr(B * mc.dflash_intermediate_dim * 4);
        self.draft_act_h = self.arena.alloc_addr(B * mc.dflash_intermediate_dim * 2);
        self.lm_blk_val = self.arena.alloc_addr(mc.dflash_draft_tokens * 512 * mc.dflash_selector_top_k * 4);
        self.lm_blk_idx = self.arena.alloc_addr(mc.dflash_draft_tokens * 512 * mc.dflash_selector_top_k * 4);

        // Priority 2 (DDR5): Force DFlash KV (41.25 MiB) + 1.47 GiB weights directly to pinned DDR5
        // so they NEVER steal the reserved 108 MiB VRAM needed by Target RT + SWA-2048 BF16 KV!
        // Keep DFlash KV in its own pinned buffer (`kv_buf`) for instant prefix-cache snapshotting.
        self.arena.max_vram_usage_bytes = 1;
        self.arena.donor = null;
        self.arena.slab_size_max = 256 * 1024 * 1024;
        const kv_half_bytes: u64 = @as(u64, mc.dflash_kv_head_count) * mc.swa_ring_cap * mc.dflash_head_dim * 2;
        const total_kv_bytes: u64 = @as(u64, mc.dflash_layer_count) * 2 * kv_half_bytes;
        self.kv_buf = ctx.create_host_buffer(total_kv_bytes, false, true);
        for (0..mc.dflash_layer_count) |dl| {
            self.k_cache[dl] = self.kv_buf.address + @as(u64, dl) * 2 * kv_half_bytes;
            self.v_cache[dl] = self.kv_buf.address + (@as(u64, dl) * 2 + 1) * kv_half_bytes;
        }

        self.fc = self.upload_nvfp4_native(&stage, "fc", mc.dflash_hidden_dim, 5 * mc.dflash_hidden_dim);

        var nb: [160]u8 = undefined;
        var l: u32 = 0;
        while (l < mc.dflash_layer_count) : (l += 1) {
            const lw = &self.layers[l];
            lw.input_ln = self.upload_f32_from_bf16(&stage, std.fmt.bufPrint(&nb, "layers.{d}.input_layernorm.weight", .{l}) catch unreachable, mc.dflash_hidden_dim);
            lw.post_attn_ln = self.upload_f32_from_bf16(&stage, std.fmt.bufPrint(&nb, "layers.{d}.post_attention_layernorm.weight", .{l}) catch unreachable, mc.dflash_hidden_dim);
            lw.attn_conv_base = self.upload_f32_from_bf16(&stage, std.fmt.bufPrint(&nb, "layers.{d}.attention_conv.base_kernel", .{l}) catch unreachable, 4 * mc.dflash_hidden_dim);
            lw.attn_conv_proj = self.pack_bf16_to_nvfp4(pk_layout, pk_pipe, &stage, &amax_buf, std.fmt.bufPrint(&nb, "layers.{d}.attention_conv.kernel_projection.weight", .{l}) catch unreachable, mc.dflash_conv_proj_dim, mc.dflash_hidden_dim);
            lw.q_proj = self.upload_nvfp4_native(&stage, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_proj", .{l}) catch unreachable, mc.q_dim, mc.dflash_hidden_dim);
            lw.k_proj = self.upload_nvfp4_native(&stage, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_proj", .{l}) catch unreachable, mc.dflash_kv_head_count * mc.dflash_head_dim, mc.dflash_hidden_dim);
            lw.v_proj = self.upload_nvfp4_native(&stage, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.v_proj", .{l}) catch unreachable, mc.dflash_kv_head_count * mc.dflash_head_dim, mc.dflash_hidden_dim);
            lw.o_proj = self.upload_nvfp4_native(&stage, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.o_proj", .{l}) catch unreachable, mc.dflash_hidden_dim, mc.q_dim);
            lw.q_norm = self.upload_f32_from_bf16(&stage, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_norm.weight", .{l}) catch unreachable, mc.dflash_head_dim);
            lw.k_norm = self.upload_f32_from_bf16(&stage, std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_norm.weight", .{l}) catch unreachable, mc.dflash_head_dim);
            lw.mlp_conv_base = self.upload_f32_from_bf16(&stage, std.fmt.bufPrint(&nb, "layers.{d}.mlp_conv.base_kernel", .{l}) catch unreachable, 4 * mc.dflash_hidden_dim);
            lw.mlp_conv_proj = self.pack_bf16_to_nvfp4(pk_layout, pk_pipe, &stage, &amax_buf, std.fmt.bufPrint(&nb, "layers.{d}.mlp_conv.kernel_projection.weight", .{l}) catch unreachable, mc.dflash_conv_proj_dim, mc.dflash_hidden_dim);
            lw.gate_proj = self.upload_nvfp4_native(&stage, std.fmt.bufPrint(&nb, "layers.{d}.mlp.gate_proj", .{l}) catch unreachable, mc.dflash_intermediate_dim, mc.dflash_hidden_dim);
            lw.up_proj = self.upload_nvfp4_native(&stage, std.fmt.bufPrint(&nb, "layers.{d}.mlp.up_proj", .{l}) catch unreachable, mc.dflash_intermediate_dim, mc.dflash_hidden_dim);
            lw.down_proj = self.upload_nvfp4_native(&stage, std.fmt.bufPrint(&nb, "layers.{d}.mlp.down_proj", .{l}) catch unreachable, mc.dflash_hidden_dim, mc.dflash_intermediate_dim);
        }

        self.ctrl_buf = ctx.create_host_buffer(@sizeOf(MuseDFlashControl), true, true);
        self.ctrl = @ptrCast(@alignCast(self.ctrl_buf.mapped.?));
        self.ctrl.* = .{};

        self.pipe_ops = kernels.PipePair.create(ctx, @sizeOf(MuseDFlashPC), spv_muse_dflash, 64);

        self.loaded = true;
        const dt_ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t0)) / 1_000_000.0;
        tiger.print_stdout("[muse_dflash2] Loaded in {d:.0}ms | VRAM={d:.3} GiB (+{d:.3} GiB donated) | DDR5 spill={d:.3} GiB | Codebooks=197 MiB mmap\n", .{
            dt_ms,
            @as(f64, @floatFromInt(self.arena.total_reserved_bytes)) / (1024.0 * 1024.0 * 1024.0),
            @as(f64, @floatFromInt(self.arena.total_donated_bytes)) / (1024.0 * 1024.0 * 1024.0),
            @as(f64, @floatFromInt(self.arena.total_fallback_bytes)) / (1024.0 * 1024.0 * 1024.0),
        });
        return true;
    }

    pub fn deinit(self: *MuseDFlash2) void {
        if (!self.loaded) return;
        self.pipe_ops.destroy(self.ctx);
        if (self.kv_buf.buffer != vk.VK_NULL_HANDLE) self.ctx.destroy_buffer(&self.kv_buf);
        self.ctx.destroy_buffer(&self.ctrl_buf);
        self.arena.deinit();
        self.sf.close_file();
        self.* = .{};
    }

    inline fn dispatch(self: *const MuseDFlash2, cmd: vk.VkCommandBuffer, pair: kernels.PipePair, pc: anytype, gx: u32, gy: u32, gz: u32) void {
        self.ctx.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pair.pipe);
        self.ctx.vkCmdPushConstants(cmd, pair.layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, @sizeOf(@TypeOf(pc)), &pc);
        self.ctx.vkCmdDispatch(cmd, gx, gy, gz);
    }

    fn cmd_lin(
        self: *const MuseDFlash2,
        cmd: vk.VkCommandBuffer,
        linear_gemv: *const kernels.SpecPipeSet,
        linear_wmma_b16: kernels.PipePair,
        linear_wmma_b64: kernels.PipePair,
        lw: *const LinearWeight,
        x_h: u64,
        y: u64,
        B: u32,
    ) void {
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
            self.dispatch(cmd, linear_wmma_b64, pc, (lw.rows + 63) / 64, 1, 1);
            return;
        }
        if (B == 16) {
            const pc: MuseWmmaB16PC = .{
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
            self.dispatch(cmd, linear_wmma_b16, pc, (lw.rows + 63) / 64, 1, 1);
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
        self.dispatch(cmd, linear_gemv.pair(B), pc, (lw.rows + 15) / 16, 1, 1);
    }

    pub fn emit_ctx_append(
        self: *const MuseDFlash2,
        cmd: vk.VkCommandBuffer,
        B: u32,
        linear_gemv: *const kernels.SpecPipeSet,
        linear_wmma_b16: kernels.PipePair,
        linear_wmma_b64: kernels.PipePair,
        aux_h_addr: u64,
        d_pos_addr: u64,
        d_count_addr: u64,
    ) void {
        self.cmd_lin(cmd, linear_gemv, linear_wmma_b16, linear_wmma_b64, &self.fc, aux_h_addr, self.ctx_fc_out, B);
        self.ctx.cmd_compute_barrier(cmd);

        self.dispatch(cmd, self.pipe_ops, MuseDFlashPC{
            .a0 = self.ctx_fc_out,
            .a1 = self.hidden_norm,
            .a2 = self.ctx_norm_h,
            .a3 = 0,
            .a4 = d_count_addr,
            .a5 = 0,
            .a6 = 0,
            .p0 = B,
            .p1 = 0,
            .f0 = 0.0,
            .mode = 0,
        }, B, 1, 1);
        self.ctx.cmd_compute_barrier(cmd);

        for (0..mc.dflash_layer_count) |dl| {
            const lw = &self.layers[dl];
            self.cmd_lin(cmd, linear_gemv, linear_wmma_b16, linear_wmma_b64, &lw.k_proj, self.ctx_norm_h, self.ctx_k_tmp, B);
            self.cmd_lin(cmd, linear_gemv, linear_wmma_b16, linear_wmma_b64, &lw.v_proj, self.ctx_norm_h, self.ctx_v_tmp, B);
            self.ctx.cmd_compute_barrier(cmd);

            self.dispatch(cmd, self.pipe_ops, MuseDFlashPC{
                .a0 = self.ctx_k_tmp,
                .a1 = self.ctx_v_tmp,
                .a2 = lw.k_norm,
                .a3 = self.k_cache[dl],
                .a4 = self.v_cache[dl],
                .a5 = d_pos_addr,
                .a6 = d_count_addr,
                .p0 = B,
                .p1 = 0,
                .f0 = 0.0,
                .mode = 2,
            }, mc.dflash_kv_head_count, B, 1);
            self.ctx.cmd_compute_barrier(cmd);
        }
    }

    pub fn record_draft_b16(
        self: *MuseDFlash2,
        linear_gemv: *const kernels.SpecPipeSet,
        linear_wmma_b16: kernels.PipePair,
        linear_wmma_b64: kernels.PipePair,
        linear_bf16: kernels.PipePair,
        pipe_lm_head: kernels.PipePair,
        embed_w_addr: u64,
        embed_s_addr: u64,
        embed_gs: f32,
        target_lm_head: *const LinearWeight,
    ) void {
        tiger.assert(self.loaded);
        if (self.cmd_draft == null) self.cmd_draft = self.ctx.alloc_command_buffer();
        const cmd = self.cmd_draft;

        const bi: vk.VkCommandBufferBeginInfo = .{};
        tiger.assert_vk(self.ctx.vkResetCommandBuffer(cmd, 0));
        tiger.assert_vk(self.ctx.vkBeginCommandBuffer(cmd, &bi));

        const d_anchor_pos = self.ctrl_buf.address + @offsetOf(MuseDFlashControl, "anchor_pos");
        const d_draft_toks = self.ctrl_buf.address + @offsetOf(MuseDFlashControl, "draft_tokens");
        const d_cand_ids = self.ctrl_buf.address + @offsetOf(MuseDFlashControl, "cand_ids");
        const d_cand_vals = self.ctrl_buf.address + @offsetOf(MuseDFlashControl, "cand_vals");
        const d_h_proj = self.ctrl_buf.address + @offsetOf(MuseDFlashControl, "h_proj");
        const B: u32 = mc.dflash_block_size; // 16

        // 0. RAW Un-Normed NVFP4 Embed lookup for [anchor, MASK x 15] -> draft_x [16, 6656] F32
        self.dispatch(cmd, self.pipe_ops, MuseDFlashPC{
            .a0 = embed_w_addr,
            .a1 = embed_s_addr,
            .a2 = d_draft_toks,
            .a3 = self.draft_x,
            .a4 = 0,
            .a5 = 0,
            .a6 = 0,
            .p0 = B,
            .p1 = if (self.normed_embed) 1 else 0,
            .f0 = embed_gs,
            .mode = 7,
        }, B, 1, 1);
        self.ctx.cmd_compute_barrier(cmd);

        const n_splits: u32 = 8;

        // 1. 5 DFlash-2 Decoder Layers (ALL projections run as 16x64 RDNA 3 WMMA!)
        for (0..mc.dflash_layer_count) |dl| {
            const lw = &self.layers[dl];

            // ---- Attention Sublayer ----
            self.dispatch(cmd, self.pipe_ops, MuseDFlashPC{
                .a0 = self.draft_x,
                .a1 = lw.input_ln,
                .a2 = self.draft_u_h,
                .a3 = self.draft_u_f,
                .a4 = 0,
                .a5 = 0,
                .a6 = 0,
                .p0 = B,
                .p1 = 0,
                .f0 = 0.0,
                .mode = 0,
            }, B, 1, 1);
            self.ctx.cmd_compute_barrier(cmd);

            self.cmd_lin(cmd, linear_gemv, linear_wmma_b16, linear_wmma_b64, &lw.attn_conv_proj, self.draft_u_h, self.draft_delta, B);
            self.ctx.cmd_compute_barrier(cmd);

            // Pre-attention grouped causal conv (side=0) -> draft_conv_h [16, 6656] F16
            self.dispatch(cmd, self.pipe_ops, MuseDFlashPC{
                .a0 = self.draft_u_f,
                .a1 = self.draft_delta,
                .a2 = lw.attn_conv_base,
                .a3 = self.draft_conv_h,
                .a4 = 0,
                .a5 = 0,
                .a6 = 0,
                .p0 = 0,
                .p1 = 0,
                .f0 = 0.0,
                .mode = 1,
            }, mc.dflash_hidden_dim / 256, 1, 1);
            self.ctx.cmd_compute_barrier(cmd);

            // Q, K, V projections
            self.cmd_lin(cmd, linear_gemv, linear_wmma_b16, linear_wmma_b64, &lw.q_proj, self.draft_conv_h, self.draft_q_raw, B);
            self.cmd_lin(cmd, linear_gemv, linear_wmma_b16, linear_wmma_b64, &lw.k_proj, self.draft_conv_h, self.draft_k_raw, B);
            self.cmd_lin(cmd, linear_gemv, linear_wmma_b16, linear_wmma_b64, &lw.v_proj, self.draft_conv_h, self.draft_v_blk, B);
            self.ctx.cmd_compute_barrier(cmd);

            // Q/K norm + RoPE
            self.dispatch(cmd, self.pipe_ops, MuseDFlashPC{
                .a0 = self.draft_q_raw,
                .a1 = self.draft_k_raw,
                .a2 = lw.q_norm,
                .a3 = lw.k_norm,
                .a4 = self.draft_q,
                .a5 = self.draft_k_blk,
                .a6 = d_anchor_pos,
                .p0 = B,
                .p1 = 0,
                .f0 = 0.0,
                .mode = 3,
            }, mc.dflash_head_count + mc.dflash_kv_head_count, B, 1);
            self.ctx.cmd_compute_barrier(cmd);

            // Zero-Spill Batch-Shared Split-K GQA-4 Attention over ctx ring + draft block (2 halves of 8 tokens -> 8x less PCIe KV!)
            self.dispatch(cmd, self.pipe_ops, MuseDFlashPC{
                .a0 = self.draft_q,
                .a1 = self.k_cache[dl],
                .a2 = self.v_cache[dl],
                .a3 = self.draft_k_blk,
                .a4 = self.draft_v_blk,
                .a5 = self.draft_split_buf,
                .a6 = d_anchor_pos,
                .p0 = if (self.is_causal) 1 else 0,
                .p1 = n_splits,
                .f0 = 0.0,
                .mode = 4,
            }, mc.dflash_kv_head_count, B / 8, n_splits);
            self.ctx.cmd_compute_barrier(cmd);

            // Merge splits -> draft_attn_h [16, 4096] F16
            self.dispatch(cmd, self.pipe_ops, MuseDFlashPC{
                .a0 = self.draft_split_buf,
                .a1 = self.draft_attn_h,
                .a2 = 0,
                .a3 = 0,
                .a4 = 0,
                .a5 = 0,
                .a6 = 0,
                .p0 = 0,
                .p1 = n_splits,
                .f0 = 0.0,
                .mode = 5,
            }, mc.dflash_head_count, B, 1);
            self.ctx.cmd_compute_barrier(cmd);

            // O proj -> draft_sub_out [16, 6656] F32
            self.cmd_lin(cmd, linear_gemv, linear_wmma_b16, linear_wmma_b64, &lw.o_proj, self.draft_attn_h, self.draft_sub_out, B);
            self.ctx.cmd_compute_barrier(cmd);

            // Post-attention grouped causal conv (side=1) + residual add into draft_x!
            self.dispatch(cmd, self.pipe_ops, MuseDFlashPC{
                .a0 = self.draft_sub_out,
                .a1 = self.draft_delta,
                .a2 = lw.attn_conv_base,
                .a3 = self.draft_x,
                .a4 = 0,
                .a5 = 0,
                .a6 = 0,
                .p0 = 1,
                .p1 = 0,
                .f0 = 0.0,
                .mode = 1,
            }, mc.dflash_hidden_dim / 256, 1, 1);
            self.ctx.cmd_compute_barrier(cmd);

            // ---- MLP Sublayer ----
            self.dispatch(cmd, self.pipe_ops, MuseDFlashPC{
                .a0 = self.draft_x,
                .a1 = lw.post_attn_ln,
                .a2 = self.draft_u_h,
                .a3 = self.draft_u_f,
                .a4 = 0,
                .a5 = 0,
                .a6 = 0,
                .p0 = B,
                .p1 = 0,
                .f0 = 0.0,
                .mode = 0,
            }, B, 1, 1);
            self.ctx.cmd_compute_barrier(cmd);

            self.cmd_lin(cmd, linear_gemv, linear_wmma_b16, linear_wmma_b64, &lw.mlp_conv_proj, self.draft_u_h, self.draft_delta, B);
            self.ctx.cmd_compute_barrier(cmd);

            self.dispatch(cmd, self.pipe_ops, MuseDFlashPC{
                .a0 = self.draft_u_f,
                .a1 = self.draft_delta,
                .a2 = lw.mlp_conv_base,
                .a3 = self.draft_conv_h,
                .a4 = 0,
                .a5 = 0,
                .a6 = 0,
                .p0 = 0,
                .p1 = 0,
                .f0 = 0.0,
                .mode = 1,
            }, mc.dflash_hidden_dim / 256, 1, 1);
            self.ctx.cmd_compute_barrier(cmd);

            self.cmd_lin(cmd, linear_gemv, linear_wmma_b16, linear_wmma_b64, &lw.gate_proj, self.draft_conv_h, self.draft_gate, B);
            self.cmd_lin(cmd, linear_gemv, linear_wmma_b16, linear_wmma_b64, &lw.up_proj, self.draft_conv_h, self.draft_up, B);
            self.ctx.cmd_compute_barrier(cmd);

            self.dispatch(cmd, self.pipe_ops, MuseDFlashPC{
                .a0 = self.draft_gate,
                .a1 = self.draft_up,
                .a2 = self.draft_act_h,
                .a3 = 0,
                .a4 = 0,
                .a5 = 0,
                .a6 = 0,
                .p0 = B,
                .p1 = 0,
                .f0 = 0.0,
                .mode = 6,
            }, (mc.dflash_intermediate_dim + 255) / 256, B, 1);
            self.ctx.cmd_compute_barrier(cmd);

            self.cmd_lin(cmd, linear_gemv, linear_wmma_b16, linear_wmma_b64, &lw.down_proj, self.draft_act_h, self.draft_sub_out, B);
            self.ctx.cmd_compute_barrier(cmd);

            self.dispatch(cmd, self.pipe_ops, MuseDFlashPC{
                .a0 = self.draft_sub_out,
                .a1 = self.draft_delta,
                .a2 = lw.mlp_conv_base,
                .a3 = self.draft_x,
                .a4 = 0,
                .a5 = 0,
                .a6 = 0,
                .p0 = 1,
                .p1 = 0,
                .f0 = 0.0,
                .mode = 1,
            }, mc.dflash_hidden_dim / 256, 1, 1);
            self.ctx.cmd_compute_barrier(cmd);
        }

        // 2. Final draft norm -> draft_u_h [16, 6656] F16
        self.dispatch(cmd, self.pipe_ops, MuseDFlashPC{
            .a0 = self.draft_x,
            .a1 = self.norm,
            .a2 = self.draft_u_h,
            .a3 = 0,
            .a4 = 0,
            .a5 = 0,
            .a6 = 0,
            .p0 = B,
            .p1 = 0,
            .f0 = 0.0,
            .mode = 0,
        }, B, 1, 1);
        self.ctx.cmd_compute_barrier(cmd);

        // 3. Candidate Selector hidden_projection (BF16 [256, 6656]) on rows 1..15 -> ctrl.h_proj [15, 256] F32
        // Note: linear_bf16.comp uses Grid=(rows, gy, 1) -> 1 WG per output row (256 WGs total)!
        const rows1_15_h = self.draft_u_h + @as(u64, mc.dflash_hidden_dim) * 2;
        self.dispatch(cmd, linear_bf16, kernels.LinearBf16PC{
            .w_addr = self.sel_hproj.data,
            .x_h_addr = rows1_15_h,
            .y_addr = d_h_proj,
            .rows = mc.dflash_selector_rank,
            .cols = mc.dflash_hidden_dim,
            .B = mc.dflash_draft_tokens,
        }, mc.dflash_selector_rank, 1, 1);

        // 4. Fast 2-pass Bitonic-32 Unary Top-16 over target NVFP4 LM Head (RAW logits -> matches candidate_selector scale!)
        const raw_lm_scale = target_lm_head.global_scale / mc.output_multiplier;
        self.dispatch(cmd, pipe_lm_head, MuseLmHeadPC{
            .w_addr = target_lm_head.data,
            .s_addr = target_lm_head.scales,
            .x_h_addr = rows1_15_h,
            .blk_val_addr = self.lm_blk_val,
            .blk_idx_addr = self.lm_blk_idx,
            .out_tokens_addr = d_cand_vals,
            .d_pos_addr = d_cand_ids,
            .d_tokens_addr = 0,
            .sample_cfg_addr = 0,
            .V = mc.vocab_size,
            .global_scale = raw_lm_scale,
            .B = mc.dflash_draft_tokens,
            .stage = 3,
            .advance_b1 = 0,
        }, 512, 2, 1);
        self.ctx.cmd_compute_barrier(cmd);

        self.dispatch(cmd, pipe_lm_head, MuseLmHeadPC{
            .w_addr = target_lm_head.data,
            .s_addr = target_lm_head.scales,
            .x_h_addr = rows1_15_h,
            .blk_val_addr = self.lm_blk_val,
            .blk_idx_addr = self.lm_blk_idx,
            .out_tokens_addr = d_cand_vals,
            .d_pos_addr = d_cand_ids,
            .d_tokens_addr = 0,
            .sample_cfg_addr = 0,
            .V = mc.vocab_size,
            .global_scale = raw_lm_scale,
            .B = mc.dflash_draft_tokens,
            .stage = 4,
            .advance_b1 = 0,
        }, mc.dflash_draft_tokens, 1, 1);

        tiger.assert_vk(self.ctx.vkEndCommandBuffer(cmd));
    }

    inline fn gumbel_noise_cpu(seed: u32, pos: u32, vid: u32) f32 {
        var h: u32 = (vid *% 0x9E3779B1) ^ (pos *% 0x85EBCA77) ^ seed;
        h ^= h >> 16;
        h *%= 0x7FEB352D;
        h ^= h >> 15;
        h *%= 0x846CA68B;
        h ^= h >> 16;
        const u: f32 = std.math.clamp((@as(f32, @floatFromInt(h >> 8)) + 0.5) * (1.0 / 16777216.0), 1e-7, 1.0 - 1e-7);
        return -@log(-@log(u));
    }

    /// Runs GPU draft forward + CPU bilinear candidate path selector for `n_draft` (1..15) tokens.
    pub fn draft_block(
        self: *MuseDFlash2,
        anchor_pos: i32,
        anchor_token: i32,
        n_draft: u32,
        inv_temp: f32,
        seed: u32,
        out_tokens: *[mc.dflash_block_size]i32,
    ) void {
        tiger.assert(self.loaded and n_draft <= mc.dflash_draft_tokens);
        self.ctrl.anchor_pos = anchor_pos;
        self.ctrl.draft_tokens[0] = anchor_token;
        for (1..mc.dflash_block_size) |i| self.ctrl.draft_tokens[i] = mc.dflash_mask_token_id;

        self.ctx.submit_and_wait(self.cmd_draft);

        const do_gumbel = (inv_temp > 0.0);
        out_tokens[0] = anchor_token;
        var prev_tok: i32 = anchor_token;
        for (0..n_draft) |slot| {
            if (!self.use_selector) {
                const chosen = self.ctrl.cand_ids[slot][0];
                out_tokens[slot + 1] = chosen;
                prev_tok = chosen;
                continue;
            }
            const pos_u: u32 = @intCast(anchor_pos + @as(i32, @intCast(slot)));
            const p_row = self.pred_cb + @as(usize, @intCast(prev_tok)) * mc.dflash_selector_rank;
            const hp = &self.ctrl.h_proj[slot];
            var ctx_vec: [mc.dflash_selector_rank]f32 = undefined;
            for (0..mc.dflash_selector_rank) |r| {
                ctx_vec[r] = bf16_to_f32(p_row[r]) * hp[r];
            }

            var best_score: f32 = -1e30;
            var best_id: i32 = self.ctrl.cand_ids[slot][0];
            var best_trans: f32 = 0.0;
            var u0_trans: f32 = 0.0;
            for (0..mc.dflash_selector_top_k) |k| {
                const cid = self.ctrl.cand_ids[slot][k];
                if (cid < 0 or cid >= @as(i32, @intCast(mc.vocab_size))) continue;
                const s_row = self.succ_cb + @as(usize, @intCast(cid)) * mc.dflash_selector_rank;
                var trans: f32 = 0.0;
                var r: usize = 0;
                while (r < mc.dflash_selector_rank) : (r += 4) {
                    trans += ctx_vec[r + 0] * bf16_to_f32(s_row[r + 0]) +
                        ctx_vec[r + 1] * bf16_to_f32(s_row[r + 1]) +
                        ctx_vec[r + 2] * bf16_to_f32(s_row[r + 2]) +
                        ctx_vec[r + 3] * bf16_to_f32(s_row[r + 3]);
                }
                if (k == 0) u0_trans = trans;
                const raw_sc = self.ctrl.cand_vals[slot][k] + self.sel_scale * trans;
                const score = if (do_gumbel) blk: {
                    const soft = std.math.tanh(raw_sc * mc.output_multiplier * 0.05) * 20.0;
                    break :blk soft * inv_temp + gumbel_noise_cpu(seed, pos_u, @intCast(cid));
                } else raw_sc;
                if (score > best_score) {
                    best_score = score;
                    best_id = cid;
                    best_trans = trans;
                }
            }
            if (self.debug_steps > 0 and slot < 4) {
                tiger.print_stdout("  [df_sel pos={d} s={d}] u0={d}({d:.2}+t={d:.2}) u1={d}({d:.2}) -> pick={d}(sc={d:.2}, t={d:.2}) hp0..2=({d:.3},{d:.3},{d:.3})\n", .{
                    anchor_pos, slot,
                    self.ctrl.cand_ids[slot][0], self.ctrl.cand_vals[slot][0], u0_trans,
                    self.ctrl.cand_ids[slot][1], self.ctrl.cand_vals[slot][1],
                    best_id, best_score, best_trans,
                    hp[0], hp[1], hp[2],
                });
            }
            out_tokens[slot + 1] = best_id;
            prev_tok = best_id;
        }
        if (self.debug_steps > 0) self.debug_steps -= 1;
    }
};
