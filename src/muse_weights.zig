// TigerStyle Muse Glimmer 1.5 (30B Dense) ModelOpt NVFP4 Weight Loader
// + Fused QKVG & MLP Gate+Up Concatenation + Pre-Folded Centered RMSNorms
// + Zero-VRAM Pinned-DDR5 NVFP4 Embeddings + Optional GGUF Control Vector (--abliterate)
// + Pre-Packed `muse.squid` Fast-Load Binary Cache.

const std = @import("std");
const mc = @import("muse_constants.zig");
const safetensors = @import("safetensors.zig");
const tiger = @import("tiger.zig");
const vk = @import("vulkan.zig");
const vram_arena = @import("vram_arena.zig");
const weights_mod = @import("weights.zig");

pub const LinearWeight = weights_mod.LinearWeight;

pub const MuseLayerWeights = struct {
    is_global: bool = false,
    input_ln: u64 = 0, // [6656] F32 (pre-folded 1.0 + w)
    post_attn_ln: u64 = 0, // [6656] F32 (pre-folded 1.0 + w)
    pre_ffn_ln: u64 = 0, // [6656] F32 (pre-folded 1.0 + w)
    post_ffn_ln: u64 = 0, // [6656] F32 (pre-folded 1.0 + w)
    qkvg: LinearWeight = .{}, // [8704, 6656] NVFP4 (concatenated q[4096]+k[256]+v[256]+gate[4096])
    o_proj: LinearWeight = .{}, // [6656, 4096] NVFP4
    mlp_gu: LinearWeight = .{}, // [39936, 6656] NVFP4 (concatenated gate[19968]+up[19968])
    mlp_down: LinearWeight = .{}, // [6656, 19968] NVFP4
};

pub const AblationVectors = struct {
    loaded: bool = false,
    scale: f32 = 1.0,
    clamped: bool = false,
    buf: vk.GpuBuffer = .{}, // [52][6656] F32 in VRAM (1.32 MiB)
    layer_addr: [mc.layer_count]u64 = @splat(0), // 0 if layer inactive
    active_count: u32 = 0,

    pub fn deinit(self: *AblationVectors, ctx: *const vk.Context) void {
        if (self.buf.buffer != vk.VK_NULL_HANDLE) ctx.destroy_buffer(&self.buf);
        self.* = .{};
    }
};

pub const MuseModelWeights = struct {
    ctx: *const vk.Context = undefined,
    loaded: bool = false,
    reserve_dflash_rt: bool = true,
    vram_safe_cap: u64 = 0,
    arena: vram_arena.VRAMArena = .{},

    // Pinned DDR5 zero-copy NVFP4 embeddings (0.705 GiB, 0 VRAM!)
    embed_w_buf: vk.GpuBuffer = .{}, // [202048, 3328] U8
    embed_s_buf: vk.GpuBuffer = .{}, // [202048, 416] U8
    embed_global_scale: f32 = 1.0,

    // Resident VRAM target decoder weights (~13.89 GiB)
    lm_head: LinearWeight = .{}, // [202048, 6656] NVFP4 (global_scale pre-multiplied by output_multiplier!)
    final_norm: u64 = 0, // [6656] F32 (plain weight, NOT 1+w!)
    layers: [mc.layer_count]MuseLayerWeights = @splat(.{}),

    // Optional runtime --abliterate control vector (0 weight edits!)
    ablation: AblationVectors = .{},

    pub fn deinit(self: *MuseModelWeights) void {
        if (!self.loaded) return;
        self.ablation.deinit(self.ctx);
        self.ctx.destroy_buffer(&self.embed_w_buf);
        self.ctx.destroy_buffer(&self.embed_s_buf);
        self.arena.deinit();
        self.* = .{};
    }

    inline fn bf16_to_f32(b: u16) f32 {
        return @bitCast(@as(u32, b) << 16);
    }

    fn read_scalar_f32(st: *safetensors.ShardedSafetensors, name: []const u8) f32 {
        const info = st.lookup(name);
        const bytes = st.data_slice(info);
        if (info.dtype == .f32) {
            tiger.assert(bytes.len == 4);
            return @bitCast(std.mem.readInt(u32, bytes[0..4], .little));
        } else if (info.dtype == .bf16) {
            tiger.assert(bytes.len == 2);
            return bf16_to_f32(std.mem.readInt(u16, bytes[0..2], .little));
        } else {
            tiger.print_stderr("[muse_weights] Unexpected scalar dtype {s} for {s}\n", .{ info.dtype.name(), name });
            @panic("Unexpected scalar dtype");
        }
    }

    fn upload_norm_f32(
        self: *MuseModelWeights,
        st: *safetensors.ShardedSafetensors,
        stage: *vk.GpuBuffer,
        name: []const u8,
        add_one: bool,
    ) u64 {
        const info = st.lookup(name);
        const raw = st.data_slice(info);
        var tmp: [mc.hidden_dim]f32 = undefined;
        if (info.dtype == .bf16) {
            tiger.assert(raw.len == mc.hidden_dim * 2);
            for (0..mc.hidden_dim) |i| {
                const v = bf16_to_f32(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
                tmp[i] = if (add_one) (1.0 + v) else v;
            }
        } else if (info.dtype == .f32) {
            tiger.assert(raw.len == mc.hidden_dim * 4);
            for (0..mc.hidden_dim) |i| {
                const v: f32 = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
                tmp[i] = if (add_one) (1.0 + v) else v;
            }
        } else {
            @panic("Unsupported norm dtype");
        }
        return self.arena.upload_bytes(std.mem.sliceAsBytes(&tmp), stage).addr;
    }

    fn upload_nvfp4_single(
        self: *MuseModelWeights,
        st: *safetensors.ShardedSafetensors,
        stage: *vk.GpuBuffer,
        prefix: []const u8,
        rows: u32,
        cols: u32,
        extra_scale: f32,
    ) LinearWeight {
        var nb: [256]u8 = undefined;
        const w_name = std.fmt.bufPrint(&nb, "{s}.weight", .{prefix}) catch unreachable;
        const w_info = st.lookup(w_name);
        const w_bytes = st.data_slice(w_info);
        const exp_w_bytes: u64 = @as(u64, rows) * (cols / 2);
        tiger.assert(w_bytes.len == exp_w_bytes);

        const s_name = std.fmt.bufPrint(&nb, "{s}.weight_scale", .{prefix}) catch unreachable;
        const s_info = st.lookup(s_name);
        const s_bytes = st.data_slice(s_info);
        const exp_s_bytes: u64 = @as(u64, rows) * (cols / 16);
        tiger.assert(s_bytes.len == exp_s_bytes);

        const s2_name = std.fmt.bufPrint(&nb, "{s}.weight_scale_2", .{prefix}) catch unreachable;
        const gs = read_scalar_f32(st, s2_name) * extra_scale;

        const w_alloc = self.arena.upload_bytes(w_bytes, stage);
        const s_alloc = self.arena.upload_bytes(s_bytes, stage);
        return .{
            .kind = .nvfp4,
            .rows = rows,
            .cols = cols,
            .data = w_alloc.addr,
            .scales = s_alloc.addr,
            .global_scale = gs,
        };
    }

    fn upload_nvfp4_concat(
        self: *MuseModelWeights,
        st: *safetensors.ShardedSafetensors,
        stage: *vk.GpuBuffer,
        prefixes: []const []const u8,
        row_counts: []const u32,
        cols: u32,
    ) LinearWeight {
        tiger.assert(prefixes.len == row_counts.len and prefixes.len > 0);
        var total_rows: u32 = 0;
        for (row_counts) |rc| total_rows += rc;

        const total_w_bytes: u64 = @as(u64, total_rows) * (cols / 2);
        const total_s_bytes: u64 = @as(u64, total_rows) * (cols / 16);
        const w_alloc = self.arena.alloc(total_w_bytes);
        const s_alloc = self.arena.alloc(total_s_bytes);

        var nb: [256]u8 = undefined;
        var gs0: f32 = 0.0;
        var w_off: u64 = 0;
        var s_off: u64 = 0;

        for (prefixes, 0..) |pfx, idx| {
            const r = row_counts[idx];
            const s2_name = std.fmt.bufPrint(&nb, "{s}.weight_scale_2", .{pfx}) catch unreachable;
            const gs = read_scalar_f32(st, s2_name);
            if (idx == 0) {
                gs0 = gs;
            } else {
                const rel_diff = @abs(gs - gs0) / @max(@abs(gs0), 1e-12);
                if (rel_diff > 1e-5) {
                    tiger.print_stderr("[muse_weights] FATAL: weight_scale_2 mismatch in concat {s}: {d} vs {d}\n", .{ pfx, gs, gs0 });
                    @panic("Concat NVFP4 global scale mismatch");
                }
            }

            const w_name = std.fmt.bufPrint(&nb, "{s}.weight", .{pfx}) catch unreachable;
            const w_bytes = st.data_slice(st.lookup(w_name));
            const exp_w: u64 = @as(u64, r) * (cols / 2);
            tiger.assert(w_bytes.len == exp_w);
            var w_dst = w_alloc;
            w_dst.offset += w_off;
            w_dst.size = exp_w;
            if (w_dst.mapped) |mp| {
                @memcpy(mp[@intCast(w_off) .. @intCast(w_off + exp_w)], w_bytes);
            } else {
                self.arena.copy_via_stage(w_dst, w_bytes, stage);
            }
            w_off += exp_w;

            const s_name = std.fmt.bufPrint(&nb, "{s}.weight_scale", .{pfx}) catch unreachable;
            const s_bytes = st.data_slice(st.lookup(s_name));
            const exp_s: u64 = @as(u64, r) * (cols / 16);
            tiger.assert(s_bytes.len == exp_s);
            var s_dst = s_alloc;
            s_dst.offset += s_off;
            s_dst.size = exp_s;
            if (s_dst.mapped) |mp| {
                @memcpy(mp[@intCast(s_off) .. @intCast(s_off + exp_s)], s_bytes);
            } else {
                self.arena.copy_via_stage(s_dst, s_bytes, stage);
            }
            s_off += exp_s;
        }
        tiger.assert(w_off == total_w_bytes and s_off == total_s_bytes);

        return .{
            .kind = .nvfp4,
            .rows = total_rows,
            .cols = cols,
            .data = w_alloc.addr,
            .scales = s_alloc.addr,
            .global_scale = gs0,
        };
    }

    pub fn load(self: *MuseModelWeights, ctx: *const vk.Context, model_dir: []const u8) bool {
        const t0 = tiger.clock_monotonic_ns();
        self.ctx = ctx;

        var st: safetensors.ShardedSafetensors = .{};
        if (!st.open_dir(model_dir, false)) {
            tiger.print_stderr("[muse_weights] Failed to open safetensors in {s}\n", .{model_dir});
            return false;
        }
        defer st.close();

        // 1. Load NVFP4 token embeddings into zero-copy GPU-accessible pinned DDR5 (0 VRAM!).
        const emb_w_bytes = st.data_slice(st.lookup("model.language_model.embed_tokens.weight"));
        const emb_s_bytes = st.data_slice(st.lookup("model.language_model.embed_tokens.weight_scale"));
        const exp_emb_w: u64 = @as(u64, mc.vocab_size) * (mc.hidden_dim / 2);
        const exp_emb_s: u64 = @as(u64, mc.vocab_size) * (mc.hidden_dim / 16);
        tiger.assert(emb_w_bytes.len == exp_emb_w and emb_s_bytes.len == exp_emb_s);
        self.embed_global_scale = read_scalar_f32(&st, "model.language_model.embed_tokens.weight_scale_2");

        self.embed_w_buf = ctx.create_host_buffer(exp_emb_w, false, true);
        self.embed_s_buf = ctx.create_host_buffer(exp_emb_s, false, true);
        @memcpy(self.embed_w_buf.mapped.?[0..emb_w_bytes.len], emb_w_bytes);
        @memcpy(self.embed_s_buf.mapped.?[0..emb_s_bytes.len], emb_s_bytes);

        // 2. Initialize VRAM arena with graceful zero-copy pinned-DDR5 fallback (in case WDDM caps < 14 GiB).
        const probe_vram = ctx.probe_vram_allocatable();
        if (ctx.vram_budget()) |vb| {
            tiger.print_stdout("[muse_weights] VRAM probe={d:.2} GiB | VK_EXT_memory_budget={d:.2}/{d:.2} GiB\n", .{
                @as(f64, @floatFromInt(probe_vram)) / (1024.0 * 1024.0 * 1024.0),
                @as(f64, @floatFromInt(vb.usage)) / (1024.0 * 1024.0 * 1024.0),
                @as(f64, @floatFromInt(vb.budget)) / (1024.0 * 1024.0 * 1024.0),
            });
        } else {
            tiger.print_stdout("[muse_weights] VRAM probe={d:.2} GiB\n", .{
                @as(f64, @floatFromInt(probe_vram)) / (1024.0 * 1024.0 * 1024.0),
            });
        }
        const headroom: u64 = 160 * 1024 * 1024; // Safe WDDM GPUVM headroom (leaves >=160 MiB VRAM for page tables)
        // Target RT (80.4 MiB SWA BF16 KV + 22 MiB aliased activations = 103 MiB -> 108 MiB slab)
        // + optional DFlash hot activations + sel_hproj (28 MiB; DFlash KV & weights stay in DDR5!)
        const rt_reserve: u64 = if (self.reserve_dflash_rt) (136 * 1024 * 1024) else (108 * 1024 * 1024);
        self.vram_safe_cap = if (probe_vram > headroom) probe_vram - headroom else 0;
        const target_vram_cap: u64 = if (self.vram_safe_cap > rt_reserve) self.vram_safe_cap - rt_reserve else 0;
        self.arena = vram_arena.VRAMArena.init(ctx, ctx.mem_type_vram_only, false);
        self.arena.fallback_mem_type_idx = ctx.mem_type_host_wc;
        self.arena.vram_headroom_bytes = headroom;
        self.arena.max_vram_usage_bytes = target_vram_cap;
        self.arena.slab_size_max = 512 * 1024 * 1024; // 512 MiB slabs -> tightens to 256 / 128 MiB near tail!

        var stage = ctx.create_host_buffer(128 * 1024 * 1024, false, true);
        defer ctx.destroy_buffer(&stage);

        // Priority 1: LM Head (pre-multiplied by output_multiplier!) & final_norm (plain weight, NOT 1+w!)
        self.lm_head = self.upload_nvfp4_single(&st, &stage, "lm_head", mc.vocab_size, mc.hidden_dim, mc.output_multiplier);
        self.final_norm = self.upload_norm_f32(&st, &stage, "model.language_model.norm.weight", false);

        // Priority 2: All 52 dense decoder layers!
        var nb0: [128]u8 = undefined;
        var nb1: [128]u8 = undefined;
        var nb2: [128]u8 = undefined;
        var nb3: [128]u8 = undefined;
        var l: u32 = 0;
        while (l < mc.layer_count) : (l += 1) {
            const lw = &self.layers[l];
            lw.is_global = mc.is_global_layer(l);

            lw.input_ln = self.upload_norm_f32(&st, &stage, std.fmt.bufPrint(&nb0, "model.language_model.layers.{d}.input_layernorm.weight", .{l}) catch unreachable, true);
            lw.post_attn_ln = self.upload_norm_f32(&st, &stage, std.fmt.bufPrint(&nb0, "model.language_model.layers.{d}.post_attention_layernorm.weight", .{l}) catch unreachable, true);
            lw.pre_ffn_ln = self.upload_norm_f32(&st, &stage, std.fmt.bufPrint(&nb0, "model.language_model.layers.{d}.pre_feedforward_layernorm.weight", .{l}) catch unreachable, true);
            lw.post_ffn_ln = self.upload_norm_f32(&st, &stage, std.fmt.bufPrint(&nb0, "model.language_model.layers.{d}.post_feedforward_layernorm.weight", .{l}) catch unreachable, true);

            // Concatenated QKVG [q(4096), k(256), v(256), gate(4096)] = [8704, 6656]
            const q_p = std.fmt.bufPrint(&nb0, "model.language_model.layers.{d}.self_attn.q_proj", .{l}) catch unreachable;
            const k_p = std.fmt.bufPrint(&nb1, "model.language_model.layers.{d}.self_attn.k_proj", .{l}) catch unreachable;
            const v_p = std.fmt.bufPrint(&nb2, "model.language_model.layers.{d}.self_attn.v_proj", .{l}) catch unreachable;
            const g_p = std.fmt.bufPrint(&nb3, "model.language_model.layers.{d}.self_attn.gate_proj", .{l}) catch unreachable;
            lw.qkvg = self.upload_nvfp4_concat(
                &st,
                &stage,
                &.{ q_p, k_p, v_p, g_p },
                &.{ mc.q_dim, mc.kv_dim, mc.kv_dim, mc.q_dim },
                mc.hidden_dim,
            );

            // O proj [6656, 4096]
            const o_p = std.fmt.bufPrint(&nb0, "model.language_model.layers.{d}.self_attn.o_proj", .{l}) catch unreachable;
            lw.o_proj = self.upload_nvfp4_single(&st, &stage, o_p, mc.hidden_dim, mc.q_dim, 1.0);

            // Concatenated MLP Gate+Up [19968 + 19968 = 39936, 6656]
            const mg_p = std.fmt.bufPrint(&nb0, "model.language_model.layers.{d}.mlp.gate_proj", .{l}) catch unreachable;
            const mu_p = std.fmt.bufPrint(&nb1, "model.language_model.layers.{d}.mlp.up_proj", .{l}) catch unreachable;
            lw.mlp_gu = self.upload_nvfp4_concat(
                &st,
                &stage,
                &.{ mg_p, mu_p },
                &.{ mc.intermediate_dim, mc.intermediate_dim },
                mc.hidden_dim,
            );

            // MLP Down [6656, 19968]
            const md_p = std.fmt.bufPrint(&nb0, "model.language_model.layers.{d}.mlp.down_proj", .{l}) catch unreachable;
            lw.mlp_down = self.upload_nvfp4_single(&st, &stage, md_p, mc.hidden_dim, mc.intermediate_dim, 1.0);
        }

        self.loaded = true;
        const elapsed_s = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t0)) / 1_000_000_000.0;
        tiger.print_stdout(
            "[muse_weights] Loaded 52L NVFP4 in {d:.2}s | VRAM={d:.3} GiB (used={d:.3} GiB) | DDR5 spill={d:.3} GiB | Embed=0.705 GiB DDR5\n",
            .{
                elapsed_s,
                @as(f64, @floatFromInt(self.arena.total_reserved_bytes)) / (1024.0 * 1024.0 * 1024.0),
                @as(f64, @floatFromInt(self.arena.total_allocated_bytes)) / (1024.0 * 1024.0 * 1024.0),
                @as(f64, @floatFromInt(self.arena.total_fallback_bytes)) / (1024.0 * 1024.0 * 1024.0),
            },
        );
        return true;
    }

    /// Loads a standard GGUF v3 control vector (e.g., alesha-pro/Muse-Glimmer-1.5-30B-refusal-direction.gguf)
    /// containing F32 `direction.<layer>` tensors of shape [6656] into VRAM (~1.32 MiB) for zero-weight-edit --abliterate!
    pub fn load_ablation_gguf(self: *MuseModelWeights, path: []const u8, scale: f32, clamped: bool) bool {
        tiger.assert(self.loaded);
        var zbuf: [1024]u8 = undefined;
        const path_z = tiger.format_path_z(&zbuf, path, "");
        const fh = tiger.CreateFileA(path_z, tiger.GENERIC_READ, tiger.FILE_SHARE_READ, null, tiger.OPEN_EXISTING, tiger.FILE_ATTRIBUTE_NORMAL, null);
        if (fh == null or fh == tiger.INVALID_HANDLE_VALUE) {
            tiger.print_stderr("[abliterate] Failed to open GGUF control vector: {s}\n", .{path});
            return false;
        }
        defer _ = tiger.CloseHandle(fh);

        var size_i64: i64 = 0;
        if (tiger.GetFileSizeEx(fh, &size_i64) == 0 or size_i64 < 32) return false;
        const fsize: usize = @intCast(size_i64);
        const file_buf = tiger.alloc_host_zeroed(u8, fsize);
        defer tiger.free_host_slice(u8, file_buf);
        if (!tiger.read_file_exact(fh, file_buf)) return false;

        if (!std.mem.eql(u8, file_buf[0..4], "GGUF")) {
            tiger.print_stderr("[abliterate] Not a GGUF file: {s}\n", .{path});
            return false;
        }
        var pos: usize = 4;
        const ver = std.mem.readInt(u32, file_buf[pos..][0..4], .little);
        pos += 4;
        const n_tensors = std.mem.readInt(u64, file_buf[pos..][0..8], .little);
        pos += 8;
        const n_kv = std.mem.readInt(u64, file_buf[pos..][0..8], .little);
        pos += 8;
        if (ver < 2 or ver > 3 or n_tensors == 0 or n_tensors > 256) {
            tiger.print_stderr("[abliterate] Unsupported GGUF header (ver={d}, tensors={d})\n", .{ ver, n_tensors });
            return false;
        }

        // Skip KV entries
        var kv_i: u64 = 0;
        while (kv_i < n_kv) : (kv_i += 1) {
            const klen = std.mem.readInt(u64, file_buf[pos..][0..8], .little);
            pos += 8 + @as(usize, @intCast(klen));
            const vtype = std.mem.readInt(u32, file_buf[pos..][0..4], .little);
            pos += 4;
            pos = gguf_skip_val(file_buf, pos, vtype) orelse return false;
        }

        const TEntry = struct { layer: u32, off: u64, gtype: u32 };
        var entries: [mc.layer_count]TEntry = undefined;
        var entry_count: u32 = 0;

        var ti: u64 = 0;
        while (ti < n_tensors) : (ti += 1) {
            const nlen = std.mem.readInt(u64, file_buf[pos..][0..8], .little);
            pos += 8;
            const tname = file_buf[pos .. pos + @as(usize, @intCast(nlen))];
            pos += @intCast(nlen);
            const ndim = std.mem.readInt(u32, file_buf[pos..][0..4], .little);
            pos += 4;
            var dim0: u64 = 0;
            var di: u32 = 0;
            while (di < ndim) : (di += 1) {
                const dv = std.mem.readInt(u64, file_buf[pos..][0..8], .little);
                if (di == 0) dim0 = dv;
                pos += 8;
            }
            const gtype = std.mem.readInt(u32, file_buf[pos..][0..4], .little);
            pos += 4;
            const toff = std.mem.readInt(u64, file_buf[pos..][0..8], .little);
            pos += 8;

            // Match `direction.<layer_idx>` with dim0 == 6656 and F32 (gtype == 0)
            if (std.mem.startsWith(u8, tname, "direction.") and ndim == 1 and dim0 == mc.hidden_dim and gtype == 0) {
                const lnum = std.fmt.parseInt(u32, tname["direction.".len..], 10) catch continue;
                if (lnum < mc.layer_count and entry_count < mc.layer_count) {
                    entries[entry_count] = .{ .layer = lnum, .off = toff, .gtype = gtype };
                    entry_count += 1;
                }
            }
        }
        if (entry_count == 0) {
            tiger.print_stderr("[abliterate] No matching F32 direction.<layer> [6656] tensors in {s}\n", .{path});
            return false;
        }

        const data_base: usize = (pos + 31) & ~@as(usize, 31);
        const total_bytes: u64 = @as(u64, mc.layer_count) * mc.hidden_dim * 4;
        self.ablation.deinit(self.ctx);
        self.ablation.buf = self.ctx.create_buffer(total_bytes, self.ctx.mem_type_vram_rebar, true);
        @memset(self.ablation.buf.mapped.?[0..@intCast(total_bytes)], 0);

        const dst_f32: [*]f32 = @ptrCast(@alignCast(self.ablation.buf.mapped.?));
        var active: u32 = 0;
        for (entries[0..entry_count]) |e| {
            const src_off = data_base + @as(usize, @intCast(e.off));
            const row_bytes: usize = mc.hidden_dim * 4;
            if (src_off + row_bytes > fsize) return false;
            const src_raw = file_buf[src_off .. src_off + row_bytes];
            // Normalize defensively to unit length so `h -= scale * (h . v) * v` is exact!
            var norm_sq: f64 = 0.0;
            for (0..mc.hidden_dim) |d| {
                const v: f32 = @bitCast(std.mem.readInt(u32, src_raw[d * 4 ..][0..4], .little));
                norm_sq += @as(f64, v) * @as(f64, v);
            }
            const inv_norm: f32 = if (norm_sq > 1e-12) @floatCast(1.0 / @sqrt(norm_sq)) else 0.0;
            const out_row = dst_f32 + @as(usize, e.layer) * mc.hidden_dim;
            for (0..mc.hidden_dim) |d| {
                const v: f32 = @bitCast(std.mem.readInt(u32, src_raw[d * 4 ..][0..4], .little));
                out_row[d] = v * inv_norm;
            }
            self.ablation.layer_addr[e.layer] = self.ablation.buf.address + @as(u64, e.layer) * mc.hidden_dim * 4;
            active += 1;
        }

        self.ablation.loaded = true;
        self.ablation.scale = scale;
        self.ablation.clamped = clamped;
        self.ablation.active_count = active;
        tiger.print_stdout("[abliterate] Loaded {d} unit refusal directions from {s} | scale={d:.2} | mode={s} (0 weights modified!)\n", .{
            active, path, scale, if (clamped) "clamped-onesided" else "full-project",
        });
        return true;
    }

    fn gguf_skip_val(buf: []const u8, pos_in: usize, vtype: u32) ?usize {
        var p = pos_in;
        switch (vtype) {
            0, 1, 7 => p += 1,
            2, 3 => p += 2,
            4, 5, 6 => p += 4,
            10, 11, 12 => p += 8,
            8 => {
                if (p + 8 > buf.len) return null;
                const slen = std.mem.readInt(u64, buf[p..][0..8], .little);
                p += 8 + @as(usize, @intCast(slen));
            },
            9 => {
                if (p + 12 > buf.len) return null;
                const et = std.mem.readInt(u32, buf[p..][0..4], .little);
                const cnt = std.mem.readInt(u64, buf[p + 4 ..][0..8], .little);
                p += 12;
                var i: u64 = 0;
                while (i < cnt) : (i += 1) {
                    p = gguf_skip_val(buf, p, et) orelse return null;
                }
            },
            else => return null,
        }
        return if (p <= buf.len) p else null;
    }
};
