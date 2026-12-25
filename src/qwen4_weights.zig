// TigerStyle Qwen4-35B-A3B-NVFP4 Weight Loader + Dynamic LRU Hot-Expert VRAM Cache
// + Zero-Copy mmap PLE N-gram Table (shards 1..5 on NVMe SSD, 2 KB/tok read).
//
// Target checkpoint: RadixArk/Qwen4-35B-A3B-NVFP4 (11 shards, 124,267 tensors).
//   - Shards 0..4 (20.48 GB): FP8-E4M3 PLE n-gram table, kept mmap'd directly on disk (0 VRAM).
//   - Shards 5..9 (24.78 GB): 40 LM layers + embed_tokens + lm_head (vision & MTP skipped).
//   - Routed experts (10,240 x 1.6875 MiB = 16.875 GiB): already native ModelOpt NVFP4!
//     Interleaved gate+up -> w13 on load; hot experts live in VRAM slabs, cold experts in
//     GPU-accessible pinned DDR5 (<= ~5.5 GiB), swapped via a 1-spare-slot LRU pool.

const std = @import("std");
const constants = @import("constants.zig");
const q4c = @import("qwen4_constants.zig");
const safetensors = @import("safetensors.zig");
const tiger = @import("tiger.zig");
const vk = @import("vulkan.zig");
const vram_arena = @import("vram_arena.zig");
const weights_mod = @import("weights.zig");

const LinearWeight = weights_mod.LinearWeight;
const spv_pack_bf16 align(4) = @embedFile("spv_pack_bf16_nvfp4");

const PackBf16PC = extern struct {
    src_addr: u64,
    dst_w_addr: u64,
    dst_s_addr: u64,
    amax_addr: u64,
    total_elems: u32,
    mode: u32,
};

pub const HyperConnWeights = struct {
    hc_norm: u64 = 0, // [8192] BF16 (Gemma 1+w)
    down: LinearWeight = .{}, // [256, 8192] NVFP4
    up: LinearWeight = .{}, // [8192, 256] NVFP4
    block_inject: LinearWeight = .{}, // [4, 8192] BF16 (unused on final mixer)
};

pub const GdnLayerWeights = struct {
    in_proj_qkvz: LinearWeight = .{}, // [12288, 2048] per-row INT8 (concatenated qkv[8192] + z[4096])
    in_proj_ab: LinearWeight = .{}, // [64, 2048] exact BF16 (concatenated a[32] + b[32])
    conv1d_w: u64 = 0, // [8192, 4] BF16
    a_log: u64 = 0, // [32] F32
    dt_bias: u64 = 0, // [32] F32
    norm_w: u64 = 0, // [128] F32 (plain weight, NOT 1+w!)
    out_proj: LinearWeight = .{}, // [2048, 4096] per-row INT8
};

pub const QsaLayerWeights = struct {
    qkv_idx_proj: LinearWeight = .{}, // [9856, 2048] per-row INT8 (concatenated q[8192]+k[512]+v[512]+idx_qk[640])
    o_proj: LinearWeight = .{}, // [2048, 4096] per-row INT8
    q_norm: u64 = 0, // [256] F32 (Gemma 1+w)
    k_norm: u64 = 0, // [256] F32 (Gemma 1+w)
    idx_q_norm: u64 = 0, // [128] F32 (Gemma 1+w)
    idx_k_norm: u64 = 0, // [128] F32 (Gemma 1+w)
};

pub const PleWeights = struct {
    key_proj: LinearWeight = .{}, // [8192, 2048] NVFP4
    value_proj: LinearWeight = .{}, // [2048, 2048] NVFP4
    norm_key: u64 = 0, // [8192] BF16 (Gemma 1+w, group 2048)
    norm_query: u64 = 0, // [8192] BF16 (Gemma 1+w, group 2048)
    norm_conv: u64 = 0, // [8192] BF16 (Gemma 1+w, group 2048)
    conv1d_w: u64 = 0, // [8192, 4] BF16 (dilation=3)

    // Direct mmap'd FP8-E4M3 table from shards 0..4 (20.48 GB on NVMe, 0 VRAM!)
    shard_ptrs: [q4c.ple_ngram_shards]?[*]const u8 = @splat(null),
    shard_rows: [q4c.ple_ngram_shards]u32 = @splat(0),
    shard_row_offsets: [q4c.ple_ngram_shards + 1]u64 = @splat(0),
    total_rows: u64 = 0,
    weight_scale: f32 = 1.0,
    multipliers: [q4c.ple_ngram_size]i64 = @splat(0),
    head_vocab_sizes: [q4c.ple_num_heads]i64 = @splat(0),
    head_offsets: [q4c.ple_num_heads]i64 = @splat(0),
    fp8_f32_lut: [256]f32 = @splat(0.0),

    /// Computes exact Qwen4 Layer-1 PLE n-gram embedding for a single token with its 2 prior
    /// tokens (pre-masked to pad_token_id=248044 across EOS boundaries) into 2048 FP16 values.
    pub fn lookup_token_f16(self: *const PleWeights, prev2: i32, prev1: i32, cur: i32, out_f16: [*]u16) void {
        const eos = q4c.pad_token_id;
        // _shift_right_ignore_eos semantics: if cur == eos, prev1/prev2 are masked to eos;
        // if prev1 == eos, prev2 is masked to eos.
        const t0: i64 = cur;
        const t1: i64 = if (cur == eos) eos else prev1;
        const t2: i64 = if (cur == eos or prev1 == eos) eos else prev2;

        const m0 = t0 * self.multipliers[0];
        const m_bi = m0 ^ (t1 * self.multipliers[1]);
        const m_tri = m_bi ^ (t2 * self.multipliers[2]);

        var h: u32 = 0;
        while (h < q4c.ple_num_heads) : (h += 1) {
            const mixed: i64 = if (h < q4c.ple_heads_per_ngram) m_bi else m_tri;
            const vs: i64 = self.head_vocab_sizes[h];
            const rem: i64 = @mod(mixed, vs);
            const row: u64 = @intCast(rem + self.head_offsets[h]);
            const rptr = self.row_ptr(row);
            const dst = out_f16 + @as(usize, h) * q4c.ple_head_dim;
            var d: usize = 0;
            while (d < q4c.ple_head_dim) : (d += 1) {
                dst[d] = f32_to_f16_bits(self.fp8_f32_lut[rptr[d]]);
            }
        }
    }

    /// Collects the 8 mmap row addresses for a single token without dereferencing them (0 page faults).
    inline fn collect_token_ranges(self: *const PleWeights, prev2: i32, prev1: i32, cur: i32, out: *[q4c.ple_num_heads]tiger.Win32MemoryRangeEntry) void {
        const eos = q4c.pad_token_id;
        const t0: i64 = cur;
        const t1: i64 = if (cur == eos) eos else prev1;
        const t2: i64 = if (cur == eos or prev1 == eos) eos else prev2;

        const m0 = t0 * self.multipliers[0];
        const m_bi = m0 ^ (t1 * self.multipliers[1]);
        const m_tri = m_bi ^ (t2 * self.multipliers[2]);

        var h: u32 = 0;
        while (h < q4c.ple_num_heads) : (h += 1) {
            const mixed: i64 = if (h < q4c.ple_heads_per_ngram) m_bi else m_tri;
            const vs: i64 = self.head_vocab_sizes[h];
            const rem: i64 = @mod(mixed, vs);
            const row: u64 = @intCast(rem + self.head_offsets[h]);
            out[h] = .{
                .VirtualAddress = @ptrCast(self.row_ptr(row)),
                .NumberOfBytes = q4c.ple_head_dim,
            };
        }
    }

    /// Batch-prefetches PLE mmap pages for `tokens` at high NVMe queue depth via PrefetchVirtualMemory.
    /// Eliminates serialized QD=1 NVMe page faults across the 20.48 GB mmap'd table on cold prompts & decode!
    pub fn prefetch_sequence(self: *const PleWeights, tokens: []const i32, init_prev2: i32, init_prev1: i32) void {
        if (tokens.len == 0 or self.total_rows == 0) return;
        const max_batch_toks: usize = 512;
        var entries: [max_batch_toks * q4c.ple_num_heads]tiger.Win32MemoryRangeEntry = undefined;
        var p2 = init_prev2;
        var p1 = init_prev1;
        var i: usize = 0;
        while (i < tokens.len) {
            const take = @min(max_batch_toks, tokens.len - i);
            var k: usize = 0;
            while (k < take) : (k += 1) {
                const tok = tokens[i + k];
                self.collect_token_ranges(p2, p1, tok, @ptrCast(&entries[k * q4c.ple_num_heads]));
                if (tok == q4c.pad_token_id) {
                    p2 = q4c.pad_token_id;
                    p1 = q4c.pad_token_id;
                } else {
                    p2 = p1;
                    p1 = tok;
                }
            }
            tiger.prefetch_virtual_memory(entries[0 .. take * q4c.ple_num_heads]);
            i += take;
        }
    }

    inline fn row_ptr(self: *const PleWeights, global_row: u64) [*]const u8 {
        tiger.assert(global_row < self.total_rows);
        // Almost all shards have identical row count (1,250,028), so direct guess + tiny adjust is O(1).
        var s: u32 = @intCast(@min(global_row / self.shard_rows[0], q4c.ple_ngram_shards - 1));
        while (s + 1 < q4c.ple_ngram_shards and global_row >= self.shard_row_offsets[s + 1]) : (s += 1) {}
        while (s > 0 and global_row < self.shard_row_offsets[s]) : (s -= 1) {}
        const local_row = global_row - self.shard_row_offsets[s];
        return self.shard_ptrs[s].? + @as(usize, @intCast(local_row)) * q4c.ple_head_dim;
    }
};

pub const Qwen4LayerWeights = struct {
    is_qsa: bool = false,
    attn_hc: HyperConnWeights = .{},
    mlp_hc: HyperConnWeights = .{},
    gdn: GdnLayerWeights = .{},
    qsa: QsaLayerWeights = .{},
    router: LinearWeight = .{}, // [256, 2048] BF16
    shared_gate_up: LinearWeight = .{}, // [1024, 2048] NVFP4 (rows 0..511 = gate, 512..1023 = up)
    shared_down: LinearWeight = .{}, // [2048, 512] NVFP4
    shared_expert_gate: u64 = 0, // [2048] F32
    w13_exp_scales: u64 = 0, // [256, 2] F32 (gate_sc, up_sc)
    w2_exp_scales: u64 = 0, // [256] F32 (down_sc)
};

// Dynamic LRU Expert Cache:
// Every expert (layer l, id e) resides in EITHER a VRAM slot [0..vram_per_layer) OR a pinned-DDR5
// slot [0..host_per_layer). A single 1.6875 MiB spare pinned-DDR5 slot enables zero-writeback
// swap promotion via two vkCmdCopyBuffer calls (V -> spare, C -> V) between decode steps!
const SlotLoc = struct {
    buf: vk.VkBuffer = vk.VK_NULL_HANDLE,
    offset: u64 = 0,
    addr: u64 = 0,
    mapped: ?[*]u8 = null,
};

pub const ExpertLruCache = struct {
    pub const spare_pool_slots: u32 = 32;
    pub const SwapReq = struct { l: u32, cold_e: u32, vram_slot: u32, victim_e: u32, host_slot: u32 };

    vram_per_layer: u32 = 0,
    host_per_layer: u32 = 0,

    // Slab buffers backing the VRAM and pinned-DDR5 expert pools
    vram_slabs: [16]vk.GpuBuffer = @splat(.{}),
    vram_slab_count: u32 = 0,
    host_slabs: [16]vk.GpuBuffer = @splat(.{}),
    host_slab_count: u32 = 0,
    spare_host_pool: vk.GpuBuffer = .{}, // 32 x 1.6875 MiB = 54 MiB spare slots for parallel 1-barrier DMA swaps!
    spare_locs: [spare_pool_slots]SlotLoc = @splat(.{}),

    // Per-layer physical slot locations (host-side arrays)
    vram_slots: []SlotLoc = &.{}, // [layer_count * vram_per_layer]
    host_slots: []SlotLoc = &.{}, // [layer_count * host_per_layer]
    // Which expert currently occupies each VRAM slot, and its last-used tick
    vram_owner: []u16 = &.{}, // [layer_count * vram_per_layer]
    vram_last_tick: []u64 = &.{}, // [layer_count * vram_per_layer]

    // Per-expert residence & 2-hit admission tracking (eliminates 1-off cold thrashing!)
    is_in_vram: [q4c.layer_count][q4c.expert_count]bool = @splat(@splat(false)),
    slot_of_expert: [q4c.layer_count][q4c.expert_count]u16 = @splat(@splat(0)),
    cold_hits: [q4c.layer_count][q4c.expert_count]u16 = @splat(@splat(0)),
    pending_ready: u32 = 0,

    // Coherent GPU-readable indirection tables (one contiguous ReBAR VRAM buffer):
    //   [layer][256] u64 x 4 tables: w13_w, w13_s, w2_w, w2_s
    //   followed by [layer][8] u32 vram_mask (256-bit residency mask per layer for hot/cold routing!)
    table_buf: vk.GpuBuffer = .{},
    w13_w_base: u64 = 0,
    w13_s_base: u64 = 0,
    w2_w_base: u64 = 0,
    w2_s_base: u64 = 0,
    vram_mask_base: u64 = 0,
    table_u64: [*]u64 = undefined,
    vram_mask_u32: [*]u32 = undefined,

    // Optional global frequency recorder (attached only by `calibrate-experts`; null in normal inference).
    freq_counts: ?*[q4c.layer_count][q4c.expert_count]u64 = null,
    freq_tokens: u64 = 0,

    tick: u64 = 1,
    total_hits: u64 = 0,
    total_misses: u64 = 0,
    total_promotions: u64 = 0,

    pub fn init(
        self: *ExpertLruCache,
        ctx: *const vk.Context,
        vram_per_layer_in: u32,
        initial_order: ?*const [q4c.layer_count][q4c.expert_count]u16,
    ) void {
        const vpl = @min(vram_per_layer_in, q4c.expert_count);
        const hpl = q4c.expert_count - vpl;
        self.vram_per_layer = vpl;
        self.host_per_layer = hpl;
        self.vram_slab_count = 0;
        self.host_slab_count = 0;

        // Allocate coherent indirection table: 40 * 256 * 4 * 8 B = 320 KiB + 40 * 8 * 4 B vram_mask = 321.25 KiB.
        const table_elems: usize = @as(usize, q4c.layer_count) * q4c.expert_count * 4;
        const mask_words: usize = @as(usize, q4c.layer_count) * (q4c.expert_count / 32);
        const table_bytes: u64 = @as(u64, table_elems) * 8 + @as(u64, mask_words) * 4;
        // Place the 321 KiB table in ReBAR VRAM (DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT) so every
        // moe_up task / moe_down expert iteration reads its base pointers from local, L2-cacheable VRAM
        // instead of paying a serialized PCIe round trip per lookup. SQUID_TABLE_HOST=1 restores DDR5.
        var tb_env: [8]u8 = undefined;
        const tb_host = tiger.GetEnvironmentVariableA("SQUID_TABLE_HOST", &tb_env, tb_env.len) > 0 and tb_env[0] == '1';
        self.table_buf = blk: {
            if (!tb_host and ctx.mem_type_vram_rebar != std.math.maxInt(u32)) {
                if (ctx.try_create_buffer(table_bytes, ctx.mem_type_vram_rebar, true)) |b| break :blk b;
            }
            break :blk ctx.create_host_buffer(table_bytes, false, true);
        };
        self.table_u64 = @ptrCast(@alignCast(self.table_buf.mapped.?));
        const stride_bytes: u64 = @as(u64, q4c.layer_count) * q4c.expert_count * 8;
        self.w13_w_base = self.table_buf.address + 0 * stride_bytes;
        self.w13_s_base = self.table_buf.address + 1 * stride_bytes;
        self.w2_w_base = self.table_buf.address + 2 * stride_bytes;
        self.w2_s_base = self.table_buf.address + 3 * stride_bytes;
        self.vram_mask_base = self.table_buf.address + 4 * stride_bytes;
        self.vram_mask_u32 = @ptrCast(@alignCast(self.table_buf.mapped.? + @as(usize, @intCast(4 * stride_bytes))));
        @memset(self.vram_mask_u32[0..mask_words], 0);

        const total_vram_slots: usize = @as(usize, q4c.layer_count) * vpl;
        const total_host_slots: usize = @as(usize, q4c.layer_count) * hpl;
        if (total_vram_slots > 0) {
            self.vram_slots = tiger.alloc_host_zeroed(SlotLoc, total_vram_slots);
            self.vram_owner = tiger.alloc_host_zeroed(u16, total_vram_slots);
            self.vram_last_tick = tiger.alloc_host_zeroed(u64, total_vram_slots);
        }
        if (total_host_slots > 0) {
            self.host_slots = tiger.alloc_host_zeroed(SlotLoc, total_host_slots);
            self.spare_host_pool = ctx.create_host_buffer(@as(u64, spare_pool_slots) * q4c.expert_slot_bytes, false, true);
            var sp: u32 = 0;
            while (sp < spare_pool_slots) : (sp += 1) {
                const off = @as(u64, sp) * q4c.expert_slot_bytes;
                self.spare_locs[sp] = .{
                    .buf = self.spare_host_pool.buffer,
                    .offset = off,
                    .addr = self.spare_host_pool.address + off,
                    .mapped = self.spare_host_pool.mapped.? + @as(usize, @intCast(off)),
                };
            }
        }

        // Pack VRAM slots into <= 1.5 GiB slabs (~900 experts/slab) so WDDM never rejects a huge alloc.
        const slots_per_slab: usize = 800; // 800 * 1.6875 MiB = 1.35 GiB
        var idx: usize = 0;
        while (idx < total_vram_slots) {
            const take = @min(slots_per_slab, total_vram_slots - idx);
            const bytes = @as(u64, take) * q4c.expert_slot_bytes;
            tiger.assert(self.vram_slab_count < self.vram_slabs.len);
            const sb = ctx.create_buffer(bytes, ctx.mem_type_vram_only, false);
            self.vram_slabs[self.vram_slab_count] = sb;
            self.vram_slab_count += 1;
            var k: usize = 0;
            while (k < take) : (k += 1) {
                const off = @as(u64, k) * q4c.expert_slot_bytes;
                self.vram_slots[idx + k] = .{ .buf = sb.buffer, .offset = off, .addr = sb.address + off };
            }
            idx += take;
        }

        // Pack cold host-pinned slots into <= 1.35 GiB slabs.
        idx = 0;
        while (idx < total_host_slots) {
            const take = @min(slots_per_slab, total_host_slots - idx);
            const bytes = @as(u64, take) * q4c.expert_slot_bytes;
            tiger.assert(self.host_slab_count < self.host_slabs.len);
            const sb = ctx.create_host_buffer(bytes, false, true);
            self.host_slabs[self.host_slab_count] = sb;
            self.host_slab_count += 1;
            var k: usize = 0;
            while (k < take) : (k += 1) {
                const off = @as(u64, k) * q4c.expert_slot_bytes;
                self.host_slots[idx + k] = .{
                    .buf = sb.buffer,
                    .offset = off,
                    .addr = sb.address + off,
                    .mapped = sb.mapped.? + @as(usize, @intCast(off)),
                };
            }
            idx += take;
        }

        // Initial placement: rank r in [0..vpl) -> VRAM slot r, rank r in [vpl..256) -> pinned DDR5.
        // Assign descending initial ticks (vpl..1) by rank so any Turn-1 eviction drops the coldest
        // pre-seeded expert (rank vpl-1) rather than rank 0, while any dynamically hit expert gets
        // tick >= 258 and immediately overrides the static prior.
        self.tick = @as(u64, q4c.expert_count) + 1;
        var l: u32 = 0;
        while (l < q4c.layer_count) : (l += 1) {
            var r: u32 = 0;
            while (r < q4c.expert_count) : (r += 1) {
                const e: u32 = if (initial_order) |ord| ord[l][r] else r;
                if (r < vpl) {
                    self.is_in_vram[l][e] = true;
                    self.slot_of_expert[l][e] = @intCast(r);
                    const si = @as(usize, l) * vpl + r;
                    self.vram_owner[si] = @intCast(e);
                    self.vram_last_tick[si] = @as(u64, vpl - r);
                    self.set_table_entry(l, e, self.vram_slots[si].addr, true);
                } else {
                    const hs: u32 = r - vpl;
                    self.is_in_vram[l][e] = false;
                    self.slot_of_expert[l][e] = @intCast(hs);
                    const si = @as(usize, l) * hpl + hs;
                    self.set_table_entry(l, e, self.host_slots[si].addr, false);
                }
            }
        }
    }

    pub fn deinit(self: *ExpertLruCache, ctx: *const vk.Context) void {
        var i: u32 = 0;
        while (i < self.vram_slab_count) : (i += 1) ctx.destroy_buffer(&self.vram_slabs[i]);
        i = 0;
        while (i < self.host_slab_count) : (i += 1) ctx.destroy_buffer(&self.host_slabs[i]);
        ctx.destroy_buffer(&self.spare_host_pool);
        ctx.destroy_buffer(&self.table_buf);
        if (self.vram_slots.len > 0) tiger.free_host_slice(SlotLoc, self.vram_slots);
        if (self.host_slots.len > 0) tiger.free_host_slice(SlotLoc, self.host_slots);
        if (self.vram_owner.len > 0) tiger.free_host_slice(u16, self.vram_owner);
        if (self.vram_last_tick.len > 0) tiger.free_host_slice(u64, self.vram_last_tick);
        self.* = .{};
    }

    pub inline fn layer_w13_w_table(self: *const ExpertLruCache, layer: u32) u64 {
        return self.w13_w_base + @as(u64, layer) * q4c.expert_count * 8;
    }
    pub inline fn layer_w13_s_table(self: *const ExpertLruCache, layer: u32) u64 {
        return self.w13_s_base + @as(u64, layer) * q4c.expert_count * 8;
    }
    pub inline fn layer_w2_w_table(self: *const ExpertLruCache, layer: u32) u64 {
        return self.w2_w_base + @as(u64, layer) * q4c.expert_count * 8;
    }
    pub inline fn layer_w2_s_table(self: *const ExpertLruCache, layer: u32) u64 {
        return self.w2_s_base + @as(u64, layer) * q4c.expert_count * 8;
    }
    pub inline fn layer_vram_mask(self: *const ExpertLruCache, layer: u32) u64 {
        return self.vram_mask_base + @as(u64, layer) * (q4c.expert_count / 32) * 4;
    }

    inline fn set_table_entry(self: *ExpertLruCache, l: u32, e: u32, base_addr: u64, in_vram: bool) void {
        const flat: usize = @as(usize, l) * q4c.expert_count + e;
        const stride: usize = @as(usize, q4c.layer_count) * q4c.expert_count;
        self.table_u64[0 * stride + flat] = base_addr + q4c.expert_off_w13_data;
        self.table_u64[1 * stride + flat] = base_addr + q4c.expert_off_w13_scale;
        self.table_u64[2 * stride + flat] = base_addr + q4c.expert_off_w2_data;
        self.table_u64[3 * stride + flat] = base_addr + q4c.expert_off_w2_scale;
        const wi: usize = @as(usize, l) * (q4c.expert_count / 32) + (e >> 5);
        const bit: u32 = @as(u32, 1) << @intCast(e & 31);
        if (in_vram) {
            self.vram_mask_u32[wi] |= bit;
        } else {
            self.vram_mask_u32[wi] &= ~bit;
        }
    }

    pub fn slot_loc_of(self: *const ExpertLruCache, l: u32, e: u32) SlotLoc {
        const s = self.slot_of_expert[l][e];
        if (self.is_in_vram[l][e]) {
            return self.vram_slots[@as(usize, l) * self.vram_per_layer + s];
        } else {
            return self.host_slots[@as(usize, l) * self.host_per_layer + s];
        }
    }

    /// Records routed expert IDs from a completed step without issuing any GPU DMA.
    /// Increments cold-expert hit counters so only genuinely hot experts (2+ hits) get promoted.
    pub fn record_hits(self: *ExpertLruCache, routed_ids: []const i32, B: u32) void {
        self.record_hits_prefix(routed_ids, B, B);
    }

    /// Records only the first `valid_B` tokens out of a `stride_B` verify batch so rejected
    /// speculative draft tokens never pollute LRU timestamps or trigger thrashing swaps!
    pub fn record_hits_prefix(self: *ExpertLruCache, routed_ids: []const i32, stride_B: u32, valid_B: u32) void {
        if (valid_B == 0) return;
        const clamped_B = @min(valid_B, stride_B);
        const row_stride = @as(usize, stride_B) * q4c.top_k_experts;
        const n_valid = @as(usize, clamped_B) * q4c.top_k_experts;

        if (self.freq_counts) |fc| {
            self.freq_tokens += clamped_B;
            var fl: u32 = 0;
            while (fl < q4c.layer_count) : (fl += 1) {
                const row_base = @as(usize, fl) * row_stride;
                var idx: usize = 0;
                while (idx < n_valid) : (idx += 1) {
                    const eid_i = routed_ids[row_base + idx];
                    if (eid_i >= 0 and eid_i < q4c.expert_count) {
                        fc[fl][@intCast(eid_i)] += 1;
                    }
                }
            }
        }

        if (self.host_per_layer == 0 or self.vram_per_layer == 0) return;

        // Always update hit/miss telemetry across all valid_B tokens, but for large prefill batches
        // (clamped_B > 8) only update LRU recency ticks & cold_hits on the final 32 tokens with
        // per-token ticks. Updating all 160 VRAM slots with one shared tick flattens the expert_order
        // rank prior and floods cold_hits with stale prefill counts that thrash decode!
        const lru_start_tok: usize = if (clamped_B > 8 and clamped_B > 32) (clamped_B - 32) else 0;
        const lru_start_idx: usize = lru_start_tok * q4c.top_k_experts;
        const per_tok_tick: bool = (clamped_B > 8);
        const base_tick = self.tick + 1;
        if (per_tok_tick) {
            self.tick += @as(u64, clamped_B - lru_start_tok);
        } else {
            self.tick += 1;
        }
        const cur_tick = self.tick;

        var l: u32 = 0;
        while (l < q4c.layer_count) : (l += 1) {
            const v_base = @as(usize, l) * self.vram_per_layer;
            const row_base = @as(usize, l) * row_stride;
            var idx: usize = 0;
            while (idx < n_valid) : (idx += 1) {
                const eid_i = routed_ids[row_base + idx];
                if (eid_i < 0 or eid_i >= q4c.expert_count) continue;
                const e: u32 = @intCast(eid_i);
                if (self.is_in_vram[l][e]) {
                    self.total_hits += 1;
                    if (idx >= lru_start_idx) {
                        const tok_t = if (per_tok_tick) (base_tick + @as(u64, (idx - lru_start_idx) / q4c.top_k_experts)) else cur_tick;
                        self.vram_last_tick[v_base + self.slot_of_expert[l][e]] = tok_t;
                    }
                } else {
                    self.total_misses += 1;
                    if (idx >= lru_start_idx) {
                        const prev = self.cold_hits[l][e];
                        if (prev < 65535) self.cold_hits[l][e] = prev + 1;
                        if (prev >= 1) self.pending_ready = 1;
                    }
                }
            }
        }
    }

    const PromoCand = struct { l: u16, e: u16, hits: u16 };

    fn select_candidates(self: *ExpertLruCache, min_cold_hits: u16, max_swaps: u32, out_cands: *[256]PromoCand) usize {
        var n_cands: usize = 0;
        const cap_total: usize = @min(max_swaps, 256);

        var max_remaining: u16 = 0;
        var l: u32 = 0;
        while (l < q4c.layer_count) : (l += 1) {
            var e: u32 = 0;
            while (e < q4c.expert_count) : (e += 1) {
                if (self.is_in_vram[l][e]) continue;
                const h = self.cold_hits[l][e];
                if (h > max_remaining) max_remaining = h;
                if (h < min_cold_hits) continue;
                if (n_cands < cap_total) {
                    out_cands[n_cands] = .{ .l = @intCast(l), .e = @intCast(e), .hits = h };
                    n_cands += 1;
                } else {
                    var min_i: usize = 0;
                    for (1..cap_total) |ci| {
                        if (out_cands[ci].hits < out_cands[min_i].hits) min_i = ci;
                    }
                    if (h > out_cands[min_i].hits) {
                        out_cands[min_i] = .{ .l = @intCast(l), .e = @intCast(e), .hits = h };
                    }
                }
            }
        }
        // Keep pending_ready set if any cold expert still has >=2 hits (waiting for min_cold_hits or cap overflow).
        self.pending_ready = if (n_cands >= cap_total or (n_cands == 0 and max_remaining >= 2)) 1 else 0;
        if (n_cands == 0) return 0;

        // Sort candidates descending by hit count so hottest experts always promote first.
        var ci: usize = 1;
        while (ci < n_cands) : (ci += 1) {
            const key = out_cands[ci];
            var cj = ci;
            while (cj > 0 and out_cands[cj - 1].hits < key.hits) : (cj -= 1) out_cands[cj] = out_cands[cj - 1];
            out_cands[cj] = key;
        }
        return n_cands;
    }

    fn build_wave(self: *ExpertLruCache, cands: []const PromoCand, done_ptr: *usize, out_wave: *[spare_pool_slots]SwapReq) u32 {
        const cur_tick = self.tick;
        var wn: u32 = 0;
        while (done_ptr.* < cands.len and wn < spare_pool_slots) : (done_ptr.* += 1) {
            const c = cands[done_ptr.*];
            const layer: u32 = c.l;
            const e: u32 = c.e;
            if (self.is_in_vram[layer][e]) continue;
            const v_base = @as(usize, layer) * self.vram_per_layer;

            // Pick least-recently-used VRAM slot in this layer (never evict a slot used this tick!).
            // Scan from highest slot down to 0 so any tick ties evict the coldest expert_order rank
            // (slot vpl-1) rather than rank 0 (the #1 hottest expert in the layer)!
            var best_s: u32 = self.vram_per_layer - 1;
            var best_t: u64 = std.math.maxInt(u64);
            var s: u32 = self.vram_per_layer;
            while (s > 0) {
                s -= 1;
                const lt = self.vram_last_tick[v_base + s];
                if (lt < best_t) {
                    best_t = lt;
                    best_s = s;
                }
            }
            if (best_t >= cur_tick) continue;

            const victim_e: u32 = self.vram_owner[v_base + best_s];
            const host_slot: u32 = self.slot_of_expert[layer][e];
            self.vram_last_tick[v_base + best_s] = cur_tick;
            self.vram_owner[v_base + best_s] = @intCast(e);
            self.is_in_vram[layer][e] = true;
            self.slot_of_expert[layer][e] = @intCast(best_s);
            self.is_in_vram[layer][victim_e] = false;
            self.slot_of_expert[layer][victim_e] = @intCast(host_slot);
            self.cold_hits[layer][e] = 0;
            self.cold_hits[layer][victim_e] = 0;

            out_wave[wn] = .{
                .l = layer,
                .cold_e = e,
                .vram_slot = best_s,
                .victim_e = victim_e,
                .host_slot = host_slot,
            };
            wn += 1;
        }
        return wn;
    }

    fn record_wave_dma(self: *const ExpertLruCache, ctx: *const vk.Context, wave: []const SwapReq) void {
        const cmd = ctx.imm_cmd;
        const bi: vk.VkCommandBufferBeginInfo = .{ .flags = vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
        tiger.assert_vk(ctx.vkResetCommandBuffer(cmd, 0));
        tiger.assert_vk(ctx.vkBeginCommandBuffer(cmd, &bi));

        // Burst 1: ALL D2H victims -> spare_locs[0..wn) in parallel at full PCIe Gen4 x16 (~29 GB/s)!
        for (wave, 0..) |sw, k| {
            const v_loc = self.vram_slots[@as(usize, sw.l) * self.vram_per_layer + sw.vram_slot];
            const sp_loc = self.spare_locs[k];
            const r1 = [_]vk.VkBufferCopy{.{ .srcOffset = v_loc.offset, .dstOffset = sp_loc.offset, .size = q4c.expert_slot_bytes }};
            ctx.vkCmdCopyBuffer(cmd, v_loc.buf, sp_loc.buf, 1, &r1);
        }
        ctx.cmd_transfer_barrier(cmd);

        // Burst 2: ALL H2D cold experts -> VRAM slots in parallel!
        for (wave) |sw| {
            const v_loc = self.vram_slots[@as(usize, sw.l) * self.vram_per_layer + sw.vram_slot];
            const h_idx = @as(usize, sw.l) * self.host_per_layer + sw.host_slot;
            const c_loc = self.host_slots[h_idx];
            const r2 = [_]vk.VkBufferCopy{.{ .srcOffset = c_loc.offset, .dstOffset = v_loc.offset, .size = q4c.expert_slot_bytes }};
            ctx.vkCmdCopyBuffer(cmd, c_loc.buf, v_loc.buf, 1, &r2);
        }

        tiger.assert_vk(ctx.vkEndCommandBuffer(cmd));
    }

    fn commit_wave_tables(self: *ExpertLruCache, wave: []const SwapReq) void {
        for (wave, 0..) |sw, k| {
            const v_loc = self.vram_slots[@as(usize, sw.l) * self.vram_per_layer + sw.vram_slot];
            const h_idx = @as(usize, sw.l) * self.host_per_layer + sw.host_slot;
            const c_loc = self.host_slots[h_idx];
            const sp_loc = self.spare_locs[k];
            // Rotate spare_locs[k] <-> host_slots[h_idx] and publish indirection table + vram_mask!
            self.host_slots[h_idx] = sp_loc;
            self.spare_locs[k] = c_loc;
            self.set_table_entry(sw.l, sw.cold_e, v_loc.addr, true);
            self.set_table_entry(sw.l, sw.victim_e, sp_loc.addr, false);
            self.total_promotions += 1;
        }
    }

    /// Promotes up to `max_swaps` cold experts with `cold_hits >= min_cold_hits` into VRAM,
    /// prioritized by hit count, using parallel multi-spare-slot 1-copy-barrier DMA bursts!
    pub fn flush_promotions(
        self: *ExpertLruCache,
        ctx: *const vk.Context,
        min_cold_hits: u16,
        max_swaps: u32,
    ) void {
        if (self.host_per_layer == 0 or self.vram_per_layer == 0 or max_swaps == 0) return;

        var cands: [256]PromoCand = undefined;
        const n_cands = self.select_candidates(min_cold_hits, max_swaps, &cands);
        if (n_cands == 0) return;

        var wave: [spare_pool_slots]SwapReq = undefined;
        var done: usize = 0;
        while (done < n_cands) {
            const wn = self.build_wave(cands[0..n_cands], &done, &wave);
            if (wn == 0) break;
            self.record_wave_dma(ctx, wave[0..wn]);
            ctx.submit_and_wait(ctx.imm_cmd);
            self.commit_wave_tables(wave[0..wn]);
        }
    }

    pub fn clear_cold_hits(self: *ExpertLruCache) void {
        for (&self.cold_hits) |*row| {
            @memset(row, 0);
        }
        self.pending_ready = 0;
    }

    pub fn decay_cold_hits(self: *ExpertLruCache) void {
        var any_ready: u32 = 0;
        for (&self.cold_hits, 0..) |*row, l| {
            for (row, 0..) |*v, e| {
                v.* >>= 1;
                if (!self.is_in_vram[l][e] and v.* >= 2) any_ready = 1;
            }
        }
        self.pending_ready = any_ready;
    }
};

test "ExpertLruCache pending_ready does not starve promotions at min_cold_hits=3 or after decay" {
    var lru: ExpertLruCache = .{ .vram_per_layer = 1, .host_per_layer = 255 };
    lru.is_in_vram[0][0] = true;
    lru.cold_hits[0][5] = 2;
    lru.pending_ready = 1;

    // select_candidates(3, ...) finds 0 candidates but must keep pending_ready = 1 (count 2 still pending)
    var cands: [256]ExpertLruCache.PromoCand = undefined;
    try std.testing.expectEqual(@as(usize, 0), lru.select_candidates(3, 32, &cands));
    try std.testing.expect(lru.pending_ready > 0);

    // Reaching 3 hits now succeeds when selected
    lru.cold_hits[0][5] = 3;
    try std.testing.expectEqual(@as(usize, 1), lru.select_candidates(3, 32, &cands));

    // Decay from 4 -> 2 preserves pending_ready = 1
    lru.cold_hits[0][7] = 4;
    lru.decay_cold_hits();
    try std.testing.expectEqual(@as(u16, 2), lru.cold_hits[0][7]);
    try std.testing.expect(lru.pending_ready > 0);
}

const PackCtx = struct {
    ctx: *const vk.Context,
    layout: vk.VkPipelineLayout,
    pipe: vk.VkPipeline,
    stage: vk.GpuBuffer,
    amax_buf: vk.GpuBuffer,

    fn init(ctx: *const vk.Context, stage_bytes: u64) PackCtx {
        const l = ctx.create_pipeline_layout(@sizeOf(PackBf16PC));
        const p = ctx.create_compute_pipeline(l, spv_pack_bf16, 64);
        return .{
            .ctx = ctx,
            .layout = l,
            .pipe = p,
            .stage = ctx.create_host_buffer(stage_bytes, false, true),
            .amax_buf = ctx.create_host_buffer(256, true, true),
        };
    }

    fn deinit(self: *PackCtx) void {
        self.ctx.vkDestroyPipeline(self.ctx.device, self.pipe, null);
        self.ctx.vkDestroyPipelineLayout(self.ctx.device, self.layout, null);
        self.ctx.destroy_buffer(&self.stage);
        self.ctx.destroy_buffer(&self.amax_buf);
    }
};

pub const Qwen4ModelWeights = struct {
    // Default per-row INT8 dense mask: all 5 dense groups (GDN 1 | QSA 2 | Shared 4 | HC 8 | PLE 16 = 31, +0.73 GiB VRAM -> KLD 0.0683!)
    pub const default_dense_i8_mask: u32 = 1 | 2 | 4 | 8 | 16;
    pub const default_dense_fp8_mask: u32 = 0;

    ctx: *const vk.Context = undefined,
    sf: safetensors.ShardedSafetensors = .{}, // keeps shards 0..4 mmap'd for PLE!
    arena: vram_arena.VRAMArena = .{},
    experts: ExpertLruCache = .{},

    host_embed_buf: vk.GpuBuffer = .{},
    embed_tokens: u64 = 0, // [248320, 2048] BF16 in zero-copy pinned DDR5 (0.95 GiB)
    lm_head: LinearWeight = .{}, // [248320, 2048] per-row FP8 E4M3 in VRAM (0.47 GiB)
    dense_bf16_mask: u32 = 0, // Track 7 ablation (SQUID_DENSE_BF16)
    dense_fp8_mask: u32 = default_dense_fp8_mask, // Per-row FP8 dense mask (SQUID_DENSE_FP8)
    dense_i8_mask: u32 = default_dense_i8_mask, // Per-row INT8 dense mask (SQUID_DENSE_I8)
    use_expert_order: bool = true, // Track 1 static frequency-sorted VRAM pre-seeding (expert_order.bin)
    final_hc: HyperConnWeights = .{},
    ple: PleWeights = .{},
    layers: [q4c.layer_count]Qwen4LayerWeights = @splat(.{}),

    pub fn load(self: *Qwen4ModelWeights, ctx: *const vk.Context, model_dir: []const u8, vram_experts_per_layer: ?u32, runtime_reserve_bytes: u64) bool {
        return self.load_opts(ctx, model_dir, vram_experts_per_layer, runtime_reserve_bytes, true, false);
    }

    pub fn load_opts(
        self: *Qwen4ModelWeights,
        ctx: *const vk.Context,
        model_dir: []const u8,
        vram_experts_per_layer: ?u32,
        runtime_reserve_bytes: u64,
        allow_squid_cache: bool,
        save_squid_after: bool,
    ) bool {
        // Dense precision overrides (1 GDN qkvz/out, 2 QSA qkv_idx/o, 4 shared expert, 8 HC mixers, 16 PLE proj):
        // Default keeps all 5 dense groups in per-row symmetric INT8 (mask 31, .squid v3).
        self.dense_bf16_mask = 0;
        self.dense_fp8_mask = default_dense_fp8_mask;
        self.dense_i8_mask = default_dense_i8_mask;
        {
            var env_buf: [32]u8 = undefined;
            const n_bf = tiger.GetEnvironmentVariableA("SQUID_DENSE_BF16", &env_buf, env_buf.len);
            if (n_bf > 0 and n_bf < env_buf.len) self.dense_bf16_mask = std.fmt.parseInt(u32, env_buf[0..n_bf], 0) catch 0;
            const n_f8 = tiger.GetEnvironmentVariableA("SQUID_DENSE_FP8", &env_buf, env_buf.len);
            if (n_f8 > 0 and n_f8 < env_buf.len) {
                self.dense_fp8_mask = std.fmt.parseInt(u32, env_buf[0..n_f8], 0) catch default_dense_fp8_mask;
                self.dense_i8_mask &= ~self.dense_fp8_mask;
            }
            const n_i8 = tiger.GetEnvironmentVariableA("SQUID_DENSE_I8", &env_buf, env_buf.len);
            if (n_i8 > 0 and n_i8 < env_buf.len) self.dense_i8_mask = std.fmt.parseInt(u32, env_buf[0..n_i8], 0) catch default_dense_i8_mask;
            if (self.dense_bf16_mask != 0) tiger.print_stdout("[qwen4_w] SQUID_DENSE_BF16=0x{x}: dense groups kept in BF16 (squid cache bypassed)\n", .{self.dense_bf16_mask});
            if (self.dense_fp8_mask != default_dense_fp8_mask) tiger.print_stdout("[qwen4_w] SQUID_DENSE_FP8=0x{x}: custom FP8 dense mask (squid cache bypassed)\n", .{self.dense_fp8_mask});
            if (self.dense_i8_mask != default_dense_i8_mask) tiger.print_stdout("[qwen4_w] SQUID_DENSE_I8=0x{x}: custom INT8 dense mask (squid cache bypassed)\n", .{self.dense_i8_mask});
        }
        const default_dense_cfg = (self.dense_bf16_mask == 0 and self.dense_fp8_mask == default_dense_fp8_mask and self.dense_i8_mask == default_dense_i8_mask);
        if (allow_squid_cache and !save_squid_after and default_dense_cfg) {
            if (self.try_load_squid_cache(ctx, model_dir, vram_experts_per_layer, runtime_reserve_bytes)) {
                return true;
            }
        }

        const t0 = tiger.clock_monotonic_ns();
        self.ctx = ctx;

        if (!self.sf.open_dir(model_dir, false)) {
            tiger.print_stderr("[qwen4_w] Failed to open sharded safetensors in {s}\n", .{model_dir});
            return false;
        }
        tiger.print_stdout("[qwen4_w] Indexed {d} tensors across {d} shards in {d:.1}ms\n", .{
            self.sf.tensor_count,
            self.sf.shard_count,
            @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t0)) / 1_000_000.0,
        });

        // Probe available VRAM BEFORE allocating slabs so we size the LRU expert pool cleanly!
        const free_vram = ctx.probe_vram_allocatable();
        var dense_est: u64 = 1_720 * 1024 * 1024; // ~1.50 GiB all-NVFP4 dense + FP8 LM head + 512 MiB slab-rounding slack
        const byte8_only_mask = (self.dense_fp8_mask | self.dense_i8_mask) & ~self.dense_bf16_mask;
        if (self.dense_bf16_mask & 1 != 0) dense_est += 1_650 * 1024 * 1024 else if (byte8_only_mask & 1 != 0) dense_est += 460 * 1024 * 1024;
        if (self.dense_bf16_mask & 2 != 0) dense_est += 512 * 1024 * 1024 else if (byte8_only_mask & 2 != 0) dense_est += 144 * 1024 * 1024;
        if (self.dense_bf16_mask & 4 != 0) dense_est += 256 * 1024 * 1024 else if (byte8_only_mask & 4 != 0) dense_est += 64 * 1024 * 1024;
        if (self.dense_bf16_mask & 8 != 0) dense_est += 640 * 1024 * 1024 else if (byte8_only_mask & 8 != 0) dense_est += 176 * 1024 * 1024;
        if (self.dense_bf16_mask & 16 != 0) dense_est += 64 * 1024 * 1024 else if (byte8_only_mask & 16 != 0) dense_est += 16 * 1024 * 1024;
        const safety_margin: u64 = 192 * 1024 * 1024;
        const avail_for_experts: u64 = if (free_vram > dense_est + runtime_reserve_bytes + safety_margin)
            free_vram - dense_est - runtime_reserve_bytes - safety_margin
        else
            0;
        const per_layer_slot_cost: u64 = @as(u64, q4c.layer_count) * q4c.expert_slot_bytes; // ~67.5 MiB per +1 expert/layer
        const auto_vpl: u32 = @intCast(@min(@as(u64, q4c.expert_count), avail_for_experts / per_layer_slot_cost));
        const vpl: u32 = @min(vram_experts_per_layer orelse auto_vpl, q4c.expert_count);

        tiger.print_stdout("[qwen4_w] VRAM probe={d:.2} GiB | LRU expert cache={d}/{d} per layer ({d:.2} GiB VRAM + {d:.2} GiB pinned DDR5)\n", .{
            @as(f64, @floatFromInt(free_vram)) / (1024.0 * 1024.0 * 1024.0),
            vpl,
            q4c.expert_count,
            @as(f64, @floatFromInt(@as(u64, vpl) * per_layer_slot_cost)) / (1024.0 * 1024.0 * 1024.0),
            @as(f64, @floatFromInt(@as(u64, q4c.expert_count - vpl) * per_layer_slot_cost)) / (1024.0 * 1024.0 * 1024.0),
        });

        // 1. Keep PLE shards permanently mapped (only the shards referenced by shard_0..127).
        self.init_ple_mmap();

        // 2. Initialize dense VRAM arena (pure DEVICE_LOCAL VRAM for dense layers + FP8 LM head!)
        self.arena = vram_arena.VRAMArena.init(ctx, ctx.mem_type_vram_only, false);
        self.arena.slab_size_max = 512 * 1024 * 1024;

        // 3. Allocate expert LRU pools (VRAM + pinned DDR5), pre-seeded from expert_order.bin if present
        var exp_order_file: ExpertOrderFile = undefined;
        const initial_order = self.maybe_load_expert_order(model_dir, vpl, &exp_order_file);
        self.experts.init(ctx, vpl, initial_order);

        // 4. Create GPU packer (staging buffer: 128 MiB handles LM head rows / dense weights / expert batching).
        var pk = PackCtx.init(ctx, 128 * 1024 * 1024);
        defer pk.deinit();

        // 5. Load embed_tokens into zero-copy pinned DDR5 (0.95 GiB).
        {
            const ei = self.sf.lookup("model.language_model.embed_tokens.weight");
            const ebytes: u64 = @as(u64, q4c.vocab_size) * q4c.hidden_dim * 2;
            tiger.assert(ei.byte_length == ebytes);
            self.host_embed_buf = ctx.create_host_buffer(ebytes, false, true);
            @memcpy(self.host_embed_buf.mapped.?[0..@intCast(ebytes)], self.sf.data_slice(ei));
            self.embed_tokens = self.host_embed_buf.address;
            tiger.print_stdout("[qwen4_w] embed_tokens pinned in DDR5 ({d:.2} GiB)\n", .{@as(f64, @floatFromInt(ebytes)) / (1024.0 * 1024.0 * 1024.0)});
        }

        // 6. Load Layer-1 PLE scalar/projection weights.
        self.load_ple_dense(&pk);

        // 7. Load all 40 layers (dense + experts) while unmapping finished non-PLE shards to keep OS page cache lean.
        var l: u32 = 0;
        while (l < q4c.layer_count) : (l += 1) {
            self.load_layer(&pk, l);
        }

        // 8. Final hyper_connection_mixer + per-row FP8 E4M3 lm_head.
        self.final_hc = self.load_hc(&pk, "model.language_model.hyper_connection_mixer", false);
        self.lm_head = self.pack_lm_head_fp8(&pk, "lm_head.weight");

        // Unmap all non-PLE shards (keep only shards holding PLE n-gram tables mapped!).
        var si: u32 = 0;
        while (si < self.sf.shard_count) : (si += 1) {
            if (!self.shard_is_ple(si)) {
                self.sf.unmap_shard(si);
            }
        }

        const dt_s = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t0)) / 1_000_000_000.0;
        tiger.print_stdout("[qwen4_w] Loaded Qwen4-35B-A3B in {d:.2}s | Dense VRAM={d:.2} GiB | Experts VRAM={d:.2} GiB ({d}/256) | PLE mmap=20.48 GB\n", .{
            dt_s,
            @as(f64, @floatFromInt(self.arena.total_reserved_bytes)) / (1024.0 * 1024.0 * 1024.0),
            @as(f64, @floatFromInt(@as(u64, vpl) * per_layer_slot_cost)) / (1024.0 * 1024.0 * 1024.0),
            vpl,
        });

        if (save_squid_after and default_dense_cfg) {
            _ = self.save_squid_cache(model_dir);
        }
        return true;
    }

    // ---- Frequency-Sorted Static Expert Pre-Seeding (`<model_dir>/expert_order.bin`) ----

    pub const expert_order_filename = "/expert_order.bin";
    const expert_order_magic = "SQEXORD\x00".*;
    const expert_order_version: u32 = 1;

    pub const ExpertOrderFile = extern struct {
        magic: [8]u8 = expert_order_magic,
        version: u32 = expert_order_version,
        layer_count: u32 = q4c.layer_count,
        expert_count: u32 = q4c.expert_count,
        pad: u32 = 0,
        total_tokens: u64 = 0,
        checksum: u64 = 0,
        order: [q4c.layer_count][q4c.expert_count]u16 = @splat(@splat(0)),
        counts: [q4c.layer_count][q4c.expert_count]u64 = @splat(@splat(0)),
    };

    pub fn compute_expert_order_checksum(f_in: *const ExpertOrderFile) u64 {
        var f = f_in.*;
        f.checksum = 0;
        var h: u64 = 14695981039346656037;
        for (std.mem.asBytes(&f)) |b| {
            h ^= @as(u64, b);
            h *%= 1099511628211;
        }
        return if (h == 0) 1 else h;
    }

    pub fn build_expert_order_file(counts: *const [q4c.layer_count][q4c.expert_count]u64, total_tokens: u64) ExpertOrderFile {
        var f: ExpertOrderFile = .{ .total_tokens = total_tokens, .counts = counts.* };
        for (0..q4c.layer_count) |l| {
            for (0..q4c.expert_count) |e| f.order[l][e] = @intCast(e);
            // Insertion sort descending by count (tie-break by smaller expert ID for determinism).
            var i: usize = 1;
            while (i < q4c.expert_count) : (i += 1) {
                const key_e = f.order[l][i];
                const key_c = counts[l][key_e];
                var j = i;
                while (j > 0) : (j -= 1) {
                    const prev_e = f.order[l][j - 1];
                    const prev_c = counts[l][prev_e];
                    if (prev_c > key_c or (prev_c == key_c and prev_e < key_e)) break;
                    f.order[l][j] = prev_e;
                }
                f.order[l][j] = key_e;
            }
        }
        f.checksum = compute_expert_order_checksum(&f);
        return f;
    }

    pub fn save_expert_order_file(path: []const u8, f: *const ExpertOrderFile) bool {
        var final_buf: [600]u8 = undefined;
        var tmp_buf: [600]u8 = undefined;
        const final_z = tiger.format_path_z(&final_buf, path, "");
        const tmp_z = tiger.format_path_z(&tmp_buf, path, ".tmp");

        const fh = tiger.CreateFileA(tmp_z, tiger.GENERIC_WRITE, 0, null, tiger.CREATE_ALWAYS, tiger.FILE_ATTRIBUTE_NORMAL, null);
        if (fh == null or fh == tiger.INVALID_HANDLE_VALUE) {
            tiger.print_stderr("[qwen4_order] Failed to create {s}\n", .{std.mem.span(tmp_z)});
            return false;
        }
        const ok_w = tiger.write_file_exact(fh, std.mem.asBytes(f));
        _ = tiger.CloseHandle(fh);
        if (!ok_w) {
            _ = tiger.DeleteFileA(tmp_z);
            return false;
        }
        if (tiger.MoveFileExA(tmp_z, final_z, tiger.MOVEFILE_REPLACE_EXISTING) == 0) {
            _ = tiger.DeleteFileA(tmp_z);
            tiger.print_stderr("[qwen4_order] Failed to rename tmp file to {s}\n", .{std.mem.span(final_z)});
            return false;
        }
        return true;
    }

    pub fn expert_order_coverage_pct(f: *const ExpertOrderFile, top_k: u32, use_ranked: bool) f64 {
        const k = @min(top_k, q4c.expert_count);
        var covered: u64 = 0;
        var total: u64 = 0;
        for (0..q4c.layer_count) |l| {
            for (0..q4c.expert_count) |e| total += f.counts[l][e];
            for (0..k) |r| {
                const eid: usize = if (use_ranked) f.order[l][r] else r;
                covered += f.counts[l][eid];
            }
        }
        return if (total > 0) (100.0 * @as(f64, @floatFromInt(covered)) / @as(f64, @floatFromInt(total))) else 0.0;
    }

    fn maybe_load_expert_order(
        self: *const Qwen4ModelWeights,
        model_dir: []const u8,
        vpl: u32,
        out_file: *ExpertOrderFile,
    ) ?*const [q4c.layer_count][q4c.expert_count]u16 {
        if (!self.use_expert_order or vpl == 0 or vpl >= q4c.expert_count) return null;
        var env_buf: [16]u8 = undefined;
        const n_env = tiger.GetEnvironmentVariableA("SQUID_NO_EXPERT_ORDER", &env_buf, env_buf.len);
        if (n_env > 0 and env_buf[0] != '0') {
            tiger.print_stdout("[qwen4_order] SQUID_NO_EXPERT_ORDER=1: using default [0..{d}) expert order\n", .{vpl});
            return null;
        }

        var path_buf: [600]u8 = undefined;
        const path_z = tiger.format_path_z(&path_buf, model_dir, expert_order_filename);
        const fh = tiger.CreateFileA(path_z, tiger.GENERIC_READ, tiger.FILE_SHARE_READ, null, tiger.OPEN_EXISTING, tiger.FILE_ATTRIBUTE_NORMAL, null);
        if (fh == null or fh == tiger.INVALID_HANDLE_VALUE) return null;
        defer _ = tiger.CloseHandle(fh);

        var file_size_i64: i64 = 0;
        if (tiger.GetFileSizeEx(fh, &file_size_i64) == 0 or file_size_i64 != @sizeOf(ExpertOrderFile)) {
            tiger.print_stderr("[qwen4_order] Size mismatch in {s}; ignoring\n", .{std.mem.span(path_z)});
            return null;
        }
        if (!tiger.read_file_exact(fh, std.mem.asBytes(out_file))) return null;
        if (!std.mem.eql(u8, &out_file.magic, &expert_order_magic) or
            out_file.version != expert_order_version or
            out_file.layer_count != q4c.layer_count or
            out_file.expert_count != q4c.expert_count or
            compute_expert_order_checksum(out_file) != out_file.checksum)
        {
            tiger.print_stderr("[qwen4_order] Header/checksum mismatch in {s}; ignoring\n", .{std.mem.span(path_z)});
            return null;
        }
        // Validate every layer is a strict permutation of [0..expert_count).
        for (0..q4c.layer_count) |l| {
            var seen: [q4c.expert_count]bool = @splat(false);
            for (0..q4c.expert_count) |r| {
                const eid = out_file.order[l][r];
                if (eid >= q4c.expert_count or seen[eid]) {
                    tiger.print_stderr("[qwen4_order] Invalid permutation at layer {d} in {s}; ignoring\n", .{ l, std.mem.span(path_z) });
                    return null;
                }
                seen[eid] = true;
            }
        }
        const ranked_cov = expert_order_coverage_pct(out_file, vpl, true);
        const raw_cov = expert_order_coverage_pct(out_file, vpl, false);
        tiger.print_stdout("[qwen4_order] Pre-seeding VRAM top-{d} from expert_order.bin (cal_tok={d}, cal_cov={d:.1}% vs raw [0..{d}) {d:.1}%)\n", .{
            vpl, out_file.total_tokens, ranked_cov, vpl, raw_cov,
        });
        return &out_file.order;
    }

    // ---- Pre-Packed `.squid` Fast-Load Binary Cache (v3: per-row INT8 dense + concatenated GDN/QSA projections) ----

    const squid_magic = "SQUIDQ4\x00".*;
    const squid_version: u32 = 3;
    const squid_max_dense_slabs: usize = 16;

    const SquidAddr = extern struct {
        slab: u32 = std.math.maxInt(u32),
        pad: u32 = 0,
        off: u64 = 0,
    };

    const SquidLinear = extern struct {
        data: SquidAddr = .{},
        scales: SquidAddr = .{},
        rows: u32 = 0,
        cols: u32 = 0,
        global_scale: f32 = 1.0,
        kind: u32 = 0,
    };

    const SquidHc = extern struct {
        hc_norm: SquidAddr = .{},
        down: SquidLinear = .{},
        up: SquidLinear = .{},
        block_inject: SquidLinear = .{},
    };

    const SquidGdn = extern struct {
        in_proj_qkvz: SquidLinear = .{},
        in_proj_ab: SquidLinear = .{},
        conv1d_w: SquidAddr = .{},
        a_log: SquidAddr = .{},
        dt_bias: SquidAddr = .{},
        norm_w: SquidAddr = .{},
        out_proj: SquidLinear = .{},
    };

    const SquidQsa = extern struct {
        qkv_idx_proj: SquidLinear = .{},
        o_proj: SquidLinear = .{},
        q_norm: SquidAddr = .{},
        k_norm: SquidAddr = .{},
        idx_q_norm: SquidAddr = .{},
        idx_k_norm: SquidAddr = .{},
    };

    const SquidPleDense = extern struct {
        key_proj: SquidLinear = .{},
        value_proj: SquidLinear = .{},
        norm_key: SquidAddr = .{},
        norm_query: SquidAddr = .{},
        norm_conv: SquidAddr = .{},
        conv1d_w: SquidAddr = .{},
    };

    const SquidLayer = extern struct {
        is_qsa: u32 = 0,
        pad: u32 = 0,
        attn_hc: SquidHc = .{},
        mlp_hc: SquidHc = .{},
        gdn: SquidGdn = .{},
        qsa: SquidQsa = .{},
        router: SquidLinear = .{},
        shared_gate_up: SquidLinear = .{},
        shared_down: SquidLinear = .{},
        shared_expert_gate: SquidAddr = .{},
        w13_exp_scales: SquidAddr = .{},
        w2_exp_scales: SquidAddr = .{},
    };

    const SquidMetadata = extern struct {
        ple: SquidPleDense = .{},
        final_hc: SquidHc = .{},
        lm_head: SquidLinear = .{},
        layers: [q4c.layer_count]SquidLayer = @splat(.{}),
    };

    const SquidHeader = extern struct {
        magic: [8]u8 = squid_magic,
        version: u32 = squid_version,
        layer_count: u32 = q4c.layer_count,
        expert_count: u32 = q4c.expert_count,
        hidden_dim: u32 = q4c.hidden_dim,
        vocab_size: u32 = q4c.vocab_size,
        dense_slab_count: u32 = 0,
        expert_slot_bytes: u64 = q4c.expert_slot_bytes,
        embed_offset: u64 = 0,
        embed_bytes: u64 = 0,
        experts_offset: u64 = 0,
        experts_bytes: u64 = 0,
        meta_offset: u64 = 0,
        meta_bytes: u64 = @sizeOf(SquidMetadata),
        total_file_bytes: u64 = 0,
        checksum: u64 = 0,
        dense_slab_offsets: [squid_max_dense_slabs]u64 = @splat(0),
        dense_slab_used: [squid_max_dense_slabs]u64 = @splat(0),
    };

    fn compute_squid_checksum(hdr_in: *const SquidHeader, meta: *const SquidMetadata) u64 {
        var hdr = hdr_in.*;
        hdr.checksum = 0;
        var h: u64 = 14695981039346656037;
        for (std.mem.asBytes(&hdr)) |b| {
            h ^= @as(u64, b);
            h *%= 1099511628211;
        }
        for (std.mem.asBytes(meta)) |b| {
            h ^= @as(u64, b);
            h *%= 1099511628211;
        }
        return if (h == 0) 1 else h;
    }

    fn encode_addr(self: *const Qwen4ModelWeights, addr: u64) SquidAddr {
        if (addr == 0) return .{};
        var s: u32 = 0;
        while (s < self.arena.slab_count) : (s += 1) {
            const sb = self.arena.slabs[s];
            if (addr >= sb.address and addr < sb.address + sb.size) {
                return .{ .slab = s, .off = addr - sb.address };
            }
        }
        @panic("Qwen4 .squid encode_addr: address outside dense arena");
    }

    fn decode_addr(self: *const Qwen4ModelWeights, sa: SquidAddr) u64 {
        if (sa.slab == std.math.maxInt(u32)) return 0;
        tiger.assert(sa.slab < self.arena.slab_count);
        const sb = self.arena.slabs[sa.slab];
        tiger.assert(sa.off < sb.size);
        return sb.address + sa.off;
    }

    fn encode_linear(self: *const Qwen4ModelWeights, lw: LinearWeight) SquidLinear {
        return .{
            .data = self.encode_addr(lw.data),
            .scales = self.encode_addr(lw.scales),
            .rows = lw.rows,
            .cols = lw.cols,
            .global_scale = lw.global_scale,
            .kind = @intFromEnum(lw.kind),
        };
    }

    fn decode_linear(self: *const Qwen4ModelWeights, sl: SquidLinear) LinearWeight {
        return .{
            .kind = @enumFromInt(sl.kind),
            .rows = sl.rows,
            .cols = sl.cols,
            .data = self.decode_addr(sl.data),
            .scales = self.decode_addr(sl.scales),
            .global_scale = sl.global_scale,
        };
    }

    fn encode_hc(self: *const Qwen4ModelWeights, hc: HyperConnWeights) SquidHc {
        return .{
            .hc_norm = self.encode_addr(hc.hc_norm),
            .down = self.encode_linear(hc.down),
            .up = self.encode_linear(hc.up),
            .block_inject = self.encode_linear(hc.block_inject),
        };
    }

    fn decode_hc(self: *const Qwen4ModelWeights, sh: SquidHc) HyperConnWeights {
        return .{
            .hc_norm = self.decode_addr(sh.hc_norm),
            .down = self.decode_linear(sh.down),
            .up = self.decode_linear(sh.up),
            .block_inject = self.decode_linear(sh.block_inject),
        };
    }

    /// Serializes already-loaded packed Qwen4 weights (embed + dense VRAM slabs + all 10,240
    /// pre-interleaved routed experts) into `<model_dir>/qwen4.squid` via atomic tmp rename!
    pub fn save_squid_cache(self: *const Qwen4ModelWeights, model_dir: []const u8) bool {
        const t0 = tiger.clock_monotonic_ns();
        tiger.assert(self.arena.slab_count > 0 and self.arena.slab_count <= squid_max_dense_slabs);

        var final_buf: [600]u8 = undefined;
        var tmp_buf: [600]u8 = undefined;
        const final_z = tiger.format_path_z(&final_buf, model_dir, "/qwen4.squid");
        const tmp_z = tiger.format_path_z(&tmp_buf, model_dir, "/qwen4.squid.tmp");

        const fh = tiger.CreateFileA(
            tmp_z,
            tiger.GENERIC_WRITE,
            0,
            null,
            tiger.CREATE_ALWAYS,
            tiger.FILE_ATTRIBUTE_NORMAL | tiger.FILE_FLAG_SEQUENTIAL_SCAN,
            null,
        );
        if (fh == null or fh == tiger.INVALID_HANDLE_VALUE) {
            tiger.print_stderr("[qwen4_squid] Failed to create {s}\n", .{std.mem.span(tmp_z)});
            return false;
        }
        var ok = false;
        var fh_open = true;
        defer {
            if (fh_open) _ = tiger.CloseHandle(fh);
            if (!ok) _ = tiger.DeleteFileA(tmp_z);
        }

        // Build relocated metadata for all dense tensors
        var meta: SquidMetadata = .{};
        meta.ple = .{
            .key_proj = self.encode_linear(self.ple.key_proj),
            .value_proj = self.encode_linear(self.ple.value_proj),
            .norm_key = self.encode_addr(self.ple.norm_key),
            .norm_query = self.encode_addr(self.ple.norm_query),
            .norm_conv = self.encode_addr(self.ple.norm_conv),
            .conv1d_w = self.encode_addr(self.ple.conv1d_w),
        };
        meta.final_hc = self.encode_hc(self.final_hc);
        meta.lm_head = self.encode_linear(self.lm_head);
        for (0..q4c.layer_count) |l| {
            const lw = &self.layers[l];
            meta.layers[l] = .{
                .is_qsa = if (lw.is_qsa) 1 else 0,
                .attn_hc = self.encode_hc(lw.attn_hc),
                .mlp_hc = self.encode_hc(lw.mlp_hc),
                .gdn = if (!lw.is_qsa) .{
                    .in_proj_qkvz = self.encode_linear(lw.gdn.in_proj_qkvz),
                    .in_proj_ab = self.encode_linear(lw.gdn.in_proj_ab),
                    .conv1d_w = self.encode_addr(lw.gdn.conv1d_w),
                    .a_log = self.encode_addr(lw.gdn.a_log),
                    .dt_bias = self.encode_addr(lw.gdn.dt_bias),
                    .norm_w = self.encode_addr(lw.gdn.norm_w),
                    .out_proj = self.encode_linear(lw.gdn.out_proj),
                } else .{},
                .qsa = if (lw.is_qsa) .{
                    .qkv_idx_proj = self.encode_linear(lw.qsa.qkv_idx_proj),
                    .o_proj = self.encode_linear(lw.qsa.o_proj),
                    .q_norm = self.encode_addr(lw.qsa.q_norm),
                    .k_norm = self.encode_addr(lw.qsa.k_norm),
                    .idx_q_norm = self.encode_addr(lw.qsa.idx_q_norm),
                    .idx_k_norm = self.encode_addr(lw.qsa.idx_k_norm),
                } else .{},
                .router = self.encode_linear(lw.router),
                .shared_gate_up = self.encode_linear(lw.shared_gate_up),
                .shared_down = self.encode_linear(lw.shared_down),
                .shared_expert_gate = self.encode_addr(lw.shared_expert_gate),
                .w13_exp_scales = self.encode_addr(lw.w13_exp_scales),
                .w2_exp_scales = self.encode_addr(lw.w2_exp_scales),
            };
        }

        // Write 4096-byte placeholder header
        var hdr: SquidHeader = .{ .dense_slab_count = self.arena.slab_count };
        var pad_page: [4096]u8 = @splat(0);
        if (!tiger.write_file_exact(fh, &pad_page)) return false;
        var cursor: u64 = 4096;

        // 1. Write embed_tokens (0.95 GiB BF16) directly from pinned DDR5
        const ebytes: u64 = @as(u64, q4c.vocab_size) * q4c.hidden_dim * 2;
        hdr.embed_offset = cursor;
        hdr.embed_bytes = ebytes;
        if (!tiger.write_file_exact(fh, self.host_embed_buf.mapped.?[0..@intCast(ebytes)])) return false;
        cursor += ebytes;

        // Align to 4096
        const align_pad1 = tiger.align_up_u64(cursor, 4096) - cursor;
        if (align_pad1 > 0) {
            if (!tiger.write_file_exact(fh, pad_page[0..@intCast(align_pad1)])) return false;
            cursor += align_pad1;
        }

        // Temporary 68 MiB CACHED readback staging buffer (cached=true avoids ~100 MB/s uncached WC reads on CPU!)
        const stage_bytes: u64 = 68 * 1024 * 1024;
        var stage = self.ctx.create_host_buffer(stage_bytes, true, true);
        defer self.ctx.destroy_buffer(&stage);

        // 2. Write dense VRAM slabs (each aligned to 4096)
        var s: u32 = 0;
        while (s < self.arena.slab_count) : (s += 1) {
            const used = self.arena.slab_used[s];
            hdr.dense_slab_offsets[s] = cursor;
            hdr.dense_slab_used[s] = used;
            var off: u64 = 0;
            while (off < used) {
                const chunk = @min(used - off, 64 * 1024 * 1024);
                const cmd = self.ctx.imm_cmd;
                const bi: vk.VkCommandBufferBeginInfo = .{ .flags = vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
                tiger.assert_vk(self.ctx.vkResetCommandBuffer(cmd, 0));
                tiger.assert_vk(self.ctx.vkBeginCommandBuffer(cmd, &bi));
                const r = [_]vk.VkBufferCopy{.{ .srcOffset = off, .dstOffset = 0, .size = chunk }};
                self.ctx.vkCmdCopyBuffer(cmd, self.arena.slabs[s].buffer, stage.buffer, 1, &r);
                tiger.assert_vk(self.ctx.vkEndCommandBuffer(cmd));
                self.ctx.submit_and_wait(cmd);
                if (!tiger.write_file_exact(fh, stage.mapped.?[0..@intCast(chunk)])) return false;
                off += chunk;
                cursor += chunk;
            }
            const ap = tiger.align_up_u64(cursor, 4096) - cursor;
            if (ap > 0) {
                if (!tiger.write_file_exact(fh, pad_page[0..@intCast(ap)])) return false;
                cursor += ap;
            }
        }

        // 3. Write all 10,240 pre-interleaved routed experts in canonical [l=0..39][e=0..255] order!
        hdr.experts_offset = cursor;
        hdr.experts_bytes = @as(u64, q4c.layer_count) * q4c.expert_count * q4c.expert_slot_bytes;
        const max_vbatch: u32 = @intCast(stage_bytes / q4c.expert_slot_bytes); // 40 experts/batch
        var l: u32 = 0;
        while (l < q4c.layer_count) : (l += 1) {
            var e: u32 = 0;
            while (e < q4c.expert_count) {
                if (!self.experts.is_in_vram[l][e]) {
                    // Contiguous host-mapped experts -> direct WriteFile (zero GPU copy!)
                    const loc0 = self.experts.slot_loc_of(l, e);
                    var run: u32 = 1;
                    while (e + run < q4c.expert_count and !self.experts.is_in_vram[l][e + run]) {
                        const loc_n = self.experts.slot_loc_of(l, e + run);
                        if (loc_n.buf != loc0.buf or loc_n.offset != loc0.offset + @as(u64, run) * q4c.expert_slot_bytes) break;
                        run += 1;
                    }
                    const rbytes: usize = @intCast(@as(u64, run) * q4c.expert_slot_bytes);
                    if (!tiger.write_file_exact(fh, loc0.mapped.?[0..rbytes])) return false;
                    cursor += rbytes;
                    e += run;
                } else {
                    // Batch up to 40 contiguous VRAM experts in one D2H submit!
                    var cnt: u32 = 0;
                    const cmd = self.ctx.imm_cmd;
                    const bi: vk.VkCommandBufferBeginInfo = .{ .flags = vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
                    tiger.assert_vk(self.ctx.vkResetCommandBuffer(cmd, 0));
                    tiger.assert_vk(self.ctx.vkBeginCommandBuffer(cmd, &bi));
                    while (e + cnt < q4c.expert_count and cnt < max_vbatch and self.experts.is_in_vram[l][e + cnt]) {
                        const loc = self.experts.slot_loc_of(l, e + cnt);
                        const reg = [_]vk.VkBufferCopy{.{
                            .srcOffset = loc.offset,
                            .dstOffset = @as(u64, cnt) * q4c.expert_slot_bytes,
                            .size = q4c.expert_slot_bytes,
                        }};
                        self.ctx.vkCmdCopyBuffer(cmd, loc.buf, stage.buffer, 1, &reg);
                        cnt += 1;
                    }
                    tiger.assert_vk(self.ctx.vkEndCommandBuffer(cmd));
                    self.ctx.submit_and_wait(cmd);
                    const wbytes: usize = @intCast(@as(u64, cnt) * q4c.expert_slot_bytes);
                    if (!tiger.write_file_exact(fh, stage.mapped.?[0..wbytes])) return false;
                    cursor += wbytes;
                    e += cnt;
                }
            }
        }

        // 4. Write metadata + finalize header with checksum at offset 0
        const ap_m = tiger.align_up_u64(cursor, 4096) - cursor;
        if (ap_m > 0) {
            if (!tiger.write_file_exact(fh, pad_page[0..@intCast(ap_m)])) return false;
            cursor += ap_m;
        }
        hdr.meta_offset = cursor;
        hdr.meta_bytes = @sizeOf(SquidMetadata);
        if (!tiger.write_file_exact(fh, std.mem.asBytes(&meta))) return false;
        cursor += @sizeOf(SquidMetadata);
        hdr.total_file_bytes = cursor;
        hdr.checksum = compute_squid_checksum(&hdr, &meta);

        if (!tiger.seek_file(fh, 0)) return false;
        @memset(&pad_page, 0);
        @memcpy(pad_page[0..@sizeOf(SquidHeader)], std.mem.asBytes(&hdr));
        if (!tiger.write_file_exact(fh, &pad_page)) return false;

        // Close before atomic rename on Windows
        _ = tiger.CloseHandle(fh);
        fh_open = false;
        if (tiger.MoveFileExA(tmp_z, final_z, tiger.MOVEFILE_REPLACE_EXISTING) == 0) {
            tiger.print_stderr("[qwen4_squid] Failed to rename tmp cache to {s}\n", .{std.mem.span(final_z)});
            return false;
        }
        ok = true;
        const dt_s = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t0)) / 1_000_000_000.0;
        const gib = @as(f64, @floatFromInt(cursor)) / (1024.0 * 1024.0 * 1024.0);
        tiger.print_stdout("[qwen4_squid] Saved {s} ({d:.2} GiB) in {d:.2}s ({d:.2} GiB/s)\n", .{
            std.mem.span(final_z), gib, dt_s, gib / @max(dt_s, 0.001),
        });
        return true;
    }

    /// Ultra-fast streaming loader from `<model_dir>/qwen4.squid` using double-buffered async GPU DMA
    /// overlapped with sequential NVMe ReadFile (and direct-to-host-slab reads for cold experts!).
    fn try_load_squid_cache(
        self: *Qwen4ModelWeights,
        ctx: *const vk.Context,
        model_dir: []const u8,
        vram_experts_per_layer: ?u32,
        runtime_reserve_bytes: u64,
    ) bool {
        var path_buf: [600]u8 = undefined;
        const path_z = tiger.format_path_z(&path_buf, model_dir, "/qwen4.squid");
        const fh = tiger.CreateFileA(
            path_z,
            tiger.GENERIC_READ,
            tiger.FILE_SHARE_READ,
            null,
            tiger.OPEN_EXISTING,
            tiger.FILE_ATTRIBUTE_NORMAL | tiger.FILE_FLAG_SEQUENTIAL_SCAN,
            null,
        );
        if (fh == null or fh == tiger.INVALID_HANDLE_VALUE) return false;
        defer _ = tiger.CloseHandle(fh);

        var file_size_i64: i64 = 0;
        if (tiger.GetFileSizeEx(fh, &file_size_i64) == 0 or file_size_i64 < 4096) return false;
        const file_size: u64 = @intCast(file_size_i64);

        var hdr: SquidHeader = undefined;
        if (!tiger.read_file_exact(fh, std.mem.asBytes(&hdr))) return false;
        if (!std.mem.eql(u8, &hdr.magic, &squid_magic) or
            hdr.version != squid_version or
            hdr.layer_count != q4c.layer_count or
            hdr.expert_count != q4c.expert_count or
            hdr.hidden_dim != q4c.hidden_dim or
            hdr.vocab_size != q4c.vocab_size or
            hdr.expert_slot_bytes != q4c.expert_slot_bytes or
            hdr.dense_slab_count == 0 or hdr.dense_slab_count > squid_max_dense_slabs or
            hdr.meta_bytes != @sizeOf(SquidMetadata) or
            hdr.total_file_bytes != file_size)
        {
            tiger.print_stderr("[qwen4_squid] Cache header mismatch in {s}; falling back to safetensors\n", .{std.mem.span(path_z)});
            return false;
        }

        // Verify metadata checksum before allocating any VRAM
        var meta: SquidMetadata = undefined;
        if (!tiger.seek_file(fh, hdr.meta_offset)) return false;
        if (!tiger.read_file_exact(fh, std.mem.asBytes(&meta))) return false;
        if (compute_squid_checksum(&hdr, &meta) != hdr.checksum) {
            tiger.print_stderr("[qwen4_squid] Cache checksum mismatch; falling back to safetensors\n", .{});
            return false;
        }

        const t0 = tiger.clock_monotonic_ns();
        self.ctx = ctx;

        // Open safetensors index ONLY to mmap PLE n-gram shards 0..4 (shards 5..10 are NEVER touched!)
        if (!self.sf.open_dir(model_dir, false)) return false;
        self.init_ple_mmap();

        // Probe VRAM and size dynamic LRU expert pool for current --ctx and desktop budget
        var dense_exact_bytes: u64 = 0;
        for (0..hdr.dense_slab_count) |si| {
            dense_exact_bytes += tiger.align_up_u64(hdr.dense_slab_used[si], 256);
        }
        const free_vram = ctx.probe_vram_allocatable();
        const safety_margin: u64 = 192 * 1024 * 1024;
        const avail_for_experts: u64 = if (free_vram > dense_exact_bytes + runtime_reserve_bytes + safety_margin)
            free_vram - dense_exact_bytes - runtime_reserve_bytes - safety_margin
        else
            0;
        const per_layer_slot_cost: u64 = @as(u64, q4c.layer_count) * q4c.expert_slot_bytes;
        const auto_vpl: u32 = @intCast(@min(@as(u64, q4c.expert_count), avail_for_experts / per_layer_slot_cost));
        const vpl: u32 = @min(vram_experts_per_layer orelse auto_vpl, q4c.expert_count);

        tiger.print_stdout("[qwen4_squid] Fast-loading {s} | VRAM probe={d:.2} GiB | LRU={d}/{d} ({d:.2} GiB VRAM + {d:.2} GiB DDR5)\n", .{
            std.mem.span(path_z),
            @as(f64, @floatFromInt(free_vram)) / (1024.0 * 1024.0 * 1024.0),
            vpl,
            q4c.expert_count,
            @as(f64, @floatFromInt(@as(u64, vpl) * per_layer_slot_cost)) / (1024.0 * 1024.0 * 1024.0),
            @as(f64, @floatFromInt(@as(u64, q4c.expert_count - vpl) * per_layer_slot_cost)) / (1024.0 * 1024.0 * 1024.0),
        });

        // 1. Allocate exact-sized dense VRAM slabs
        self.arena = vram_arena.VRAMArena.init(ctx, ctx.mem_type_vram_only, false);
        for (0..hdr.dense_slab_count) |si| {
            const alloc_sz = tiger.align_up_u64(hdr.dense_slab_used[si], 256);
            const sb = ctx.create_buffer(alloc_sz, ctx.mem_type_vram_only, false);
            self.arena.slabs[si] = sb;
            self.arena.slab_used[si] = hdr.dense_slab_used[si];
            self.arena.slab_is_fallback[si] = false;
            self.arena.slab_count += 1;
            self.arena.total_allocated_bytes += hdr.dense_slab_used[si];
            self.arena.total_reserved_bytes += alloc_sz;
        }

        // 2. Allocate dynamic LRU expert pools (VRAM + pinned DDR5), pre-seeded from expert_order.bin if present
        var exp_order_file: ExpertOrderFile = undefined;
        const initial_order = self.maybe_load_expert_order(model_dir, vpl, &exp_order_file);
        self.experts.init(ctx, vpl, initial_order);

        // 3. Stream embed_tokens (0.95 GiB) directly into pinned DDR5 (zero extra copy!)
        self.host_embed_buf = ctx.create_host_buffer(hdr.embed_bytes, false, true);
        self.embed_tokens = self.host_embed_buf.address;
        tiger.assert(tiger.seek_file(fh, hdr.embed_offset));
        tiger.assert(tiger.read_file_exact(fh, self.host_embed_buf.mapped.?[0..@intCast(hdr.embed_bytes)]));

        // 4. Double-buffered async DMA upload (two 68 MiB stages + two cmds + two fences)!
        const stage_bytes: u64 = 68 * 1024 * 1024;
        var stages = [2]vk.GpuBuffer{
            ctx.create_host_buffer(stage_bytes, false, true),
            ctx.create_host_buffer(stage_bytes, false, true),
        };
        var cmds = [2]vk.VkCommandBuffer{ ctx.alloc_command_buffer(), ctx.alloc_command_buffer() };
        var fences = [2]vk.VkFence{ vk.VK_NULL_HANDLE, vk.VK_NULL_HANDLE };
        var in_flight = [2]bool{ false, false };
        for (0..2) |i| {
            const fci: vk.VkFenceCreateInfo = .{};
            tiger.assert_vk(ctx.vkCreateFence(ctx.device, &fci, null, &fences[i]));
        }
        defer {
            for (0..2) |i| {
                if (in_flight[i]) {
                    const fs = [_]vk.VkFence{fences[i]};
                    tiger.assert_vk(ctx.vkWaitForFences(ctx.device, 1, &fs, vk.VK_TRUE, std.math.maxInt(u64)));
                }
                ctx.vkDestroyFence(ctx.device, fences[i], null);
                ctx.destroy_buffer(&stages[i]);
            }
            ctx.vkFreeCommandBuffers(ctx.device, ctx.cmd_pool, 2, &cmds);
        }

        var slot_idx: usize = 0;

        // 5. Stream dense VRAM slabs with overlapped ReadFile + GPU DMA
        for (0..hdr.dense_slab_count) |si| {
            tiger.assert(tiger.seek_file(fh, hdr.dense_slab_offsets[si]));
            const used = hdr.dense_slab_used[si];
            var off: u64 = 0;
            while (off < used) {
                const cur = slot_idx & 1;
                if (in_flight[cur]) {
                    const fs = [_]vk.VkFence{fences[cur]};
                    tiger.assert_vk(ctx.vkWaitForFences(ctx.device, 1, &fs, vk.VK_TRUE, std.math.maxInt(u64)));
                    in_flight[cur] = false;
                }
                const chunk = @min(used - off, 64 * 1024 * 1024);
                tiger.assert(tiger.read_file_exact(fh, stages[cur].mapped.?[0..@intCast(chunk)]));

                const fs = [_]vk.VkFence{fences[cur]};
                tiger.assert_vk(ctx.vkResetFences(ctx.device, 1, &fs));
                const bi: vk.VkCommandBufferBeginInfo = .{ .flags = vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
                tiger.assert_vk(ctx.vkResetCommandBuffer(cmds[cur], 0));
                tiger.assert_vk(ctx.vkBeginCommandBuffer(cmds[cur], &bi));
                const reg = [_]vk.VkBufferCopy{.{ .srcOffset = 0, .dstOffset = off, .size = chunk }};
                ctx.vkCmdCopyBuffer(cmds[cur], stages[cur].buffer, self.arena.slabs[si].buffer, 1, &reg);
                tiger.assert_vk(ctx.vkEndCommandBuffer(cmds[cur]));
                const cb_arr = [_]vk.VkCommandBuffer{cmds[cur]};
                const sub = [_]vk.VkSubmitInfo{.{ .commandBufferCount = 1, .pCommandBuffers = &cb_arr }};
                tiger.assert_vk(ctx.vkQueueSubmit(ctx.queue, 1, &sub, fences[cur]));
                in_flight[cur] = true;
                slot_idx += 1;
                off += chunk;
            }
        }

        // 6. Stream all 40 layers x 256 pre-interleaved experts sequentially (zero seeks!):
        //    - VRAM-assigned experts: run-coalesced ReadFile -> stage[cur] -> coalesced vkCmdCopyBuffer into VRAM slabs
        //    - DDR5-assigned experts: run-coalesced ReadFile DIRECTLY into pinned DDR5 host_slabs (zero copy, zero GPU submit!)
        tiger.assert(tiger.seek_file(fh, hdr.experts_offset));
        const max_vbatch: u32 = @intCast(stage_bytes / q4c.expert_slot_bytes); // 40 experts/batch
        tiger.assert(max_vbatch > 0 and max_vbatch <= 64);

        const StageCopy = struct {
            dst_buf: vk.VkBuffer = vk.VK_NULL_HANDLE,
            dst_off: u64 = 0,
        };
        var vbatch: [64]StageCopy = @splat(.{});
        var vbatch_len: u32 = 0;

        var l: u32 = 0;
        while (l < q4c.layer_count) : (l += 1) {
            var e: u32 = 0;
            while (e < q4c.expert_count) {
                if (!self.experts.is_in_vram[l][e]) {
                    const loc0 = self.experts.slot_loc_of(l, e);
                    var run: u32 = 1;
                    while (e + run < q4c.expert_count and !self.experts.is_in_vram[l][e + run]) {
                        const loc_n = self.experts.slot_loc_of(l, e + run);
                        if (loc_n.buf != loc0.buf or loc_n.offset != loc0.offset + @as(u64, run) * q4c.expert_slot_bytes) break;
                        run += 1;
                    }
                    const rbytes: usize = @intCast(@as(u64, run) * q4c.expert_slot_bytes);
                    tiger.assert(tiger.read_file_exact(fh, loc0.mapped.?[0..rbytes]));
                    e += run;
                } else {
                    const cur = slot_idx & 1;
                    if (vbatch_len == 0 and in_flight[cur]) {
                        const fs = [_]vk.VkFence{fences[cur]};
                        tiger.assert_vk(ctx.vkWaitForFences(ctx.device, 1, &fs, vk.VK_TRUE, std.math.maxInt(u64)));
                        in_flight[cur] = false;
                    }
                    const space = max_vbatch - vbatch_len;
                    var run: u32 = 1;
                    while (run < space and e + run < q4c.expert_count and self.experts.is_in_vram[l][e + run]) : (run += 1) {}
                    const stage_off: usize = @intCast(@as(u64, vbatch_len) * q4c.expert_slot_bytes);
                    const rbytes: usize = @intCast(@as(u64, run) * q4c.expert_slot_bytes);
                    tiger.assert(tiger.read_file_exact(fh, stages[cur].mapped.?[stage_off .. stage_off + rbytes]));

                    var k: u32 = 0;
                    while (k < run) : (k += 1) {
                        const loc = self.experts.slot_loc_of(l, e + k);
                        vbatch[vbatch_len + k] = .{ .dst_buf = loc.buf, .dst_off = loc.offset };
                    }
                    vbatch_len += run;
                    e += run;

                    if (vbatch_len == max_vbatch) {
                        const fs = [_]vk.VkFence{fences[cur]};
                        tiger.assert_vk(ctx.vkResetFences(ctx.device, 1, &fs));
                        const bi: vk.VkCommandBufferBeginInfo = .{ .flags = vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
                        tiger.assert_vk(ctx.vkResetCommandBuffer(cmds[cur], 0));
                        tiger.assert_vk(ctx.vkBeginCommandBuffer(cmds[cur], &bi));

                        var bi_k: u32 = 0;
                        while (bi_k < vbatch_len) {
                            const c0 = vbatch[bi_k];
                            var crun: u32 = 1;
                            while (bi_k + crun < vbatch_len) {
                                const cn = vbatch[bi_k + crun];
                                if (cn.dst_buf != c0.dst_buf or cn.dst_off != c0.dst_off + @as(u64, crun) * q4c.expert_slot_bytes) break;
                                crun += 1;
                            }
                            const reg = [_]vk.VkBufferCopy{.{
                                .srcOffset = @as(u64, bi_k) * q4c.expert_slot_bytes,
                                .dstOffset = c0.dst_off,
                                .size = @as(u64, crun) * q4c.expert_slot_bytes,
                            }};
                            ctx.vkCmdCopyBuffer(cmds[cur], stages[cur].buffer, c0.dst_buf, 1, &reg);
                            bi_k += crun;
                        }

                        tiger.assert_vk(ctx.vkEndCommandBuffer(cmds[cur]));
                        const cb_arr = [_]vk.VkCommandBuffer{cmds[cur]};
                        const sub = [_]vk.VkSubmitInfo{.{ .commandBufferCount = 1, .pCommandBuffers = &cb_arr }};
                        tiger.assert_vk(ctx.vkQueueSubmit(ctx.queue, 1, &sub, fences[cur]));
                        in_flight[cur] = true;
                        slot_idx += 1;
                        vbatch_len = 0;
                    }
                }
            }
        }
        if (vbatch_len > 0) {
            const cur = slot_idx & 1;
            const fs = [_]vk.VkFence{fences[cur]};
            tiger.assert_vk(ctx.vkResetFences(ctx.device, 1, &fs));
            const bi: vk.VkCommandBufferBeginInfo = .{ .flags = vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
            tiger.assert_vk(ctx.vkResetCommandBuffer(cmds[cur], 0));
            tiger.assert_vk(ctx.vkBeginCommandBuffer(cmds[cur], &bi));

            var bi_k: u32 = 0;
            while (bi_k < vbatch_len) {
                const c0 = vbatch[bi_k];
                var crun: u32 = 1;
                while (bi_k + crun < vbatch_len) {
                    const cn = vbatch[bi_k + crun];
                    if (cn.dst_buf != c0.dst_buf or cn.dst_off != c0.dst_off + @as(u64, crun) * q4c.expert_slot_bytes) break;
                    crun += 1;
                }
                const reg = [_]vk.VkBufferCopy{.{
                    .srcOffset = @as(u64, bi_k) * q4c.expert_slot_bytes,
                    .dstOffset = c0.dst_off,
                    .size = @as(u64, crun) * q4c.expert_slot_bytes,
                }};
                ctx.vkCmdCopyBuffer(cmds[cur], stages[cur].buffer, c0.dst_buf, 1, &reg);
                bi_k += crun;
            }

            tiger.assert_vk(ctx.vkEndCommandBuffer(cmds[cur]));
            const cb_arr = [_]vk.VkCommandBuffer{cmds[cur]};
            const sub = [_]vk.VkSubmitInfo{.{ .commandBufferCount = 1, .pCommandBuffers = &cb_arr }};
            tiger.assert_vk(ctx.vkQueueSubmit(ctx.queue, 1, &sub, fences[cur]));
            in_flight[cur] = true;
            slot_idx += 1;
            vbatch_len = 0;
        }

        // Wait for final in-flight GPU uploads before finishing!
        for (0..2) |i| {
            if (in_flight[i]) {
                const fs = [_]vk.VkFence{fences[i]};
                tiger.assert_vk(ctx.vkWaitForFences(ctx.device, 1, &fs, vk.VK_TRUE, std.math.maxInt(u64)));
                in_flight[i] = false;
            }
        }

        // 7. Relocate all dense tensor addresses from SquidMetadata!
        self.ple.key_proj = self.decode_linear(meta.ple.key_proj);
        self.ple.value_proj = self.decode_linear(meta.ple.value_proj);
        self.ple.norm_key = self.decode_addr(meta.ple.norm_key);
        self.ple.norm_query = self.decode_addr(meta.ple.norm_query);
        self.ple.norm_conv = self.decode_addr(meta.ple.norm_conv);
        self.ple.conv1d_w = self.decode_addr(meta.ple.conv1d_w);
        self.final_hc = self.decode_hc(meta.final_hc);
        self.lm_head = self.decode_linear(meta.lm_head);
        for (0..q4c.layer_count) |li| {
            const sm = &meta.layers[li];
            const lw = &self.layers[li];
            lw.is_qsa = (sm.is_qsa != 0);
            lw.attn_hc = self.decode_hc(sm.attn_hc);
            lw.mlp_hc = self.decode_hc(sm.mlp_hc);
            if (!lw.is_qsa) {
                lw.gdn = .{
                    .in_proj_qkvz = self.decode_linear(sm.gdn.in_proj_qkvz),
                    .in_proj_ab = self.decode_linear(sm.gdn.in_proj_ab),
                    .conv1d_w = self.decode_addr(sm.gdn.conv1d_w),
                    .a_log = self.decode_addr(sm.gdn.a_log),
                    .dt_bias = self.decode_addr(sm.gdn.dt_bias),
                    .norm_w = self.decode_addr(sm.gdn.norm_w),
                    .out_proj = self.decode_linear(sm.gdn.out_proj),
                };
            } else {
                lw.qsa = .{
                    .qkv_idx_proj = self.decode_linear(sm.qsa.qkv_idx_proj),
                    .o_proj = self.decode_linear(sm.qsa.o_proj),
                    .q_norm = self.decode_addr(sm.qsa.q_norm),
                    .k_norm = self.decode_addr(sm.qsa.k_norm),
                    .idx_q_norm = self.decode_addr(sm.qsa.idx_q_norm),
                    .idx_k_norm = self.decode_addr(sm.qsa.idx_k_norm),
                };
            }
            lw.router = self.decode_linear(sm.router);
            lw.shared_gate_up = self.decode_linear(sm.shared_gate_up);
            lw.shared_down = self.decode_linear(sm.shared_down);
            lw.shared_expert_gate = self.decode_addr(sm.shared_expert_gate);
            lw.w13_exp_scales = self.decode_addr(sm.w13_exp_scales);
            lw.w2_exp_scales = self.decode_addr(sm.w2_exp_scales);
        }

        const dt_s = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t0)) / 1_000_000_000.0;
        const gib = @as(f64, @floatFromInt(file_size)) / (1024.0 * 1024.0 * 1024.0);
        tiger.print_stdout("[qwen4_squid] Loaded {d:.2} GiB in {d:.2}s ({d:.2} GiB/s) | Dense VRAM={d:.2} GiB | Experts VRAM={d:.2} GiB ({d}/256) | PLE mmap=20.48 GB\n", .{
            gib,
            dt_s,
            gib / @max(dt_s, 0.001),
            @as(f64, @floatFromInt(self.arena.total_reserved_bytes)) / (1024.0 * 1024.0 * 1024.0),
            @as(f64, @floatFromInt(@as(u64, vpl) * per_layer_slot_cost)) / (1024.0 * 1024.0 * 1024.0),
            vpl,
        });
        return true;
    }

    pub fn deinit(self: *Qwen4ModelWeights) void {
        self.experts.deinit(self.ctx);
        self.arena.deinit();
        self.ctx.destroy_buffer(&self.host_embed_buf);
        self.sf.close();
        self.* = .{};
    }

    fn shard_is_ple(self: *const Qwen4ModelWeights, shard_idx: u32) bool {
        var nbuf: [128]u8 = undefined;
        var s: u32 = 0;
        while (s < q4c.ple_ngram_shards) : (s += 1) {
            const nm = std.fmt.bufPrint(&nbuf, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{s}) catch unreachable;
            if (self.sf.lookup_optional(nm)) |info| {
                if (info.shard_index == shard_idx) return true;
            }
        }
        return false;
    }

    fn init_ple_mmap(self: *Qwen4ModelWeights) void {
        var nbuf: [128]u8 = undefined;
        var running_rows: u64 = 0;
        var s: u32 = 0;
        while (s < q4c.ple_ngram_shards) : (s += 1) {
            const nm = std.fmt.bufPrint(&nbuf, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{s}) catch unreachable;
            const info = self.sf.lookup(nm);
            tiger.assert(info.dtype == .f8_e4m3 and info.ndim == 2 and info.shape[1] == q4c.ple_head_dim);
            const slice = self.sf.data_slice(info);
            self.ple.shard_ptrs[s] = slice.ptr;
            self.ple.shard_rows[s] = info.shape[0];
            self.ple.shard_row_offsets[s] = running_rows;
            running_rows += info.shape[0];
        }
        self.ple.shard_row_offsets[q4c.ple_ngram_shards] = running_rows;
        self.ple.total_rows = running_rows;

        // Read scalar weight_scale (F32 in ModelOpt, BF16 in compressed-tensors / vLLM FP8 PLE) + I64 hashing buffers.
        const ws_info = self.sf.lookup("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale");
        const ws_bytes = self.sf.data_slice(ws_info);
        if (ws_info.dtype == .f32) {
            tiger.assert(ws_bytes.len == 4);
            self.ple.weight_scale = @bitCast(std.mem.readInt(u32, ws_bytes[0..4], .little));
        } else if (ws_info.dtype == .bf16) {
            tiger.assert(ws_bytes.len == 2);
            const b16 = std.mem.readInt(u16, ws_bytes[0..2], .little);
            self.ple.weight_scale = @bitCast(@as(u32, b16) << 16);
        } else {
            tiger.print_stderr("[qwen4_w] Unsupported PLE weight_scale dtype: {s}\n", .{ws_info.dtype.name()});
            @panic("Unsupported PLE weight_scale dtype");
        }
        tiger.assert(std.math.isFinite(self.ple.weight_scale) and self.ple.weight_scale > 0.0);

        const mul_bytes = self.sf.data_slice(self.sf.lookup("model.language_model.layers.1.ple.ple_embedding.layer_multipliers"));
        tiger.assert(mul_bytes.len == q4c.ple_ngram_size * 8);
        for (0..q4c.ple_ngram_size) |i| {
            self.ple.multipliers[i] = std.mem.readInt(i64, mul_bytes[i * 8 ..][0..8], .little);
        }
        const vs_bytes = self.sf.data_slice(self.sf.lookup("model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes"));
        tiger.assert(vs_bytes.len == q4c.ple_num_heads * 8);
        const off_bytes = self.sf.data_slice(self.sf.lookup("model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets"));
        tiger.assert(off_bytes.len == q4c.ple_num_heads * 8);
        for (0..q4c.ple_num_heads) |i| {
            self.ple.head_vocab_sizes[i] = std.mem.readInt(i64, vs_bytes[i * 8 ..][0..8], .little);
            self.ple.head_offsets[i] = std.mem.readInt(i64, off_bytes[i * 8 ..][0..8], .little);
        }

        // Build FP8 E4M3 * weight_scale LUT for ultra-fast CPU lookup.
        for (0..256) |code| {
            self.ple.fp8_f32_lut[code] = decode_e4m3_cpu(@intCast(code)) * self.ple.weight_scale;
        }
    }

    fn load_ple_dense(self: *Qwen4ModelWeights, pk: *PackCtx) void {
        self.ple.key_proj = self.load_dense(pk, 16, "model.language_model.layers.1.ple.key_proj.weight", q4c.hc_dim, q4c.ple_embed_dim);
        self.ple.value_proj = self.load_dense(pk, 16, "model.language_model.layers.1.ple.value_proj.weight", q4c.hidden_dim, q4c.ple_embed_dim);
        self.ple.norm_key = self.upload_raw_tensor(pk, "model.language_model.layers.1.ple.norm_key.weight", q4c.hc_dim * 2);
        self.ple.norm_query = self.upload_raw_tensor(pk, "model.language_model.layers.1.ple.norm_query.weight", q4c.hc_dim * 2);
        self.ple.norm_conv = self.upload_raw_tensor(pk, "model.language_model.layers.1.ple.norm_conv.weight", q4c.hc_dim * 2);
        self.ple.conv1d_w = self.upload_raw_tensor(pk, "model.language_model.layers.1.ple.conv1d.weight", q4c.hc_dim * q4c.ple_conv_kernel * 2);
    }

    fn load_hc(self: *Qwen4ModelWeights, pk: *PackCtx, prefix: []const u8, has_inject: bool) HyperConnWeights {
        var nbuf: [160]u8 = undefined;
        var hc: HyperConnWeights = .{};
        hc.hc_norm = self.upload_raw_tensor(pk, std.fmt.bufPrint(&nbuf, "{s}.hc_norm.weight", .{prefix}) catch unreachable, q4c.hc_dim * 2);
        hc.down = self.load_dense(pk, 8, std.fmt.bufPrint(&nbuf, "{s}.input_mix_weight_down.weight", .{prefix}) catch unreachable, q4c.hc_lowrank, q4c.hc_dim);
        hc.up = self.load_dense(pk, 8, std.fmt.bufPrint(&nbuf, "{s}.input_mix_weight_up.weight", .{prefix}) catch unreachable, q4c.hc_dim, q4c.hc_lowrank);
        if (has_inject) {
            hc.block_inject = self.load_bf16_exact(pk, std.fmt.bufPrint(&nbuf, "{s}.block_inject_weight.weight", .{prefix}) catch unreachable, q4c.hc_count, q4c.hc_dim);
        }
        return hc;
    }

    fn load_layer(self: *Qwen4ModelWeights, pk: *PackCtx, l: u32) void {
        const lw = &self.layers[l];
        lw.is_qsa = q4c.is_qsa_layer(l);
        var pbuf: [160]u8 = undefined;
        var nbuf: [192]u8 = undefined;

        lw.attn_hc = self.load_hc(pk, std.fmt.bufPrint(&pbuf, "model.language_model.layers.{d}.attn_hyper_connection", .{l}) catch unreachable, true);
        lw.mlp_hc = self.load_hc(pk, std.fmt.bufPrint(&pbuf, "model.language_model.layers.{d}.mlp_hyper_connection", .{l}) catch unreachable, true);

        if (!lw.is_qsa) {
            var n0: [192]u8 = undefined;
            var n1: [192]u8 = undefined;
            const qkv_name = std.fmt.bufPrint(&n0, "model.language_model.layers.{d}.linear_attn.in_proj_qkv.weight", .{l}) catch unreachable;
            const z_name = std.fmt.bufPrint(&n1, "model.language_model.layers.{d}.linear_attn.in_proj_z.weight", .{l}) catch unreachable;
            lw.gdn.in_proj_qkvz = self.load_dense_concat(pk, 1, &.{ qkv_name, z_name }, &.{ q4c.gdn_conv_dim, q4c.gdn_val_width }, q4c.hidden_dim);

            const a_name = std.fmt.bufPrint(&n0, "model.language_model.layers.{d}.linear_attn.in_proj_a.weight", .{l}) catch unreachable;
            const b_name = std.fmt.bufPrint(&n1, "model.language_model.layers.{d}.linear_attn.in_proj_b.weight", .{l}) catch unreachable;
            lw.gdn.in_proj_ab = self.load_bf16_concat(pk, &.{ a_name, b_name }, &.{ q4c.gdn_v_heads, q4c.gdn_v_heads }, q4c.hidden_dim);

            lw.gdn.conv1d_w = self.upload_raw_tensor(pk, std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.conv1d.weight", .{l}) catch unreachable, q4c.gdn_conv_dim * q4c.gdn_conv_kernel * 2);
            lw.gdn.a_log = self.upload_tensor_as_f32(pk, std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.A_log", .{l}) catch unreachable, q4c.gdn_v_heads);
            lw.gdn.dt_bias = self.upload_tensor_as_f32(pk, std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.dt_bias", .{l}) catch unreachable, q4c.gdn_v_heads);
            lw.gdn.norm_w = self.upload_tensor_as_f32(pk, std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.norm.weight", .{l}) catch unreachable, q4c.gdn_v_dim);
            lw.gdn.out_proj = self.load_dense(pk, 1, std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.out_proj.weight", .{l}) catch unreachable, q4c.hidden_dim, q4c.gdn_val_width);
        } else {
            var n0: [192]u8 = undefined;
            var n1: [192]u8 = undefined;
            var n2: [192]u8 = undefined;
            var n3: [192]u8 = undefined;
            const q_name = std.fmt.bufPrint(&n0, "model.language_model.layers.{d}.self_attn.q_proj.weight", .{l}) catch unreachable;
            const k_name = std.fmt.bufPrint(&n1, "model.language_model.layers.{d}.self_attn.k_proj.weight", .{l}) catch unreachable;
            const v_name = std.fmt.bufPrint(&n2, "model.language_model.layers.{d}.self_attn.v_proj.weight", .{l}) catch unreachable;
            const i_name = std.fmt.bufPrint(&n3, "model.language_model.layers.{d}.self_attn.indexer.index_qk_proj.weight", .{l}) catch unreachable;
            lw.qsa.qkv_idx_proj = self.load_dense_concat(pk, 2, &.{ q_name, k_name, v_name, i_name }, &.{ q4c.q_proj_out_dim, q4c.kv_dim, q4c.kv_dim, q4c.idx_qk_out_dim }, q4c.hidden_dim);

            lw.qsa.o_proj = self.load_dense(pk, 2, std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.self_attn.o_proj.weight", .{l}) catch unreachable, q4c.hidden_dim, q4c.q_dim);
            lw.qsa.q_norm = self.upload_tensor_as_f32(pk, std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.self_attn.q_norm.weight", .{l}) catch unreachable, q4c.head_dim);
            lw.qsa.k_norm = self.upload_tensor_as_f32(pk, std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.self_attn.k_norm.weight", .{l}) catch unreachable, q4c.head_dim);
            lw.qsa.idx_q_norm = self.upload_tensor_as_f32(pk, std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.self_attn.indexer.q_layernorm.weight", .{l}) catch unreachable, q4c.idx_head_dim);
            lw.qsa.idx_k_norm = self.upload_tensor_as_f32(pk, std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.self_attn.indexer.k_layernorm.weight", .{l}) catch unreachable, q4c.idx_head_dim);
        }

        // Router (exact BF16) + shared expert (NVFP4) + shared_expert_gate (F32).
        lw.router = self.load_bf16_exact(pk, std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.gate.weight", .{l}) catch unreachable, q4c.expert_count, q4c.hidden_dim);
        lw.shared_expert_gate = self.upload_tensor_as_f32(pk, std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.shared_expert_gate.weight", .{l}) catch unreachable, q4c.hidden_dim);
        {
            const half_bytes: usize = @as(usize, q4c.shared_intermediate_dim) * q4c.hidden_dim * 2;
            const g_info = self.sf.lookup(std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.shared_expert.gate_proj.weight", .{l}) catch unreachable);
            const u_info = self.sf.lookup(std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.shared_expert.up_proj.weight", .{l}) catch unreachable);
            tiger.assert(g_info.byte_length == half_bytes and u_info.byte_length == half_bytes);
            @memcpy(pk.stage.mapped.?[0..half_bytes], self.sf.data_slice(g_info));
            @memcpy(pk.stage.mapped.?[half_bytes .. 2 * half_bytes], self.sf.data_slice(u_info));
            if (self.dense_bf16_mask & 4 != 0) {
                const tmp = tiger.alloc_host_zeroed(u8, 2 * half_bytes);
                defer tiger.free_host_slice(u8, tmp);
                @memcpy(tmp, pk.stage.mapped.?[0 .. 2 * half_bytes]);
                const addr = self.arena.upload_bytes(tmp, &pk.stage).addr;
                lw.shared_gate_up = .{ .kind = .bf16, .rows = 2 * q4c.shared_intermediate_dim, .cols = q4c.hidden_dim, .data = addr, .scales = 0, .global_scale = 1.0 };
            } else if (self.dense_i8_mask & 4 != 0) {
                lw.shared_gate_up = self.pack_stage_bf16_to_i8(pk, 2 * q4c.shared_intermediate_dim, q4c.hidden_dim);
            } else if (self.dense_fp8_mask & 4 != 0) {
                lw.shared_gate_up = self.pack_stage_bf16_to_fp8(pk, 2 * q4c.shared_intermediate_dim, q4c.hidden_dim);
            } else {
                lw.shared_gate_up = self.pack_stage_bf16_to_nvfp4(pk, 2 * q4c.shared_intermediate_dim, q4c.hidden_dim);
            }
        }
        lw.shared_down = self.load_dense(pk, 4, std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.shared_expert.down_proj.weight", .{l}) catch unreachable, q4c.hidden_dim, q4c.shared_intermediate_dim);

        // Routed NVFP4 experts (256 experts): interleave gate_proj + up_proj row-by-row into w13!
        self.load_layer_experts(pk, l);
    }

    fn load_layer_experts(self: *Qwen4ModelWeights, pk: *PackCtx, l: u32) void {
        var nbuf: [192]u8 = undefined;
        var w13_scales: [q4c.expert_count * 2]f32 = undefined;
        var w2_scales: [q4c.expert_count]f32 = undefined;

        const w13_row_w: usize = q4c.hidden_dim / 2; // 1024 B
        const w13_row_s: usize = q4c.hidden_dim / 16; // 128 B
        const w13_proj_w_bytes: usize = q4c.moe_intermediate_dim * w13_row_w;
        const w13_proj_s_bytes: usize = q4c.moe_intermediate_dim * w13_row_s;
        const w2_proj_w_bytes: usize = @intCast(q4c.expert_w2_data_bytes);
        const w2_proj_s_bytes: usize = @intCast(q4c.expert_w2_scale_bytes);
        const slot_bytes: usize = @intCast(q4c.expert_slot_bytes);
        const batch_cap: u32 = @intCast(@min(pk.stage.size / q4c.expert_slot_bytes, 64));
        tiger.assert(batch_cap >= 16);

        // Auto-detect NVFP4 checkpoint schema:
        //   - compressed-tensors (`nvfp4-pack-quantized`): `weight_packed` + `weight_scale` + `weight_global_scale` (= 1/s2)
        //   - ModelOpt (`RadixArk`):                       `weight`        + `weight_scale` + `weight_scale_2`      (= s2)
        const probe_ct_name = std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.experts.0.gate_proj.weight_packed", .{l}) catch unreachable;
        const is_compressed_tensors = self.sf.lookup_optional(probe_ct_name) != null;
        const w_suffix: []const u8 = if (is_compressed_tensors) "weight_packed" else "weight";
        const s2_suffix: []const u8 = if (is_compressed_tensors) "weight_global_scale" else "weight_scale_2";
        if (l == 0) {
            tiger.print_stdout("[qwen4_w] Routed expert schema: {s}\n", .{
                if (is_compressed_tensors) "compressed-tensors NVFP4 (weight_packed + 1/weight_global_scale)" else "ModelOpt NVFP4 (weight + weight_scale_2)",
            });
        }

        var e0: u32 = 0;
        while (e0 < q4c.expert_count) : (e0 += batch_cap) {
            const count = @min(batch_cap, q4c.expert_count - e0);
            const cmd = self.ctx.imm_cmd;
            const bi: vk.VkCommandBufferBeginInfo = .{ .flags = vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
            tiger.assert_vk(self.ctx.vkResetCommandBuffer(cmd, 0));
            tiger.assert_vk(self.ctx.vkBeginCommandBuffer(cmd, &bi));

            var k: u32 = 0;
            while (k < count) : (k += 1) {
                const e = e0 + k;
                const dst = pk.stage.mapped.? + @as(usize, k) * slot_bytes;

                // Gate + Up weights interleaved row-by-row: row 2*p = gate[p], row 2*p+1 = up[p].
                const gw = self.sf.data_slice(self.sf.lookup(std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.experts.{d}.gate_proj.{s}", .{ l, e, w_suffix }) catch unreachable));
                const uw = self.sf.data_slice(self.sf.lookup(std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.experts.{d}.up_proj.{s}", .{ l, e, w_suffix }) catch unreachable));
                const gs = self.sf.data_slice(self.sf.lookup(std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.experts.{d}.gate_proj.weight_scale", .{ l, e }) catch unreachable));
                const us = self.sf.data_slice(self.sf.lookup(std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.experts.{d}.up_proj.weight_scale", .{ l, e }) catch unreachable));
                const gs2 = self.sf.data_slice(self.sf.lookup(std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.experts.{d}.gate_proj.{s}", .{ l, e, s2_suffix }) catch unreachable));
                const us2 = self.sf.data_slice(self.sf.lookup(std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.experts.{d}.up_proj.{s}", .{ l, e, s2_suffix }) catch unreachable));

                const dw = self.sf.data_slice(self.sf.lookup(std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.experts.{d}.down_proj.{s}", .{ l, e, w_suffix }) catch unreachable));
                const ds = self.sf.data_slice(self.sf.lookup(std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.experts.{d}.down_proj.weight_scale", .{ l, e }) catch unreachable));
                const ds2 = self.sf.data_slice(self.sf.lookup(std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.experts.{d}.down_proj.{s}", .{ l, e, s2_suffix }) catch unreachable));

                tiger.assert(gw.len == w13_proj_w_bytes and uw.len == w13_proj_w_bytes);
                tiger.assert(gs.len == w13_proj_s_bytes and us.len == w13_proj_s_bytes);
                tiger.assert(dw.len == w2_proj_w_bytes and ds.len == w2_proj_s_bytes);
                tiger.assert(gs2.len == 4 and us2.len == 4 and ds2.len == 4);

                const g_raw: f32 = @bitCast(std.mem.readInt(u32, gs2[0..4], .little));
                const u_raw: f32 = @bitCast(std.mem.readInt(u32, us2[0..4], .little));
                const d_raw: f32 = @bitCast(std.mem.readInt(u32, ds2[0..4], .little));
                tiger.assert(std.math.isFinite(g_raw) and g_raw > 0.0);
                tiger.assert(std.math.isFinite(u_raw) and u_raw > 0.0);
                tiger.assert(std.math.isFinite(d_raw) and d_raw > 0.0);

                w13_scales[2 * e + 0] = if (is_compressed_tensors) (1.0 / g_raw) else g_raw;
                w13_scales[2 * e + 1] = if (is_compressed_tensors) (1.0 / u_raw) else u_raw;
                w2_scales[e] = if (is_compressed_tensors) (1.0 / d_raw) else d_raw;

                const dst_w13 = dst + q4c.expert_off_w13_data;
                const dst_s13 = dst + q4c.expert_off_w13_scale;
                var p: usize = 0;
                while (p < q4c.moe_intermediate_dim) : (p += 1) {
                    @memcpy(dst_w13[(2 * p + 0) * w13_row_w ..][0..w13_row_w], gw[p * w13_row_w ..][0..w13_row_w]);
                    @memcpy(dst_w13[(2 * p + 1) * w13_row_w ..][0..w13_row_w], uw[p * w13_row_w ..][0..w13_row_w]);
                    @memcpy(dst_s13[(2 * p + 0) * w13_row_s ..][0..w13_row_s], gs[p * w13_row_s ..][0..w13_row_s]);
                    @memcpy(dst_s13[(2 * p + 1) * w13_row_s ..][0..w13_row_s], us[p * w13_row_s ..][0..w13_row_s]);
                }
                @memcpy((dst + q4c.expert_off_w2_data)[0..w2_proj_w_bytes], dw);
                @memcpy((dst + q4c.expert_off_w2_scale)[0..w2_proj_s_bytes], ds);

                const loc = self.experts.slot_loc_of(l, e);
                const reg = [_]vk.VkBufferCopy{.{
                    .srcOffset = @as(u64, k) * q4c.expert_slot_bytes,
                    .dstOffset = loc.offset,
                    .size = q4c.expert_slot_bytes,
                }};
                self.ctx.vkCmdCopyBuffer(cmd, pk.stage.buffer, loc.buf, 1, &reg);
            }
            tiger.assert_vk(self.ctx.vkEndCommandBuffer(cmd));
            self.ctx.submit_and_wait(cmd);
        }

        self.layers[l].w13_exp_scales = self.arena.upload_bytes(std.mem.sliceAsBytes(&w13_scales), &pk.stage).addr;
        self.layers[l].w2_exp_scales = self.arena.upload_bytes(std.mem.sliceAsBytes(&w2_scales), &pk.stage).addr;
    }

    fn upload_raw_tensor(self: *Qwen4ModelWeights, pk: *PackCtx, name: []const u8, expected_bytes: u64) u64 {
        const info = self.sf.lookup(name);
        tiger.assert(info.byte_length == expected_bytes);
        return self.arena.upload_bytes(self.sf.data_slice(info), &pk.stage).addr;
    }

    fn upload_tensor_as_f32(self: *Qwen4ModelWeights, pk: *PackCtx, name: []const u8, count: u32) u64 {
        const info = self.sf.lookup(name);
        const src = self.sf.data_slice(info);
        var tmp: [2048]f32 = undefined;
        tiger.assert(count <= tmp.len);
        if (info.dtype == .f32) {
            tiger.assert(src.len == @as(usize, count) * 4);
            return self.arena.upload_bytes(src, &pk.stage).addr;
        }
        tiger.assert(info.dtype == .bf16 and src.len == @as(usize, count) * 2);
        var i: usize = 0;
        while (i < count) : (i += 1) {
            const b16 = std.mem.readInt(u16, src[i * 2 ..][0..2], .little);
            tmp[i] = @bitCast(@as(u32, b16) << 16);
        }
        return self.arena.upload_bytes(std.mem.sliceAsBytes(tmp[0..count]), &pk.stage).addr;
    }

    fn load_bf16_exact(self: *Qwen4ModelWeights, pk: *PackCtx, name: []const u8, rows: u32, cols: u32) LinearWeight {
        const bytes: u64 = @as(u64, rows) * cols * 2;
        const addr = self.upload_raw_tensor(pk, name, bytes);
        return .{ .kind = .bf16, .rows = rows, .cols = cols, .data = addr, .scales = 0, .global_scale = 1.0 };
    }

    fn load_dense(self: *Qwen4ModelWeights, pk: *PackCtx, group: u32, name: []const u8, rows: u32, cols: u32) LinearWeight {
        if (self.dense_bf16_mask & group != 0) return self.load_bf16_exact(pk, name, rows, cols);
        if (self.dense_i8_mask & group != 0) return self.load_bf16_as_i8(pk, name, rows, cols);
        if (self.dense_fp8_mask & group != 0) return self.load_bf16_as_fp8(pk, name, rows, cols);
        return self.load_bf16_as_nvfp4(pk, name, rows, cols);
    }

    fn load_dense_concat(
        self: *Qwen4ModelWeights,
        pk: *PackCtx,
        group: u32,
        names: []const []const u8,
        rows_list: []const u32,
        cols: u32,
    ) LinearWeight {
        tiger.assert(names.len == rows_list.len and names.len > 0);
        var total_rows: u32 = 0;
        var off: usize = 0;
        for (names, rows_list) |nm, r| {
            const info = self.sf.lookup(nm);
            const nb: usize = @as(usize, r) * cols * 2;
            tiger.assert(info.dtype == .bf16 and info.byte_length == nb);
            tiger.assert(off + nb <= pk.stage.size);
            @memcpy(pk.stage.mapped.?[off .. off + nb], self.sf.data_slice(info));
            off += nb;
            total_rows += r;
        }
        if (self.dense_bf16_mask & group != 0) {
            const tmp = tiger.alloc_host_zeroed(u8, off);
            defer tiger.free_host_slice(u8, tmp);
            @memcpy(tmp, pk.stage.mapped.?[0..off]);
            const addr = self.arena.upload_bytes(tmp, &pk.stage).addr;
            return .{ .kind = .bf16, .rows = total_rows, .cols = cols, .data = addr, .scales = 0, .global_scale = 1.0 };
        }
        if (self.dense_i8_mask & group != 0) return self.pack_stage_bf16_to_i8(pk, total_rows, cols);
        if (self.dense_fp8_mask & group != 0) return self.pack_stage_bf16_to_fp8(pk, total_rows, cols);
        return self.pack_stage_bf16_to_nvfp4(pk, total_rows, cols);
    }

    fn load_bf16_concat(
        self: *Qwen4ModelWeights,
        pk: *PackCtx,
        names: []const []const u8,
        rows_list: []const u32,
        cols: u32,
    ) LinearWeight {
        tiger.assert(names.len == rows_list.len and names.len > 0);
        var total_rows: u32 = 0;
        for (rows_list) |r| total_rows += r;
        const total_bytes: usize = @as(usize, total_rows) * cols * 2;
        const tmp = tiger.alloc_host_zeroed(u8, total_bytes);
        defer tiger.free_host_slice(u8, tmp);
        var off: usize = 0;
        for (names, rows_list) |nm, r| {
            const info = self.sf.lookup(nm);
            const nb: usize = @as(usize, r) * cols * 2;
            tiger.assert(info.dtype == .bf16 and info.byte_length == nb);
            @memcpy(tmp[off .. off + nb], self.sf.data_slice(info));
            off += nb;
        }
        const addr = self.arena.upload_bytes(tmp, &pk.stage).addr;
        return .{ .kind = .bf16, .rows = total_rows, .cols = cols, .data = addr, .scales = 0, .global_scale = 1.0 };
    }

    fn load_bf16_as_i8(self: *Qwen4ModelWeights, pk: *PackCtx, name: []const u8, rows: u32, cols: u32) LinearWeight {
        const info = self.sf.lookup(name);
        const expected: usize = @as(usize, rows) * cols * 2;
        tiger.assert(info.dtype == .bf16 and info.byte_length == expected);
        tiger.assert(expected <= pk.stage.size);
        @memcpy(pk.stage.mapped.?[0..expected], self.sf.data_slice(info));
        return self.pack_stage_bf16_to_i8(pk, rows, cols);
    }

    fn pack_stage_bf16_to_i8(self: *Qwen4ModelWeights, pk: *PackCtx, rows: u32, cols: u32) LinearWeight {
        tiger.assert(rows > 0 and cols > 0 and cols % 16 == 0);
        const dst_w = self.arena.alloc_addr(@as(u64, rows) * cols);
        const dst_s = self.arena.alloc_addr(@as(u64, rows) * 4);

        const cmd = self.ctx.imm_cmd;
        const bi: vk.VkCommandBufferBeginInfo = .{ .flags = vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
        tiger.assert_vk(self.ctx.vkResetCommandBuffer(cmd, 0));
        tiger.assert_vk(self.ctx.vkBeginCommandBuffer(cmd, &bi));
        self.ctx.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pk.pipe);
        const pc: PackBf16PC = .{
            .src_addr = pk.stage.address,
            .dst_w_addr = dst_w,
            .dst_s_addr = dst_s,
            .amax_addr = 0,
            .total_elems = cols,
            .mode = 3,
        };
        self.ctx.vkCmdPushConstants(cmd, pk.layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, @sizeOf(PackBf16PC), &pc);
        self.ctx.vkCmdDispatch(cmd, rows, 1, 1);
        tiger.assert_vk(self.ctx.vkEndCommandBuffer(cmd));
        self.ctx.submit_and_wait(cmd);
        return .{ .kind = .i8, .rows = rows, .cols = cols, .data = dst_w, .scales = dst_s, .global_scale = 1.0 };
    }

    fn load_bf16_as_fp8(self: *Qwen4ModelWeights, pk: *PackCtx, name: []const u8, rows: u32, cols: u32) LinearWeight {
        const info = self.sf.lookup(name);
        const expected: usize = @as(usize, rows) * cols * 2;
        tiger.assert(info.dtype == .bf16 and info.byte_length == expected);
        tiger.assert(expected <= pk.stage.size);
        @memcpy(pk.stage.mapped.?[0..expected], self.sf.data_slice(info));
        return self.pack_stage_bf16_to_fp8(pk, rows, cols);
    }

    fn pack_stage_bf16_to_fp8(self: *Qwen4ModelWeights, pk: *PackCtx, rows: u32, cols: u32) LinearWeight {
        tiger.assert(rows > 0 and cols > 0 and cols % 16 == 0);
        const dst_w = self.arena.alloc_addr(@as(u64, rows) * cols);
        const dst_s = self.arena.alloc_addr(@as(u64, rows) * 4);

        const cmd = self.ctx.imm_cmd;
        const bi: vk.VkCommandBufferBeginInfo = .{ .flags = vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
        tiger.assert_vk(self.ctx.vkResetCommandBuffer(cmd, 0));
        tiger.assert_vk(self.ctx.vkBeginCommandBuffer(cmd, &bi));
        self.ctx.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pk.pipe);
        const pc: PackBf16PC = .{
            .src_addr = pk.stage.address,
            .dst_w_addr = dst_w,
            .dst_s_addr = dst_s,
            .amax_addr = 0,
            .total_elems = cols,
            .mode = 2,
        };
        self.ctx.vkCmdPushConstants(cmd, pk.layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, @sizeOf(PackBf16PC), &pc);
        self.ctx.vkCmdDispatch(cmd, rows, 1, 1);
        tiger.assert_vk(self.ctx.vkEndCommandBuffer(cmd));
        self.ctx.submit_and_wait(cmd);
        return .{ .kind = .fp8, .rows = rows, .cols = cols, .data = dst_w, .scales = dst_s, .global_scale = 1.0 };
    }

    fn load_bf16_as_nvfp4(self: *Qwen4ModelWeights, pk: *PackCtx, name: []const u8, rows: u32, cols: u32) LinearWeight {
        const info = self.sf.lookup(name);
        const expected: usize = @as(usize, rows) * cols * 2;
        tiger.assert(info.dtype == .bf16 and info.byte_length == expected);
        tiger.assert(expected <= pk.stage.size);
        @memcpy(pk.stage.mapped.?[0..expected], self.sf.data_slice(info));
        return self.pack_stage_bf16_to_nvfp4(pk, rows, cols);
    }

    fn pack_stage_bf16_to_nvfp4(self: *Qwen4ModelWeights, pk: *PackCtx, rows: u32, cols: u32) LinearWeight {
        tiger.assert(rows > 0 and cols > 0 and cols % 16 == 0);
        const total_elems: u32 = rows * cols;
        const total_blk16: u32 = total_elems / 16;
        const dst_w = self.arena.alloc_addr(@as(u64, rows) * (cols / 2));
        const dst_s = self.arena.alloc_addr(@as(u64, rows) * (cols / 16));

        const amax_ptr: *u32 = @ptrCast(@alignCast(pk.amax_buf.mapped.?));
        amax_ptr.* = 0;

        const cmd = self.ctx.imm_cmd;
        const bi: vk.VkCommandBufferBeginInfo = .{ .flags = vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
        tiger.assert_vk(self.ctx.vkResetCommandBuffer(cmd, 0));
        tiger.assert_vk(self.ctx.vkBeginCommandBuffer(cmd, &bi));
        self.ctx.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pk.pipe);

        const pc0: PackBf16PC = .{ .src_addr = pk.stage.address, .dst_w_addr = 0, .dst_s_addr = 0, .amax_addr = pk.amax_buf.address, .total_elems = total_elems, .mode = 0 };
        self.ctx.vkCmdPushConstants(cmd, pk.layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, @sizeOf(PackBf16PC), &pc0);
        self.ctx.vkCmdDispatch(cmd, @min((total_elems + 255) / 256, 4096), 1, 1);
        self.ctx.cmd_compute_barrier(cmd);

        const pc1: PackBf16PC = .{ .src_addr = pk.stage.address, .dst_w_addr = dst_w, .dst_s_addr = dst_s, .amax_addr = pk.amax_buf.address, .total_elems = total_blk16, .mode = 1 };
        self.ctx.vkCmdPushConstants(cmd, pk.layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, @sizeOf(PackBf16PC), &pc1);
        self.ctx.vkCmdDispatch(cmd, (total_blk16 + 255) / 256, 1, 1);
        tiger.assert_vk(self.ctx.vkEndCommandBuffer(cmd));
        self.ctx.submit_and_wait(cmd);

        const amax: f32 = @bitCast(amax_ptr.*);
        const gscale: f32 = @max(amax / (448.0 * 6.0), 1e-12);
        return .{ .kind = .nvfp4, .rows = rows, .cols = cols, .data = dst_w, .scales = dst_s, .global_scale = gscale };
    }

    fn pack_lm_head_fp8(self: *Qwen4ModelWeights, pk: *PackCtx, name: []const u8) LinearWeight {
        const info = self.sf.lookup(name);
        const V: u32 = q4c.vocab_size;
        const K: u32 = q4c.hidden_dim;
        const total_src_bytes: u64 = @as(u64, V) * K * 2;
        tiger.assert(info.dtype == .bf16 and info.byte_length == total_src_bytes);
        const src_all = self.sf.data_slice(info);

        const dst_w = self.arena.alloc_addr(@as(u64, V) * K);
        const dst_s = self.arena.alloc_addr(@as(u64, V) * 4);
        const row_src_bytes: usize = @as(usize, K) * 2;
        const chunk_rows: u32 = @intCast(@min(pk.stage.size / row_src_bytes, 16384));

        var r0: u32 = 0;
        while (r0 < V) : (r0 += chunk_rows) {
            const cnt = @min(chunk_rows, V - r0);
            const copy_bytes: usize = @as(usize, cnt) * row_src_bytes;
            const src_off: usize = @as(usize, r0) * row_src_bytes;
            @memcpy(pk.stage.mapped.?[0..copy_bytes], src_all[src_off .. src_off + copy_bytes]);

            const cmd = self.ctx.imm_cmd;
            const bi: vk.VkCommandBufferBeginInfo = .{ .flags = vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
            tiger.assert_vk(self.ctx.vkResetCommandBuffer(cmd, 0));
            tiger.assert_vk(self.ctx.vkBeginCommandBuffer(cmd, &bi));
            self.ctx.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pk.pipe);
            const pc: PackBf16PC = .{
                .src_addr = pk.stage.address,
                .dst_w_addr = dst_w + @as(u64, r0) * K,
                .dst_s_addr = dst_s + @as(u64, r0) * 4,
                .amax_addr = 0,
                .total_elems = K,
                .mode = 2,
            };
            self.ctx.vkCmdPushConstants(cmd, pk.layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, @sizeOf(PackBf16PC), &pc);
            self.ctx.vkCmdDispatch(cmd, cnt, 1, 1);
            tiger.assert_vk(self.ctx.vkEndCommandBuffer(cmd));
            self.ctx.submit_and_wait(cmd);
        }
        return .{ .kind = .fp8, .rows = V, .cols = K, .data = dst_w, .scales = dst_s, .global_scale = 1.0 };
    }
};

fn decode_e4m3_cpu(code: u8) f32 {
    const sign: u32 = (@as(u32, code) >> 7) & 1;
    const exp: u32 = (@as(u32, code) >> 3) & 0xF;
    const man: u32 = @as(u32, code) & 0x7;
    var val: f32 = 0.0;
    if (exp == 0) {
        val = @as(f32, @floatFromInt(man)) * (1.0 / 512.0);
    } else if (exp == 15 and man == 7) {
        val = 0.0;
    } else {
        const f32_bits: u32 = ((exp + 120) << 23) | (man << 20);
        val = @bitCast(f32_bits);
    }
    return if (sign != 0) -val else val;
}

inline fn f32_to_f16_bits(v: f32) u16 {
    const h: f16 = @floatCast(v);
    return @bitCast(h);
}
