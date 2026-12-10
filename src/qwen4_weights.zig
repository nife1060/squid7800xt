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
    in_proj_qkv: LinearWeight = .{}, // [8192, 2048] NVFP4
    in_proj_z: LinearWeight = .{}, // [4096, 2048] NVFP4
    in_proj_a: LinearWeight = .{}, // [32, 2048] BF16
    in_proj_b: LinearWeight = .{}, // [32, 2048] BF16
    conv1d_w: u64 = 0, // [8192, 4] BF16
    a_log: u64 = 0, // [32] F32
    dt_bias: u64 = 0, // [32] F32
    norm_w: u64 = 0, // [128] F32 (plain weight, NOT 1+w!)
    out_proj: LinearWeight = .{}, // [2048, 4096] NVFP4
};

pub const QsaLayerWeights = struct {
    q_proj: LinearWeight = .{}, // [8192, 2048] NVFP4 (interleaved [q(256), gate(256)] x 16 heads)
    k_proj: LinearWeight = .{}, // [512, 2048] NVFP4
    v_proj: LinearWeight = .{}, // [512, 2048] NVFP4
    o_proj: LinearWeight = .{}, // [2048, 4096] NVFP4
    q_norm: u64 = 0, // [256] F32 (Gemma 1+w)
    k_norm: u64 = 0, // [256] F32 (Gemma 1+w)
    idx_qk_proj: LinearWeight = .{}, // [640, 2048] NVFP4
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
};

pub const ExpertLruCache = struct {
    pub const spare_pool_slots: u32 = 32;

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

    // Coherent GPU-readable indirection tables (one contiguous ReBAR/host-visible buffer):
    //   [layer][256] u64 x 4 tables: w13_w, w13_s, w2_w, w2_s
    table_buf: vk.GpuBuffer = .{},
    w13_w_base: u64 = 0,
    w13_s_base: u64 = 0,
    w2_w_base: u64 = 0,
    w2_s_base: u64 = 0,
    table_u64: [*]u64 = undefined,

    tick: u64 = 1,
    total_hits: u64 = 0,
    total_misses: u64 = 0,
    total_promotions: u64 = 0,

    pub fn init(self: *ExpertLruCache, ctx: *const vk.Context, vram_per_layer_in: u32) void {
        const vpl = @min(vram_per_layer_in, q4c.expert_count);
        const hpl = q4c.expert_count - vpl;
        self.vram_per_layer = vpl;
        self.host_per_layer = hpl;
        self.vram_slab_count = 0;
        self.host_slab_count = 0;

        // Allocate coherent indirection table: 40 * 256 * 4 * 8 B = 320 KiB.
        const table_elems: usize = @as(usize, q4c.layer_count) * q4c.expert_count * 4;
        const table_bytes: u64 = @as(u64, table_elems) * 8;
        self.table_buf = ctx.create_host_buffer(table_bytes, false, true);
        self.table_u64 = @ptrCast(@alignCast(self.table_buf.mapped.?));
        const stride_bytes: u64 = @as(u64, q4c.layer_count) * q4c.expert_count * 8;
        self.w13_w_base = self.table_buf.address + 0 * stride_bytes;
        self.w13_s_base = self.table_buf.address + 1 * stride_bytes;
        self.w2_w_base = self.table_buf.address + 2 * stride_bytes;
        self.w2_s_base = self.table_buf.address + 3 * stride_bytes;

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
                self.host_slots[idx + k] = .{ .buf = sb.buffer, .offset = off, .addr = sb.address + off };
            }
            idx += take;
        }

        // Initial placement: experts [0..vpl) in VRAM, [vpl..256) in pinned DDR5.
        var l: u32 = 0;
        while (l < q4c.layer_count) : (l += 1) {
            var e: u32 = 0;
            while (e < q4c.expert_count) : (e += 1) {
                if (e < vpl) {
                    self.is_in_vram[l][e] = true;
                    self.slot_of_expert[l][e] = @intCast(e);
                    const si = @as(usize, l) * vpl + e;
                    self.vram_owner[si] = @intCast(e);
                    self.vram_last_tick[si] = 0;
                    self.set_table_entry(l, e, self.vram_slots[si].addr);
                } else {
                    const hs: u32 = e - vpl;
                    self.is_in_vram[l][e] = false;
                    self.slot_of_expert[l][e] = @intCast(hs);
                    const si = @as(usize, l) * hpl + hs;
                    self.set_table_entry(l, e, self.host_slots[si].addr);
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

    inline fn set_table_entry(self: *ExpertLruCache, l: u32, e: u32, base_addr: u64) void {
        const flat: usize = @as(usize, l) * q4c.expert_count + e;
        const stride: usize = @as(usize, q4c.layer_count) * q4c.expert_count;
        self.table_u64[0 * stride + flat] = base_addr + q4c.expert_off_w13_data;
        self.table_u64[1 * stride + flat] = base_addr + q4c.expert_off_w13_scale;
        self.table_u64[2 * stride + flat] = base_addr + q4c.expert_off_w2_data;
        self.table_u64[3 * stride + flat] = base_addr + q4c.expert_off_w2_scale;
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
        if (self.host_per_layer == 0 or self.vram_per_layer == 0 or valid_B == 0) return;
        self.tick += 1;
        const cur_tick = self.tick;
        const row_stride = @as(usize, stride_B) * q4c.top_k_experts;
        const n_valid = @as(usize, @min(valid_B, stride_B)) * q4c.top_k_experts;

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
                    self.vram_last_tick[v_base + self.slot_of_expert[l][e]] = cur_tick;
                } else {
                    self.total_misses += 1;
                    const prev = self.cold_hits[l][e];
                    if (prev < 65535) self.cold_hits[l][e] = prev + 1;
                    if (prev == 1) self.pending_ready += 1;
                }
            }
        }
    }

    /// Promotes up to `max_swaps` cold experts with `cold_hits >= min_cold_hits` into VRAM,
    /// prioritized by hit count, using parallel multi-spare-slot 1-barrier DMA bursts!
    pub fn flush_promotions(
        self: *ExpertLruCache,
        ctx: *const vk.Context,
        min_cold_hits: u16,
        max_swaps: u32,
    ) void {
        if (self.host_per_layer == 0 or self.vram_per_layer == 0 or max_swaps == 0) return;

        const Cand = struct { l: u16, e: u16, hits: u16 };
        var cands: [256]Cand = undefined;
        var n_cands: usize = 0;
        const cap_total: usize = @min(max_swaps, 256);

        var l: u32 = 0;
        while (l < q4c.layer_count) : (l += 1) {
            var e: u32 = 0;
            while (e < q4c.expert_count) : (e += 1) {
                if (self.is_in_vram[l][e]) continue;
                const h = self.cold_hits[l][e];
                if (h < min_cold_hits) continue;
                if (n_cands < cap_total) {
                    cands[n_cands] = .{ .l = @intCast(l), .e = @intCast(e), .hits = h };
                    n_cands += 1;
                } else {
                    // Replace weakest candidate if this one is hotter
                    var min_i: usize = 0;
                    for (1..cap_total) |ci| {
                        if (cands[ci].hits < cands[min_i].hits) min_i = ci;
                    }
                    if (h > cands[min_i].hits) {
                        cands[min_i] = .{ .l = @intCast(l), .e = @intCast(e), .hits = h };
                    }
                }
            }
        }
        self.pending_ready = 0;
        if (n_cands == 0) return;

        // Sort candidates descending by hit count so hottest experts always promote first.
        var ci: usize = 1;
        while (ci < n_cands) : (ci += 1) {
            const key = cands[ci];
            var cj = ci;
            while (cj > 0 and cands[cj - 1].hits < key.hits) : (cj -= 1) cands[cj] = cands[cj - 1];
            cands[cj] = key;
        }

        const cur_tick = self.tick;
        const SwapReq = struct { l: u32, cold_e: u32, vram_slot: u32, victim_e: u32, host_slot: u32 };
        var wave: [spare_pool_slots]SwapReq = undefined;

        var done: usize = 0;
        while (done < n_cands) {
            var wn: u32 = 0;
            while (done < n_cands and wn < spare_pool_slots) : (done += 1) {
                const c = cands[done];
                const layer: u32 = c.l;
                const e: u32 = c.e;
                if (self.is_in_vram[layer][e]) continue;
                const v_base = @as(usize, layer) * self.vram_per_layer;

                // Pick least-recently-used VRAM slot in this layer (never evict a slot used this tick!).
                var best_s: u32 = 0;
                var best_t: u64 = std.math.maxInt(u64);
                var s: u32 = 0;
                while (s < self.vram_per_layer) : (s += 1) {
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

                wave[wn] = .{
                    .l = layer,
                    .cold_e = e,
                    .vram_slot = best_s,
                    .victim_e = victim_e,
                    .host_slot = host_slot,
                };
                wn += 1;
            }
            if (wn == 0) break;

            // Execute entire wave of up to 32 swaps in TWO parallel bursts with ONE single barrier!
            const cmd = ctx.imm_cmd;
            const bi: vk.VkCommandBufferBeginInfo = .{ .flags = vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
            tiger.assert_vk(ctx.vkResetCommandBuffer(cmd, 0));
            tiger.assert_vk(ctx.vkBeginCommandBuffer(cmd, &bi));

            // Burst 1: ALL D2H victims -> spare_locs[0..wn) in parallel!
            var k: u32 = 0;
            while (k < wn) : (k += 1) {
                const sw = wave[k];
                const v_loc = self.vram_slots[@as(usize, sw.l) * self.vram_per_layer + sw.vram_slot];
                const sp_loc = self.spare_locs[k];
                const r1 = [_]vk.VkBufferCopy{.{ .srcOffset = v_loc.offset, .dstOffset = sp_loc.offset, .size = q4c.expert_slot_bytes }};
                ctx.vkCmdCopyBuffer(cmd, v_loc.buf, sp_loc.buf, 1, &r1);
            }
            ctx.cmd_full_barrier(cmd);

            // Burst 2: ALL H2D cold experts -> VRAM slots in parallel!
            k = 0;
            while (k < wn) : (k += 1) {
                const sw = wave[k];
                const v_loc = self.vram_slots[@as(usize, sw.l) * self.vram_per_layer + sw.vram_slot];
                const h_idx = @as(usize, sw.l) * self.host_per_layer + sw.host_slot;
                const c_loc = self.host_slots[h_idx];
                const sp_loc = self.spare_locs[k];
                const r2 = [_]vk.VkBufferCopy{.{ .srcOffset = c_loc.offset, .dstOffset = v_loc.offset, .size = q4c.expert_slot_bytes }};
                ctx.vkCmdCopyBuffer(cmd, c_loc.buf, v_loc.buf, 1, &r2);

                // Rotate spare_locs[k] <-> host_slots[h_idx]
                self.host_slots[h_idx] = sp_loc;
                self.spare_locs[k] = c_loc;
                self.set_table_entry(sw.l, sw.cold_e, v_loc.addr);
                self.set_table_entry(sw.l, sw.victim_e, sp_loc.addr);
                self.total_promotions += 1;
            }

            tiger.assert_vk(ctx.vkEndCommandBuffer(cmd));
            ctx.submit_and_wait(cmd);
        }
    }

    pub fn decay_cold_hits(self: *ExpertLruCache) void {
        for (&self.cold_hits) |*row| {
            for (row) |*v| v.* >>= 1;
        }
        self.pending_ready = 0;
    }
};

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
    ctx: *const vk.Context = undefined,
    sf: safetensors.ShardedSafetensors = .{}, // keeps shards 0..4 mmap'd for PLE!
    arena: vram_arena.VRAMArena = .{},
    experts: ExpertLruCache = .{},

    host_embed_buf: vk.GpuBuffer = .{},
    embed_tokens: u64 = 0, // [248320, 2048] BF16 in zero-copy pinned DDR5 (0.95 GiB)
    lm_head: LinearWeight = .{}, // [248320, 2048] per-row FP8 E4M3 in VRAM (0.47 GiB)
    final_hc: HyperConnWeights = .{},
    ple: PleWeights = .{},
    layers: [q4c.layer_count]Qwen4LayerWeights = @splat(.{}),

    pub fn load(self: *Qwen4ModelWeights, ctx: *const vk.Context, model_dir: []const u8, vram_experts_per_layer: ?u32, runtime_reserve_bytes: u64) bool {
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
        const dense_est: u64 = 1_550 * 1024 * 1024; // ~1.50 GiB dense + FP8 LM head + alignment slack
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

        // 3. Allocate expert LRU pools (VRAM + pinned DDR5)
        self.experts.init(ctx, vpl);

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

        // Read scalar weight_scale + I64 hashing buffers.
        const ws_bytes = self.sf.data_slice(self.sf.lookup("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"));
        tiger.assert(ws_bytes.len == 4);
        self.ple.weight_scale = @bitCast(std.mem.readInt(u32, ws_bytes[0..4], .little));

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
        self.ple.key_proj = self.load_bf16_as_nvfp4(pk, "model.language_model.layers.1.ple.key_proj.weight", q4c.hc_dim, q4c.ple_embed_dim);
        self.ple.value_proj = self.load_bf16_as_nvfp4(pk, "model.language_model.layers.1.ple.value_proj.weight", q4c.hidden_dim, q4c.ple_embed_dim);
        self.ple.norm_key = self.upload_raw_tensor(pk, "model.language_model.layers.1.ple.norm_key.weight", q4c.hc_dim * 2);
        self.ple.norm_query = self.upload_raw_tensor(pk, "model.language_model.layers.1.ple.norm_query.weight", q4c.hc_dim * 2);
        self.ple.norm_conv = self.upload_raw_tensor(pk, "model.language_model.layers.1.ple.norm_conv.weight", q4c.hc_dim * 2);
        self.ple.conv1d_w = self.upload_raw_tensor(pk, "model.language_model.layers.1.ple.conv1d.weight", q4c.hc_dim * q4c.ple_conv_kernel * 2);
    }

    fn load_hc(self: *Qwen4ModelWeights, pk: *PackCtx, prefix: []const u8, has_inject: bool) HyperConnWeights {
        var nbuf: [160]u8 = undefined;
        var hc: HyperConnWeights = .{};
        hc.hc_norm = self.upload_raw_tensor(pk, std.fmt.bufPrint(&nbuf, "{s}.hc_norm.weight", .{prefix}) catch unreachable, q4c.hc_dim * 2);
        hc.down = self.load_bf16_as_nvfp4(pk, std.fmt.bufPrint(&nbuf, "{s}.input_mix_weight_down.weight", .{prefix}) catch unreachable, q4c.hc_lowrank, q4c.hc_dim);
        hc.up = self.load_bf16_as_nvfp4(pk, std.fmt.bufPrint(&nbuf, "{s}.input_mix_weight_up.weight", .{prefix}) catch unreachable, q4c.hc_dim, q4c.hc_lowrank);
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
            lw.gdn.in_proj_qkv = self.load_bf16_as_nvfp4(pk, std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.in_proj_qkv.weight", .{l}) catch unreachable, q4c.gdn_conv_dim, q4c.hidden_dim);
            lw.gdn.in_proj_z = self.load_bf16_as_nvfp4(pk, std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.in_proj_z.weight", .{l}) catch unreachable, q4c.gdn_val_width, q4c.hidden_dim);
            lw.gdn.in_proj_a = self.load_bf16_exact(pk, std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.in_proj_a.weight", .{l}) catch unreachable, q4c.gdn_v_heads, q4c.hidden_dim);
            lw.gdn.in_proj_b = self.load_bf16_exact(pk, std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.in_proj_b.weight", .{l}) catch unreachable, q4c.gdn_v_heads, q4c.hidden_dim);
            lw.gdn.conv1d_w = self.upload_raw_tensor(pk, std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.conv1d.weight", .{l}) catch unreachable, q4c.gdn_conv_dim * q4c.gdn_conv_kernel * 2);
            lw.gdn.a_log = self.upload_tensor_as_f32(pk, std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.A_log", .{l}) catch unreachable, q4c.gdn_v_heads);
            lw.gdn.dt_bias = self.upload_tensor_as_f32(pk, std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.dt_bias", .{l}) catch unreachable, q4c.gdn_v_heads);
            lw.gdn.norm_w = self.upload_tensor_as_f32(pk, std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.norm.weight", .{l}) catch unreachable, q4c.gdn_v_dim);
            lw.gdn.out_proj = self.load_bf16_as_nvfp4(pk, std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.out_proj.weight", .{l}) catch unreachable, q4c.hidden_dim, q4c.gdn_val_width);
        } else {
            lw.qsa.q_proj = self.load_bf16_as_nvfp4(pk, std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.self_attn.q_proj.weight", .{l}) catch unreachable, q4c.q_proj_out_dim, q4c.hidden_dim);
            lw.qsa.k_proj = self.load_bf16_as_nvfp4(pk, std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.self_attn.k_proj.weight", .{l}) catch unreachable, q4c.kv_dim, q4c.hidden_dim);
            lw.qsa.v_proj = self.load_bf16_as_nvfp4(pk, std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.self_attn.v_proj.weight", .{l}) catch unreachable, q4c.kv_dim, q4c.hidden_dim);
            lw.qsa.o_proj = self.load_bf16_as_nvfp4(pk, std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.self_attn.o_proj.weight", .{l}) catch unreachable, q4c.hidden_dim, q4c.q_dim);
            lw.qsa.q_norm = self.upload_tensor_as_f32(pk, std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.self_attn.q_norm.weight", .{l}) catch unreachable, q4c.head_dim);
            lw.qsa.k_norm = self.upload_tensor_as_f32(pk, std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.self_attn.k_norm.weight", .{l}) catch unreachable, q4c.head_dim);
            lw.qsa.idx_qk_proj = self.load_bf16_as_nvfp4(pk, std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.self_attn.indexer.index_qk_proj.weight", .{l}) catch unreachable, q4c.idx_qk_out_dim, q4c.hidden_dim);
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
            lw.shared_gate_up = self.pack_stage_bf16_to_nvfp4(pk, 2 * q4c.shared_intermediate_dim, q4c.hidden_dim);
        }
        lw.shared_down = self.load_bf16_as_nvfp4(pk, std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.shared_expert.down_proj.weight", .{l}) catch unreachable, q4c.hidden_dim, q4c.shared_intermediate_dim);

        // Routed NVFP4 experts (256 experts): interleave gate_proj + up_proj row-by-row into w13!
        self.load_layer_experts(pk, l);
    }

    fn load_layer_experts(self: *Qwen4ModelWeights, pk: *PackCtx, l: u32) void {
        var nbuf: [192]u8 = undefined;
        var w13_scales: [q4c.expert_count * 2]f32 = undefined;
        var w2_scales: [q4c.expert_count]f32 = undefined;

        const w13_row_w: usize = q4c.hidden_dim / 2; // 1024 B
        const w13_row_s: usize = q4c.hidden_dim / 16; // 128 B
        const slot_bytes: usize = @intCast(q4c.expert_slot_bytes);
        const batch_cap: u32 = @intCast(@min(pk.stage.size / q4c.expert_slot_bytes, 64));
        tiger.assert(batch_cap >= 16);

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
                const gw = self.sf.data_slice(self.sf.lookup(std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.experts.{d}.gate_proj.weight", .{ l, e }) catch unreachable));
                const uw = self.sf.data_slice(self.sf.lookup(std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.experts.{d}.up_proj.weight", .{ l, e }) catch unreachable));
                const gs = self.sf.data_slice(self.sf.lookup(std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.experts.{d}.gate_proj.weight_scale", .{ l, e }) catch unreachable));
                const us = self.sf.data_slice(self.sf.lookup(std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.experts.{d}.up_proj.weight_scale", .{ l, e }) catch unreachable));
                const gs2 = self.sf.data_slice(self.sf.lookup(std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.experts.{d}.gate_proj.weight_scale_2", .{ l, e }) catch unreachable));
                const us2 = self.sf.data_slice(self.sf.lookup(std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.experts.{d}.up_proj.weight_scale_2", .{ l, e }) catch unreachable));

                const dw = self.sf.data_slice(self.sf.lookup(std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.experts.{d}.down_proj.weight", .{ l, e }) catch unreachable));
                const ds = self.sf.data_slice(self.sf.lookup(std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.experts.{d}.down_proj.weight_scale", .{ l, e }) catch unreachable));
                const ds2 = self.sf.data_slice(self.sf.lookup(std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.experts.{d}.down_proj.weight_scale_2", .{ l, e }) catch unreachable));

                w13_scales[2 * e + 0] = @bitCast(std.mem.readInt(u32, gs2[0..4], .little));
                w13_scales[2 * e + 1] = @bitCast(std.mem.readInt(u32, us2[0..4], .little));
                w2_scales[e] = @bitCast(std.mem.readInt(u32, ds2[0..4], .little));

                const dst_w13 = dst + q4c.expert_off_w13_data;
                const dst_s13 = dst + q4c.expert_off_w13_scale;
                var p: usize = 0;
                while (p < q4c.moe_intermediate_dim) : (p += 1) {
                    @memcpy(dst_w13[(2 * p + 0) * w13_row_w ..][0..w13_row_w], gw[p * w13_row_w ..][0..w13_row_w]);
                    @memcpy(dst_w13[(2 * p + 1) * w13_row_w ..][0..w13_row_w], uw[p * w13_row_w ..][0..w13_row_w]);
                    @memcpy(dst_s13[(2 * p + 0) * w13_row_s ..][0..w13_row_s], gs[p * w13_row_s ..][0..w13_row_s]);
                    @memcpy(dst_s13[(2 * p + 1) * w13_row_s ..][0..w13_row_s], us[p * w13_row_s ..][0..w13_row_s]);
                }
                @memcpy((dst + q4c.expert_off_w2_data)[0..@intCast(q4c.expert_w2_data_bytes)], dw);
                @memcpy((dst + q4c.expert_off_w2_scale)[0..@intCast(q4c.expert_w2_scale_bytes)], ds);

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
