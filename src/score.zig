// `score` subcommand: teacher-forced log-probabilities for quality evaluation (eval/quality.py).
//
// Input  (--tokens): raw little-endian i32 token ids, a whole number of windows of --window tokens.
// Output (--out):    for each window w and position i in [0, window-1), one record predicting
//                    tokens[w*window + i + 1]:
//                      f32 target_logprob, f32 entropy (nats), i32 top_ids[K], f32 top_logprobs[K]
//                    Logprobs use the model's final softcap (30 * tanh(x / 30)) and a softmax over
//                    the unpadded vocab.

const std = @import("std");
const constants = @import("constants.zig");
const engine_mod = @import("engine.zig");
const q4c = @import("qwen4_constants.zig");
const q4e = @import("qwen4_engine.zig");
const q4t = @import("qwen4_tokenizer.zig");
const q4w = @import("qwen4_weights.zig");
const tiger = @import("tiger.zig");
const tokenizer_mod = @import("tokenizer.zig");

pub const top_k_max: u32 = 64;
const final_softcap: f32 = 30.0;

pub const Options = struct {
    tokens_path: []const u8,
    out_path: []const u8,
    window: u32,
    top_k: u32,
};

const RowCtx = struct {
    window_tokens: []const i32,
    top_k: u32,
    out: []u8,
    out_len: usize = 0,
    capped: []f32,
    use_softcap: bool = true,
    nll_sum: f64 = 0.0,
    top1_hits: u64 = 0,
    n_scored: u64 = 0,
};

fn on_row(cb_ctx: ?*anyopaque, pos: usize, logits: []const f32) void {
    const rc: *RowCtx = @ptrCast(@alignCast(cb_ctx.?));
    if (pos + 1 >= rc.window_tokens.len) return;
    const target: usize = @intCast(rc.window_tokens[pos + 1]);
    tiger.assert(target < logits.len);

    var top_ids: [top_k_max]i32 = undefined;
    var top_vals: [top_k_max]f32 = undefined;
    var n_top: u32 = 0;
    var vmax: f32 = -std.math.inf(f32);
    for (logits, 0..) |raw, i| {
        const v = if (rc.use_softcap) (std.math.tanh(raw / final_softcap) * final_softcap) else raw;
        rc.capped[i] = v;
        if (v > vmax) vmax = v;
        if (n_top < rc.top_k or v > top_vals[n_top - 1]) {
            var j: u32 = if (n_top < rc.top_k) n_top else rc.top_k - 1;
            if (n_top < rc.top_k) n_top += 1;
            while (j > 0 and top_vals[j - 1] < v) : (j -= 1) {
                top_vals[j] = top_vals[j - 1];
                top_ids[j] = top_ids[j - 1];
            }
            top_vals[j] = v;
            top_ids[j] = @intCast(i);
        }
    }
    if (n_top > 0 and @as(usize, @intCast(top_ids[0])) == target) rc.top1_hits += 1;
    var sum: f64 = 0.0;
    var sum_xe: f64 = 0.0;
    for (rc.capped[0..logits.len]) |v| {
        const d: f64 = v - vmax;
        const e = @exp(d);
        sum += e;
        sum_xe += e * d;
    }
    const log_z: f64 = @log(sum);
    const entropy: f64 = log_z - sum_xe / sum;
    const target_lp: f64 = @as(f64, rc.capped[target] - vmax) - log_z;
    rc.nll_sum -= target_lp;
    rc.n_scored += 1;

    const rec = rc.out[rc.out_len..];
    var o: usize = 0;
    std.mem.writeInt(u32, rec[o..][0..4], @bitCast(@as(f32, @floatCast(target_lp))), .little);
    o += 4;
    std.mem.writeInt(u32, rec[o..][0..4], @bitCast(@as(f32, @floatCast(entropy))), .little);
    o += 4;
    for (0..rc.top_k) |k| {
        std.mem.writeInt(u32, rec[o..][0..4], @bitCast(top_ids[k]), .little);
        o += 4;
    }
    for (0..rc.top_k) |k| {
        const lp: f32 = @floatCast(@as(f64, top_vals[k] - vmax) - log_z);
        std.mem.writeInt(u32, rec[o..][0..4], @bitCast(lp), .little);
        o += 4;
    }
    rc.out_len += o;
}

fn read_tokens(path: []const u8) []i32 {
    var path_buf: [1024]u8 = undefined;
    const path_z = tiger.format_path_z(&path_buf, path, "");
    const fh = tiger.CreateFileA(path_z, tiger.GENERIC_READ, tiger.FILE_SHARE_READ, null, tiger.OPEN_EXISTING, tiger.FILE_ATTRIBUTE_NORMAL, null);
    if (fh == null or fh == tiger.INVALID_HANDLE_VALUE) {
        tiger.print_stderr("[score] cannot open {s}\n", .{path});
        std.process.exit(1);
    }
    defer _ = tiger.CloseHandle(fh);
    var size_i64: i64 = 0;
    tiger.assert(tiger.GetFileSizeEx(fh, &size_i64) != 0 and size_i64 > 0 and @mod(size_i64, 4) == 0);
    const n: usize = @intCast(@divExact(size_i64, 4));
    const toks = tiger.alloc_host_zeroed(i32, n);
    const bytes: []u8 = std.mem.sliceAsBytes(toks);
    var got: usize = 0;
    while (got < bytes.len) {
        const chunk: u32 = @intCast(@min(bytes.len - got, 1 << 24));
        var nread: u32 = 0;
        tiger.assert(tiger.ReadFile(fh, bytes[got..].ptr, chunk, &nread, null) != 0 and nread > 0);
        got += nread;
    }
    return toks;
}

pub fn run(eng: *engine_mod.Engine, tok: *const tokenizer_mod.Tokenizer, opt: Options) void {
    tiger.assert(opt.window >= 16 and opt.window % 8 == 0);
    tiger.assert(opt.top_k >= 1 and opt.top_k <= top_k_max);
    const toks = read_tokens(opt.tokens_path);
    defer tiger.free_host_slice(i32, toks);
    if (toks.len % opt.window != 0) {
        tiger.print_stderr("[score] {d} tokens is not a multiple of --window {d}\n", .{ toks.len, opt.window });
        std.process.exit(1);
    }
    for (toks) |t| tiger.assert(t >= 0 and t < constants.vocab_unpadded_count);
    const n_windows = toks.len / opt.window;

    // Tokenization cross-check: the harness prints the GGUF detokenization of the same ids.
    tiger.print_stdout("[score] first ids decode as: \"", .{});
    for (toks[0..@min(toks.len, 24)]) |id| tiger.print_stdout("{s}", .{tok.decode_token_bytes(id, false)});
    tiger.print_stdout("\"\n", .{});

    const rec_bytes: usize = 8 + 8 * @as(usize, opt.top_k);
    const out = tiger.alloc_host_zeroed(u8, n_windows * (opt.window - 1) * rec_bytes);
    defer tiger.free_host_slice(u8, out);
    const capped = tiger.alloc_host_zeroed(f32, constants.vocab_unpadded_count);
    defer tiger.free_host_slice(f32, capped);

    var rc: RowCtx = .{ .window_tokens = &.{}, .top_k = opt.top_k, .out = out, .capped = capped };
    const t0 = tiger.clock_monotonic_ns();
    for (0..n_windows) |w| {
        rc.window_tokens = toks[w * opt.window ..][0..opt.window];
        eng.score_tokens(rc.window_tokens, on_row, @ptrCast(&rc));
        const nll = rc.nll_sum / @as(f64, @floatFromInt(@max(rc.n_scored, 1)));
        tiger.print_stdout("[score] window {d}/{d}  running ppl={d:.4}\n", .{ w + 1, n_windows, @exp(nll) });
    }
    tiger.assert(rc.out_len == out.len);
    const secs = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t0)) / 1e9;

    var path_buf: [1024]u8 = undefined;
    const path_z = tiger.format_path_z(&path_buf, opt.out_path, "");
    const fh = tiger.CreateFileA(path_z, tiger.GENERIC_WRITE, 0, null, tiger.CREATE_ALWAYS, tiger.FILE_ATTRIBUTE_NORMAL, null);
    if (fh == null or fh == tiger.INVALID_HANDLE_VALUE) {
        tiger.print_stderr("[score] cannot create {s}\n", .{opt.out_path});
        std.process.exit(1);
    }
    tiger.write_handle_all(fh, out);
    _ = tiger.CloseHandle(fh);
    tiger.print_stdout("[score] {d} positions in {d:.1}s, ppl={d:.4} -> {s}\n", .{
        rc.n_scored, secs, @exp(rc.nll_sum / @as(f64, @floatFromInt(@max(rc.n_scored, 1)))), opt.out_path,
    });
}

fn read_text_file(path: []const u8) []u8 {
    var path_buf: [1024]u8 = undefined;
    const path_z = tiger.format_path_z(&path_buf, path, "");
    const fh = tiger.CreateFileA(path_z, tiger.GENERIC_READ, tiger.FILE_SHARE_READ, null, tiger.OPEN_EXISTING, tiger.FILE_ATTRIBUTE_NORMAL, null);
    if (fh == null or fh == tiger.INVALID_HANDLE_VALUE) {
        tiger.print_stderr("[score] cannot open {s}\n", .{path});
        std.process.exit(1);
    }
    defer _ = tiger.CloseHandle(fh);
    var size_i64: i64 = 0;
    tiger.assert(tiger.GetFileSizeEx(fh, &size_i64) != 0 and size_i64 > 0);
    const n: usize = @intCast(size_i64);
    const buf = tiger.alloc_host_zeroed(u8, n);
    var got: usize = 0;
    while (got < n) {
        const chunk: u32 = @intCast(@min(n - got, 1 << 24));
        var nread: u32 = 0;
        tiger.assert(tiger.ReadFile(fh, buf[got..].ptr, chunk, &nread, null) != 0 and nread > 0);
        got += nread;
    }
    return buf;
}

pub fn run_qwen4(eng: *q4e.Qwen4Engine, tok: *const q4t.Qwen4Tokenizer, opt: Options) void {
    tiger.assert(opt.window >= 16 and opt.window % 8 == 0);
    tiger.assert(opt.top_k >= 1 and opt.top_k <= top_k_max);

    var owned_toks: []i32 = &.{};
    var toks: []const i32 = &.{};
    if (std.mem.endsWith(u8, opt.tokens_path, ".i32")) {
        owned_toks = read_tokens(opt.tokens_path);
        toks = owned_toks;
    } else {
        const raw = read_text_file(opt.tokens_path);
        defer tiger.free_host_slice(u8, raw);
        var scratch = tokenizer_mod.TokenizerScratch.init();
        defer scratch.deinit();
        const cap_bytes: usize = @min(raw.len, @as(usize, opt.window) * 24);
        owned_toks = tiger.alloc_host_zeroed(i32, cap_bytes + 64);
        const n_enc = tok.encode_into(raw[0..cap_bytes], false, &scratch, owned_toks);
        const n_win = @min(n_enc / opt.window, 4);
        tiger.assert(n_win >= 1);
        toks = owned_toks[0 .. n_win * opt.window];
    }
    defer tiger.free_host_slice(i32, owned_toks);

    if (toks.len % opt.window != 0) {
        tiger.print_stderr("[score] {d} tokens is not a multiple of --window {d}\n", .{ toks.len, opt.window });
        std.process.exit(1);
    }
    for (toks) |t| tiger.assert(t >= 0 and t < q4c.vocab_size);
    const n_windows = toks.len / opt.window;

    tiger.print_stdout("[qwen4 score] {d} windows x {d} tokens (no softcap, vocab={d})\n", .{ n_windows, opt.window, q4c.vocab_size });
    tiger.print_stdout("[qwen4 score] first ids decode as: \"", .{});
    for (toks[0..@min(toks.len, 24)]) |id| tiger.print_stdout("{s}", .{tok.decode_token_bytes(id, false)});
    tiger.print_stdout("\"\n", .{});

    const rec_bytes: usize = 8 + 8 * @as(usize, opt.top_k);
    const out = tiger.alloc_host_zeroed(u8, n_windows * (opt.window - 1) * rec_bytes);
    defer tiger.free_host_slice(u8, out);
    const capped = tiger.alloc_host_zeroed(f32, q4c.vocab_size);
    defer tiger.free_host_slice(f32, capped);

    var rc: RowCtx = .{
        .window_tokens = &.{},
        .top_k = opt.top_k,
        .out = out,
        .capped = capped,
        .use_softcap = false,
    };
    const t0 = tiger.clock_monotonic_ns();
    for (0..n_windows) |w| {
        rc.window_tokens = toks[w * opt.window ..][0..opt.window];
        eng.score_tokens(rc.window_tokens, on_row, @ptrCast(&rc));
        const nll = rc.nll_sum / @as(f64, @floatFromInt(@max(rc.n_scored, 1)));
        const acc = 100.0 * @as(f64, @floatFromInt(rc.top1_hits)) / @as(f64, @floatFromInt(@max(rc.n_scored, 1)));
        tiger.print_stdout("[qwen4 score] window {d}/{d}  running ppl={d:.4}  top1_acc={d:.2}%\n", .{ w + 1, n_windows, @exp(nll), acc });
    }
    const secs = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t0)) / 1e9;

    if (opt.out_path.len > 0) {
        var path_buf: [1024]u8 = undefined;
        const path_z = tiger.format_path_z(&path_buf, opt.out_path, "");
        const fh = tiger.CreateFileA(path_z, tiger.GENERIC_WRITE, 0, null, tiger.CREATE_ALWAYS, tiger.FILE_ATTRIBUTE_NORMAL, null);
        if (fh != null and fh != tiger.INVALID_HANDLE_VALUE) {
            tiger.write_handle_all(fh, out[0..rc.out_len]);
            _ = tiger.CloseHandle(fh);
        }
    }
    const final_ppl = @exp(rc.nll_sum / @as(f64, @floatFromInt(@max(rc.n_scored, 1))));
    const final_acc = 100.0 * @as(f64, @floatFromInt(rc.top1_hits)) / @as(f64, @floatFromInt(@max(rc.n_scored, 1)));
    tiger.print_stdout("[qwen4 score] {d} positions in {d:.1}s, ppl={d:.4}, top1_acc={d:.2}%\n", .{ rc.n_scored, secs, final_ppl, final_acc });
}

// ---------------------------------------------------------------- Track 7: KLD vs a BF16 reference
//
// --tokens FILE.qkld (written by eval/kld.py prepare from basalt-quality-v2 reference safetensors):
//   "QKLD" u32 version=1  u64 n_conv  u64 n_tok  u64 n_ids
//   i64 conv_off[n_conv+1]  i64 row_off[n_tok+1]  i32 tokens[n_tok]  i32 ref_ids[n_ids]
//   Row i of a conversation (global index g) predicts token g+1; it is scored iff row_off[g+1] > row_off[g],
//   and ref_ids[row_off[g]..row_off[g+1]] are the reference's top token ids for it.
// --out FILE: for every scored row in order: i32 our_top1, f32 our_logprob(true next token),
//   f32 our_logprob(ref_ids[j]) for each of the row's reference ids. Metrics are computed by eval/kld.py.

pub const KldPath = enum { prefill, verify };

pub const KldOptions = struct {
    ref_path: []const u8,
    out_path: []const u8,
    path: KldPath = .prefill,
};

const KldConvCtx = struct {
    tokens: []const i32,
    row_off: []const i64, // this conversation's n_tok+1 absolute offsets
    ids: []const i32,
    out: []u8,
    out_len: usize = 0,
    rows: u64 = 0,
    nll: f64 = 0.0,
    top1_ref: u64 = 0,
};

const VL = 16;
const Vf = @Vector(VL, f32);

fn on_row_kld(cb_ctx: ?*anyopaque, pos: usize, logits: []const f32) void {
    const c: *KldConvCtx = @ptrCast(@alignCast(cb_ctx.?));
    if (pos + 1 >= c.tokens.len) return;
    const r0: usize = @intCast(c.row_off[pos]);
    const r1: usize = @intCast(c.row_off[pos + 1]);
    if (r1 == r0) return;

    // Full-vocab log-softmax (f32 lanes, f64 reduction)
    const n = logits.len;
    const nv = n / VL * VL;
    var vmax_v: Vf = @splat(-std.math.inf(f32));
    var i: usize = 0;
    while (i < nv) : (i += VL) vmax_v = @max(vmax_v, @as(Vf, logits[i..][0..VL].*));
    var vmax: f32 = @reduce(.Max, vmax_v);
    while (i < n) : (i += 1) vmax = @max(vmax, logits[i]);
    const vm: Vf = @splat(vmax);
    var sum: f64 = 0.0;
    i = 0;
    while (i < nv) {
        var acc: Vf = @splat(0.0);
        const end = @min(i + 4096, nv);
        while (i < end) : (i += VL) acc += @exp(@as(Vf, logits[i..][0..VL].*) - vm);
        sum += @reduce(.Add, acc);
    }
    while (i < n) : (i += 1) sum += @exp(logits[i] - vmax);
    const lse: f64 = @as(f64, vmax) + @log(sum);
    var top1: usize = 0;
    for (logits, 0..) |v, k| {
        if (v == vmax) {
            top1 = k;
            break;
        }
    }

    const target: usize = @intCast(c.tokens[pos + 1]);
    const lp_true: f64 = @as(f64, logits[target]) - lse;
    c.nll -= lp_true;
    c.rows += 1;
    if (@as(i32, @intCast(top1)) == c.ids[r0]) c.top1_ref += 1;

    const rec = c.out[c.out_len..];
    std.mem.writeInt(u32, rec[0..4], @bitCast(@as(i32, @intCast(top1))), .little);
    std.mem.writeInt(u32, rec[4..8], @bitCast(@as(f32, @floatCast(lp_true))), .little);
    var o: usize = 8;
    for (c.ids[r0..r1]) |id| {
        const lp: f32 = @floatCast(@as(f64, logits[@intCast(id)]) - lse);
        std.mem.writeInt(u32, rec[o..][0..4], @bitCast(lp), .little);
        o += 4;
    }
    c.out_len += o;
}

pub fn run_qwen4_kld(eng: *q4e.Qwen4Engine, opt: KldOptions) void {
    const raw = read_text_file(opt.ref_path);
    defer tiger.free_host_slice(u8, raw);
    if (raw.len < 32 or !std.mem.eql(u8, raw[0..4], "QKLD") or std.mem.readInt(u32, raw[4..8], .little) != 1) {
        tiger.print_stderr("[kld] {s} is not a QKLD v1 file (run eval/kld.py prepare)\n", .{opt.ref_path});
        std.process.exit(1);
    }
    const n_conv: usize = @intCast(std.mem.readInt(u64, raw[8..16], .little));
    const n_tok: usize = @intCast(std.mem.readInt(u64, raw[16..24], .little));
    const n_ids: usize = @intCast(std.mem.readInt(u64, raw[24..32], .little));
    var off: usize = 32;
    const conv_off: []const i64 = @alignCast(std.mem.bytesAsSlice(i64, raw[off..][0 .. 8 * (n_conv + 1)]));
    off += 8 * (n_conv + 1);
    const row_off: []const i64 = @alignCast(std.mem.bytesAsSlice(i64, raw[off..][0 .. 8 * (n_tok + 1)]));
    off += 8 * (n_tok + 1);
    const tokens: []const i32 = @alignCast(std.mem.bytesAsSlice(i32, raw[off..][0 .. 4 * n_tok]));
    off += 4 * n_tok;
    const ids: []const i32 = @alignCast(std.mem.bytesAsSlice(i32, raw[off..][0 .. 4 * n_ids]));
    tiger.assert(off + 4 * n_ids == raw.len);
    for (tokens) |t| tiger.assert(t >= 0 and t < q4c.vocab_size);
    for (ids) |t| tiger.assert(t >= 0 and t < q4c.vocab_size);

    var n_rows: usize = 0;
    var max_len: usize = 0;
    for (0..n_tok) |g| {
        if (row_off[g + 1] > row_off[g]) n_rows += 1;
    }
    for (0..n_conv) |ci| max_len = @max(max_len, @as(usize, @intCast(conv_off[ci + 1] - conv_off[ci])));
    tiger.print_stdout("[kld] {d} conversations, {d} tokens (max {d}), {d} scored rows, {d} ref ids, path={s}\n", .{ n_conv, n_tok, max_len, n_rows, n_ids, @tagName(opt.path) });

    const out = tiger.alloc_host_zeroed(u8, 4 * (2 * n_rows + n_ids));
    defer tiger.free_host_slice(u8, out);
    const pad_buf = tiger.alloc_host_zeroed(i32, max_len + 8);
    defer tiger.free_host_slice(i32, pad_buf);

    var out_len: usize = 0;
    var rows: u64 = 0;
    var nll: f64 = 0.0;
    var top1_ref: u64 = 0;
    const t0 = tiger.clock_monotonic_ns();
    for (0..n_conv) |ci| {
        const a: usize = @intCast(conv_off[ci]);
        const b: usize = @intCast(conv_off[ci + 1]);
        var c: KldConvCtx = .{
            .tokens = tokens[a..b],
            .row_off = row_off[a .. b + 1],
            .ids = ids,
            .out = out[out_len..],
        };
        switch (opt.path) {
            .prefill => eng.score_tokens_prefill(tokens[a..b], on_row_kld, @ptrCast(&c)),
            .verify => {
                // B=8 verify windows; pad to a multiple of 8 (padding only follows scored rows)
                const len = b - a;
                const n8 = (len + 7) / 8 * 8;
                @memcpy(pad_buf[0..len], tokens[a..b]);
                for (pad_buf[len..n8]) |*t| t.* = q4c.pad_token_id;
                c.tokens = pad_buf[0..n8];
                var kb: KldBounded = .{ .c = &c, .len = len };
                eng.score_tokens(pad_buf[0..n8], on_row_kld_bounded, @ptrCast(&kb));
            },
        }
        out_len += c.out_len;
        rows += c.rows;
        nll += c.nll;
        top1_ref += c.top1_ref;
        if ((ci + 1) % 10 == 0 or ci + 1 == n_conv) {
            const secs = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t0)) / 1e9;
            tiger.print_stdout("[kld] {d}/{d} convs  rows={d}  ppl={d:.4}  top1==ref_top1 {d:.2}%  {d:.0}s\n", .{ ci + 1, n_conv, rows, @exp(nll / @as(f64, @floatFromInt(@max(rows, 1)))), 100.0 * @as(f64, @floatFromInt(top1_ref)) / @as(f64, @floatFromInt(@max(rows, 1))), secs });
        }
    }
    tiger.assert(out_len == out.len);
    var path_buf: [1024]u8 = undefined;
    const path_z = tiger.format_path_z(&path_buf, opt.out_path, "");
    const fh = tiger.CreateFileA(path_z, tiger.GENERIC_WRITE, 0, null, tiger.CREATE_ALWAYS, tiger.FILE_ATTRIBUTE_NORMAL, null);
    if (fh == null or fh == tiger.INVALID_HANDLE_VALUE) {
        tiger.print_stderr("[kld] cannot write {s}\n", .{opt.out_path});
        std.process.exit(1);
    }
    tiger.write_handle_all(fh, out[0..out_len]);
    _ = tiger.CloseHandle(fh);
    tiger.print_stdout("[kld] wrote {d} rows to {s}\n", .{ rows, opt.out_path });
}

const KldBounded = struct { c: *KldConvCtx, len: usize };

fn on_row_kld_bounded(cb_ctx: ?*anyopaque, pos: usize, logits: []const f32) void {
    const kb: *const KldBounded = @ptrCast(@alignCast(cb_ctx.?));
    if (pos + 1 >= kb.len) return; // padded rows (and their row_off entries) do not exist
    on_row_kld(@ptrCast(kb.c), pos, logits);
}

// ---------------------------------------------------------------- Track 1: Expert frequency calibration
//
// Sweeps a QKLD corpus through super-chunk prefill (no LM head) to record exact per-layer
// routed expert activation frequencies and writes `<model_dir>/expert_order.bin` for zero-cost
// static VRAM pre-seeding at load time.

pub fn run_qwen4_calibrate_experts(eng: *q4e.Qwen4Engine, ref_path: []const u8, out_path: []const u8) void {
    const raw = read_text_file(ref_path);
    defer tiger.free_host_slice(u8, raw);
    if (raw.len < 32 or !std.mem.eql(u8, raw[0..4], "QKLD") or std.mem.readInt(u32, raw[4..8], .little) != 1) {
        tiger.print_stderr("[cal] {s} is not a QKLD v1 file (run eval/kld.py prepare)\n", .{ref_path});
        std.process.exit(1);
    }
    const n_conv: usize = @intCast(std.mem.readInt(u64, raw[8..16], .little));
    const n_tok: usize = @intCast(std.mem.readInt(u64, raw[16..24], .little));
    const n_ids: usize = @intCast(std.mem.readInt(u64, raw[24..32], .little));
    var off: usize = 32;
    const conv_off: []const i64 = @alignCast(std.mem.bytesAsSlice(i64, raw[off..][0 .. 8 * (n_conv + 1)]));
    off += 8 * (n_conv + 1);
    off += 8 * (n_tok + 1); // skip row_off
    const tokens: []const i32 = @alignCast(std.mem.bytesAsSlice(i32, raw[off..][0 .. 4 * n_tok]));
    off += 4 * n_tok;
    tiger.assert(off + 4 * n_ids == raw.len);
    for (tokens) |t| tiger.assert(t >= 0 and t < q4c.vocab_size);

    tiger.print_stdout("[cal] Calibrating expert frequencies over {d} conversations ({d} tokens) from {s}\n", .{ n_conv, n_tok, ref_path });

    var counts: [q4c.layer_count][q4c.expert_count]u64 = @splat(@splat(0));
    eng.weights.experts.freq_counts = &counts;
    eng.weights.experts.freq_tokens = 0;
    defer eng.weights.experts.freq_counts = null;

    const t0 = tiger.clock_monotonic_ns();
    var skipped: usize = 0;
    for (0..n_conv) |ci| {
        const a: usize = @intCast(conv_off[ci]);
        const b: usize = @intCast(conv_off[ci + 1]);
        const conv = tokens[a..b];
        if (conv.len >= eng.ctx_cap) {
            skipped += 1;
            continue;
        }
        eng.prefill_only(conv);
        if ((ci + 1) % 4 == 0) {
            eng.weights.experts.flush_promotions(eng.ctx, 2, 64);
        }
        if ((ci + 1) % 25 == 0 or ci + 1 == n_conv) {
            const secs = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t0)) / 1e9;
            const tps = @as(f64, @floatFromInt(eng.weights.experts.freq_tokens)) / @max(secs, 0.001);
            tiger.print_stdout("[cal] {d}/{d} convs  tokens={d}  {d:.1} tok/s  {d:.1}s\n", .{
                ci + 1, n_conv, eng.weights.experts.freq_tokens, tps, secs,
            });
        }
    }
    const total_tokens = eng.weights.experts.freq_tokens;
    tiger.assert(total_tokens > 0);
    if (skipped > 0) {
        tiger.print_stdout("[cal] Skipped {d} conversations exceeding --ctx {d}\n", .{ skipped, eng.ctx_cap });
    }

    const order_file = q4w.Qwen4ModelWeights.build_expert_order_file(&counts, total_tokens);
    tiger.assert(q4w.Qwen4ModelWeights.save_expert_order_file(out_path, &order_file));

    // Print coverage curve across common RX 7800 XT VRAM capacities (and per-layer min/max at K=162).
    const ks = [_]u32{ 128, 150, 162, 164, 167, 192, 205 };
    tiger.print_stdout("[cal] Wrote {s} ({d} bytes, {d} tokens, {d} expert activations)\n", .{
        out_path, @sizeOf(q4w.Qwen4ModelWeights.ExpertOrderFile), total_tokens, total_tokens * q4c.layer_count * q4c.top_k_experts,
    });
    tiger.print_stdout("[cal] Static VRAM coverage (frequency-sorted vs arbitrary [0..K)):\n", .{});
    for (ks) |k| {
        const cov_sorted = q4w.Qwen4ModelWeights.expert_order_coverage_pct(&order_file, k, true);
        const cov_raw = q4w.Qwen4ModelWeights.expert_order_coverage_pct(&order_file, k, false);
        tiger.print_stdout("  top-{d: >3}/256: {d: >5.2}%  (vs raw [0..{d}): {d: >5.2}%, gain +{d:.2} pp)\n", .{
            k, cov_sorted, k, cov_raw, cov_sorted - cov_raw,
        });
    }
    var min_cov: f64 = 100.0;
    var max_cov: f64 = 0.0;
    var min_l: usize = 0;
    var max_l: usize = 0;
    for (0..q4c.layer_count) |l| {
        var l_tot: u64 = 0;
        var l_cov: u64 = 0;
        for (0..q4c.expert_count) |e| l_tot += order_file.counts[l][e];
        for (0..162) |r| l_cov += order_file.counts[l][order_file.order[l][r]];
        const pct = 100.0 * @as(f64, @floatFromInt(l_cov)) / @as(f64, @floatFromInt(@max(l_tot, 1)));
        if (pct < min_cov) {
            min_cov = pct;
            min_l = l;
        }
        if (pct > max_cov) {
            max_cov = pct;
            max_l = l;
        }
    }
    tiger.print_stdout("[cal] Per-layer top-162 coverage range: min={d:.2}% (L{d}) .. max={d:.2}% (L{d})\n", .{
        min_cov, min_l, max_cov, max_l,
    });
}
