const std = @import("std");
const constants = @import("constants.zig");
const engine_mod = @import("engine.zig");
const model_arch = @import("model_arch.zig");
const muse_constants = @import("muse_constants.zig");
const muse_dflash = @import("muse_dflash.zig");
const muse_engine = @import("muse_engine.zig");
const muse_server = @import("muse_server.zig");
const muse_tokenizer = @import("muse_tokenizer.zig");
const muse_weights = @import("muse_weights.zig");
const qwen4_constants = @import("qwen4_constants.zig");
const qwen4_dflash = @import("qwen4_dflash.zig");
const qwen4_engine = @import("qwen4_engine.zig");
const qwen4_server = @import("qwen4_server.zig");
const qwen4_tokenizer = @import("qwen4_tokenizer.zig");
const qwen4_vision = @import("qwen4_vision.zig");
const qwen4_weights = @import("qwen4_weights.zig");
const safetensors = @import("safetensors.zig");
const tiger = @import("tiger.zig");
const tokenizer_mod = @import("tokenizer.zig");
const vk = @import("vulkan.zig");
const weights_mod = @import("weights.zig");
const bench_ceilings = @import("bench_ceilings.zig");
const server_mod = @import("server.zig");
const score_mod = @import("score.zig");

extern "kernel32" fn GetCommandLineW() callconv(.winapi) [*:0]const u16;

/// Command-line arguments decoded from the UTF-16 command line into UTF-8.
///
/// The argument buffer is sized from the actual command line once at startup, so long
/// `--prompt` values are never truncated. (The previous fixed 8 KiB buffer silently cut
/// prompts at a point that depended on the length of the preceding arguments, e.g. the
/// exe/model paths, which looked like run-to-run tokenizer nondeterminism.)
/// Quoting follows the MSVC CRT rules so arguments with embedded quotes and backslashes
/// round-trip exactly as shells (PowerShell, Git Bash) encode them.
const CliArgs = struct {
    buf: []u8 = &.{},
    slices: [64][]const u8 = undefined,
    count: usize = 0,

    fn parse(self: *CliArgs) void {
        const raw = std.mem.span(GetCommandLineW());
        // Each UTF-16 code unit becomes at most 3 UTF-8 bytes (surrogate pairs: 2 units -> 4 bytes).
        self.buf = tiger.alloc_host_zeroed(u8, raw.len * 3 + 1);
        var out_len: usize = 0;
        var i: usize = 0;
        while (i < raw.len) {
            while (i < raw.len and (raw[i] == ' ' or raw[i] == '\t')) : (i += 1) {}
            if (i >= raw.len) break;
            if (self.count == self.slices.len) {
                tiger.print_stderr("[args] Too many arguments (max {d})\n", .{self.slices.len});
                std.process.exit(2);
            }
            const start = out_len;
            var in_quotes = false;
            if (self.count == 0) {
                // argv[0]: quotes delimit, backslashes are literal (path separators).
                while (i < raw.len) : (i += 1) {
                    const c = raw[i];
                    if (c == '"') {
                        in_quotes = !in_quotes;
                        continue;
                    }
                    if (!in_quotes and (c == ' ' or c == '\t')) break;
                    i += append_utf16_as_utf8(self.buf, &out_len, raw, i);
                }
            } else {
                while (i < raw.len) {
                    const c = raw[i];
                    if (c == '\\') {
                        var n_bs: usize = 0;
                        while (i < raw.len and raw[i] == '\\') : (i += 1) n_bs += 1;
                        const before_quote = i < raw.len and raw[i] == '"';
                        // 2n backslashes + quote -> n backslashes (quote handled next iteration);
                        // 2n+1 backslashes + quote -> n backslashes + literal quote.
                        const emit_bs = if (before_quote) n_bs / 2 else n_bs;
                        var k: usize = 0;
                        while (k < emit_bs) : (k += 1) {
                            self.buf[out_len] = '\\';
                            out_len += 1;
                        }
                        if (before_quote and (n_bs & 1) == 1) {
                            self.buf[out_len] = '"';
                            out_len += 1;
                            i += 1;
                        }
                        continue;
                    }
                    if (c == '"') {
                        if (in_quotes and i + 1 < raw.len and raw[i + 1] == '"') {
                            // "" inside a quoted span is a literal quote.
                            self.buf[out_len] = '"';
                            out_len += 1;
                            i += 2;
                            continue;
                        }
                        in_quotes = !in_quotes;
                        i += 1;
                        continue;
                    }
                    if (!in_quotes and (c == ' ' or c == '\t')) break;
                    i += 1 + append_utf16_as_utf8(self.buf, &out_len, raw, i);
                }
            }
            self.slices[self.count] = self.buf[start..out_len];
            self.count += 1;
        }
        tiger.assert(out_len <= self.buf.len);
    }

    /// Appends the code point starting at raw[i] as UTF-8. Returns the number of EXTRA
    /// code units consumed (1 for a surrogate pair, else 0). Lone surrogates become U+FFFD.
    fn append_utf16_as_utf8(out: []u8, out_len: *usize, raw: []const u16, i: usize) usize {
        var cp: u32 = raw[i];
        var extra: usize = 0;
        if (cp >= 0xD800 and cp <= 0xDBFF and i + 1 < raw.len and raw[i + 1] >= 0xDC00 and raw[i + 1] <= 0xDFFF) {
            cp = 0x10000 + ((cp - 0xD800) << 10) + (@as(u32, raw[i + 1]) - 0xDC00);
            extra = 1;
        } else if (cp >= 0xD800 and cp <= 0xDFFF) {
            cp = 0xFFFD;
        }
        const n = std.unicode.utf8Encode(@intCast(cp), out[out_len.*..]) catch unreachable;
        out_len.* += n;
        return extra;
    }

    fn get(self: *const CliArgs, idx: usize) ?[]const u8 {
        if (idx >= self.count) return null;
        return self.slices[idx];
    }
};

fn stream_print_cb(ctx_raw: *anyopaque, token_id: i32) bool {
    const tok: *const tokenizer_mod.Tokenizer = @ptrCast(@alignCast(ctx_raw));
    const bytes = tok.decode_token_bytes(token_id, true);
    if (bytes.len > 0) {
        tiger.write_handle_all(tiger.GetStdHandle(tiger.STD_OUTPUT_HANDLE), bytes);
    }
    return true;
}

fn qwen4_stream_print_cb(ctx_raw: *anyopaque, token_id: i32) bool {
    const tok: *const qwen4_tokenizer.Qwen4Tokenizer = @ptrCast(@alignCast(ctx_raw));
    const bytes = tok.decode_token_bytes(token_id, false);
    if (bytes.len > 0) {
        tiger.write_handle_all(tiger.GetStdHandle(tiger.STD_OUTPUT_HANDLE), bytes);
    }
    return true;
}

fn muse_stream_print_cb(ctx_raw: *anyopaque, token_id: i32) bool {
    const tok: *const muse_tokenizer.MuseTokenizer = @ptrCast(@alignCast(ctx_raw));
    const bytes = tok.decode_token_bytes(token_id, false);
    if (bytes.len > 0) {
        tiger.write_handle_all(tiger.GetStdHandle(tiger.STD_OUTPUT_HANDLE), bytes);
    }
    return true;
}

pub fn main() void {
    var args: CliArgs = .{};
    args.parse();

    const subcmd = args.get(1) orelse "ceilings";

    if (std.mem.eql(u8, subcmd, "ceilings")) {
        var ctx: vk.Context = .{};
        ctx.init();
        defer ctx.deinit();
        bench_ceilings.run(&ctx);
        return;
    }

    if (std.mem.eql(u8, subcmd, "inspect")) {
        const model_dir = args.get(2) orelse "models/inkling-2-mini";
        const arch = model_arch.detect(model_dir);
        tiger.print_stdout("[inspect] dir={s} arch={s}\n", .{ model_dir, arch.name() });
        if (arch == .muse_glimmer) {
            tiger.print_stdout("[muse_glimmer] layers={d} hidden={d} inter={d} heads={d}/{d} swa={d}\n", .{
                muse_constants.layer_count,
                muse_constants.hidden_dim,
                muse_constants.intermediate_dim,
                muse_constants.head_count,
                muse_constants.kv_head_count,
                muse_constants.sliding_window,
            });
            var mtok: muse_tokenizer.MuseTokenizer = .{};
            if (mtok.load(model_dir)) {
                defer mtok.deinit();
                var scr = tokenizer_mod.TokenizerScratch.init();
                defer scr.deinit();
                var pbuf: [4096]u8 = undefined;
                var w = tiger.ByteWriter.init(&pbuf);
                muse_tokenizer.MuseTokenizer.render_single_user_prompt(&w, "Write a Python LRU cache with tests.", "low");
                var ids: [512]i32 = undefined;
                const n = mtok.encode_into(w.slice(), true, &scr, &ids);
                tiger.print_stdout("[muse_tok] encoded {d} tokens:", .{n});
                for (ids[0..@min(n, 24)]) |id| tiger.print_stdout(" {d}", .{id});
                tiger.print_stdout("\n", .{});
            }
        }
        if (arch == .qwen4_moe) {
            tiger.print_stdout("[qwen4] layers={d} hidden={d} experts={d} slot_bytes={d}\n", .{
                qwen4_constants.layer_count,
                qwen4_constants.hidden_dim,
                qwen4_constants.expert_count,
                qwen4_constants.expert_slot_bytes,
            });
            var qtok: qwen4_tokenizer.Qwen4Tokenizer = .{};
            if (qtok.load(model_dir)) {
                defer qtok.deinit();
                var scr = tokenizer_mod.TokenizerScratch.init();
                defer scr.deinit();
                var pbuf: [4096]u8 = undefined;
                var w = tiger.ByteWriter.init(&pbuf);
                qwen4_tokenizer.Qwen4Tokenizer.render_single_user_prompt(&w, "Write a Python LRU cache with tests. 2026!", "off");
                var ids: [512]i32 = undefined;
                const n = qtok.encode_into(w.slice(), true, &scr, &ids);
                tiger.print_stdout("[qwen4_tok] encoded {d} tokens:", .{n});
                for (ids[0..n]) |id| tiger.print_stdout(" {d}", .{id});
                tiger.print_stdout("\n[qwen4_tok] roundtrip: ", .{});
                for (ids[0..n]) |id| {
                    const b = qtok.decode_token_bytes(id, false);
                    tiger.write_handle_all(tiger.GetStdHandle(tiger.STD_OUTPUT_HANDLE), b);
                }
                tiger.print_stdout("\n", .{});
            }
        }
        var st: safetensors.ShardedSafetensors = .{};
        if (!st.open_dir(model_dir, false)) {
            tiger.print_stderr("[inspect] Failed to open safetensors in {s}\n", .{model_dir});
            std.process.exit(1);
        }
        defer st.close();
        tiger.print_stdout("[inspect] shards={d} tensors={d} name_arena={d} KiB\n", .{
            st.shard_count,
            st.tensor_count,
            st.name_arena_used / 1024,
        });
        var shown: u32 = 0;
        while (shown < @min(st.tensor_count, 8)) : (shown += 1) {
            const t = &st.tensors[shown];
            const tname = st.name_arena[t.name_offset .. t.name_offset + t.name_length];
            tiger.print_stdout("  [shard {d}] {s} dtype={s} ndim={d} shape=[{d},{d},{d},{d}] bytes={d}\n", .{
                t.shard_index, tname, t.dtype.name(), t.ndim, t.shape[0], t.shape[1], t.shape[2], t.shape[3], t.byte_length,
            });
        }
        return;
    }

    if (std.mem.eql(u8, subcmd, "pack")) {
        const model_dir = args.get(2) orelse "models/qwen4-35b-a3b-nvfp4";
        const arch = model_arch.detect(model_dir);
        if (arch != .qwen4_moe) {
            tiger.print_stderr("[pack] Pre-packed .squid cache is currently implemented for qwen4_moe models.\n", .{});
            std.process.exit(2);
        }
        var ctx: vk.Context = .{};
        ctx.init();
        defer ctx.deinit();

        var qw: qwen4_weights.Qwen4ModelWeights = .{};
        tiger.assert(qw.load_opts(&ctx, model_dir, null, 256 * 1024 * 1024, false, true));
        defer qw.deinit();
        tiger.print_stdout("[pack] Qwen4-35B-A3B .squid cache ready!\n", .{});
        return;
    }

    if (std.mem.eql(u8, subcmd, "visioncheck")) {
        const model_dir = args.get(2) orelse "models/qwen4-35b-a3b-nvfp4";
        var img_path: []const u8 = "";
        var dump_patches_path: []const u8 = "";
        var dump_out_path: []const u8 = "";
        var vi: usize = 3;
        while (vi < args.count) : (vi += 1) {
            const flag = args.slices[vi];
            if (std.mem.eql(u8, flag, "--image") and vi + 1 < args.count) {
                vi += 1;
                img_path = args.slices[vi];
            } else if (std.mem.eql(u8, flag, "--dump-patches") and vi + 1 < args.count) {
                vi += 1;
                dump_patches_path = args.slices[vi];
            } else if (std.mem.eql(u8, flag, "--dump-out") and vi + 1 < args.count) {
                vi += 1;
                dump_out_path = args.slices[vi];
            }
        }
        var ctx: vk.Context = .{};
        ctx.init();
        defer ctx.deinit();

        var qvis: qwen4_vision.Qwen4Vision = .{};
        tiger.assert(qvis.load(&ctx, model_dir));
        defer qvis.deinit();

        var grid_h: u32 = 16; // 256x256 synthetic default -> 256 patches -> 64 merged tokens
        var grid_w: u32 = 16;
        var patches: []u16 = &.{};
        defer if (patches.len > 0) tiger.free_host_slice(u16, patches);

        if (img_path.len > 0) {
            var dec = qwen4_vision.decode_image_source(img_path, 0) orelse {
                tiger.print_stderr("[visioncheck] Failed to decode image: {s}\n", .{img_path});
                std.process.exit(1);
            };
            defer dec.deinit();
            tiger.print_stdout("[visioncheck] Decoded {s}: orig={d}x{d} -> resized={d}x{d} grid=({d}x{d}) merged={d}\n", .{
                img_path, dec.orig_w, dec.orig_h, dec.size.width, dec.size.height, dec.size.grid_h, dec.size.grid_w, dec.size.n_merged,
            });
            grid_h = dec.size.grid_h;
            grid_w = dec.size.grid_w;
            patches = tiger.alloc_host_zeroed(u16, @as(usize, dec.size.n_patches) * qwen4_constants.vis_patch_dim);
            qwen4_vision.pack_rgb_to_patches_f16(&dec, patches.ptr);
        } else {
            // Deterministic synthetic RGB image (256x256 -> grid 16x16)
            const h_px: u32 = grid_h * qwen4_constants.vis_patch_size;
            const w_px: u32 = grid_w * qwen4_constants.vis_patch_size;
            const rgb = tiger.alloc_host_zeroed(u8, @as(usize, h_px) * w_px * 3);
            defer tiger.free_host_slice(u8, rgb);
            for (0..h_px) |y| {
                for (0..w_px) |x| {
                    const o = (y * w_px + x) * 3;
                    rgb[o + 0] = @truncate((x * 3 + y) & 255);
                    rgb[o + 1] = @truncate((y * 2 + 40) & 255);
                    rgb[o + 2] = @truncate(((x ^ y) * 5) & 255);
                }
            }
            const dec: qwen4_vision.DecodedImage = .{
                .rgb = rgb,
                .size = .{ .height = h_px, .width = w_px, .grid_h = grid_h, .grid_w = grid_w, .n_patches = grid_h * grid_w, .n_merged = (grid_h * grid_w) / 4 },
                .orig_h = h_px,
                .orig_w = w_px,
                .content_hash = 0x12345678,
            };
            patches = tiger.alloc_host_zeroed(u16, @as(usize, dec.size.n_patches) * qwen4_constants.vis_patch_dim);
            qwen4_vision.pack_rgb_to_patches_f16(&dec, patches.ptr);
        }

        if (dump_patches_path.len > 0) {
            var pbuf: [1024]u8 = undefined;
            @memcpy(pbuf[0..dump_patches_path.len], dump_patches_path);
            pbuf[dump_patches_path.len] = 0;
            const fh = tiger.CreateFileA(@ptrCast(&pbuf), tiger.GENERIC_WRITE, 0, null, tiger.CREATE_ALWAYS, tiger.FILE_ATTRIBUTE_NORMAL, null);
            tiger.assert(fh != null and fh != tiger.INVALID_HANDLE_VALUE);
            tiger.write_handle_all(fh, std.mem.sliceAsBytes(patches));
            _ = tiger.CloseHandle(fh);
        }

        var enc = qvis.encode_patches_f16(patches, grid_h, grid_w, 1) orelse {
            tiger.print_stderr("[visioncheck] encode_patches_f16 failed!\n", .{});
            std.process.exit(1);
        };
        defer enc.deinit();

        if (dump_out_path.len > 0) {
            var pbuf: [1024]u8 = undefined;
            @memcpy(pbuf[0..dump_out_path.len], dump_out_path);
            pbuf[dump_out_path.len] = 0;
            const fh = tiger.CreateFileA(@ptrCast(&pbuf), tiger.GENERIC_WRITE, 0, null, tiger.CREATE_ALWAYS, tiger.FILE_ATTRIBUTE_NORMAL, null);
            tiger.assert(fh != null and fh != tiger.INVALID_HANDLE_VALUE);
            tiger.write_handle_all(fh, std.mem.sliceAsBytes(enc.embeds_f32));
            _ = tiger.CloseHandle(fh);
        }

        var min_v: f32 = 1e30;
        var max_v: f32 = -1e30;
        var sum_sq: f64 = 0.0;
        var n_nan: u32 = 0;
        for (enc.embeds_f32) |v| {
            if (std.math.isNan(v) or std.math.isInf(v)) {
                n_nan += 1;
            } else {
                if (v < min_v) min_v = v;
                if (v > max_v) max_v = v;
                sum_sq += @as(f64, v) * @as(f64, v);
            }
        }
        const rms = @sqrt(sum_sq / @as(f64, @floatFromInt(enc.embeds_f32.len)));
        tiger.print_stdout("[visioncheck] out=[{d}, {d}] min={d:.4} max={d:.4} rms={d:.4} nan={d} first8:", .{
            enc.n_merged, qwen4_constants.vis_out_hidden_dim, min_v, max_v, rms, n_nan,
        });
        for (enc.embeds_f32[0..8]) |v| tiger.print_stdout(" {d:.4}", .{v});
        tiger.print_stdout("\n", .{});
        tiger.assert(n_nan == 0);
        return;
    }

    if (std.mem.eql(u8, subcmd, "load")) {
        const model_dir = args.get(2) orelse "models/inkling-2-mini";
        const arch = model_arch.detect(model_dir);
        if (arch == .muse_glimmer) {
            var mtok: muse_tokenizer.MuseTokenizer = .{};
            tiger.assert(mtok.load(model_dir));
            defer mtok.deinit();

            var ctx: vk.Context = .{};
            ctx.init();
            defer ctx.deinit();

            var mw: muse_weights.MuseModelWeights = .{};
            tiger.assert(mw.load(&ctx, model_dir));
            defer mw.deinit();
            tiger.print_stdout("[load] Muse-Glimmer-1.5-30B-NVFP4 SUCCESS!\n", .{});
            return;
        }
        if (arch == .qwen4_moe) {
            var qtok: qwen4_tokenizer.Qwen4Tokenizer = .{};
            tiger.assert(qtok.load(model_dir));
            defer qtok.deinit();

            var ctx: vk.Context = .{};
            ctx.init();
            defer ctx.deinit();

            var qw: qwen4_weights.Qwen4ModelWeights = .{};
            tiger.assert(qw.load(&ctx, model_dir, null, 768 * 1024 * 1024));
            defer qw.deinit();
            tiger.print_stdout("[load] Qwen4-35B-A3B SUCCESS!\n", .{});
            return;
        }
        var tok: tokenizer_mod.Tokenizer = .{};
        tiger.assert(tok.load(model_dir));
        defer tok.deinit();

        var ctx: vk.Context = .{};
        ctx.init();
        defer ctx.deinit();

        var w: weights_mod.ModelWeights = .{};
        tiger.assert(w.load(&ctx, model_dir, true, 32768));
        defer w.deinit();
        tiger.print_stdout("[load] SUCCESS!\n", .{});
        return;
    }

    if (std.mem.eql(u8, subcmd, "generate") or std.mem.eql(u8, subcmd, "bench") or std.mem.eql(u8, subcmd, "profile") or std.mem.eql(u8, subcmd, "serve") or std.mem.eql(u8, subcmd, "longctx") or std.mem.eql(u8, subcmd, "prefixcheck") or std.mem.eql(u8, subcmd, "attncheck") or std.mem.eql(u8, subcmd, "dflashcheck") or std.mem.eql(u8, subcmd, "sccheck") or std.mem.eql(u8, subcmd, "score") or std.mem.eql(u8, subcmd, "kld") or std.mem.eql(u8, subcmd, "calibrate-experts")) {
        const is_score = std.mem.eql(u8, subcmd, "score");
        const is_kld = std.mem.eql(u8, subcmd, "kld");
        const is_cal = std.mem.eql(u8, subcmd, "calibrate-experts");
        const model_dir = args.get(2) orelse "models/inkling-2-mini";
        const arch = model_arch.detect(model_dir);
        var prompt_text: []const u8 = "Write a Python LRU cache with tests.";
        var max_tokens: u32 = 256;
        var ctx_len: u32 = if (arch == .muse_glimmer) 262144 else if (arch == .qwen4_moe) 8192 else 65536;
        var runs: u32 = 3;
        var mtp: u32 = if (arch == .muse_glimmer) muse_constants.dflash_draft_tokens else 7;
        var draft_vocab: u32 = 49152;
        var spec_threshold: f32 = if (arch == .qwen4_moe) -1.0 else 0.80;
        var temperature: f32 = 0.0;
        var seed: u32 = 42;
        var debug_mtp: bool = false;
        var effort: []const u8 = if (arch == .muse_glimmer) "xhigh" else "none";
        var effort_explicit: bool = false;
        var abliterate_enabled: bool = false;
        var abliterate_path: []const u8 = "models/muse-glimmer-1.5-refusal/Muse-Glimmer-1.5-30B-refusal-direction.gguf";
        var abliterate_scale: f32 = 1.0;
        var abliterate_clamped: bool = false;
        var host: []const u8 = "127.0.0.1";
        var port: u16 = 8000;
        var api_key: []const u8 = "";
        var model_name: []const u8 = arch.default_model_name();
        var model_name_explicit: bool = false;
        var no_prefix_cache: bool = false;
        var expert_tier: ?u32 = null; // null = auto (size from VRAM budget and --ctx)
        var kv_format: constants.KVFormat = .q4;
        var score_tokens_path: []const u8 = "";
        var score_out_path: []const u8 = "";
        var score_window: u32 = 1024;
        var score_top_k: u32 = 20;
        var kld_path: score_mod.KldPath = .prefill;
        var draft_model_dir: []const u8 = "";
        var no_squid_cache: bool = false;
        var save_squid_cache: bool = false;
        var no_expert_order: bool = false;
        var preload_vision: bool = false;
        var no_vision: bool = false;
        var image_paths: [8][]const u8 = undefined;
        var image_path_count: usize = 0;
        var prompt_file_path: []const u8 = "";
        var prompt_file_buf: []u8 = &.{};
        defer if (prompt_file_buf.len > 0) tiger.free_host_slice(u8, prompt_file_buf);

        var ai: usize = 3;
        while (ai < args.count) : (ai += 1) {
            const flag = args.slices[ai];
            if (std.mem.eql(u8, flag, "--prompt") and ai + 1 < args.count) {
                ai += 1;
                prompt_text = args.slices[ai];
            } else if (std.mem.eql(u8, flag, "--prompt-file") and ai + 1 < args.count) {
                ai += 1;
                prompt_file_path = args.slices[ai];
            } else if (std.mem.eql(u8, flag, "--max-tokens") and ai + 1 < args.count) {
                ai += 1;
                max_tokens = std.fmt.parseInt(u32, args.slices[ai], 10) catch 256;
            } else if (std.mem.eql(u8, flag, "--ctx") and ai + 1 < args.count) {
                ai += 1;
                ctx_len = std.fmt.parseInt(u32, args.slices[ai], 10) catch 65536;
            } else if (std.mem.eql(u8, flag, "--runs") and ai + 1 < args.count) {
                ai += 1;
                runs = std.fmt.parseInt(u32, args.slices[ai], 10) catch 3;
            } else if (std.mem.eql(u8, flag, "--mtp") and ai + 1 < args.count) {
                ai += 1;
                mtp = std.fmt.parseInt(u32, args.slices[ai], 10) catch 7;
            } else if (std.mem.eql(u8, flag, "--draft-vocab") and ai + 1 < args.count) {
                ai += 1;
                draft_vocab = std.fmt.parseInt(u32, args.slices[ai], 10) catch 49152;
            } else if (std.mem.eql(u8, flag, "--spec-threshold") and ai + 1 < args.count) {
                ai += 1;
                spec_threshold = std.fmt.parseFloat(f32, args.slices[ai]) catch 0.80;
            } else if (std.mem.eql(u8, flag, "--temperature") and ai + 1 < args.count) {
                ai += 1;
                temperature = std.fmt.parseFloat(f32, args.slices[ai]) catch 0.0;
            } else if (std.mem.eql(u8, flag, "--seed") and ai + 1 < args.count) {
                ai += 1;
                seed = std.fmt.parseInt(u32, args.slices[ai], 10) catch 42;
            } else if (std.mem.eql(u8, flag, "--host") and ai + 1 < args.count) {
                ai += 1;
                host = args.slices[ai];
            } else if (std.mem.eql(u8, flag, "--port") and ai + 1 < args.count) {
                ai += 1;
                port = std.fmt.parseInt(u16, args.slices[ai], 10) catch 8000;
            } else if (std.mem.eql(u8, flag, "--api-key") and ai + 1 < args.count) {
                ai += 1;
                api_key = args.slices[ai];
            } else if (std.mem.eql(u8, flag, "--model-name") and ai + 1 < args.count) {
                ai += 1;
                model_name = args.slices[ai];
                model_name_explicit = true;
            } else if (std.mem.eql(u8, flag, "--expert-tier") and ai + 1 < args.count) {
                ai += 1;
                expert_tier = if (std.mem.eql(u8, args.slices[ai], "auto")) null else (std.fmt.parseInt(u32, args.slices[ai], 10) catch null);
            } else if (std.mem.eql(u8, flag, "--kv") and ai + 1 < args.count) {
                ai += 1;
                kv_format = if (std.mem.eql(u8, args.slices[ai], "bf16")) .bf16 else .q4;
            } else if (std.mem.eql(u8, flag, "--tokens") and ai + 1 < args.count) {
                ai += 1;
                score_tokens_path = args.slices[ai];
            } else if (std.mem.eql(u8, flag, "--out") and ai + 1 < args.count) {
                ai += 1;
                score_out_path = args.slices[ai];
            } else if (std.mem.eql(u8, flag, "--window") and ai + 1 < args.count) {
                ai += 1;
                score_window = std.fmt.parseInt(u32, args.slices[ai], 10) catch 1024;
            } else if (std.mem.eql(u8, flag, "--kld-path") and ai + 1 < args.count) {
                ai += 1;
                kld_path = if (std.mem.eql(u8, args.slices[ai], "verify")) .verify else .prefill;
            } else if (std.mem.eql(u8, flag, "--topk") and ai + 1 < args.count) {
                ai += 1;
                score_top_k = std.fmt.parseInt(u32, args.slices[ai], 10) catch 20;
            } else if (std.mem.eql(u8, flag, "--no-prefix-cache")) {
                no_prefix_cache = true;
            } else if (std.mem.eql(u8, flag, "--debug-mtp")) {
                debug_mtp = true;
            } else if (std.mem.eql(u8, flag, "--effort") and ai + 1 < args.count) {
                ai += 1;
                effort = args.slices[ai];
                effort_explicit = true;
            } else if (std.mem.eql(u8, flag, "--draft-model") and ai + 1 < args.count) {
                ai += 1;
                draft_model_dir = args.slices[ai];
            } else if (std.mem.eql(u8, flag, "--no-cache")) {
                no_squid_cache = true;
            } else if (std.mem.eql(u8, flag, "--save-cache")) {
                save_squid_cache = true;
            } else if (std.mem.eql(u8, flag, "--no-expert-order")) {
                no_expert_order = true;
            } else if (std.mem.eql(u8, flag, "--vision")) {
                preload_vision = true;
            } else if (std.mem.eql(u8, flag, "--no-vision")) {
                no_vision = true;
            } else if (std.mem.eql(u8, flag, "--abliterate")) {
                abliterate_enabled = true;
                if (ai + 1 < args.count and !std.mem.startsWith(u8, args.slices[ai + 1], "--")) {
                    ai += 1;
                    const val = args.slices[ai];
                    if (std.fmt.parseFloat(f32, val)) |sc| {
                        abliterate_scale = sc;
                    } else |_| {
                        if (std.mem.lastIndexOfScalar(u8, val, ':')) |colon| {
                            if (colon > 2) {
                                if (std.fmt.parseFloat(f32, val[colon + 1 ..])) |sc| {
                                    abliterate_path = val[0..colon];
                                    abliterate_scale = sc;
                                } else |_| {
                                    abliterate_path = val;
                                }
                            } else {
                                abliterate_path = val;
                            }
                        } else {
                            abliterate_path = val;
                        }
                    }
                }
            } else if (std.mem.eql(u8, flag, "--abliterate-clamped")) {
                abliterate_enabled = true;
                abliterate_clamped = true;
            } else if (std.mem.eql(u8, flag, "--image") and ai + 1 < args.count) {
                ai += 1;
                if (image_path_count < image_paths.len) {
                    image_paths[image_path_count] = args.slices[ai];
                    image_path_count += 1;
                }
            }
        }

        if (arch == .muse_glimmer) {
            var mtok: muse_tokenizer.MuseTokenizer = .{};
            tiger.assert(mtok.load(model_dir));
            defer mtok.deinit();

            var ctx: vk.Context = .{};
            ctx.init();
            defer ctx.deinit();

            var draft_path_buf: [512]u8 = undefined;
            const resolved_draft = if (mtp > 0 or std.mem.eql(u8, subcmd, "dflashcheck") or std.mem.eql(u8, subcmd, "profile"))
                muse_dflash.MuseDFlash2.resolve_draft_path(model_dir, draft_model_dir, &draft_path_buf)
            else
                null;

            var mw: muse_weights.MuseModelWeights = .{ .reserve_dflash_rt = (resolved_draft != null) };
            tiger.assert(mw.load(&ctx, model_dir));
            defer mw.deinit();

            if (abliterate_enabled) {
                if (!mw.load_ablation_gguf(abliterate_path, abliterate_scale, abliterate_clamped)) {
                    tiger.print_stderr("[muse] Failed to load --abliterate control vector from {s}\n", .{abliterate_path});
                    std.process.exit(1);
                }
            }

            var mdf: muse_dflash.MuseDFlash2 = .{};
            var mdf_ptr: ?*muse_dflash.MuseDFlash2 = null;
            if (resolved_draft) |ddir| {
                if (mdf.load(&ctx, ddir, &mw.arena)) {
                    mdf_ptr = &mdf;
                }
            }
            defer mdf.deinit();

            var meng: muse_engine.MuseEngine = .{};
            meng.init(&ctx, &mw, mdf_ptr, ctx_len);
            meng.sample_params = .{ .temperature = temperature, .seed = seed };
            meng.prefix_cache_enabled = !no_prefix_cache;
            defer meng.deinit();

            if (std.mem.eql(u8, subcmd, "serve")) {
                muse_server.run(&meng, &mtok, .{
                    .host = host,
                    .port = port,
                    .model_name = model_name,
                    .api_key = api_key,
                    .default_effort = effort,
                    .default_mtp = mtp,
                    .default_temperature = temperature,
                    .context_tokens_max = ctx_len,
                });
                return;
            }
            if (std.mem.eql(u8, subcmd, "longctx")) {
                meng.bench_longctx();
                return;
            }

            var scratch = tokenizer_mod.TokenizerScratch.init();
            defer scratch.deinit();
            if (prompt_file_path.len > 0) {
                var pz_buf: [1024]u8 = undefined;
                const pz = tiger.format_path_z(&pz_buf, prompt_file_path, "");
                const fh = tiger.CreateFileA(pz, tiger.GENERIC_READ, tiger.FILE_SHARE_READ, null, tiger.OPEN_EXISTING, tiger.FILE_ATTRIBUTE_NORMAL, null);
                if (fh == null or fh == tiger.INVALID_HANDLE_VALUE) {
                    tiger.print_stderr("[muse] Failed to open --prompt-file: {s}\n", .{prompt_file_path});
                    std.process.exit(1);
                }
                defer _ = tiger.CloseHandle(fh);
                var sz64: i64 = 0;
                tiger.assert(tiger.GetFileSizeEx(fh, &sz64) != 0 and sz64 > 0);
                prompt_file_buf = tiger.alloc_host_zeroed(u8, @intCast(sz64));
                tiger.assert(tiger.read_file_exact(fh, prompt_file_buf));
                prompt_text = prompt_file_buf;
            }
            const prompt_ids = tiger.alloc_host_zeroed(i32, @max(ctx_len, 32768));
            defer tiger.free_host_slice(i32, prompt_ids);

            const tmpl_cap: usize = @max(prompt_text.len * 2 + 16384, 65536);
            const tmpl_buf = tiger.alloc_host_zeroed(u8, tmpl_cap);
            defer tiger.free_host_slice(u8, tmpl_buf);
            var writer = tiger.ByteWriter.init(tmpl_buf);
            muse_tokenizer.MuseTokenizer.render_single_user_prompt(&writer, prompt_text, effort);
            const n_prompt = mtok.encode_into(writer.slice(), true, &scratch, prompt_ids);
            tiger.assert(n_prompt > 0);
            tiger.print_stdout("[muse prompt] len={d} effort={s} abliterate={s} ids:", .{
                n_prompt, effort, if (mw.ablation.loaded) "on" else "off",
            });
            for (prompt_ids[0..@min(n_prompt, 24)]) |id| tiger.print_stdout(" {d}", .{id});
            tiger.print_stdout("\n", .{});

            if (std.mem.eql(u8, subcmd, "dflashcheck")) {
                meng.verify_dflash_parity(prompt_ids[0..n_prompt], @min(max_tokens, 128));
                return;
            }
            if (std.mem.eql(u8, subcmd, "profile")) {
                meng.profile_stages(prompt_ids[0..n_prompt]);
                return;
            }

            const out_buf = tiger.alloc_host_zeroed(i32, @max(max_tokens, 64));
            defer tiger.free_host_slice(i32, out_buf);

            if (std.mem.eql(u8, subcmd, "generate")) {
                tiger.print_stdout("\n--- Output ---\n", .{});
                const st = meng.generate(prompt_ids[0..n_prompt], max_tokens, mtp, out_buf, muse_stream_print_cb, @ptrCast(&mtok));
                const dec_toks: f64 = @floatFromInt(if (st.generated_tokens > 0) st.generated_tokens - 1 else 0);
                const tps: f64 = if (st.decode_ms > 0.0) (dec_toks * 1000.0 / st.decode_ms) else 0.0;
                const acc_pct: f64 = if (st.total_drafts > 0) (100.0 * @as(f64, @floatFromInt(st.total_accepted)) / @as(f64, @floatFromInt(st.total_drafts))) else 0.0;
                const al: f64 = if (st.spec_steps > 0) (dec_toks / @as(f64, @floatFromInt(st.spec_steps))) else 1.0;
                tiger.print_stdout(
                    "\n--- Stats ---\n[muse gen] prompt={d} gen={d} prefill={d:.2}ms ({d:.1} tok/s) decode={d:.2}ms speed={d:.2} tok/s | dflash2 AL={d:.2} acc={d:.1}% lookup={d}/{d}\n",
                    .{
                        st.prompt_tokens,
                        st.generated_tokens,
                        st.prefill_ms,
                        @as(f64, @floatFromInt(st.prompt_tokens)) * 1000.0 / @max(st.prefill_ms, 0.01),
                        st.decode_ms,
                        tps,
                        al,
                        acc_pct,
                        st.lookup_steps,
                        st.spec_steps,
                    },
                );
                return;
            }

            // bench: 1 warmup + N runs median
            _ = meng.generate(prompt_ids[0..n_prompt], @min(64, max_tokens), mtp, out_buf, null, null);
            var speeds: [64]f64 = undefined;
            const n_runs: usize = @min(@max(runs, 1), 64);
            var r: usize = 0;
            while (r < n_runs) : (r += 1) {
                const st = meng.generate(prompt_ids[0..n_prompt], max_tokens, mtp, out_buf, null, null);
                const dec_toks: f64 = @floatFromInt(if (st.generated_tokens > 0) st.generated_tokens - 1 else 0);
                const tps: f64 = if (st.decode_ms > 0.0) (dec_toks * 1000.0 / st.decode_ms) else 0.0;
                const acc_pct: f64 = if (st.total_drafts > 0) (100.0 * @as(f64, @floatFromInt(st.total_accepted)) / @as(f64, @floatFromInt(st.total_drafts))) else 0.0;
                const al: f64 = if (st.spec_steps > 0) (dec_toks / @as(f64, @floatFromInt(st.spec_steps))) else 1.0;
                speeds[r] = tps;
                tiger.print_stdout("  run {d}: gen={d} prefill={d:.2}ms decode={d:.2}ms -> {d:.2} tok/s | AL={d:.2} acc={d:.1}% lookup={d}/{d}\n", .{
                    r + 1, st.generated_tokens, st.prefill_ms, st.decode_ms, tps, al, acc_pct, st.lookup_steps, st.spec_steps,
                });
            }
            var ii: usize = 1;
            while (ii < n_runs) : (ii += 1) {
                const k = speeds[ii];
                var jj = ii;
                while (jj > 0 and speeds[jj - 1] > k) : (jj -= 1) speeds[jj] = speeds[jj - 1];
                speeds[jj] = k;
            }
            tiger.print_stdout("[muse bench] MEDIAN decode (mtp={d}): {d:.2} tok/s\n", .{ mtp, speeds[n_runs / 2] });
            return;
        }

        if (arch == .qwen4_moe) {
            if (is_swift_model_dir(model_dir)) {
                if (!model_name_explicit) model_name = "swift-qwen4-35b-a3b";
                if (!effort_explicit) effort = "xhigh";
            }
            if (is_score) {
                if (score_tokens_path.len == 0) {
                    tiger.print_stderr("Usage: squid7800xt score <qwen4_dir> --tokens in.i32|text.txt [--out out.bin --window 1024 --topk 20]\n", .{});
                    std.process.exit(2);
                }
                mtp = 0;
                ctx_len = @max(ctx_len, score_window + 64);
            }
            if (is_kld) {
                if (score_tokens_path.len == 0 or score_out_path.len == 0) {
                    tiger.print_stderr("Usage: squid7800xt kld <qwen4_dir> --tokens ref.qkld --out ours.bin --ctx N [--kld-path prefill|verify]\n", .{});
                    std.process.exit(2);
                }
                mtp = 0;
            }
            if (is_cal) {
                mtp = 0;
                if (score_tokens_path.len == 0) score_tokens_path = "eval/out/kld_ref_ctx5120_every1.qkld";
            }
            var qtok: qwen4_tokenizer.Qwen4Tokenizer = .{};
            tiger.assert(qtok.load(model_dir));
            defer qtok.deinit();

            var ctx: vk.Context = .{};
            ctx.init();
            defer ctx.deinit();

            var draft_path_buf: [512]u8 = undefined;
            const resolved_draft = if (mtp > 0 or std.mem.eql(u8, subcmd, "dflashcheck"))
                qwen4_dflash.DFlash2.resolve_draft_path(model_dir, draft_model_dir, &draft_path_buf)
            else
                null;
            const want_dflash = resolved_draft != null;

            var qw: qwen4_weights.Qwen4ModelWeights = .{};
            qw.use_expert_order = !no_expert_order;
            const vram_exp_override: ?u32 = if (expert_tier) |hi| (qwen4_constants.expert_count - @min(hi, qwen4_constants.expert_count)) else null;
            const rt_reserve = qwen4_engine.Qwen4Engine.estimate_runtime_vram_bytes(ctx_len, kv_format, want_dflash);
            tiger.assert(qw.load_opts(&ctx, model_dir, vram_exp_override, rt_reserve, !no_squid_cache, save_squid_cache));
            defer qw.deinit();

            var dflash: qwen4_dflash.DFlash2 = .{};
            var dflash_ptr: ?*qwen4_dflash.DFlash2 = null;
            if (resolved_draft) |ddir| {
                if (dflash.load(&ctx, ddir)) {
                    dflash_ptr = &dflash;
                }
            }
            defer dflash.deinit();

            var qvis: qwen4_vision.Qwen4Vision = .{};
            var qvis_ptr: ?*qwen4_vision.Qwen4Vision = null;
            if (!no_vision) {
                if (preload_vision or image_path_count > 0) {
                    if (qvis.load(&ctx, model_dir)) {
                        qvis_ptr = &qvis;
                    }
                } else if (qvis.probe(&ctx, model_dir)) {
                    qvis_ptr = &qvis;
                }
            }
            defer qvis.deinit();

            var qeng: qwen4_engine.Qwen4Engine = .{};
            qeng.init(&ctx, &qw, dflash_ptr, ctx_len, kv_format);
            qeng.vision = qvis_ptr;
            qeng.spec_threshold = spec_threshold;
            qeng.sample_params = .{ .temperature = temperature, .seed = seed };
            qeng.debug_mtp = debug_mtp;
            qeng.prefix_cache.enabled = !no_prefix_cache;
            defer qeng.deinit();

            if (std.mem.eql(u8, subcmd, "serve")) {
                qwen4_server.run(&qeng, &qtok, .{
                    .host = host,
                    .port = port,
                    .model_name = model_name,
                    .model_path = model_dir,
                    .api_key = api_key,
                    .default_effort = effort,
                    .default_mtp = mtp,
                    .default_temperature = temperature,
                    .context_tokens_max = ctx_len,
                });
                return;
            }
            if (std.mem.eql(u8, subcmd, "longctx")) {
                qeng.bench_longctx(&qtok);
                return;
            }
            if (std.mem.eql(u8, subcmd, "prefixcheck")) {
                qeng.verify_prefix_cache(&qtok);
                return;
            }
            if (is_cal) {
                var default_out_buf: [600]u8 = undefined;
                const cal_out: []const u8 = if (score_out_path.len > 0)
                    score_out_path
                else
                    std.mem.span(tiger.format_path_z(&default_out_buf, model_dir, qwen4_weights.Qwen4ModelWeights.expert_order_filename));
                score_mod.run_qwen4_calibrate_experts(&qeng, score_tokens_path, cal_out);
                return;
            }
            if (is_kld) {
                score_mod.run_qwen4_kld(&qeng, .{ .ref_path = score_tokens_path, .out_path = score_out_path, .path = kld_path });
                return;
            }
            if (is_score) {
                score_mod.run_qwen4(&qeng, &qtok, .{
                    .tokens_path = score_tokens_path,
                    .out_path = score_out_path,
                    .window = score_window,
                    .top_k = score_top_k,
                });
                return;
            }

            var scratch = tokenizer_mod.TokenizerScratch.init();
            defer scratch.deinit();

            const prompt_ids = tiger.alloc_host_zeroed(i32, 32768);
            defer tiger.free_host_slice(i32, prompt_ids);
            var n_prompt: usize = 0;
            var cli_images: [8]qwen4_vision.EncodedImage = @splat(.{});
            var cli_spans: [8]qwen4_engine.ImageSpan = @splat(.{});
            var cli_img_count: usize = 0;
            defer for (cli_images[0..cli_img_count]) |*ci| ci.deinit();

            if (image_path_count > 0) {
                tiger.assert(qvis_ptr != null);
                const norm_eff = qwen4_tokenizer.Qwen4Tokenizer.normalize_effort(effort);
                var hdr_buf: [256]u8 = undefined;
                const hdr = std.fmt.bufPrint(&hdr_buf, "<|im_start|>system\nReasoning effort is set to {s}.<|im_end|>\n<|im_start|>user\n", .{norm_eff}) catch unreachable;
                n_prompt += qtok.encode_into(hdr, true, &scratch, prompt_ids[n_prompt..]);

                var ii_img: usize = 0;
                while (ii_img < image_path_count) : (ii_img += 1) {
                    const enc_im = qvis_ptr.?.encode_image_source(image_paths[ii_img], 0) orelse {
                        tiger.print_stderr("[qwen4] Failed to decode/encode --image {s}\n", .{image_paths[ii_img]});
                        std.process.exit(1);
                    };
                    cli_images[cli_img_count] = enc_im;
                    cli_spans[cli_img_count] = .{
                        .grid_t = enc_im.grid_t,
                        .grid_h = enc_im.grid_h,
                        .grid_w = enc_im.grid_w,
                        .n_merged = enc_im.n_merged,
                        .content_hash = enc_im.content_hash,
                        .embeds_f32 = enc_im.embeds_f32,
                    };
                    cli_img_count += 1;

                    prompt_ids[n_prompt] = qwen4_constants.vision_start_token_id;
                    n_prompt += 1;
                    var kp: u32 = 0;
                    while (kp < enc_im.n_merged) : (kp += 1) {
                        prompt_ids[n_prompt] = qwen4_constants.image_pad_token_id;
                        n_prompt += 1;
                    }
                    prompt_ids[n_prompt] = qwen4_constants.vision_end_token_id;
                    n_prompt += 1;
                }
                n_prompt += qtok.encode_into(prompt_text, false, &scratch, prompt_ids[n_prompt..]);
                const tail = if (std.mem.eql(u8, norm_eff, "off"))
                    "<|im_end|>\n<|im_start|>assistant\n<think></think>"
                else
                    "<|im_end|>\n<|im_start|>assistant\n<think>";
                n_prompt += qtok.encode_into(tail, true, &scratch, prompt_ids[n_prompt..]);
            } else {
                var tmpl_buf: [65536]u8 = undefined;
                var writer = tiger.ByteWriter.init(&tmpl_buf);
                qwen4_tokenizer.Qwen4Tokenizer.render_single_user_prompt(&writer, prompt_text, effort);
                n_prompt = qtok.encode_into(writer.slice(), true, &scratch, prompt_ids);
            }
            tiger.assert(n_prompt > 0);
            tiger.print_stdout("[qwen4 prompt] len={d} images={d} ids:", .{ n_prompt, cli_img_count });
            for (prompt_ids[0..@min(n_prompt, 32)]) |id| tiger.print_stdout(" {d}", .{id});
            tiger.print_stdout("\n", .{});

            if (std.mem.eql(u8, subcmd, "dflashcheck")) {
                qeng.probe_dflash_taps(prompt_ids[0..n_prompt]);
                return;
            }
            if (std.mem.eql(u8, subcmd, "sccheck")) {
                qeng.sc_check(prompt_ids[0..n_prompt]);
                return;
            }
            if (std.mem.eql(u8, subcmd, "profile")) {
                qeng.profile_stages(prompt_ids[0..n_prompt]);
                return;
            }

            const out_buf = tiger.alloc_host_zeroed(i32, @max(max_tokens, 64));
            defer tiger.free_host_slice(i32, out_buf);

            if (std.mem.eql(u8, subcmd, "generate")) {
                tiger.print_stdout("\n--- Output ---\n", .{});
                const mm_cli: qwen4_engine.MultimodalInput = .{ .images = cli_spans[0..cli_img_count] };
                const st = qeng.generate_multimodal(prompt_ids[0..n_prompt], 0, mm_cli, max_tokens, mtp, out_buf, qwen4_stream_print_cb, @ptrCast(&qtok));
                const dec_toks: f64 = @floatFromInt(if (st.generated_tokens > 0) st.generated_tokens - 1 else 0);
                const tps: f64 = if (st.decode_ms > 0.0) (dec_toks * 1000.0 / st.decode_ms) else 0.0;
                const total_e = qw.experts.total_hits + qw.experts.total_misses;
                const hit_pct: f64 = if (total_e > 0) (100.0 * @as(f64, @floatFromInt(qw.experts.total_hits)) / @as(f64, @floatFromInt(total_e))) else 100.0;
                const acc_pct: f64 = if (st.total_drafts > 0) (100.0 * @as(f64, @floatFromInt(st.total_accepted)) / @as(f64, @floatFromInt(st.total_drafts))) else 0.0;
                const al: f64 = if (st.spec_steps > 0) (dec_toks / @as(f64, @floatFromInt(st.spec_steps))) else 1.0;
                tiger.print_stdout(
                    "\n--- Stats ---\n[qwen4 gen] prompt={d} gen={d} prefill={d:.2}ms ({d:.1} tok/s) decode={d:.2}ms speed={d:.2} tok/s | dflash2 AL={d:.2} acc={d:.1}% lookup={d}/{d} | LRU hit={d:.1}% (promos={d})\n",
                    .{
                        st.prompt_tokens,
                        st.generated_tokens,
                        st.prefill_ms,
                        @as(f64, @floatFromInt(st.prompt_tokens)) * 1000.0 / @max(st.prefill_ms, 0.01),
                        st.decode_ms,
                        tps,
                        al,
                        acc_pct,
                        st.lookup_steps,
                        st.spec_steps,
                        hit_pct,
                        qw.experts.total_promotions,
                    },
                );
                qeng.spec_stats.print();
                return;
            }

            // bench: 1 warmup + N runs median (shows warm LRU expert cache hit rate!)
            _ = qeng.generate(prompt_ids[0..n_prompt], @min(64, max_tokens), mtp, out_buf, null, null);
            qeng.spec_stats.reset();
            var speeds: [64]f64 = undefined;
            const n_runs: usize = @min(@max(runs, 1), 64);
            var r: usize = 0;
            while (r < n_runs) : (r += 1) {
                qeng.invalidate_prefix_cache();
                qw.experts.total_hits = 0;
                qw.experts.total_misses = 0;
                qw.experts.total_promotions = 0;
                const st = qeng.generate(prompt_ids[0..n_prompt], max_tokens, mtp, out_buf, null, null);
                const dec_toks: f64 = @floatFromInt(if (st.generated_tokens > 0) st.generated_tokens - 1 else 0);
                const tps: f64 = if (st.decode_ms > 0.0) (dec_toks * 1000.0 / st.decode_ms) else 0.0;
                const total_e = qw.experts.total_hits + qw.experts.total_misses;
                const hit_pct: f64 = if (total_e > 0) (100.0 * @as(f64, @floatFromInt(qw.experts.total_hits)) / @as(f64, @floatFromInt(total_e))) else 100.0;
                const acc_pct: f64 = if (st.total_drafts > 0) (100.0 * @as(f64, @floatFromInt(st.total_accepted)) / @as(f64, @floatFromInt(st.total_drafts))) else 0.0;
                const al: f64 = if (st.spec_steps > 0) (dec_toks / @as(f64, @floatFromInt(st.spec_steps))) else 1.0;
                speeds[r] = tps;
                tiger.print_stdout("  run {d}: gen={d} prefill={d:.2}ms decode={d:.2}ms -> {d:.2} tok/s | AL={d:.2} acc={d:.1}% lookup={d}/{d} | LRU hit={d:.1}% (promos={d})\n", .{
                    r + 1, st.generated_tokens, st.prefill_ms, st.decode_ms, tps, al, acc_pct, st.lookup_steps, st.spec_steps, hit_pct, qw.experts.total_promotions,
                });
            }
            var ii: usize = 1;
            while (ii < n_runs) : (ii += 1) {
                const k = speeds[ii];
                var jj = ii;
                while (jj > 0 and speeds[jj - 1] > k) : (jj -= 1) speeds[jj] = speeds[jj - 1];
                speeds[jj] = k;
            }
            tiger.print_stdout("[qwen4 bench] MEDIAN decode (mtp={d}): {d:.2} tok/s\n", .{ mtp, speeds[n_runs / 2] });
            qeng.spec_stats.print();
            return;
        }

        if (is_score) {
            if (score_tokens_path.len == 0 or score_out_path.len == 0) {
                tiger.print_stderr("Usage: squid7800xt score <model_dir> --tokens in.i32 --out out.bin [--window 1024 --topk 20 --ctx N]\n", .{});
                std.process.exit(2);
            }
            mtp = 0; // scoring never uses the DSpark head; skip loading it
            ctx_len = @max(ctx_len, score_window + 64);
        }

        var tok: tokenizer_mod.Tokenizer = .{};
        tiger.assert(tok.load(model_dir));
        defer tok.deinit();

        var ctx: vk.Context = .{};
        ctx.init();
        defer ctx.deinit();

        var w: weights_mod.ModelWeights = .{};
        const mtp_info = weights_mod.probe_mtp_files(model_dir, mtp > 0, draft_vocab);
        w.expert_hi_count = @min(
            expert_tier orelse engine_mod.Engine.plan_expert_tier(&ctx, ctx_len, mtp_info.has_mtp, mtp_info.has_mtp and !mtp_info.has_draft_vocab_file, kv_format),
            constants.expert_count - 1,
        );
        tiger.assert(w.load(&ctx, model_dir, mtp > 0, draft_vocab));
        defer w.deinit();

        var eng: engine_mod.Engine = .{};
        eng.init(&ctx, &w, ctx_len, kv_format);
        eng.spec_threshold = spec_threshold;
        eng.debug_mtp = debug_mtp;
        eng.sample_params = .{ .temperature = temperature, .seed = seed };
        eng.prefix_cache.enabled = !no_prefix_cache;
        defer eng.deinit();

        if (std.mem.eql(u8, subcmd, "serve")) {
            server_mod.run(&eng, &tok, .{
                .host = host,
                .port = port,
                .model_name = model_name,
                .api_key = api_key,
                .default_effort = effort,
                .default_mtp = mtp,
                .default_temperature = temperature,
                .context_tokens_max = ctx_len,
            });
            return;
        }

        if (std.mem.eql(u8, subcmd, "longctx")) {
            eng.bench_longctx();
            return;
        }
        if (std.mem.eql(u8, subcmd, "attncheck")) {
            eng.check_attention();
            return;
        }
        if (is_score) {
            score_mod.run(&eng, &tok, .{
                .tokens_path = score_tokens_path,
                .out_path = score_out_path,
                .window = score_window,
                .top_k = score_top_k,
            });
            return;
        }

        var scratch = tokenizer_mod.TokenizerScratch.init();
        defer scratch.deinit();

        var tmpl_buf: [65536]u8 = undefined;
        var writer = tiger.ByteWriter.init(&tmpl_buf);
        tokenizer_mod.Tokenizer.render_single_user_prompt(&writer, prompt_text, effort);

        const prompt_ids = tiger.alloc_host_zeroed(i32, 32768);
        defer tiger.free_host_slice(i32, prompt_ids);
        const n_prompt = tok.encode_into(writer.slice(), true, &scratch, prompt_ids);
        tiger.assert(n_prompt > 0);
        tiger.print_stdout("[prompt] len={d} ids:", .{n_prompt});
        for (prompt_ids[0..@min(n_prompt, 32)]) |id| tiger.print_stdout(" {d}", .{id});
        tiger.print_stdout("\n", .{});

        if (std.mem.eql(u8, subcmd, "profile")) {
            eng.profile_stages(prompt_ids[0..n_prompt]);
            return;
        }

        const out_buf = tiger.alloc_host_zeroed(i32, @max(max_tokens, 64));
        defer tiger.free_host_slice(i32, out_buf);

        if (std.mem.eql(u8, subcmd, "generate")) {
            tiger.print_stdout("\n--- Output ---\n", .{});
            const st = eng.generate(prompt_ids[0..n_prompt], max_tokens, mtp, out_buf, stream_print_cb, @ptrCast(&tok));
            const dec_toks: f64 = @floatFromInt(if (st.generated_tokens > 0) st.generated_tokens - 1 else 0);
            const tps: f64 = if (st.decode_ms > 0.0) (dec_toks * 1000.0 / st.decode_ms) else 0.0;
            const acc_pct: f64 = if (st.total_drafts > 0) (100.0 * @as(f64, @floatFromInt(st.total_accepted)) / @as(f64, @floatFromInt(st.total_drafts))) else 0.0;
            const dl: f64 = if (st.spec_steps > 0) (dec_toks / @as(f64, @floatFromInt(st.spec_steps))) else 1.0;
            tiger.print_stdout(
                "\n--- Stats ---\n[gen] prompt={d} gen={d} prefill={d:.2}ms ({d:.1} tok/s) decode={d:.2}ms speed={d:.2} tok/s | mtp={d} acc={d:.1}% dl={d:.2} lookup={d}/{d}\n",
                .{
                    st.prompt_tokens,
                    st.generated_tokens,
                    st.prefill_ms,
                    @as(f64, @floatFromInt(st.prompt_tokens)) * 1000.0 / @max(st.prefill_ms, 0.01),
                    st.decode_ms,
                    tps,
                    mtp,
                    acc_pct,
                    dl,
                    st.lookup_steps,
                    st.spec_steps,
                },
            );
            return;
        }

        // bench: 1 warmup + N runs median
        _ = eng.generate(prompt_ids[0..n_prompt], @min(32, max_tokens), mtp, out_buf, null, null);
        var speeds: [64]f64 = undefined;
        const n_runs: usize = @min(@max(runs, 1), 64);
        var r: usize = 0;
        while (r < n_runs) : (r += 1) {
            const st = eng.generate(prompt_ids[0..n_prompt], max_tokens, mtp, out_buf, null, null);
            const dec_toks: f64 = @floatFromInt(if (st.generated_tokens > 0) st.generated_tokens - 1 else 0);
            const tps: f64 = if (st.decode_ms > 0.0) (dec_toks * 1000.0 / st.decode_ms) else 0.0;
            const acc_pct: f64 = if (st.total_drafts > 0) (100.0 * @as(f64, @floatFromInt(st.total_accepted)) / @as(f64, @floatFromInt(st.total_drafts))) else 0.0;
            const dl: f64 = if (st.spec_steps > 0) (dec_toks / @as(f64, @floatFromInt(st.spec_steps))) else 1.0;
            speeds[r] = tps;
            tiger.print_stdout("  run {d}: gen={d} prefill={d:.2}ms (cached={d}) decode={d:.2}ms -> {d:.2} tok/s (acc={d:.1}% dl={d:.2} lookup={d}/{d})\n", .{
                r + 1, st.generated_tokens, st.prefill_ms, st.cached_tokens, st.decode_ms, tps, acc_pct, dl, st.lookup_steps, st.spec_steps,
            });
        }
        var i: usize = 1;
        while (i < n_runs) : (i += 1) {
            const k = speeds[i];
            var j = i;
            while (j > 0 and speeds[j - 1] > k) : (j -= 1) speeds[j] = speeds[j - 1];
            speeds[j] = k;
        }
        tiger.print_stdout("[bench] MEDIAN decode (mtp={d}): {d:.2} tok/s\n", .{ mtp, speeds[n_runs / 2] });
        return;
    }

    tiger.print_stderr("Usage: squid7800xt <ceilings|pack|load|generate|bench|profile|longctx|attncheck|dflashcheck|score|serve> [model_dir] [--prompt ... --max-tokens N --ctx N --mtp N --host H --port P --expert-tier auto|N --no-cache --save-cache]\n", .{});
}

fn is_swift_model_dir(path: []const u8) bool {
    const needle = "swift";
    if (path.len < needle.len) return false;
    var i: usize = 0;
    while (i + needle.len <= path.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(path[i .. i + needle.len], needle)) return true;
    }
    return false;
}

test {
    _ = tiger;
    _ = tokenizer_mod;
    _ = @import("http_common.zig");
    _ = qwen4_server;
    _ = qwen4_weights;
    _ = server_mod;
}
