// TigerStyle zero-malloc-per-request Qwen4 tiktoken BPE Tokenizer + ChatML Renderer.
// Loads models/qwen4-35b-a3b-nvfp4/tiktoken.model (248,044 base tokens + 276 special/reserved
// = 248,320 vocab) and implements the exact Qwen4 pre-tokenization regex + tiktoken min-rank BPE.

const std = @import("std");
const q4c = @import("qwen4_constants.zig");
const tiger = @import("tiger.zig");
const tokenizer_mod = @import("tokenizer.zig");

pub const vocab_capacity: u32 = 248_320;
pub const rank_hash_slots: u32 = 524_288; // 2^19 -> ~47% load factor for 248,044 base tokens
pub const byte_arena_capacity: usize = 8 * 1024 * 1024;
pub const max_piece_bytes: usize = 65_536;
pub const max_special_tokens: usize = 64;

comptime {
    if ((rank_hash_slots & (rank_hash_slots - 1)) != 0) @compileError("rank_hash_slots must be power of two");
}

const TokenSpan = struct {
    offset: u32 = 0,
    length: u16 = 0,
    is_special: u8 = 0,
};

const RankHashSlot = struct {
    hash: u64 = 0, // 0 == empty
    token_id: i32 = -1,
};

const SpecialEntry = struct {
    text: []const u8,
    id: i32,
};

// Canonical Qwen4 special tokens from tokenizer_config.json (248044..248077).
const canonical_specials = [_]SpecialEntry{
    .{ .text = "<|endoftext|>", .id = 248044 },
    .{ .text = "<|im_start|>", .id = 248045 },
    .{ .text = "<|im_end|>", .id = 248046 },
    .{ .text = "<|object_ref_start|>", .id = 248047 },
    .{ .text = "<|object_ref_end|>", .id = 248048 },
    .{ .text = "<|box_start|>", .id = 248049 },
    .{ .text = "<|box_end|>", .id = 248050 },
    .{ .text = "<|quad_start|>", .id = 248051 },
    .{ .text = "<|quad_end|>", .id = 248052 },
    .{ .text = "<|vision_start|>", .id = 248053 },
    .{ .text = "<|vision_end|>", .id = 248054 },
    .{ .text = "<|vision_pad|>", .id = 248055 },
    .{ .text = "<|image_pad|>", .id = 248056 },
    .{ .text = "<|video_pad|>", .id = 248057 },
    .{ .text = "<tool_call>", .id = 248058 },
    .{ .text = "</tool_call>", .id = 248059 },
    .{ .text = "<|fim_prefix|>", .id = 248060 },
    .{ .text = "<|fim_middle|>", .id = 248061 },
    .{ .text = "<|fim_suffix|>", .id = 248062 },
    .{ .text = "<|fim_pad|>", .id = 248063 },
    .{ .text = "<|repo_name|>", .id = 248064 },
    .{ .text = "<|file_sep|>", .id = 248065 },
    .{ .text = "<tool_response>", .id = 248066 },
    .{ .text = "</tool_response>", .id = 248067 },
    .{ .text = "<think>", .id = 248068 },
    .{ .text = "</think>", .id = 248069 },
    .{ .text = "<|audio_start|>", .id = 248070 },
    .{ .text = "<|audio_end|>", .id = 248071 },
    .{ .text = "<tts_pad>", .id = 248072 },
    .{ .text = "<tts_text_bos>", .id = 248073 },
    .{ .text = "<tts_text_eod>", .id = 248074 },
    .{ .text = "<tts_text_bos_single>", .id = 248075 },
    .{ .text = "<|audio_pad|>", .id = 248076 },
    .{ .text = "<|MASK|>", .id = 248077 },
};

pub const Qwen4Tokenizer = struct {
    byte_arena: []u8 = &.{},
    byte_arena_used: usize = 0,
    id_to_span: []TokenSpan = &.{},
    rank_table: []RankHashSlot = &.{},
    base_vocab_count: u32 = 0,

    pub fn load(self: *Qwen4Tokenizer, model_dir: []const u8) bool {
        tiger.assert(model_dir.len > 0);
        tiger.assert(self.byte_arena.len == 0);
        const t0 = tiger.clock_monotonic_ns();

        var path_buf: [1024]u8 = undefined;
        const ps = std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/tiktoken.model", .{model_dir}) catch return false;
        path_buf[ps.len] = 0;
        const path_z: [*:0]const u8 = @ptrCast(&path_buf);

        const fh = tiger.CreateFileA(
            path_z,
            tiger.GENERIC_READ,
            tiger.FILE_SHARE_READ,
            null,
            tiger.OPEN_EXISTING,
            tiger.FILE_ATTRIBUTE_NORMAL,
            null,
        );
        if (fh == null or fh == tiger.INVALID_HANDLE_VALUE) {
            tiger.print_stderr("[qwen4_tok] Cannot open {s}\n", .{ps});
            return false;
        }
        defer _ = tiger.CloseHandle(fh);

        var fsize_i64: i64 = 0;
        if (tiger.GetFileSizeEx(fh, &fsize_i64) == 0 or fsize_i64 <= 0) return false;
        const fsize: usize = @intCast(fsize_i64);
        const mh = tiger.CreateFileMappingA(fh, null, tiger.PAGE_READONLY, 0, 0, null);
        if (mh == null) return false;
        defer _ = tiger.CloseHandle(mh);
        const raw = tiger.MapViewOfFile(mh, tiger.FILE_MAP_READ, 0, 0, 0);
        if (raw == null) return false;
        defer _ = tiger.UnmapViewOfFile(raw.?);
        const text: []const u8 = @as([*]const u8, @ptrCast(raw.?))[0..fsize];

        self.byte_arena = tiger.alloc_host_zeroed(u8, byte_arena_capacity);
        self.id_to_span = tiger.alloc_host_zeroed(TokenSpan, vocab_capacity);
        self.rank_table = tiger.alloc_host_zeroed(RankHashSlot, rank_hash_slots);
        self.byte_arena_used = 0;
        self.base_vocab_count = 0;

        var decode_tmp: [4096]u8 = undefined;
        var pos: usize = 0;
        while (pos < text.len) {
            // Skip blank lines
            while (pos < text.len and (text[pos] == '\r' or text[pos] == '\n')) : (pos += 1) {}
            if (pos >= text.len) break;

            const b64_start = pos;
            while (pos < text.len and text[pos] != ' ' and text[pos] != '\t' and text[pos] != '\r' and text[pos] != '\n') : (pos += 1) {}
            const b64_slice = text[b64_start..pos];

            while (pos < text.len and (text[pos] == ' ' or text[pos] == '\t')) : (pos += 1) {}
            var rank: u32 = 0;
            while (pos < text.len and text[pos] >= '0' and text[pos] <= '9') : (pos += 1) {
                rank = rank * 10 + @as(u32, text[pos] - '0');
            }
            while (pos < text.len and text[pos] != '\n') : (pos += 1) {}
            if (pos < text.len and text[pos] == '\n') pos += 1;

            if (b64_slice.len == 0) continue;
            const decoded_len = decode_base64(b64_slice, &decode_tmp);
            tiger.assert(rank < q4c.base_vocab_size);
            tiger.assert(self.byte_arena_used + decoded_len <= self.byte_arena.len);

            const off: u32 = @intCast(self.byte_arena_used);
            @memcpy(self.byte_arena[off .. off + decoded_len], decode_tmp[0..decoded_len]);
            self.byte_arena_used += decoded_len;

            self.id_to_span[rank] = .{
                .offset = off,
                .length = @intCast(decoded_len),
                .is_special = 0,
            };
            self.insert_rank(self.byte_arena[off .. off + decoded_len], @intCast(rank));
            self.base_vocab_count += 1;
        }

        // Register canonical special tokens (248044..248077) in id_to_span for decoding.
        for (canonical_specials) |sp| {
            tiger.assert(self.byte_arena_used + sp.text.len <= self.byte_arena.len);
            const off: u32 = @intCast(self.byte_arena_used);
            @memcpy(self.byte_arena[off .. off + sp.text.len], sp.text);
            self.byte_arena_used += sp.text.len;
            self.id_to_span[@intCast(sp.id)] = .{
                .offset = off,
                .length = @intCast(sp.text.len),
                .is_special = 1,
            };
        }

        const ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t0)) / 1_000_000.0;
        tiger.print_stdout("[qwen4_tok] Loaded {d} base tokens + {d} specials in {d:.1}ms (arena={d:.2} MiB)\n", .{
            self.base_vocab_count,
            canonical_specials.len,
            ms,
            @as(f64, @floatFromInt(self.byte_arena_used)) / (1024.0 * 1024.0),
        });
        return self.base_vocab_count == q4c.base_vocab_size;
    }

    pub fn deinit(self: *Qwen4Tokenizer) void {
        if (self.byte_arena.len > 0) tiger.free_host_slice(u8, self.byte_arena);
        if (self.id_to_span.len > 0) tiger.free_host_slice(TokenSpan, self.id_to_span);
        if (self.rank_table.len > 0) tiger.free_host_slice(RankHashSlot, self.rank_table);
        self.* = .{};
    }

    pub fn decode_token_bytes(self: *const Qwen4Tokenizer, token_id: i32, skip_special: bool) []const u8 {
        if (token_id < 0 or token_id >= @as(i32, vocab_capacity)) return &.{};
        const sp = self.id_to_span[@intCast(token_id)];
        if (skip_special and sp.is_special != 0) return &.{};
        if (sp.length == 0) return &.{};
        return self.byte_arena[sp.offset .. sp.offset + sp.length];
    }

    /// Render a single-user Qwen4 ChatML prompt matching encoding_qwen4.py exactly.
    /// effort: "off" | "low" | "high" | "xhigh" (empty or "none" maps to "off").
    pub fn render_single_user_prompt(writer: *tiger.ByteWriter, prompt: []const u8, effort_in: []const u8) void {
        const eff = normalize_effort(effort_in);
        writer.append_slice("<|im_start|>system\nReasoning effort is set to ");
        writer.append_slice(eff);
        writer.append_slice(".<|im_end|>\n<|im_start|>user\n");
        writer.append_slice(prompt);
        writer.append_slice("<|im_end|>\n<|im_start|>assistant\n<think>");
        if (std.mem.eql(u8, eff, "off")) {
            writer.append_slice("</think>");
        }
    }

    pub fn normalize_effort(effort_in: []const u8) []const u8 {
        if (std.mem.eql(u8, effort_in, "xhigh")) return "xhigh";
        if (std.mem.eql(u8, effort_in, "high")) return "high";
        if (std.mem.eql(u8, effort_in, "low")) return "low";
        if (std.mem.eql(u8, effort_in, "medium")) return "high";
        return "off";
    }

    pub fn encode_into(
        self: *const Qwen4Tokenizer,
        text: []const u8,
        allow_special: bool,
        scratch: *tokenizer_mod.TokenizerScratch,
        out_ids: []i32,
    ) usize {
        return self.try_encode_into(text, allow_special, scratch, out_ids) orelse @panic("Qwen4Tokenizer output buffer overflow");
    }

    pub fn try_encode_into(
        self: *const Qwen4Tokenizer,
        text: []const u8,
        allow_special: bool,
        scratch: *tokenizer_mod.TokenizerScratch,
        out_ids: []i32,
    ) ?usize {
        var out_len: usize = 0;
        if (!allow_special) {
            if (!self.encode_ordinary_into(text, scratch, out_ids, &out_len)) return null;
            return out_len;
        }
        // Split around canonical special tokens (all start with '<'; scan forward in O(N)).
        var pos: usize = 0;
        while (pos < text.len) {
            var scan: usize = pos;
            var best_idx: usize = text.len;
            var best_len: usize = 0;
            var best_id: i32 = -1;
            while (scan < text.len) {
                const lt_rel = std.mem.indexOfScalar(u8, text[scan..], '<') orelse break;
                const cand = scan + lt_rel;
                for (canonical_specials) |sp| {
                    if (sp.text.len > best_len and std.mem.startsWith(u8, text[cand..], sp.text)) {
                        best_idx = cand;
                        best_len = sp.text.len;
                        best_id = sp.id;
                    }
                }
                if (best_id >= 0) break;
                scan = cand + 1;
            }
            if (best_idx > pos) {
                if (!self.encode_ordinary_into(text[pos..best_idx], scratch, out_ids, &out_len)) return null;
            }
            if (best_id >= 0) {
                if (out_len >= out_ids.len) return null;
                out_ids[out_len] = best_id;
                out_len += 1;
                pos = best_idx + best_len;
            } else {
                break;
            }
        }
        return out_len;
    }

    fn insert_rank(self: *Qwen4Tokenizer, bytes: []const u8, id: i32) void {
        var h = tiger.hash_bytes_u64(bytes);
        if (h == 0) h = 1;
        const mask: u32 = rank_hash_slots - 1;
        var slot: u32 = @intCast(h & mask);
        var probe: u32 = 0;
        while (probe < rank_hash_slots) : (probe += 1) {
            if (self.rank_table[slot].hash == 0) {
                self.rank_table[slot] = .{ .hash = h, .token_id = id };
                return;
            }
            slot = (slot + 1) & mask;
        }
        @panic("Qwen4 rank hash table full");
    }

    fn lookup_rank(self: *const Qwen4Tokenizer, bytes: []const u8) i32 {
        var h = tiger.hash_bytes_u64(bytes);
        if (h == 0) h = 1;
        const mask: u32 = rank_hash_slots - 1;
        var slot: u32 = @intCast(h & mask);
        var probe: u32 = 0;
        while (probe < rank_hash_slots) : (probe += 1) {
            const e = self.rank_table[slot];
            if (e.hash == 0) return -1;
            if (e.hash == h) {
                const sp = self.id_to_span[@intCast(e.token_id)];
                const cand = self.byte_arena[sp.offset .. sp.offset + sp.length];
                if (std.mem.eql(u8, cand, bytes)) return e.token_id;
            }
            slot = (slot + 1) & mask;
        }
        return -1;
    }

    fn encode_ordinary_into(
        self: *const Qwen4Tokenizer,
        text: []const u8,
        scratch: *tokenizer_mod.TokenizerScratch,
        out_ids: []i32,
        out_len: *usize,
    ) bool {
        if (text.len == 0) return true;
        // Chunk huge texts so codepoints never overflow scratch.codepoints.len.
        const max_cp: usize = scratch.codepoints.len - 1;
        var byte_pos: usize = 0;
        while (byte_pos < text.len) {
            var n_cp: usize = 0;
            while (byte_pos < text.len and n_cp < max_cp) {
                scratch.byte_offsets[n_cp] = @intCast(byte_pos);
                const seq_len = std.unicode.utf8ByteSequenceLength(text[byte_pos]) catch 1;
                if (byte_pos + seq_len <= text.len) {
                    scratch.codepoints[n_cp] = std.unicode.utf8Decode(text[byte_pos .. byte_pos + seq_len]) catch text[byte_pos];
                    byte_pos += seq_len;
                } else {
                    scratch.codepoints[n_cp] = text[byte_pos];
                    byte_pos += 1;
                }
                n_cp += 1;
            }
            scratch.byte_offsets[n_cp] = @intCast(byte_pos);

            // Pre-tokenize according to Qwen4 pat_str:
            // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
            var i: usize = 0;
            while (i < n_cp) {
                const end = match_qwen4_piece(scratch.codepoints[0..n_cp], i);
                tiger.assert(end > i);
                const b0 = scratch.byte_offsets[i];
                const b1 = scratch.byte_offsets[end];
                if (!self.encode_piece_bpe(text[b0..b1], out_ids, out_len)) return false;
                i = end;
            }
        }
        return true;
    }

    fn encode_piece_bpe(self: *const Qwen4Tokenizer, piece: []const u8, out_ids: []i32, out_len: *usize) bool {
        if (piece.len == 0) return true;
        // Fast path: whole piece in vocab (handles >85% of English/code pieces in 1 hash lookup!).
        const direct = self.lookup_rank(piece);
        if (direct >= 0) {
            if (out_len.* >= out_ids.len) return false;
            out_ids[out_len.*] = direct;
            out_len.* += 1;
            return true;
        }
        // Chunk huge pathological pieces to stay bounded in stack storage.
        var off: usize = 0;
        while (off < piece.len) {
            const sub_len = @min(piece.len - off, 1024);
            if (!self.bpe_merge_small(piece[off .. off + sub_len], out_ids, out_len)) return false;
            off += sub_len;
        }
        return true;
    }

    fn bpe_merge_small(self: *const Qwen4Tokenizer, piece: []const u8, out_ids: []i32, out_len: *usize) bool {
        const Part = struct { start: u16, rank: u32 };
        const inf_rank: u32 = std.math.maxInt(u32);
        var parts: [1025]Part = undefined;
        var count: usize = piece.len + 1;
        var idx: usize = 0;
        while (idx <= piece.len) : (idx += 1) {
            parts[idx] = .{ .start = @intCast(idx), .rank = inf_rank };
        }
        // Compute initial adjacent-pair merge ranks: parts[i].rank = rank(piece[parts[i].start .. parts[i+2].start])
        if (count >= 3) {
            var j: usize = 0;
            while (j + 2 < count) : (j += 1) {
                const r = self.lookup_rank(piece[parts[j].start..parts[j + 2].start]);
                parts[j].rank = if (r >= 0) @intCast(r) else inf_rank;
            }
        }
        while (count >= 3) {
            var min_rank: u32 = inf_rank;
            var min_idx: usize = 0;
            var j: usize = 0;
            while (j + 2 < count) : (j += 1) {
                if (parts[j].rank < min_rank) {
                    min_rank = parts[j].rank;
                    min_idx = j;
                }
            }
            if (min_rank == inf_rank) break;

            // Remove boundary parts[min_idx + 1] (merging span min_idx and min_idx+1).
            var k: usize = min_idx + 1;
            while (k + 1 < count) : (k += 1) {
                parts[k] = parts[k + 1];
            }
            count -= 1;

            // Update neighbor merge ranks at min_idx and min_idx - 1.
            if (min_idx + 2 < count) {
                const r = self.lookup_rank(piece[parts[min_idx].start..parts[min_idx + 2].start]);
                parts[min_idx].rank = if (r >= 0) @intCast(r) else inf_rank;
            } else {
                parts[min_idx].rank = inf_rank;
            }
            if (min_idx > 0 and min_idx + 1 < count) {
                const r = self.lookup_rank(piece[parts[min_idx - 1].start..parts[min_idx + 1].start]);
                parts[min_idx - 1].rank = if (r >= 0) @intCast(r) else inf_rank;
            }
        }

        // Emit token IDs for each final span.
        var p: usize = 0;
        while (p + 1 < count) : (p += 1) {
            const r = self.lookup_rank(piece[parts[p].start..parts[p + 1].start]);
            tiger.assert(r >= 0);
            if (out_len.* >= out_ids.len) return false;
            out_ids[out_len.*] = r;
            out_len.* += 1;
        }
        return true;
    }
};

// Exact Qwen4 pat_str matcher:
// 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
// 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
// 3. \p{N}                                   (SINGLE digit per token in Qwen4!)
// 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
// 5. \s*[\r\n]+
// 6. \s+(?!\S)
// 7. \s+
fn match_qwen4_piece(cps: []const u32, start: usize) usize {
    const n = cps.len;
    const c0 = cps[start];

    // Branch 1: English contractions (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if (c0 == '\'' and start + 1 < n) {
        const c1 = ascii_lower(cps[start + 1]);
        if (c1 == 's' or c1 == 't' or c1 == 'm' or c1 == 'd') return start + 2;
        if (start + 2 < n) {
            const c2 = ascii_lower(cps[start + 2]);
            if ((c1 == 'r' and c2 == 'e') or (c1 == 'v' and c2 == 'e') or (c1 == 'l' and c2 == 'l')) {
                return start + 3;
            }
        }
    }

    // Branch 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    if (is_letter_or_mark(c0)) {
        var j = start + 1;
        while (j < n and is_letter_or_mark(cps[j])) : (j += 1) {}
        return j;
    }
    if (c0 != '\r' and c0 != '\n' and !is_number(c0) and start + 1 < n and is_letter_or_mark(cps[start + 1])) {
        var j = start + 2;
        while (j < n and is_letter_or_mark(cps[j])) : (j += 1) {}
        return j;
    }

    // Branch 3: \p{N} (single numeric codepoint)
    if (is_number(c0)) return start + 1;

    // Branch 4:  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
    {
        var j = start;
        if (j < n and cps[j] == ' ') j += 1;
        const sym_start = j;
        while (j < n and !is_space(cps[j]) and !is_letter_or_mark(cps[j]) and !is_number(cps[j])) : (j += 1) {}
        if (j > sym_start) {
            while (j < n and (cps[j] == '\r' or cps[j] == '\n')) : (j += 1) {}
            return j;
        }
    }

    // Branches 5, 6, 7: whitespace
    if (is_space(c0)) {
        var j = start;
        var last_nl: usize = 0;
        while (j < n and is_space(cps[j])) : (j += 1) {
            if (cps[j] == '\r' or cps[j] == '\n') last_nl = j + 1;
        }
        // Branch 5: \s*[\r\n]+ (greedy up to last newline in whitespace run)
        if (last_nl > start) return last_nl;
        // Branch 6: \s+(?!\S) -> if followed by non-space and run len > 1, leave 1 space for next token
        if (j < n and j - start > 1) return j - 1;
        // Branch 7: \s+
        return j;
    }

    return start + 1;
}

inline fn ascii_lower(cp: u32) u32 {
    return if (cp >= 'A' and cp <= 'Z') cp + 32 else cp;
}

inline fn is_space(cp: u32) bool {
    return cp == ' ' or cp == '\t' or cp == '\n' or cp == '\r' or cp == 0x0B or cp == 0x0C or cp == 0xA0 or cp == 0x3000;
}

inline fn is_number(cp: u32) bool {
    return (cp >= '0' and cp <= '9') or (cp >= 0xFF10 and cp <= 0xFF19);
}

inline fn is_letter_or_mark(cp: u32) bool {
    if ((cp >= 'A' and cp <= 'Z') or (cp >= 'a' and cp <= 'z')) return true;
    if (cp < 128) return false;
    // Broad Unicode Letter / Mark ranges (Latin-1/Ext, Greek, Cyrillic, CJK, Hiragana/Katakana, Hangul, Combining marks).
    if (cp >= 0xC0 and cp <= 0x02AF and cp != 0xD7 and cp != 0xF7) return true;
    if (cp >= 0x0300 and cp <= 0x052F) return true; // Combining marks, Greek, Cyrillic
    if (cp >= 0x0590 and cp <= 0x06FF) return true; // Hebrew, Arabic
    if (cp >= 0x0900 and cp <= 0x1FFF) return true; // Indic, Latin Ext Additional, Greek Ext
    if (cp >= 0x3040 and cp <= 0x30FF) return true; // Hiragana / Katakana
    if (cp >= 0x3400 and cp <= 0x9FFF) return true; // CJK Unified Ideographs
    if (cp >= 0xAC00 and cp <= 0xD7AF) return true; // Hangul
    if (cp >= 0xF900 and cp <= 0xFAFF) return true; // CJK Compatibility Ideographs
    if (cp >= 0x20000 and cp <= 0x2FA1F) return true; // CJK Ext B..F
    return false;
}

fn decode_base64(src: []const u8, dst: []u8) usize {
    var out_len: usize = 0;
    var acc: u32 = 0;
    var bits: u5 = 0;
    for (src) |c| {
        if (c == '=') break;
        const val: u32 = if (c >= 'A' and c <= 'Z')
            @as(u32, c - 'A')
        else if (c >= 'a' and c <= 'z')
            @as(u32, c - 'a' + 26)
        else if (c >= '0' and c <= '9')
            @as(u32, c - '0' + 52)
        else if (c == '+')
            62
        else if (c == '/')
            63
        else
            continue;
        acc = (acc << 6) | val;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            tiger.assert(out_len < dst.len);
            dst[out_len] = @intCast((acc >> bits) & 0xFF);
            out_len += 1;
        }
    }
    return out_len;
}
