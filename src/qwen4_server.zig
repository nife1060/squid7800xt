// TigerStyle OpenAI + llama.cpp Router-Mode HTTP/1.1 + SSE Server for Qwen4-35B-A3B.
// Zero dynamic allocation per request; all buffers pre-allocated once at startup.
// Supports:
//   - Dual-stack IPv4 + IPv6 ([::1] / 127.0.0.1 / wildcard), Transfer-Encoding: chunked, Expect: 100-continue
//   - Optional --api-key (Authorization: Bearer / X-API-Key), CORS OPTIONS
//   - Discovery & Router Mode: /, /health, /v1/health, /props, /v1/props, /slots, /v1/slots,
//     /v1/models, /models, /v1/models/<id>, /models/load, /models/unload
//   - Tokenizer: POST /tokenize, POST /detokenize
//   - Completions: POST /v1/chat/completions, /chat/completions, /v1/completions, /completions, /completion
//   - Official Qwen4 ChatML + Tools Protocol (encoding_qwen4.py & qwen4_detector.py):
//     anti-injection segment tokenization, reasoning_effort / enable_thinking / preserve_thinking,
//     XML <tool_call><function=...><parameter=...>...</tool_call> streaming & JSON parsing with schema-aware types,
//     multi-turn assistant tool_calls & role="tool" reordering, stop sequences, UTF-8 safe streaming,
//     and 3-slot Host-RAM + Live-GPU prefix state caching (cached_tokens + timings).

const std = @import("std");
const engine_mod = @import("engine.zig");
const q4c = @import("qwen4_constants.zig");
const q4e = @import("qwen4_engine.zig");
const q4t = @import("qwen4_tokenizer.zig");
const q4v = @import("qwen4_vision.zig");
const server_mod = @import("server.zig");
const tiger = @import("tiger.zig");
const tokenizer_mod = @import("tokenizer.zig");

const req_buf_bytes: usize = 32 * 1024 * 1024;
const chunk_buf_bytes: usize = 32 * 1024 * 1024;
const url_buf_bytes: usize = 24 * 1024 * 1024;
const response_buf_bytes: usize = 4 * 1024 * 1024;
const content_buf_bytes: usize = 2 * 1024 * 1024;
const reasoning_buf_bytes: usize = 2 * 1024 * 1024;
const tool_store_buf_bytes: usize = 1 * 1024 * 1024;
const tool_raw_buf_bytes: usize = 256 * 1024;
const scratch_str_buf_bytes: usize = 2 * 1024 * 1024;
const scratch_str2_buf_bytes: usize = 512 * 1024;
const sse_buf_bytes: usize = 1 * 1024 * 1024;
const max_prompt_tokens: usize = 131_072;
const max_tool_calls: usize = 32;
const max_stop_sequences: usize = 16;
const stop_sequence_max_bytes: usize = 128;

const ParsedToolCall = struct {
    id_hex: [16]u8 = @splat('0'),
    name_offset: usize = 0,
    name_len: usize = 0,
    args_offset: usize = 0,
    args_len: usize = 0,
};

const StopList = struct {
    buf: [max_stop_sequences][stop_sequence_max_bytes]u8 = undefined,
    lens: [max_stop_sequences]usize = @splat(0),
    count: usize = 0,
    max_len: usize = 0,

    fn add(self: *StopList, seq: []const u8) void {
        if (seq.len == 0 or seq.len > stop_sequence_max_bytes or self.count >= max_stop_sequences) return;
        @memcpy(self.buf[self.count][0..seq.len], seq);
        self.lens[self.count] = seq.len;
        if (seq.len > self.max_len) self.max_len = seq.len;
        self.count += 1;
    }

    fn find_first(self: *const StopList, haystack: []const u8) ?usize {
        var best: ?usize = null;
        var i: usize = 0;
        while (i < self.count) : (i += 1) {
            const needle = self.buf[i][0..self.lens[i]];
            if (std.mem.indexOf(u8, haystack, needle)) |idx| {
                if (best == null or idx < best.?) best = idx;
            }
        }
        return best;
    }
};

const ServerBuffers = struct {
    req_buf: []u8 = &.{},
    chunk_buf: []u8 = &.{},
    url_buf: []u8 = &.{},
    response_buf: []u8 = &.{},
    content_buf: []u8 = &.{},
    reasoning_buf: []u8 = &.{},
    tool_store_buf: []u8 = &.{},
    tool_raw_buf: []u8 = &.{},
    scratch_str_buf: []u8 = &.{},
    scratch_str2_buf: []u8 = &.{},
    sse_buf: []u8 = &.{},
    prompt_tokens: []i32 = &.{},
    tok_scratch: tokenizer_mod.TokenizerScratch,

    fn init() ServerBuffers {
        return .{
            .req_buf = tiger.alloc_host_zeroed(u8, req_buf_bytes),
            .chunk_buf = tiger.alloc_host_zeroed(u8, chunk_buf_bytes),
            .url_buf = tiger.alloc_host_zeroed(u8, url_buf_bytes),
            .response_buf = tiger.alloc_host_zeroed(u8, response_buf_bytes),
            .content_buf = tiger.alloc_host_zeroed(u8, content_buf_bytes),
            .reasoning_buf = tiger.alloc_host_zeroed(u8, reasoning_buf_bytes),
            .tool_store_buf = tiger.alloc_host_zeroed(u8, tool_store_buf_bytes),
            .tool_raw_buf = tiger.alloc_host_zeroed(u8, tool_raw_buf_bytes),
            .scratch_str_buf = tiger.alloc_host_zeroed(u8, scratch_str_buf_bytes),
            .scratch_str2_buf = tiger.alloc_host_zeroed(u8, scratch_str2_buf_bytes),
            .sse_buf = tiger.alloc_host_zeroed(u8, sse_buf_bytes),
            .prompt_tokens = tiger.alloc_host_zeroed(i32, max_prompt_tokens),
            .tok_scratch = tokenizer_mod.TokenizerScratch.init(),
        };
    }

    fn deinit(self: *ServerBuffers) void {
        tiger.free_host_slice(u8, self.req_buf);
        tiger.free_host_slice(u8, self.chunk_buf);
        tiger.free_host_slice(u8, self.url_buf);
        tiger.free_host_slice(u8, self.response_buf);
        tiger.free_host_slice(u8, self.content_buf);
        tiger.free_host_slice(u8, self.reasoning_buf);
        tiger.free_host_slice(u8, self.tool_store_buf);
        tiger.free_host_slice(u8, self.tool_raw_buf);
        tiger.free_host_slice(u8, self.scratch_str_buf);
        tiger.free_host_slice(u8, self.scratch_str2_buf);
        tiger.free_host_slice(u8, self.sse_buf);
        tiger.free_host_slice(i32, self.prompt_tokens);
        self.tok_scratch.deinit();
    }
};

// --- Qwen4 Stream Parser (UTF-8 safe, <think> split, XML <tool_call> extraction) ---

const StreamDelta = struct {
    content: []const u8 = &.{},
    reasoning: []const u8 = &.{},
};

const Qwen4StreamParser = struct {
    tok: *const q4t.Qwen4Tokenizer,
    raw_mode: bool,
    tools_json: []const u8,
    in_think: bool,
    in_tool_call: bool = false,
    content_writer: tiger.ByteWriter,
    reasoning_writer: tiger.ByteWriter,
    tool_store_writer: tiger.ByteWriter,
    tool_raw_writer: tiger.ByteWriter,
    tool_calls: [max_tool_calls]ParsedToolCall = undefined,
    tool_call_count: usize = 0,
    utf8_pending: [16]u8 = undefined,
    utf8_pending_len: usize = 0,
    prng: u64 = 0x9E3779B97F4A7C15,

    fn init(
        tok: *const q4t.Qwen4Tokenizer,
        raw_mode: bool,
        start_in_think: bool,
        tools_json: []const u8,
        buffers: *ServerBuffers,
        seed: u64,
    ) Qwen4StreamParser {
        return .{
            .tok = tok,
            .raw_mode = raw_mode,
            .tools_json = tools_json,
            .in_think = start_in_think and !raw_mode,
            .content_writer = tiger.ByteWriter.init(buffers.content_buf),
            .reasoning_writer = tiger.ByteWriter.init(buffers.reasoning_buf),
            .tool_store_writer = tiger.ByteWriter.init(buffers.tool_store_buf),
            .tool_raw_writer = tiger.ByteWriter.init(buffers.tool_raw_buf),
            .prng = seed ^ 0xA0761D6478BD642F,
        };
    }

    fn flush_pending_into_current(self: *Qwen4StreamParser) StreamDelta {
        var delta: StreamDelta = .{};
        if (self.utf8_pending_len == 0) return delta;
        const chunk = self.utf8_pending[0..self.utf8_pending_len];
        if (self.in_think and !self.raw_mode) {
            const start = self.reasoning_writer.length;
            _ = self.reasoning_writer.try_append_slice(chunk);
            delta.reasoning = self.reasoning_writer.buffer[start..self.reasoning_writer.length];
        } else {
            const start = self.content_writer.length;
            _ = self.content_writer.try_append_slice(chunk);
            delta.content = self.content_writer.buffer[start..self.content_writer.length];
        }
        self.utf8_pending_len = 0;
        return delta;
    }

    fn feed(self: *Qwen4StreamParser, tid: i32) StreamDelta {
        var delta: StreamDelta = .{};
        if (tid == q4c.eos_token_id or tid == q4c.pad_token_id) return delta;

        if (!self.raw_mode) {
            if (tid == q4c.think_open_id) {
                delta = self.flush_pending_into_current();
                self.in_think = true;
                return delta;
            }
            if (tid == q4c.think_close_id) {
                delta = self.flush_pending_into_current();
                self.in_think = false;
                return delta;
            }
            if (tid == q4c.tool_call_open_id) {
                delta = self.flush_pending_into_current();
                self.in_think = false;
                self.in_tool_call = true;
                self.tool_raw_writer.length = 0;
                return delta;
            }
            if (tid == q4c.tool_call_close_id) {
                if (self.in_tool_call) {
                    self.finalize_tool_call();
                    self.in_tool_call = false;
                }
                return delta;
            }
        }

        const bytes = self.tok.decode_token_bytes(tid, !self.raw_mode);
        if (bytes.len == 0) return delta;

        if (self.in_tool_call and !self.raw_mode) {
            _ = self.tool_raw_writer.try_append_slice(bytes);
            return delta;
        }

        // UTF-8 boundary buffering so multi-byte characters (emoji/CJK) never split across SSE chunks.
        var combined: [256]u8 = undefined;
        var comb_len: usize = 0;
        if (self.utf8_pending_len > 0) {
            @memcpy(combined[0..self.utf8_pending_len], self.utf8_pending[0..self.utf8_pending_len]);
            comb_len = self.utf8_pending_len;
            self.utf8_pending_len = 0;
        }
        const avail = combined.len - comb_len;
        const copy_len = @min(bytes.len, avail);
        @memcpy(combined[comb_len .. comb_len + copy_len], bytes[0..copy_len]);
        comb_len += copy_len;

        const valid_len = valid_utf8_prefix_len(combined[0..comb_len]);
        const rem = comb_len - valid_len;
        if (rem > 0 and rem <= self.utf8_pending.len) {
            @memcpy(self.utf8_pending[0..rem], combined[valid_len..comb_len]);
            self.utf8_pending_len = rem;
        }

        const emit = combined[0..valid_len];
        if (emit.len > 0) {
            if (self.in_think and !self.raw_mode) {
                const start = self.reasoning_writer.length;
                _ = self.reasoning_writer.try_append_slice(emit);
                delta.reasoning = self.reasoning_writer.buffer[start..self.reasoning_writer.length];
            } else {
                const start = self.content_writer.length;
                _ = self.content_writer.try_append_slice(emit);
                delta.content = self.content_writer.buffer[start..self.content_writer.length];
            }
        }
        return delta;
    }

    fn finalize_tool_call(self: *Qwen4StreamParser) void {
        if (self.tool_call_count >= max_tool_calls) return;
        const raw = self.tool_raw_writer.slice();

        // Parse Qwen4 XML tool call format:
        //   <function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>
        const fn_tag = "<function=";
        const fn_idx = std.mem.indexOf(u8, raw, fn_tag) orelse return;
        const name_start = fn_idx + fn_tag.len;
        const gt_rel = std.mem.indexOfScalar(u8, raw[name_start..], '>') orelse return;
        const fn_name = trim_ascii_ws(raw[name_start .. name_start + gt_rel]);
        if (fn_name.len == 0) return;

        const body_start = name_start + gt_rel + 1;
        const body_end = std.mem.indexOfPos(u8, raw, body_start, "</function>") orelse raw.len;
        const body = raw[body_start..body_end];

        const saved_len = self.tool_store_writer.length;
        var tc: ParsedToolCall = .{};
        fill_random_hex(&self.prng, &tc.id_hex);
        tc.name_offset = self.tool_store_writer.length;
        if (!self.tool_store_writer.try_append_slice(fn_name)) {
            self.tool_store_writer.length = saved_len;
            return;
        }
        tc.name_len = fn_name.len;

        tc.args_offset = self.tool_store_writer.length;
        if (!self.tool_store_writer.try_append_byte('{')) {
            self.tool_store_writer.length = saved_len;
            return;
        }

        const param_open = "<parameter=";
        const param_close = "</parameter>";
        var pos: usize = 0;
        var n_params: usize = 0;
        while (pos < body.len) {
            const p_idx = std.mem.indexOfPos(u8, body, pos, param_open) orelse break;
            const k_start = p_idx + param_open.len;
            const k_gt_rel = std.mem.indexOfScalar(u8, body[k_start..], '>') orelse break;
            const p_key = trim_ascii_ws(body[k_start .. k_start + k_gt_rel]);

            var v_start = k_start + k_gt_rel + 1;
            const close_idx = std.mem.indexOfPos(u8, body, v_start, param_close) orelse body.len;
            var v_end = close_idx;

            // Strip exactly one leading newline after '>' and one trailing newline before '</parameter>'.
            if (v_start < v_end and body[v_start] == '\r') v_start += 1;
            if (v_start < v_end and body[v_start] == '\n') v_start += 1;
            if (v_end > v_start and body[v_end - 1] == '\n') v_end -= 1;
            if (v_end > v_start and body[v_end - 1] == '\r') v_end -= 1;
            const p_val = body[v_start..v_end];

            if (p_key.len > 0) {
                if (n_params > 0 and !self.tool_store_writer.try_append_byte(',')) {
                    self.tool_store_writer.length = saved_len;
                    return;
                }
                if (!self.tool_store_writer.try_append_json_escaped(p_key) or !self.tool_store_writer.try_append_byte(':')) {
                    self.tool_store_writer.length = saved_len;
                    return;
                }

                // Schema-aware typing (matches qwen4_detector.py + encoding_qwen4.py):
                // If schema declares "string", always emit JSON string; otherwise emit raw JSON if valid.
                const schema_type = lookup_param_schema_type(self.tools_json, fn_name, p_key);
                const force_string = (schema_type != null and std.mem.eql(u8, schema_type.?, "string"));
                const trimmed_val = trim_ascii_ws(p_val);
                const val_ok = if (!force_string and is_valid_json_nonstring(trimmed_val))
                    self.tool_store_writer.try_append_slice(trimmed_val)
                else
                    self.tool_store_writer.try_append_json_escaped(p_val);
                if (!val_ok) {
                    self.tool_store_writer.length = saved_len;
                    return;
                }
                n_params += 1;
            }

            pos = if (close_idx < body.len) (close_idx + param_close.len) else body.len;
        }

        if (!self.tool_store_writer.try_append_byte('}')) {
            self.tool_store_writer.length = saved_len;
            return;
        }
        tc.args_len = self.tool_store_writer.length - tc.args_offset;
        self.tool_calls[self.tool_call_count] = tc;
        self.tool_call_count += 1;
    }
};

// --- Segment-Based Anti-Injection Qwen4 ChatML + Tools Prompt Encoder ---

const Q4PromptEncoder = struct {
    tok: *const q4t.Qwen4Tokenizer,
    scratch: *tokenizer_mod.TokenizerScratch,
    out_ids: []i32,
    len: usize = 0,
    overflow: bool = false,
    vision: ?*q4v.Qwen4Vision = null,
    url_buf: []u8 = &.{},
    images: [16]q4e.ImageSpan = @splat(.{}),
    image_count: usize = 0,
    vision_err: bool = false,

    fn emit(self: *Q4PromptEncoder, text: []const u8, allow_special: bool) void {
        if (text.len == 0 or self.overflow) return;
        const n = self.tok.try_encode_into(text, allow_special, self.scratch, self.out_ids[self.len..]) orelse {
            self.overflow = true;
            return;
        };
        self.len += n;
    }

    inline fn sp(self: *Q4PromptEncoder, text: []const u8) void {
        self.emit(text, true);
    }

    inline fn dt(self: *Q4PromptEncoder, text: []const u8) void {
        self.emit(text, false);
    }

    fn emit_image_url(self: *Q4PromptEncoder, url: []const u8) void {
        if (self.overflow or self.vision_err) return;
        // HTTP image_url only accepts base64 data: URIs (never arbitrary local/UNC file paths!).
        if (!std.mem.startsWith(u8, url, "data:")) {
            self.vision_err = true;
            return;
        }
        const vis = self.vision orelse {
            self.vision_err = true;
            return;
        };
        if (self.image_count >= self.images.len) {
            self.vision_err = true;
            return;
        }
        const encoded = vis.encode_image_source_cached(url, 0) orelse {
            self.vision_err = true;
            return;
        };
        const need: usize = @as(usize, encoded.n_merged) + 2;
        if (self.len + need + 16 > self.out_ids.len) {
            self.overflow = true;
            return;
        }
        self.out_ids[self.len] = q4c.vision_start_token_id;
        self.len += 1;
        var k: u32 = 0;
        while (k < encoded.n_merged) : (k += 1) {
            self.out_ids[self.len] = q4c.image_pad_token_id;
            self.len += 1;
        }
        self.out_ids[self.len] = q4c.vision_end_token_id;
        self.len += 1;
        self.images[self.image_count] = .{
            .grid_t = encoded.grid_t,
            .grid_h = encoded.grid_h,
            .grid_w = encoded.grid_w,
            .n_merged = encoded.n_merged,
            .content_hash = encoded.content_hash,
            .embeds_f32 = encoded.embeds_f32,
        };
        self.image_count += 1;
    }
};

// --- Dual-Stack Winsock2 Server Loop ---

pub fn run(eng: *q4e.Qwen4Engine, tok: *const q4t.Qwen4Tokenizer, config: server_mod.ServerConfig) void {
    var wsa: tiger.WSAData = std.mem.zeroes(tiger.WSAData);
    tiger.assert(tiger.WSAStartup(0x0202, &wsa) == 0);
    defer _ = tiger.WSACleanup();

    var listen_socks: [2]tiger.SOCKET = .{ tiger.INVALID_SOCKET, tiger.INVALID_SOCKET };
    var listen_count: usize = 0;

    const want_both_loopback = std.mem.eql(u8, config.host, "localhost") or std.mem.eql(u8, config.host, "127.0.0.1");
    const want_wildcard = std.mem.eql(u8, config.host, "0.0.0.0") or std.mem.eql(u8, config.host, "::") or std.mem.eql(u8, config.host, "*");
    const is_ipv6_literal = std.mem.indexOfScalar(u8, config.host, ':') != null;

    if (!is_ipv6_literal or want_wildcard) {
        const s4 = create_listen_v4(if (want_wildcard) "0.0.0.0" else config.host, config.port);
        if (s4 != tiger.INVALID_SOCKET) {
            listen_socks[listen_count] = s4;
            listen_count += 1;
        }
    }
    if (want_both_loopback or want_wildcard or is_ipv6_literal) {
        const s6 = create_listen_v6(want_wildcard, config.port);
        if (s6 != tiger.INVALID_SOCKET) {
            listen_socks[listen_count] = s6;
            listen_count += 1;
        }
    }

    if (listen_count == 0) {
        tiger.print_stderr("[qwen4_srv] Failed to bind any listening socket on {s}:{d}\n", .{
            config.host, config.port,
        });
        return;
    }
    defer {
        for (listen_socks[0..listen_count]) |s| _ = tiger.closesocket(s);
    }

    var buffers = ServerBuffers.init();
    defer buffers.deinit();

    var prng_state: u64 = tiger.clock_monotonic_ns() ^ 0x517CC1B727220A95;
    if (prng_state == 0) prng_state = 1;

    tiger.print_stdout(
        "[qwen4_srv] OpenAI + llama.cpp server listening on http://{s}:{d}/v1 (model={s}, ctx={d}, mtp={d}, effort={s}, cache={s}, sockets={d})\n",
        .{
            config.host,
            config.port,
            config.model_name,
            config.context_tokens_max,
            config.default_mtp,
            q4t.Qwen4Tokenizer.normalize_effort(config.default_effort),
            if (eng.prefix_cache.enabled) "on" else "off",
            listen_count,
        },
    );
    if (want_both_loopback and listen_count == 2) {
        tiger.print_stdout("[qwen4_srv] Bound dual-stack: http://127.0.0.1:{d}/v1 AND http://[::1]:{d}/v1\n", .{ config.port, config.port });
    }
    if (config.api_key.len > 0) {
        tiger.print_stdout("[qwen4_srv] API key authentication enabled (Authorization: Bearer <key>)\n", .{});
    }

    while (true) {
        var client: tiger.SOCKET = tiger.INVALID_SOCKET;
        if (listen_count == 1) {
            client = tiger.accept(listen_socks[0], null, null);
        } else {
            var pfds: [2]tiger.WSAPOLLFD = .{
                .{ .fd = listen_socks[0], .events = tiger.POLLRDNORM, .revents = 0 },
                .{ .fd = listen_socks[1], .events = tiger.POLLRDNORM, .revents = 0 },
            };
            const ready = tiger.WSAPoll(&pfds, 2, -1);
            if (ready > 0) {
                if ((pfds[0].revents & tiger.POLLRDNORM) != 0) {
                    client = tiger.accept(listen_socks[0], null, null);
                } else if ((pfds[1].revents & tiger.POLLRDNORM) != 0) {
                    client = tiger.accept(listen_socks[1], null, null);
                }
            }
        }
        if (client == tiger.INVALID_SOCKET) continue;
        var nodelay: i32 = 1;
        _ = tiger.setsockopt(client, tiger.IPPROTO_TCP, tiger.TCP_NODELAY, @ptrCast(&nodelay), @sizeOf(i32));
        handle_client(client, eng, tok, config, &buffers, &prng_state);
        _ = tiger.closesocket(client);
    }
}

fn create_listen_v4(host: []const u8, port: u16) tiger.SOCKET {
    const s = tiger.socket(tiger.AF_INET, tiger.SOCK_STREAM, tiger.IPPROTO_TCP);
    if (s == tiger.INVALID_SOCKET) return tiger.INVALID_SOCKET;
    var reuse: i32 = 1;
    _ = tiger.setsockopt(s, tiger.SOL_SOCKET, tiger.SO_REUSEADDR, @ptrCast(&reuse), @sizeOf(i32));
    var addr: tiger.SockaddrIn = std.mem.zeroes(tiger.SockaddrIn);
    addr.sin_family = tiger.AF_INET;
    addr.sin_port = tiger.htons(port);
    addr.sin_addr = parse_ipv4(host);
    if (tiger.bind(s, @ptrCast(&addr), @sizeOf(tiger.SockaddrIn)) != 0 or tiger.listen(s, 16) != 0) {
        _ = tiger.closesocket(s);
        return tiger.INVALID_SOCKET;
    }
    return s;
}

fn create_listen_v6(wildcard: bool, port: u16) tiger.SOCKET {
    const s = tiger.socket(tiger.AF_INET6, tiger.SOCK_STREAM, tiger.IPPROTO_TCP);
    if (s == tiger.INVALID_SOCKET) return tiger.INVALID_SOCKET;
    var reuse: i32 = 1;
    _ = tiger.setsockopt(s, tiger.SOL_SOCKET, tiger.SO_REUSEADDR, @ptrCast(&reuse), @sizeOf(i32));
    var v6only: i32 = 1;
    _ = tiger.setsockopt(s, tiger.IPPROTO_IPV6, tiger.IPV6_V6ONLY, @ptrCast(&v6only), @sizeOf(i32));
    var addr: tiger.SockaddrIn6 = std.mem.zeroes(tiger.SockaddrIn6);
    addr.sin6_family = tiger.AF_INET6;
    addr.sin6_port = tiger.htons(port);
    if (!wildcard) addr.sin6_addr[15] = 1; // ::1
    if (tiger.bind(s, @ptrCast(&addr), @sizeOf(tiger.SockaddrIn6)) != 0 or tiger.listen(s, 16) != 0) {
        _ = tiger.closesocket(s);
        return tiger.INVALID_SOCKET;
    }
    return s;
}

fn parse_ipv4(host: []const u8) u32 {
    if (std.mem.eql(u8, host, "0.0.0.0")) return 0;
    if (std.mem.eql(u8, host, "localhost")) return 0x0100007F;
    var octets: [4]u8 = .{ 127, 0, 0, 1 };
    var idx: usize = 0;
    var val: u32 = 0;
    for (host) |c| {
        if (c == '.') {
            if (idx < 4) octets[idx] = @intCast(val & 0xff);
            idx += 1;
            val = 0;
        } else if (c >= '0' and c <= '9') {
            val = val * 10 + (c - '0');
        }
    }
    if (idx < 4) octets[idx] = @intCast(val & 0xff);
    return @as(u32, octets[0]) | (@as(u32, octets[1]) << 8) | (@as(u32, octets[2]) << 16) | (@as(u32, octets[3]) << 24);
}

// --- HTTP/1.1 Request Parsing (Content-Length + Chunked + Expect: 100-continue) ---

const HttpRequest = struct {
    method: []const u8,
    path: []const u8,
    headers: []const u8,
    body: []const u8,
};

fn read_http_request(sock: tiger.SOCKET, req_buf: []u8, chunk_buf: []u8) ?HttpRequest {
    var total: usize = 0;
    var hdr_end: ?usize = null;
    var content_len: usize = 0;
    var is_chunked: bool = false;
    var sent_continue: bool = false;

    while (total < req_buf.len) {
        if (hdr_end) |he| {
            if (is_chunked) {
                if (chunked_body_complete(req_buf[he..total])) break;
            } else {
                if (total - he >= content_len) break;
            }
        } else if (total >= 65536) {
            return null;
        }
        const avail: i32 = @intCast(@min(req_buf.len - total, 65536));
        const n = tiger.recv(sock, req_buf[total..].ptr, avail, 0);
        if (n <= 0) break;
        total += @intCast(n);

        if (hdr_end == null) {
            if (std.mem.indexOf(u8, req_buf[0..total], "\r\n\r\n")) |idx| {
                if (idx >= 65536) return null;
                hdr_end = idx + 4;
                const hdr_block = req_buf[0..idx];
                if (find_header_value(hdr_block, "transfer-encoding")) |te| {
                    if (contains_ignore_case(te, "chunked")) is_chunked = true;
                }
                if (!is_chunked) {
                    if (find_header_value(hdr_block, "content-length")) |cl| {
                        content_len = std.fmt.parseInt(usize, trim_ascii_ws(cl), 10) catch return null;
                        if (content_len > req_buf.len - hdr_end.?) return null;
                    }
                }
                if (!sent_continue) {
                    if (find_header_value(hdr_block, "expect")) |ex| {
                        if (contains_ignore_case(ex, "100-continue")) {
                            _ = send_all(sock, "HTTP/1.1 100 Continue\r\n\r\n");
                            sent_continue = true;
                        }
                    }
                }
            }
        }
    }
    const he = hdr_end orelse return null;
    const line_end = std.mem.indexOf(u8, req_buf[0..he], "\r\n") orelse return null;
    const req_line = req_buf[0..line_end];
    const sp1 = std.mem.indexOfScalar(u8, req_line, ' ') orelse return null;
    const method = req_line[0..sp1];
    const rest = req_line[sp1 + 1 ..];
    const sp2 = std.mem.indexOfScalar(u8, rest, ' ') orelse rest.len;
    var path = rest[0..sp2];
    if (std.mem.indexOfScalar(u8, path, '?')) |q| path = path[0..q];

    const headers = req_buf[line_end + 2 .. he - 2];
    var body: []const u8 = &.{};
    if (is_chunked) {
        if (!chunked_body_complete(req_buf[he..total])) return null;
        const dec_len = decode_chunked_body(req_buf[he..total], chunk_buf) orelse return null;
        body = chunk_buf[0..dec_len];
    } else if (content_len > 0) {
        if (total - he < content_len) return null;
        body = req_buf[he .. he + content_len];
    }
    return .{ .method = method, .path = path, .headers = headers, .body = body };
}

fn chunked_body_complete(data: []const u8) bool {
    var pos: usize = 0;
    while (pos < data.len) {
        const crlf = std.mem.indexOfPos(u8, data, pos, "\r\n") orelse return false;
        var sz_str = trim_ascii_ws(data[pos..crlf]);
        if (std.mem.indexOfScalar(u8, sz_str, ';')) |semi| sz_str = trim_ascii_ws(sz_str[0..semi]);
        const chunk_sz = std.fmt.parseInt(usize, sz_str, 16) catch return false;
        pos = crlf + 2;
        if (chunk_sz == 0) {
            return (pos + 2 <= data.len and data[pos] == '\r' and data[pos + 1] == '\n') or
                (std.mem.indexOfPos(u8, data, pos, "\r\n\r\n") != null);
        }
        if (chunk_sz > data.len - pos or data.len - pos - chunk_sz < 2) return false;
        pos += chunk_sz + 2;
    }
    return false;
}

fn decode_chunked_body(src: []const u8, dst: []u8) ?usize {
    var pos: usize = 0;
    var out_len: usize = 0;
    while (pos < src.len) {
        const crlf = std.mem.indexOfPos(u8, src, pos, "\r\n") orelse return null;
        var sz_str = trim_ascii_ws(src[pos..crlf]);
        if (std.mem.indexOfScalar(u8, sz_str, ';')) |semi| sz_str = trim_ascii_ws(sz_str[0..semi]);
        const chunk_sz = std.fmt.parseInt(usize, sz_str, 16) catch return null;
        pos = crlf + 2;
        if (chunk_sz == 0) return out_len;
        if (chunk_sz > src.len - pos or chunk_sz > dst.len - out_len) return null;
        @memcpy(dst[out_len .. out_len + chunk_sz], src[pos .. pos + chunk_sz]);
        out_len += chunk_sz;
        pos += chunk_sz;
        if (pos + 2 <= src.len and src[pos] == '\r' and src[pos + 1] == '\n') pos += 2;
    }
    return null;
}

fn find_header_value(headers: []const u8, target_lower: []const u8) ?[]const u8 {
    var pos: usize = 0;
    while (pos < headers.len) {
        const line_end = std.mem.indexOfPos(u8, headers, pos, "\r\n") orelse headers.len;
        const line = headers[pos..line_end];
        if (std.mem.indexOfScalar(u8, line, ':')) |colon| {
            if (eql_ignore_case(trim_ascii_ws(line[0..colon]), target_lower)) {
                return trim_ascii_ws(line[colon + 1 ..]);
            }
        }
        pos = if (line_end + 2 <= headers.len) line_end + 2 else headers.len;
    }
    return null;
}

fn check_auth(headers: []const u8, api_key: []const u8) bool {
    return tiger.check_api_key(find_header_value(headers, "authorization"), find_header_value(headers, "x-api-key"), api_key);
}

// --- Route Dispatcher ---

fn handle_client(
    sock: tiger.SOCKET,
    eng: *q4e.Qwen4Engine,
    tok: *const q4t.Qwen4Tokenizer,
    config: server_mod.ServerConfig,
    buffers: *ServerBuffers,
    prng_state: *u64,
) void {
    const req = read_http_request(sock, buffers.req_buf, buffers.chunk_buf) orelse return;

    if (std.mem.eql(u8, req.method, "OPTIONS")) {
        _ = send_all(sock, "HTTP/1.1 204 No Content\r\n" ++
            "Access-Control-Allow-Origin: *\r\n" ++
            "Access-Control-Allow-Headers: Authorization, Content-Type, X-API-Key, HTTP-Referer, X-Title\r\n" ++
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" ++
            "Content-Length: 0\r\nConnection: close\r\n\r\n");
        return;
    }

    if (std.mem.eql(u8, req.method, "GET") and (std.mem.eql(u8, req.path, "/health") or std.mem.eql(u8, req.path, "/v1/health"))) {
        send_json_response(sock, 200, "{\"status\":\"ok\",\"slots_idle\":1,\"slots_processing\":0}");
        return;
    }
    if (std.mem.eql(u8, req.method, "GET") and std.mem.eql(u8, req.path, "/")) {
        var bw = tiger.ByteWriter.init(buffers.response_buf);
        bw.append_slice("{\"status\":\"ok\",\"engine\":\"squid7800xt\",\"arch\":\"qwen4_moe\",\"model\":");
        bw.append_json_escaped(config.model_name);
        bw.append_byte('}');
        send_json_response(sock, 200, bw.slice());
        return;
    }

    if (!check_auth(req.headers, config.api_key)) {
        send_error_json(sock, 401, "Invalid API key", "authentication_error", buffers.response_buf);
        return;
    }

    if (std.mem.eql(u8, req.method, "GET") and (std.mem.eql(u8, req.path, "/props") or std.mem.eql(u8, req.path, "/v1/props"))) {
        const has_vision: bool = (eng.vision != null and eng.vision.?.available);
        var bw = tiger.ByteWriter.init(buffers.response_buf);
        bw.append_fmt("{{\"default_generation_settings\":{{\"n_ctx\":{d},\"n_predict\":-1,\"temperature\":{d:.2},\"model\":", .{
            config.context_tokens_max, config.default_temperature,
        });
        bw.append_json_escaped(config.model_name);
        bw.append_slice("},\"total_slots\":1,\"model_path\":");
        bw.append_json_escaped(if (config.model_path.len > 0) config.model_path else "models/qwen4-35b-a3b-nvfp4");
        bw.append_fmt(",\"chat_template\":\"qwen4\",\"chat_template_caps\":{{\"supports_tools\":true,\"supports_thinking\":true,\"supports_preserve_reasoning\":true}},\"modalities\":{{\"vision\":{s},\"audio\":false}},\"build_info\":\"squid7800xt-qwen4-vulkan-1.4\"}}", .{
            if (has_vision) "true" else "false",
        });
        send_json_response(sock, 200, bw.slice());
        return;
    }

    if (std.mem.eql(u8, req.method, "GET") and (std.mem.eql(u8, req.path, "/slots") or std.mem.eql(u8, req.path, "/v1/slots"))) {
        var bw = tiger.ByteWriter.init(buffers.response_buf);
        bw.append_fmt("[{{\"id\":0,\"id_task\":0,\"n_ctx\":{d},\"is_processing\":false,\"cache_tokens\":{d}}}]", .{
            config.context_tokens_max, eng.prefix_cache.session_len,
        });
        send_json_response(sock, 200, bw.slice());
        return;
    }

    if (std.mem.eql(u8, req.method, "POST") and (std.mem.eql(u8, req.path, "/models/load") or std.mem.eql(u8, req.path, "/models/unload"))) {
        send_json_response(sock, 200, "{\"success\":true}");
        return;
    }

    if (std.mem.eql(u8, req.method, "GET") and (std.mem.eql(u8, req.path, "/v1/models") or std.mem.eql(u8, req.path, "/models") or std.mem.startsWith(u8, req.path, "/v1/models/"))) {
        var bw = tiger.ByteWriter.init(buffers.response_buf);
        const created = tiger.epoch_seconds();
        const has_vision: bool = (eng.vision != null and eng.vision.?.available);
        const mod_json: []const u8 = if (has_vision) "{\"vision\":true,\"audio\":false}" else "{\"vision\":false,\"audio\":false}";
        const in_mod_json: []const u8 = if (has_vision) "[\"text\",\"image\"]" else "[\"text\"]";
        const args_json: []const u8 = if (has_vision) "[\"--mmproj\",\"builtin\"]" else "[]";
        if (std.mem.startsWith(u8, req.path, "/v1/models/")) {
            bw.append_slice("{\"id\":");
            bw.append_json_escaped(config.model_name);
            bw.append_fmt(",\"object\":\"model\",\"created\":{d},\"owned_by\":\"squid7800xt\",\"max_model_len\":{d},\"modalities\":{s},\"architecture\":{{\"input_modalities\":{s},\"output_modalities\":[\"text\"]}},\"meta\":{{\"vocab_type\":2,\"n_vocab\":{d},\"n_ctx_train\":262144,\"n_embd\":{d},\"n_params\":35000000000}},\"status\":{{\"value\":\"loaded\",\"args\":{s}}}}}", .{
                created, config.context_tokens_max, mod_json, in_mod_json, q4c.vocab_size, q4c.hidden_dim, args_json,
            });
        } else {
            const caps_json: []const u8 = if (has_vision) "[\"completion\",\"tools\",\"reasoning\",\"vision\"]" else "[\"completion\",\"tools\",\"reasoning\"]";
            bw.append_slice("{\"object\":\"list\",\"data\":[{\"id\":");
            bw.append_json_escaped(config.model_name);
            bw.append_fmt(",\"object\":\"model\",\"created\":{d},\"owned_by\":\"squid7800xt\",\"max_model_len\":{d},\"modalities\":{s},\"architecture\":{{\"input_modalities\":{s},\"output_modalities\":[\"text\"]}},\"meta\":{{\"vocab_type\":2,\"n_vocab\":{d},\"n_ctx_train\":262144,\"n_embd\":{d},\"n_params\":35000000000}},\"capabilities\":{s},\"status\":{{\"value\":\"loaded\",\"args\":{s}}}}}],\"models\":[{{\"name\":", .{
                created, config.context_tokens_max, mod_json, in_mod_json, q4c.vocab_size, q4c.hidden_dim, caps_json, args_json,
            });
            bw.append_json_escaped(config.model_name);
            bw.append_slice(",\"model\":");
            bw.append_json_escaped(config.model_name);
            bw.append_fmt(",\"modalities\":{s},\"capabilities\":{s},\"details\":{{\"context_length\":{d},\"quantization_level\":\"NVFP4\"}}}}]}}", .{
                mod_json, caps_json, config.context_tokens_max,
            });
        }
        send_json_response(sock, 200, bw.slice());
        return;
    }

    if (std.mem.eql(u8, req.method, "POST") and (std.mem.eql(u8, req.path, "/tokenize") or std.mem.eql(u8, req.path, "/v1/tokenize"))) {
        handle_tokenize(sock, tok, req.body, buffers);
        return;
    }
    if (std.mem.eql(u8, req.method, "POST") and (std.mem.eql(u8, req.path, "/detokenize") or std.mem.eql(u8, req.path, "/v1/detokenize"))) {
        handle_detokenize(sock, tok, req.body, buffers);
        return;
    }

    if (std.mem.eql(u8, req.method, "POST") and (std.mem.eql(u8, req.path, "/v1/chat/completions") or std.mem.eql(u8, req.path, "/chat/completions"))) {
        handle_chat_completions(sock, eng, tok, config, req.body, buffers, prng_state);
        return;
    }

    if (std.mem.eql(u8, req.method, "POST") and (std.mem.eql(u8, req.path, "/v1/completions") or std.mem.eql(u8, req.path, "/completions") or std.mem.eql(u8, req.path, "/completion"))) {
        const llama_native = std.mem.eql(u8, req.path, "/completion");
        handle_text_completions(sock, eng, tok, config, req.body, llama_native, buffers, prng_state);
        return;
    }

    tiger.print_stdout("[qwen4_http] 404 {s} {s}\n", .{ req.method, req.path });
    send_error_json(sock, 404, "Endpoint not found", "invalid_request_error", buffers.response_buf);
}

// --- /tokenize & /detokenize ---

fn handle_tokenize(sock: tiger.SOCKET, tok: *const q4t.Qwen4Tokenizer, body: []const u8, buffers: *ServerBuffers) void {
    var content: []const u8 = "";
    var parse_special: bool = true;
    var with_pieces: bool = false;

    var pos: usize = 0;
    tokenizer_mod.skip_ws(body, &pos);
    if (pos < body.len and body[pos] == '{') {
        pos += 1;
        var kbuf: [64]u8 = undefined;
        var iter: u32 = 0;
        while (pos < body.len and iter < 64) : (iter += 1) {
            tokenizer_mod.skip_ws(body, &pos);
            if (pos >= body.len or body[pos] == '}') break;
            const k = tokenizer_mod.parse_json_string(body, &pos, &kbuf) orelse break;
            tokenizer_mod.skip_ws(body, &pos);
            if (pos < body.len and body[pos] == ':') pos += 1;
            tokenizer_mod.skip_ws(body, &pos);
            if (std.mem.eql(u8, k, "content") or std.mem.eql(u8, k, "prompt")) {
                content = tokenizer_mod.parse_json_string(body, &pos, buffers.scratch_str_buf) orelse "";
            } else if (std.mem.eql(u8, k, "parse_special") or std.mem.eql(u8, k, "add_special")) {
                parse_special = parse_json_bool(body, &pos);
            } else if (std.mem.eql(u8, k, "with_pieces")) {
                with_pieces = parse_json_bool(body, &pos);
            } else {
                tokenizer_mod.skip_json_value(body, &pos);
            }
            tokenizer_mod.skip_ws(body, &pos);
            if (pos < body.len and body[pos] == ',') pos += 1;
        }
    }

    const n = tok.try_encode_into(content, parse_special, &buffers.tok_scratch, buffers.prompt_tokens) orelse {
        send_error_json(sock, 400, "Input exceeds token buffer capacity", "invalid_request_error", buffers.response_buf);
        return;
    };
    var bw = tiger.ByteWriter.init(buffers.response_buf);
    var ok = bw.try_append_slice("{\"tokens\":[");
    for (buffers.prompt_tokens[0..n], 0..) |tid, i| {
        if (!ok) break;
        if (i > 0) ok = bw.try_append_byte(',');
        if (!ok) break;
        if (with_pieces) {
            ok = bw.try_append_fmt("{{\"id\":{d},\"piece\":", .{tid}) and
                bw.try_append_json_escaped(tok.decode_token_bytes(tid, false)) and
                bw.try_append_byte('}');
        } else {
            ok = bw.try_append_fmt("{d}", .{tid});
        }
    }
    ok = ok and bw.try_append_slice("]}");
    if (!ok) {
        send_error_json(sock, 413, "Tokenize response exceeds buffer capacity", "invalid_request_error", buffers.response_buf);
        return;
    }
    send_json_response(sock, 200, bw.slice());
}

fn handle_detokenize(sock: tiger.SOCKET, tok: *const q4t.Qwen4Tokenizer, body: []const u8, buffers: *ServerBuffers) void {
    var cw = tiger.ByteWriter.init(buffers.content_buf);
    if (extract_raw_field(body, "tokens")) |arr| {
        if (arr.len >= 2 and arr[0] == '[') {
            var pos: usize = 1;
            var iter: usize = 0;
            while (pos < arr.len and iter < max_prompt_tokens) : (iter += 1) {
                tokenizer_mod.skip_ws(arr, &pos);
                if (pos >= arr.len or arr[pos] == ']') break;
                const prev_pos = pos;
                if (parse_json_i64_opt(arr, &pos)) |v| {
                    if (v >= 0 and v < q4c.vocab_size) {
                        _ = cw.try_append_slice(tok.decode_token_bytes(@intCast(v), false));
                    }
                }
                if (pos == prev_pos) break;
                tokenizer_mod.skip_ws(arr, &pos);
                if (pos < arr.len and arr[pos] == ',') pos += 1;
            }
        }
    }
    var bw = tiger.ByteWriter.init(buffers.response_buf);
    if (!bw.try_append_slice("{\"content\":") or !bw.try_append_json_escaped(cw.slice()) or !bw.try_append_byte('}')) {
        send_error_json(sock, 413, "Detokenize response exceeds buffer capacity", "invalid_request_error", buffers.response_buf);
        return;
    }
    send_json_response(sock, 200, bw.slice());
}

// --- POST /v1/chat/completions ---

fn handle_chat_completions(
    sock: tiger.SOCKET,
    eng: *q4e.Qwen4Engine,
    tok: *const q4t.Qwen4Tokenizer,
    config: server_mod.ServerConfig,
    body: []const u8,
    buffers: *ServerBuffers,
    prng_state: *u64,
) void {
    var req_model_buf: [128]u8 = undefined;
    var req_model: []const u8 = config.model_name;
    var effort_buf: [32]u8 = undefined;
    var effort_explicit: ?[]const u8 = null;
    var enable_thinking_opt: ?bool = null;
    var preserve_thinking: bool = true; // matches encoding_qwen4.py default!
    var raw_thinking: bool = false;
    var max_tokens: i32 = 4096;
    var req_temp: f32 = config.default_temperature;
    var req_seed: u64 = 0;
    var has_seed: bool = false;
    var req_mtp: i32 = @intCast(config.default_mtp);
    var stream: bool = false;
    var messages_raw: []const u8 = &.{};
    var tools_raw: []const u8 = &.{};
    var stops: StopList = .{};

    var pos: usize = 0;
    tokenizer_mod.skip_ws(body, &pos);
    if (pos >= body.len or body[pos] != '{') {
        send_error_json(sock, 400, "Request body must be a JSON object", "invalid_request_error", buffers.response_buf);
        return;
    }
    pos += 1;
    var kbuf: [128]u8 = undefined;
    var field_iter: u32 = 0;
    while (pos < body.len and field_iter < 128) : (field_iter += 1) {
        tokenizer_mod.skip_ws(body, &pos);
        if (pos >= body.len or body[pos] == '}') break;
        const k = tokenizer_mod.parse_json_string(body, &pos, &kbuf) orelse break;
        tokenizer_mod.skip_ws(body, &pos);
        if (pos < body.len and body[pos] == ':') pos += 1;
        tokenizer_mod.skip_ws(body, &pos);

        if (std.mem.eql(u8, k, "messages")) {
            const s = pos;
            tokenizer_mod.skip_json_value(body, &pos);
            messages_raw = body[s..pos];
        } else if (std.mem.eql(u8, k, "tools")) {
            const s = pos;
            tokenizer_mod.skip_json_value(body, &pos);
            tools_raw = body[s..pos];
        } else if (std.mem.eql(u8, k, "model")) {
            if (tokenizer_mod.parse_json_string(body, &pos, &req_model_buf)) |ms| {
                req_model = ms;
            } else {
                tokenizer_mod.skip_json_value(body, &pos);
            }
        } else if (std.mem.eql(u8, k, "max_tokens") or std.mem.eql(u8, k, "max_completion_tokens")) {
            if (parse_json_i64_opt(body, &pos)) |v| {
                if (v > 0) max_tokens = @intCast(std.math.clamp(v, 1, std.math.maxInt(i32)));
            }
        } else if (std.mem.eql(u8, k, "temperature")) {
            if (parse_json_f64_opt(body, &pos)) |v| req_temp = @floatCast(v);
        } else if (std.mem.eql(u8, k, "seed")) {
            if (parse_json_i64_opt(body, &pos)) |v| {
                req_seed = @bitCast(v);
                has_seed = true;
            }
        } else if (std.mem.eql(u8, k, "stream")) {
            stream = parse_json_bool(body, &pos);
        } else if (std.mem.eql(u8, k, "mtp")) {
            if (parse_json_i64_opt(body, &pos)) |v| req_mtp = @intCast(std.math.clamp(v, 0, 7));
        } else if (std.mem.eql(u8, k, "reasoning_effort")) {
            if (tokenizer_mod.parse_json_string(body, &pos, &effort_buf)) |es| {
                effort_explicit = es;
            } else {
                tokenizer_mod.skip_json_value(body, &pos);
            }
        } else if (std.mem.eql(u8, k, "enable_thinking")) {
            enable_thinking_opt = parse_json_bool_opt(body, &pos);
        } else if (std.mem.eql(u8, k, "preserve_thinking") or std.mem.eql(u8, k, "keep_history_thinking")) {
            if (parse_json_bool_opt(body, &pos)) |b| preserve_thinking = b;
        } else if (std.mem.eql(u8, k, "raw_thinking")) {
            raw_thinking = parse_json_bool(body, &pos);
        } else if (std.mem.eql(u8, k, "chat_template_kwargs")) {
            const s = pos;
            tokenizer_mod.skip_json_value(body, &pos);
            const kw = body[s..pos];
            if (extract_bool_field(kw, "enable_thinking")) |et| enable_thinking_opt = et;
            if (extract_bool_field(kw, "preserve_thinking")) |pt| preserve_thinking = pt;
            if (extract_string_field(kw, "reasoning_effort", &effort_buf)) |es| effort_explicit = es;
        } else if (std.mem.eql(u8, k, "stop")) {
            parse_stop_field(body, &pos, &stops);
        } else {
            tokenizer_mod.skip_json_value(body, &pos);
        }

        tokenizer_mod.skip_ws(body, &pos);
        if (pos < body.len and body[pos] == ',') pos += 1;
    }

    if (messages_raw.len < 2 or messages_raw[0] != '[') {
        send_error_json(sock, 400, "'messages' must be a non-empty array", "invalid_request_error", buffers.response_buf);
        return;
    }

    // Resolve effective Qwen4 reasoning_effort ("off" | "low" | "high" | "xhigh")
    var eff: []const u8 = if (effort_explicit) |e| q4t.Qwen4Tokenizer.normalize_effort(e) else q4t.Qwen4Tokenizer.normalize_effort(config.default_effort);
    if (enable_thinking_opt) |et| {
        if (!et) {
            eff = "off";
        } else if (std.mem.eql(u8, eff, "off")) {
            eff = "high";
        }
    }
    const thinking_on: bool = !std.mem.eql(u8, eff, "off");

    if (max_tokens < 1) max_tokens = 1;
    if (!std.math.isFinite(req_temp) or req_temp < 0.0) req_temp = 0.0;
    req_mtp = tiger.max_i32(0, tiger.min_i32(7, req_mtp));

    // Anti-injection segment-by-segment ChatML + Tools + Vision tokenization (exact match to encoding_qwen4.py!)
    var enc: Q4PromptEncoder = .{
        .tok = tok,
        .scratch = &buffers.tok_scratch,
        .out_ids = buffers.prompt_tokens,
        .vision = eng.vision,
        .url_buf = buffers.url_buf,
    };
    const sys_prefix_toks = encode_qwen4_chat_zero_alloc(
        &enc,
        messages_raw,
        tools_raw,
        eff,
        preserve_thinking,
        buffers.scratch_str_buf,
        buffers.scratch_str2_buf,
    );
    const prompt_len = enc.len;
    if (enc.vision_err) {
        send_error_json(sock, 400, "Failed to decode or encode image input (ensure vision is enabled and image is valid PNG/JPEG/WebP/BMP)", "invalid_request_error", buffers.response_buf);
        return;
    }
    if (enc.overflow or prompt_len == 0 or prompt_len + 8 >= eng.ctx_cap) {
        send_error_json(sock, 400, "Prompt is empty or exceeds max_context", "invalid_request_error", buffers.response_buf);
        return;
    }
    const mm_in: q4e.MultimodalInput = .{ .images = enc.images[0..enc.image_count] };
    const gen_limit: u32 = @min(@as(u32, @intCast(max_tokens)), eng.ctx_cap - @as(u32, @intCast(prompt_len)) - 8);

    var req_id_buf: [33]u8 = undefined;
    @memcpy(req_id_buf[0..9], "chatcmpl-");
    fill_random_hex(prng_state, req_id_buf[9..33]);
    const req_id = req_id_buf[0..33];
    const created: i64 = tiger.epoch_seconds();

    var parser = Qwen4StreamParser.init(tok, raw_thinking, thinking_on, tools_raw, buffers, prng_state.*);
    if (!has_seed) {
        req_seed = prng_state.* ^ tiger.clock_monotonic_ns();
        prng_state.* = prng_state.* *% 6364136223846793005 +% 1;
    }
    eng.sample_params = .{
        .temperature = req_temp,
        .seed = @truncate(req_seed),
    };

    if (!stream) {
        const CollectCtx = struct {
            parser: *Qwen4StreamParser,
            stops: *const StopList,
            hit_stop: bool = false,
            fn on_token(ctx_ptr: *anyopaque, tid: i32) bool {
                const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
                if (tid == q4c.eos_token_id or tid == q4c.pad_token_id) return false;
                _ = self.parser.feed(tid);
                if (self.stops.count > 0 and !self.parser.in_think and !self.parser.in_tool_call) {
                    if (self.stops.find_first(self.parser.content_writer.slice())) |idx| {
                        self.parser.content_writer.length = idx;
                        self.hit_stop = true;
                        return false;
                    }
                }
                return true;
            }
        };
        var cctx: CollectCtx = .{ .parser = &parser, .stops = &stops };
        const stats = eng.generate_multimodal(
            buffers.prompt_tokens[0..prompt_len],
            sys_prefix_toks,
            mm_in,
            gen_limit,
            @intCast(req_mtp),
            &.{},
            CollectCtx.on_token,
            @ptrCast(&cctx),
        );
        _ = parser.flush_pending_into_current();
        if (parser.in_tool_call and parser.tool_raw_writer.length > 0) {
            parser.finalize_tool_call();
        }

        const hit_eos: bool = (stats.last_token_id == q4c.eos_token_id or stats.last_token_id == q4c.pad_token_id);
        const finish_reason: []const u8 = if (parser.tool_call_count > 0)
            "tool_calls"
        else if (cctx.hit_stop or hit_eos)
            "stop"
        else
            "length";

        const dec_toks: f64 = @floatFromInt(if (stats.generated_tokens > 0) stats.generated_tokens - 1 else 0);
        const tps: f64 = if (stats.decode_ms > 0.0) (dec_toks * 1000.0 / stats.decode_ms) else 0.0;

        var bw = tiger.ByteWriter.init(buffers.response_buf);
        var ok = bw.try_append_slice("{\"id\":") and
            bw.try_append_json_escaped(req_id) and
            bw.try_append_fmt(",\"object\":\"chat.completion\",\"created\":{d},\"model\":", .{created}) and
            bw.try_append_json_escaped(req_model) and
            bw.try_append_slice(",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
        if (ok) {
            if (parser.tool_call_count > 0 and parser.content_writer.length == 0) {
                ok = bw.try_append_slice("null");
            } else {
                ok = bw.try_append_json_escaped(parser.content_writer.slice());
            }
        }
        if (ok and parser.reasoning_writer.length > 0) {
            ok = bw.try_append_slice(",\"reasoning_content\":") and bw.try_append_json_escaped(parser.reasoning_writer.slice());
        }
        if (ok and parser.tool_call_count > 0) {
            ok = bw.try_append_slice(",\"tool_calls\":[");
            var ti: usize = 0;
            while (ok and ti < parser.tool_call_count) : (ti += 1) {
                const tc = parser.tool_calls[ti];
                if (ti > 0) ok = bw.try_append_byte(',');
                ok = ok and bw.try_append_slice("{\"id\":\"call_") and
                    bw.try_append_slice(&tc.id_hex) and
                    bw.try_append_slice("\",\"type\":\"function\",\"function\":{\"name\":") and
                    bw.try_append_json_escaped(parser.tool_store_writer.buffer[tc.name_offset .. tc.name_offset + tc.name_len]) and
                    bw.try_append_slice(",\"arguments\":") and
                    bw.try_append_json_escaped(parser.tool_store_writer.buffer[tc.args_offset .. tc.args_offset + tc.args_len]) and
                    bw.try_append_slice("}}");
            }
            ok = ok and bw.try_append_byte(']');
        }
        ok = ok and bw.try_append_slice("},\"finish_reason\":") and
            bw.try_append_json_escaped(finish_reason) and
            bw.try_append_fmt("}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}},\"timings\":{{\"prompt_n\":{d},\"prompt_ms\":{d:.2},\"predicted_n\":{d},\"predicted_ms\":{d:.2},\"predicted_per_second\":{d:.2},\"cache_n\":{d}}}}}", .{
                stats.prompt_tokens,
                stats.generated_tokens,
                stats.prompt_tokens + stats.generated_tokens,
                stats.cached_tokens,
                stats.prompt_tokens - stats.cached_tokens,
                stats.prefill_ms,
                stats.generated_tokens,
                stats.decode_ms,
                tps,
                stats.cached_tokens,
            });
        if (!ok) {
            send_error_json(sock, 500, "Response exceeded output buffer capacity (use stream=true for very large outputs)", "server_error", buffers.response_buf);
            return;
        }

        tiger.print_stdout(
            "[qwen4_http] POST /v1/chat/completions (json) prompt={d} (cached={d}) gen={d} tools={d} prefill={d:.1}ms decode={d:.1}ms ({d:.1} tok/s)\n",
            .{ stats.prompt_tokens, stats.cached_tokens, stats.generated_tokens, parser.tool_call_count, stats.prefill_ms, stats.decode_ms, tps },
        );
        send_json_response(sock, 200, bw.slice());
        return;
    }

    // Streaming SSE response
    if (!send_sse_headers(sock)) return;
    if (!send_chat_sse_delta(sock, buffers.sse_buf, req_id, created, req_model, .role, "assistant", null, null)) return;

    const StreamCtx = struct {
        sock: tiger.SOCKET,
        sse_buf: []u8,
        req_id: []const u8,
        created: i64,
        req_model: []const u8,
        parser: *Qwen4StreamParser,
        stops: *const StopList,
        emitted_content_len: usize = 0,
        hit_stop: bool = false,
        conn_ok: bool = true,

        fn on_token(ctx_ptr: *anyopaque, tid: i32) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
            if (tid == q4c.eos_token_id or tid == q4c.pad_token_id) return false;
            const d = self.parser.feed(tid);
            if (d.reasoning.len > 0) {
                if (!send_chat_sse_delta(self.sock, self.sse_buf, self.req_id, self.created, self.req_model, .reasoning, d.reasoning, null, null)) {
                    self.conn_ok = false;
                    return false;
                }
            }
            if (d.content.len > 0) {
                if (self.stops.count > 0) {
                    const full = self.parser.content_writer.slice();
                    if (self.stops.find_first(full)) |idx| {
                        if (idx > self.emitted_content_len) {
                            _ = send_chat_sse_delta(self.sock, self.sse_buf, self.req_id, self.created, self.req_model, .content, full[self.emitted_content_len..idx], null, null);
                        }
                        self.emitted_content_len = idx;
                        self.hit_stop = true;
                        return false;
                    }
                    const hold: usize = if (self.stops.max_len > 1) self.stops.max_len - 1 else 0;
                    if (full.len > self.emitted_content_len + hold) {
                        const raw_end = full.len - hold;
                        const safe_len = valid_utf8_prefix_len(full[self.emitted_content_len..raw_end]);
                        if (safe_len > 0) {
                            const send_end = self.emitted_content_len + safe_len;
                            if (!send_chat_sse_delta(self.sock, self.sse_buf, self.req_id, self.created, self.req_model, .content, full[self.emitted_content_len..send_end], null, null)) {
                                self.conn_ok = false;
                                return false;
                            }
                            self.emitted_content_len = send_end;
                        }
                    }
                } else {
                    if (!send_chat_sse_delta(self.sock, self.sse_buf, self.req_id, self.created, self.req_model, .content, d.content, null, null)) {
                        self.conn_ok = false;
                        return false;
                    }
                    self.emitted_content_len = self.parser.content_writer.length;
                }
            }
            return true;
        }
    };

    var sctx: StreamCtx = .{
        .sock = sock,
        .sse_buf = buffers.sse_buf,
        .req_id = req_id,
        .created = created,
        .req_model = req_model,
        .parser = &parser,
        .stops = &stops,
    };
    const stats = eng.generate_multimodal(
        buffers.prompt_tokens[0..prompt_len],
        sys_prefix_toks,
        mm_in,
        gen_limit,
        @intCast(req_mtp),
        &.{},
        StreamCtx.on_token,
        @ptrCast(&sctx),
    );
    if (!sctx.conn_ok) return;

    const tail = parser.flush_pending_into_current();
    if (tail.reasoning.len > 0) {
        _ = send_chat_sse_delta(sock, buffers.sse_buf, req_id, created, req_model, .reasoning, tail.reasoning, null, null);
    }
    if (stops.count > 0 and !sctx.hit_stop and sctx.emitted_content_len < parser.content_writer.length) {
        _ = send_chat_sse_delta(sock, buffers.sse_buf, req_id, created, req_model, .content, parser.content_writer.slice()[sctx.emitted_content_len..], null, null);
    } else if (stops.count == 0 and tail.content.len > 0) {
        _ = send_chat_sse_delta(sock, buffers.sse_buf, req_id, created, req_model, .content, tail.content, null, null);
    }
    if (parser.in_tool_call and parser.tool_raw_writer.length > 0) {
        parser.finalize_tool_call();
    }

    if (parser.tool_call_count > 0) {
        _ = send_chat_sse_tool_calls(sock, buffers.sse_buf, req_id, created, req_model, &parser);
    }

    const hit_eos: bool = (stats.last_token_id == q4c.eos_token_id or stats.last_token_id == q4c.pad_token_id);
    const finish_reason: []const u8 = if (parser.tool_call_count > 0)
        "tool_calls"
    else if (sctx.hit_stop or hit_eos)
        "stop"
    else
        "length";
    _ = send_chat_sse_delta(sock, buffers.sse_buf, req_id, created, req_model, .empty, "", finish_reason, stats);
    _ = send_all(sock, "data: [DONE]\n\n");

    const dec_toks: f64 = @floatFromInt(if (stats.generated_tokens > 0) stats.generated_tokens - 1 else 0);
    const tps: f64 = if (stats.decode_ms > 0.0) (dec_toks * 1000.0 / stats.decode_ms) else 0.0;
    tiger.print_stdout(
        "[qwen4_http] POST /v1/chat/completions (stream) prompt={d} (cached={d}) gen={d} tools={d} prefill={d:.1}ms decode={d:.1}ms ({d:.1} tok/s)\n",
        .{ stats.prompt_tokens, stats.cached_tokens, stats.generated_tokens, parser.tool_call_count, stats.prefill_ms, stats.decode_ms, tps },
    );
}

// --- POST /v1/completions & /completion ---

fn handle_text_completions(
    sock: tiger.SOCKET,
    eng: *q4e.Qwen4Engine,
    tok: *const q4t.Qwen4Tokenizer,
    config: server_mod.ServerConfig,
    body: []const u8,
    llama_native: bool,
    buffers: *ServerBuffers,
    prng_state: *u64,
) void {
    var req_model_buf: [128]u8 = undefined;
    var req_model: []const u8 = config.model_name;
    var prompt: []const u8 = "";
    var max_tokens: i32 = 256;
    var req_temp: f32 = config.default_temperature;
    var req_seed: u64 = 0;
    var has_seed: bool = false;
    var req_mtp: i32 = @intCast(config.default_mtp);
    var stream: bool = false;
    var echo: bool = false;
    var stops: StopList = .{};

    var pos: usize = 0;
    tokenizer_mod.skip_ws(body, &pos);
    if (pos >= body.len or body[pos] != '{') {
        send_error_json(sock, 400, "Request body must be a JSON object", "invalid_request_error", buffers.response_buf);
        return;
    }
    pos += 1;
    var kbuf: [64]u8 = undefined;
    var iter: u32 = 0;
    while (pos < body.len and iter < 64) : (iter += 1) {
        tokenizer_mod.skip_ws(body, &pos);
        if (pos >= body.len or body[pos] == '}') break;
        const k = tokenizer_mod.parse_json_string(body, &pos, &kbuf) orelse break;
        tokenizer_mod.skip_ws(body, &pos);
        if (pos < body.len and body[pos] == ':') pos += 1;
        tokenizer_mod.skip_ws(body, &pos);

        if (std.mem.eql(u8, k, "prompt")) {
            if (pos < body.len and body[pos] == '"') {
                prompt = tokenizer_mod.parse_json_string(body, &pos, buffers.scratch_str_buf) orelse "";
            } else if (pos < body.len and body[pos] == '[') {
                pos += 1;
                tokenizer_mod.skip_ws(body, &pos);
                if (pos < body.len and body[pos] == '"') {
                    prompt = tokenizer_mod.parse_json_string(body, &pos, buffers.scratch_str_buf) orelse "";
                }
                while (pos < body.len and body[pos] != ']') : (pos += 1) {}
                if (pos < body.len and body[pos] == ']') pos += 1;
            } else {
                tokenizer_mod.skip_json_value(body, &pos);
            }
        } else if (std.mem.eql(u8, k, "model")) {
            if (tokenizer_mod.parse_json_string(body, &pos, &req_model_buf)) |ms| req_model = ms else tokenizer_mod.skip_json_value(body, &pos);
        } else if (std.mem.eql(u8, k, "max_tokens") or std.mem.eql(u8, k, "n_predict")) {
            if (parse_json_i64_opt(body, &pos)) |v| {
                if (v > 0) max_tokens = @intCast(std.math.clamp(v, 1, std.math.maxInt(i32)));
            }
        } else if (std.mem.eql(u8, k, "temperature")) {
            if (parse_json_f64_opt(body, &pos)) |v| req_temp = @floatCast(v);
        } else if (std.mem.eql(u8, k, "seed")) {
            if (parse_json_i64_opt(body, &pos)) |v| {
                req_seed = @bitCast(v);
                has_seed = true;
            }
        } else if (std.mem.eql(u8, k, "stream")) {
            stream = parse_json_bool(body, &pos);
        } else if (std.mem.eql(u8, k, "echo")) {
            echo = parse_json_bool(body, &pos);
        } else if (std.mem.eql(u8, k, "mtp")) {
            if (parse_json_i64_opt(body, &pos)) |v| req_mtp = @intCast(std.math.clamp(v, 0, 7));
        } else if (std.mem.eql(u8, k, "stop")) {
            parse_stop_field(body, &pos, &stops);
        } else {
            tokenizer_mod.skip_json_value(body, &pos);
        }
        tokenizer_mod.skip_ws(body, &pos);
        if (pos < body.len and body[pos] == ',') pos += 1;
    }

    if (prompt.len == 0) {
        send_error_json(sock, 400, "'prompt' must be a non-empty string", "invalid_request_error", buffers.response_buf);
        return;
    }
    if (max_tokens < 1) max_tokens = 1;
    if (!std.math.isFinite(req_temp) or req_temp < 0.0) req_temp = 0.0;
    req_mtp = tiger.max_i32(0, tiger.min_i32(7, req_mtp));

    const prompt_len = tok.try_encode_into(prompt, true, &buffers.tok_scratch, buffers.prompt_tokens) orelse {
        send_error_json(sock, 400, "Prompt exceeds max_context", "invalid_request_error", buffers.response_buf);
        return;
    };
    if (prompt_len == 0 or prompt_len + 8 >= eng.ctx_cap) {
        send_error_json(sock, 400, "Prompt exceeds max_context", "invalid_request_error", buffers.response_buf);
        return;
    }
    const gen_limit: u32 = @min(@as(u32, @intCast(max_tokens)), eng.ctx_cap - @as(u32, @intCast(prompt_len)) - 8);

    var req_id_buf: [29]u8 = undefined;
    @memcpy(req_id_buf[0..5], "cmpl-");
    fill_random_hex(prng_state, req_id_buf[5..29]);
    const req_id = req_id_buf[0..29];
    const created: i64 = tiger.epoch_seconds();

    var parser = Qwen4StreamParser.init(tok, true, false, &.{}, buffers, prng_state.*);
    if (!has_seed) {
        req_seed = prng_state.* ^ tiger.clock_monotonic_ns();
        prng_state.* = prng_state.* *% 6364136223846793005 +% 1;
    }
    eng.sample_params = .{
        .temperature = req_temp,
        .seed = @truncate(req_seed),
    };

    if (!stream) {
        const CmplCtx = struct {
            parser: *Qwen4StreamParser,
            stops: *const StopList,
            hit_stop: bool = false,
            fn on_token(ctx_ptr: *anyopaque, tid: i32) bool {
                const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
                if (tid == q4c.eos_token_id or tid == q4c.pad_token_id) return false;
                _ = self.parser.feed(tid);
                if (self.stops.count > 0) {
                    if (self.stops.find_first(self.parser.content_writer.slice())) |idx| {
                        self.parser.content_writer.length = idx;
                        self.hit_stop = true;
                        return false;
                    }
                }
                return true;
            }
        };
        var cctx: CmplCtx = .{ .parser = &parser, .stops = &stops };
        const stats = eng.generate(buffers.prompt_tokens[0..prompt_len], gen_limit, @intCast(req_mtp), &.{}, CmplCtx.on_token, @ptrCast(&cctx));
        _ = parser.flush_pending_into_current();
        const hit_eos: bool = (stats.last_token_id == q4c.eos_token_id or stats.last_token_id == q4c.pad_token_id);
        const dec_toks: f64 = @floatFromInt(if (stats.generated_tokens > 0) stats.generated_tokens - 1 else 0);
        const tps: f64 = if (stats.decode_ms > 0.0) (dec_toks * 1000.0 / stats.decode_ms) else 0.0;

        var bw = tiger.ByteWriter.init(buffers.response_buf);
        var ok = true;
        if (llama_native) {
            ok = bw.try_append_slice("{\"content\":") and
                bw.try_append_json_escaped(parser.content_writer.slice()) and
                bw.try_append_fmt(",\"stop\":true,\"tokens_predicted\":{d},\"tokens_evaluated\":{d},\"tokens_cached\":{d},\"timings\":{{\"prompt_n\":{d},\"prompt_ms\":{d:.2},\"predicted_n\":{d},\"predicted_ms\":{d:.2},\"predicted_per_second\":{d:.2}}}}}", .{
                    stats.generated_tokens,
                    stats.prompt_tokens,
                    stats.cached_tokens,
                    stats.prompt_tokens - stats.cached_tokens,
                    stats.prefill_ms,
                    stats.generated_tokens,
                    stats.decode_ms,
                    tps,
                });
        } else {
            ok = bw.try_append_slice("{\"id\":") and
                bw.try_append_json_escaped(req_id) and
                bw.try_append_fmt(",\"object\":\"text_completion\",\"created\":{d},\"model\":", .{created}) and
                bw.try_append_json_escaped(req_model) and
                bw.try_append_slice(",\"choices\":[{\"index\":0,\"text\":");
            if (ok) {
                if (echo) {
                    var tw = tiger.ByteWriter.init(buffers.scratch_str2_buf);
                    _ = tw.try_append_slice(prompt);
                    _ = tw.try_append_slice(parser.content_writer.slice());
                    ok = bw.try_append_json_escaped(tw.slice());
                } else {
                    ok = bw.try_append_json_escaped(parser.content_writer.slice());
                }
            }
            ok = ok and bw.try_append_slice(",\"logprobs\":null,\"finish_reason\":") and
                bw.try_append_json_escaped(if (cctx.hit_stop or hit_eos) "stop" else "length") and
                bw.try_append_fmt("}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}},\"timings\":{{\"prompt_n\":{d},\"prompt_ms\":{d:.2},\"predicted_n\":{d},\"predicted_ms\":{d:.2},\"predicted_per_second\":{d:.2}}}}}", .{
                    stats.prompt_tokens,
                    stats.generated_tokens,
                    stats.prompt_tokens + stats.generated_tokens,
                    stats.cached_tokens,
                    stats.prompt_tokens - stats.cached_tokens,
                    stats.prefill_ms,
                    stats.generated_tokens,
                    stats.decode_ms,
                    tps,
                });
        }
        if (!ok) {
            send_error_json(sock, 500, "Response exceeded output buffer capacity", "server_error", buffers.response_buf);
            return;
        }
        tiger.print_stdout(
            "[qwen4_http] POST {s} (json) prompt={d} (cached={d}) gen={d} prefill={d:.1}ms decode={d:.1}ms ({d:.1} tok/s)\n",
            .{ if (llama_native) "/completion" else "/v1/completions", stats.prompt_tokens, stats.cached_tokens, stats.generated_tokens, stats.prefill_ms, stats.decode_ms, tps },
        );
        send_json_response(sock, 200, bw.slice());
        return;
    }

    if (!send_sse_headers(sock)) return;
    const StreamCmplCtx = struct {
        sock: tiger.SOCKET,
        sse_buf: []u8,
        req_id: []const u8,
        created: i64,
        req_model: []const u8,
        parser: *Qwen4StreamParser,
        stops: *const StopList,
        llama_native: bool,
        emitted_len: usize = 0,
        hit_stop: bool = false,
        conn_ok: bool = true,

        fn emit_text(self: *@This(), text: []const u8) bool {
            if (text.len == 0) return true;
            var bw = tiger.ByteWriter.init(self.sse_buf);
            if (self.llama_native) {
                bw.append_slice("data: {\"content\":");
                bw.append_json_escaped(text);
                bw.append_slice(",\"stop\":false}\n\n");
            } else {
                bw.append_slice("data: {\"id\":");
                bw.append_json_escaped(self.req_id);
                bw.append_fmt(",\"object\":\"text_completion\",\"created\":{d},\"model\":", .{self.created});
                bw.append_json_escaped(self.req_model);
                bw.append_slice(",\"choices\":[{\"index\":0,\"text\":");
                bw.append_json_escaped(text);
                bw.append_slice(",\"logprobs\":null,\"finish_reason\":null}]}\n\n");
            }
            return send_all(self.sock, bw.slice());
        }

        fn on_token(ctx_ptr: *anyopaque, tid: i32) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
            if (tid == q4c.eos_token_id or tid == q4c.pad_token_id) return false;
            const d = self.parser.feed(tid);
            if (d.content.len > 0) {
                if (self.stops.count > 0) {
                    const full = self.parser.content_writer.slice();
                    if (self.stops.find_first(full)) |idx| {
                        if (idx > self.emitted_len) {
                            _ = self.emit_text(full[self.emitted_len..idx]);
                        }
                        self.emitted_len = idx;
                        self.hit_stop = true;
                        return false;
                    }
                    const hold: usize = if (self.stops.max_len > 1) self.stops.max_len - 1 else 0;
                    if (full.len > self.emitted_len + hold) {
                        const raw_end = full.len - hold;
                        const safe_len = valid_utf8_prefix_len(full[self.emitted_len..raw_end]);
                        if (safe_len > 0) {
                            const send_end = self.emitted_len + safe_len;
                            if (!self.emit_text(full[self.emitted_len..send_end])) {
                                self.conn_ok = false;
                                return false;
                            }
                            self.emitted_len = send_end;
                        }
                    }
                } else {
                    if (!self.emit_text(d.content)) {
                        self.conn_ok = false;
                        return false;
                    }
                    self.emitted_len = self.parser.content_writer.length;
                }
            }
            return true;
        }
    };

    var sc: StreamCmplCtx = .{
        .sock = sock,
        .sse_buf = buffers.sse_buf,
        .req_id = req_id,
        .created = created,
        .req_model = req_model,
        .parser = &parser,
        .stops = &stops,
        .llama_native = llama_native,
    };
    const stats = eng.generate(buffers.prompt_tokens[0..prompt_len], gen_limit, @intCast(req_mtp), &.{}, StreamCmplCtx.on_token, @ptrCast(&sc));
    if (!sc.conn_ok) return;

    const tail = parser.flush_pending_into_current();
    if (stops.count > 0 and !sc.hit_stop and sc.emitted_len < parser.content_writer.length) {
        _ = sc.emit_text(parser.content_writer.slice()[sc.emitted_len..]);
    } else if (stops.count == 0 and tail.content.len > 0) {
        _ = sc.emit_text(tail.content);
    }

    const dec_toks: f64 = @floatFromInt(if (stats.generated_tokens > 0) stats.generated_tokens - 1 else 0);
    const tps: f64 = if (stats.decode_ms > 0.0) (dec_toks * 1000.0 / stats.decode_ms) else 0.0;
    var fw = tiger.ByteWriter.init(buffers.sse_buf);
    if (llama_native) {
        fw.append_fmt("data: {{\"content\":\"\",\"stop\":true,\"tokens_predicted\":{d},\"tokens_evaluated\":{d},\"tokens_cached\":{d},\"timings\":{{\"prompt_ms\":{d:.2},\"predicted_ms\":{d:.2},\"predicted_per_second\":{d:.2}}}}}\n\n", .{
            stats.generated_tokens,
            stats.prompt_tokens,
            stats.cached_tokens,
            stats.prefill_ms,
            stats.decode_ms,
            tps,
        });
        _ = send_all(sock, fw.slice());
    } else {
        const hit_eos: bool = (stats.last_token_id == q4c.eos_token_id or stats.last_token_id == q4c.pad_token_id);
        fw.append_slice("data: {\"id\":");
        fw.append_json_escaped(req_id);
        fw.append_fmt(",\"object\":\"text_completion\",\"created\":{d},\"model\":", .{created});
        fw.append_json_escaped(req_model);
        fw.append_slice(",\"choices\":[{\"index\":0,\"text\":\"\",\"logprobs\":null,\"finish_reason\":");
        fw.append_json_escaped(if (sc.hit_stop or hit_eos) "stop" else "length");
        fw.append_fmt("}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}}}\n\ndata: [DONE]\n\n", .{
            stats.prompt_tokens,
            stats.generated_tokens,
            stats.prompt_tokens + stats.generated_tokens,
            stats.cached_tokens,
        });
        _ = send_all(sock, fw.slice());
    }
    tiger.print_stdout(
        "[qwen4_http] POST {s} (stream) prompt={d} (cached={d}) gen={d} prefill={d:.1}ms decode={d:.1}ms ({d:.1} tok/s)\n",
        .{ if (llama_native) "/completion" else "/v1/completions", stats.prompt_tokens, stats.cached_tokens, stats.generated_tokens, stats.prefill_ms, stats.decode_ms, tps },
    );
}

// --- SSE Delta & Tool-Call Emitters ---

const DeltaKind = enum { role, content, reasoning, empty };

fn send_chat_sse_delta(
    sock: tiger.SOCKET,
    sse_buf: []u8,
    req_id: []const u8,
    created: i64,
    req_model: []const u8,
    kind: DeltaKind,
    text: []const u8,
    finish_reason: ?[]const u8,
    usage: ?engine_mod.GenerateStats,
) bool {
    var bw = tiger.ByteWriter.init(sse_buf);
    bw.append_slice("data: {\"id\":");
    bw.append_json_escaped(req_id);
    bw.append_fmt(",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":", .{created});
    bw.append_json_escaped(req_model);
    bw.append_slice(",\"choices\":[{\"index\":0,\"delta\":{");
    switch (kind) {
        .role => {
            bw.append_slice("\"role\":");
            bw.append_json_escaped(text);
        },
        .content => {
            bw.append_slice("\"content\":");
            bw.append_json_escaped(text);
        },
        .reasoning => {
            bw.append_slice("\"reasoning_content\":");
            bw.append_json_escaped(text);
        },
        .empty => {},
    }
    bw.append_slice("},\"finish_reason\":");
    if (finish_reason) |fr| {
        bw.append_json_escaped(fr);
    } else {
        bw.append_slice("null");
    }
    bw.append_slice("}]");
    if (usage) |st| {
        const dec_toks: f64 = @floatFromInt(if (st.generated_tokens > 0) st.generated_tokens - 1 else 0);
        const tps: f64 = if (st.decode_ms > 0.0) (dec_toks * 1000.0 / st.decode_ms) else 0.0;
        bw.append_fmt(",\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}},\"timings\":{{\"prompt_n\":{d},\"prompt_ms\":{d:.2},\"predicted_n\":{d},\"predicted_ms\":{d:.2},\"predicted_per_second\":{d:.2},\"cache_n\":{d}}}", .{
            st.prompt_tokens,
            st.generated_tokens,
            st.prompt_tokens + st.generated_tokens,
            st.cached_tokens,
            st.prompt_tokens - st.cached_tokens,
            st.prefill_ms,
            st.generated_tokens,
            st.decode_ms,
            tps,
            st.cached_tokens,
        });
    }
    bw.append_slice("}\n\n");
    return send_all(sock, bw.slice());
}

fn send_chat_sse_tool_calls(
    sock: tiger.SOCKET,
    sse_buf: []u8,
    req_id: []const u8,
    created: i64,
    req_model: []const u8,
    parser: *const Qwen4StreamParser,
) bool {
    var ti: usize = 0;
    while (ti < parser.tool_call_count) : (ti += 1) {
        const tc = parser.tool_calls[ti];
        const tname = parser.tool_store_writer.buffer[tc.name_offset .. tc.name_offset + tc.name_len];
        const targs = parser.tool_store_writer.buffer[tc.args_offset .. tc.args_offset + tc.args_len];
        var bw = tiger.ByteWriter.init(sse_buf);
        const ok = bw.try_append_slice("data: {\"id\":") and
            bw.try_append_json_escaped(req_id) and
            bw.try_append_fmt(",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":", .{created}) and
            bw.try_append_json_escaped(req_model) and
            bw.try_append_fmt(",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{d},\"id\":\"call_", .{ti}) and
            bw.try_append_slice(&tc.id_hex) and
            bw.try_append_slice("\",\"type\":\"function\",\"function\":{\"name\":") and
            bw.try_append_json_escaped(tname) and
            bw.try_append_slice(",\"arguments\":") and
            bw.try_append_json_escaped(targs) and
            bw.try_append_slice("}}]},\"finish_reason\":null}]}\n\n");
        if (!ok) return false;
        if (!send_all(sock, bw.slice())) return false;
    }
    return true;
}

// --- Official Qwen4 ChatML + Tools Zero-Alloc Segment Encoder (matches encoding_qwen4.py) ---

fn encode_qwen4_chat_zero_alloc(
    enc: *Q4PromptEncoder,
    messages_json: []const u8,
    tools_json: []const u8,
    eff: []const u8,
    preserve_thinking: bool,
    scratch1: []u8,
    scratch2: []u8,
) usize {
    // 1. Pre-scan messages_json to collect object slices (up to 1024) and find last_user_idx.
    var msg_slices: [1024][]const u8 = undefined;
    var msg_count: usize = 0;
    var last_user_idx: i32 = -1;
    {
        var pos: usize = 1;
        while (pos < messages_json.len and msg_count < 1024) {
            tokenizer_mod.skip_ws(messages_json, &pos);
            if (pos >= messages_json.len or messages_json[pos] == ']') break;
            const s = pos;
            tokenizer_mod.skip_json_value(messages_json, &pos);
            const obj = messages_json[s..pos];
            if (obj.len >= 2 and obj[0] == '{') {
                msg_slices[msg_count] = obj;
                var rbuf: [32]u8 = undefined;
                const role = extract_string_field(obj, "role", &rbuf) orelse "user";
                if (std.mem.eql(u8, role, "user")) {
                    last_user_idx = @intCast(msg_count);
                }
                msg_count += 1;
            }
            tokenizer_mod.skip_ws(messages_json, &pos);
            if (pos < messages_json.len and messages_json[pos] == ',') pos += 1;
        }
    }

    // 2. Leading system turn: reasoning effort instruction + optional # Tools block (exact encoding_qwen4.py layout!).
    enc.sp("<|im_start|>system\n");
    var eff_line_buf: [64]u8 = undefined;
    const eff_line = std.fmt.bufPrint(&eff_line_buf, "Reasoning effort is set to {s}.", .{eff}) catch "Reasoning effort is set to off.";
    enc.dt(eff_line);

    const has_tools = (tools_json.len > 2 and tools_json[0] == '[' and has_non_empty_json_array(tools_json));
    if (has_tools) {
        enc.sp("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        var tp: usize = 1;
        var t_iter: u32 = 0;
        while (tp < tools_json.len and t_iter < 256) : (t_iter += 1) {
            tokenizer_mod.skip_ws(tools_json, &tp);
            if (tp >= tools_json.len or tools_json[tp] == ']') break;
            const ts = tp;
            tokenizer_mod.skip_json_value(tools_json, &tp);
            const tool_obj = trim_ascii_ws(tools_json[ts..tp]);
            if (tool_obj.len >= 2 and tool_obj[0] == '{') {
                // Normalize to {"type": "function", "function": ...} if bare schema, else emit verbatim!
                const has_fn = extract_raw_field(tool_obj, "function") != null;
                var type_buf: [32]u8 = undefined;
                const ttype = extract_string_field(tool_obj, "type", &type_buf);
                if (has_fn and ttype != null and std.mem.eql(u8, ttype.?, "function")) {
                    enc.dt(tool_obj);
                } else if (has_fn) {
                    var tw = tiger.ByteWriter.init(scratch1);
                    _ = tw.try_append_slice("{\"type\": \"function\", \"function\": ");
                    _ = tw.try_append_slice(extract_raw_field(tool_obj, "function").?);
                    _ = tw.try_append_byte('}');
                    enc.dt(tw.slice());
                } else {
                    var tw = tiger.ByteWriter.init(scratch1);
                    _ = tw.try_append_slice("{\"type\": \"function\", \"function\": ");
                    _ = tw.try_append_slice(tool_obj);
                    _ = tw.try_append_byte('}');
                    enc.dt(tw.slice());
                }
                enc.sp("\n");
            }
            tokenizer_mod.skip_ws(tools_json, &tp);
            if (tp < tools_json.len and tools_json[tp] == ',') tp += 1;
        }
        enc.sp("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n");
        enc.dt("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
        enc.sp("</tool_call>");
    }
    enc.sp("<|im_end|>\n");

    var system_prefix_tokens: usize = enc.len;
    var in_leading_system: bool = true;
    var last_assistant_tc_raw: []const u8 = &.{};

    // 3. Render conversation messages in order (with tool-result reordering by tool_call_id!).
    var mi: usize = 0;
    while (mi < msg_count) {
        const msg_obj = msg_slices[mi];
        var role_buf: [32]u8 = undefined;
        const role_raw = extract_string_field(msg_obj, "role", &role_buf) orelse "user";
        const is_sys = std.mem.eql(u8, role_raw, "system") or std.mem.eql(u8, role_raw, "developer");
        if (!is_sys and in_leading_system) {
            in_leading_system = false;
            system_prefix_tokens = enc.len;
        }

        if (is_sys) {
            enc.sp("<|im_start|>system\n");
            emit_message_content(enc, msg_obj, false, scratch1);
            enc.sp("<|im_end|>\n");
            if (in_leading_system) system_prefix_tokens = enc.len;
            mi += 1;
        } else if (std.mem.eql(u8, role_raw, "user")) {
            enc.sp("<|im_start|>user\n");
            emit_message_content(enc, msg_obj, false, scratch1);
            enc.sp("<|im_end|>\n");
            last_assistant_tc_raw = &.{};
            mi += 1;
        } else if (std.mem.eql(u8, role_raw, "assistant")) {
            enc.sp("<|im_start|>assistant\n<think>");
            // Historical thinking: keep if preserve_thinking OR after last_user_idx!
            const keep_this_think = preserve_thinking or (@as(i32, @intCast(mi)) > last_user_idx) or (last_user_idx < 0);
            if (keep_this_think) {
                const rc_opt = extract_text_or_parts_field(msg_obj, "reasoning_content", scratch1) orelse
                    extract_text_or_parts_field(msg_obj, "reasoning", scratch1);
                if (rc_opt) |rc| {
                    const trimmed_rc = trim_ascii_ws(rc);
                    if (trimmed_rc.len > 0) enc.dt(trimmed_rc);
                }
            }
            enc.sp("</think>");
            emit_message_content(enc, msg_obj, true, scratch1);

            const tc_raw = extract_raw_field(msg_obj, "tool_calls") orelse &.{};
            last_assistant_tc_raw = tc_raw;
            if (tc_raw.len > 2 and tc_raw[0] == '[') {
                emit_assistant_tool_calls(enc, tc_raw, scratch1, scratch2);
            }
            enc.sp("<|im_end|>\n");
            mi += 1;
        } else if (std.mem.eql(u8, role_raw, "tool")) {
            // Collect consecutive tool messages and reorder by preceding assistant tool_calls[].id if resolvable.
            var run_end = mi + 1;
            while (run_end < msg_count and (run_end - mi) < 32) : (run_end += 1) {
                var r2: [32]u8 = undefined;
                const role2 = extract_string_field(msg_slices[run_end], "role", &r2) orelse "";
                if (!std.mem.eql(u8, role2, "tool")) break;
            }
            const run_len = run_end - mi;
            var order: [32]usize = undefined;
            for (0..run_len) |k| order[k] = mi + k;

            if (run_len > 1 and last_assistant_tc_raw.len > 2) {
                var keys: [32]usize = undefined;
                var all_resolved = true;
                for (0..run_len) |k| {
                    var id_b: [128]u8 = undefined;
                    const cid = extract_string_field(msg_slices[mi + k], "tool_call_id", &id_b) orelse
                        extract_string_field(msg_slices[mi + k], "id", &id_b);
                    if (cid) |id_val| {
                        if (find_tool_call_order(last_assistant_tc_raw, id_val)) |ord| {
                            keys[k] = ord;
                        } else {
                            all_resolved = false;
                            break;
                        }
                    } else {
                        all_resolved = false;
                        break;
                    }
                }
                if (all_resolved) {
                    // Insertion sort preserving relative order on ties
                    var a: usize = 1;
                    while (a < run_len) : (a += 1) {
                        const kv = keys[a];
                        const ov = order[a];
                        var b = a;
                        while (b > 0 and keys[b - 1] > kv) : (b -= 1) {
                            keys[b] = keys[b - 1];
                            order[b] = order[b - 1];
                        }
                        keys[b] = kv;
                        order[b] = ov;
                    }
                }
            }

            for (0..run_len) |k| {
                enc.sp("<|im_start|>tool\n");
                emit_message_content(enc, msg_slices[order[k]], false, scratch1);
                enc.sp("\n<|im_end|>\n");
            }
            mi = run_end;
        } else {
            // Unknown role fallback -> user
            enc.sp("<|im_start|>user\n");
            emit_message_content(enc, msg_obj, false, scratch1);
            enc.sp("<|im_end|>\n");
            mi += 1;
        }
    }

    // 4. Generation prompt (exact match to encoding_qwen4.py lines 309-318: no trailing newline!)
    enc.sp("<|im_start|>assistant\n<think>");
    if (std.mem.eql(u8, eff, "off")) {
        enc.sp("</think>");
    }
    return system_prefix_tokens;
}

fn emit_message_content(enc: *Q4PromptEncoder, msg_obj: []const u8, trim_outer: bool, scratch: []u8) void {
    const c_raw = extract_raw_field(msg_obj, "content") orelse return;
    if (c_raw.len == 0 or std.mem.eql(u8, c_raw, "null")) return;
    if (c_raw[0] == '"') {
        var cp: usize = 0;
        if (tokenizer_mod.parse_json_string(c_raw, &cp, scratch)) |cs| {
            const text = if (trim_outer) trim_ascii_ws(cs) else cs;
            if (text.len > 0) enc.dt(text);
        }
    } else if (c_raw[0] == '[') {
        // Concatenate consecutive text parts, flushing before any image_url/image part to preserve exact part order!
        var w = tiger.ByteWriter.init(scratch);
        var ap: usize = 1;
        var part_iter: u32 = 0;
        var emitted_any_visual: bool = false;
        while (ap < c_raw.len and part_iter < 128) : (part_iter += 1) {
            tokenizer_mod.skip_ws(c_raw, &ap);
            if (ap >= c_raw.len or c_raw[ap] == ']') break;
            if (c_raw[ap] == '"') {
                var ptmp: [8192]u8 = undefined;
                if (tokenizer_mod.parse_json_string(c_raw, &ap, &ptmp)) |ps| {
                    _ = w.try_append_slice(ps);
                }
            } else if (c_raw[ap] == '{') {
                const ps = ap;
                tokenizer_mod.skip_json_value(c_raw, &ap);
                const part_obj = c_raw[ps..ap];
                var pt_buf: [32]u8 = undefined;
                const ptype = extract_string_field(part_obj, "type", &pt_buf) orelse "";
                const is_img = std.mem.eql(u8, ptype, "image_url") or std.mem.eql(u8, ptype, "image") or (extract_raw_field(part_obj, "image_url") != null);
                if (is_img) {
                    // Flush any accumulated text BEFORE emitting <|vision_start|>...<|vision_end|>!
                    if (w.length > 0) {
                        const t = if (trim_outer and !emitted_any_visual) trim_ascii_ws(w.slice()) else w.slice();
                        if (t.len > 0) enc.dt(t);
                        w.length = 0;
                    }
                    emitted_any_visual = true;
                    var img_url: ?[]const u8 = null;
                    if (extract_raw_field(part_obj, "image_url")) |iu_raw| {
                        if (iu_raw.len >= 2 and iu_raw[0] == '{') {
                            if (extract_raw_field(iu_raw, "url")) |u_raw| {
                                if (u_raw.len >= 2 and u_raw[0] == '"') {
                                    var up: usize = 0;
                                    img_url = tokenizer_mod.parse_json_string(u_raw, &up, enc.url_buf);
                                }
                            }
                        } else if (iu_raw.len >= 2 and iu_raw[0] == '"') {
                            var up: usize = 0;
                            img_url = tokenizer_mod.parse_json_string(iu_raw, &up, enc.url_buf);
                        }
                    } else {
                        const alt_raw = extract_raw_field(part_obj, "image") orelse
                            extract_raw_field(part_obj, "url") orelse
                            extract_raw_field(part_obj, "path");
                        if (alt_raw) |a_raw| {
                            if (a_raw.len >= 2 and a_raw[0] == '"') {
                                var up: usize = 0;
                                img_url = tokenizer_mod.parse_json_string(a_raw, &up, enc.url_buf);
                            }
                        }
                    }
                    if (img_url) |url| {
                        enc.emit_image_url(url);
                    } else {
                        enc.vision_err = true;
                    }
                } else if (extract_raw_field(part_obj, "text")) |t_raw| {
                    if (t_raw.len >= 2 and t_raw[0] == '"') {
                        var tp: usize = 0;
                        // Unescape directly into remaining slice of scratch!
                        const rem_buf = w.buffer[w.length..];
                        if (tokenizer_mod.parse_json_string(t_raw, &tp, rem_buf)) |ts| {
                            w.length += ts.len;
                        }
                    }
                }
            } else {
                tokenizer_mod.skip_json_value(c_raw, &ap);
            }
            tokenizer_mod.skip_ws(c_raw, &ap);
            if (ap < c_raw.len and c_raw[ap] == ',') ap += 1;
        }
        const text = if (trim_outer and !emitted_any_visual) trim_ascii_ws(w.slice()) else w.slice();
        if (text.len > 0) enc.dt(text);
    } else {
        const text = if (trim_outer) trim_ascii_ws(c_raw) else c_raw;
        if (text.len > 0) enc.dt(text);
    }
}

fn emit_assistant_tool_calls(enc: *Q4PromptEncoder, tc_arr: []const u8, scratch1: []u8, scratch2: []u8) void {
    var tcp: usize = 1;
    var tc_iter: u32 = 0;
    while (tcp < tc_arr.len and tc_iter < 32) : (tc_iter += 1) {
        tokenizer_mod.skip_ws(tc_arr, &tcp);
        if (tcp >= tc_arr.len or tc_arr[tcp] == ']') break;
        const tc_start = tcp;
        tokenizer_mod.skip_json_value(tc_arr, &tcp);
        const tc_obj = tc_arr[tc_start..tcp];
        const fn_obj = extract_raw_field(tc_obj, "function") orelse tc_obj;
        var fname_buf: [256]u8 = undefined;
        const fname = extract_string_field(fn_obj, "name", &fname_buf) orelse "";
        if (fname.len > 0) {
            // Keep entire XML body in ONE contiguous data segment (exact match to encoding_qwen4.py line 460!)
            var bw = tiger.ByteWriter.init(scratch2);
            _ = bw.try_append_slice("<function=");
            _ = bw.try_append_slice(fname);
            _ = bw.try_append_slice(">\n");

            if (extract_raw_field(fn_obj, "arguments")) |args_raw| {
                var args_obj: []const u8 = &.{};
                if (args_raw.len >= 2 and args_raw[0] == '"') {
                    var ap: usize = 0;
                    if (tokenizer_mod.parse_json_string(args_raw, &ap, scratch1)) |unescaped| {
                        args_obj = trim_ascii_ws(unescaped);
                    }
                } else {
                    args_obj = trim_ascii_ws(args_raw);
                }

                if (args_obj.len >= 2 and args_obj[0] == '{') {
                    var p: usize = 1;
                    var p_iter: u32 = 0;
                    var pkey_buf: [256]u8 = undefined;
                    while (p < args_obj.len and p_iter < 128) : (p_iter += 1) {
                        tokenizer_mod.skip_ws(args_obj, &p);
                        if (p >= args_obj.len or args_obj[p] == '}') break;
                        const pk = tokenizer_mod.parse_json_string(args_obj, &p, &pkey_buf) orelse break;
                        tokenizer_mod.skip_ws(args_obj, &p);
                        if (p < args_obj.len and args_obj[p] == ':') p += 1;
                        tokenizer_mod.skip_ws(args_obj, &p);
                        const vs = p;
                        tokenizer_mod.skip_json_value(args_obj, &p);
                        const v_raw = trim_ascii_ws(args_obj[vs..p]);

                        _ = bw.try_append_slice("<parameter=");
                        _ = bw.try_append_slice(pk);
                        _ = bw.try_append_slice(">\n");
                        if (v_raw.len >= 2 and v_raw[0] == '"') {
                            var vp: usize = 0;
                            const rem = bw.buffer[bw.length..];
                            if (tokenizer_mod.parse_json_string(v_raw, &vp, rem)) |vstr| {
                                bw.length += vstr.len;
                            }
                        } else {
                            _ = bw.try_append_slice(v_raw);
                        }
                        _ = bw.try_append_slice("\n</parameter>\n");

                        tokenizer_mod.skip_ws(args_obj, &p);
                        if (p < args_obj.len and args_obj[p] == ',') p += 1;
                    }
                }
            }

            _ = bw.try_append_slice("</function>\n");
            enc.sp("<tool_call>\n");
            enc.dt(bw.slice());
            enc.sp("</tool_call>");
        }

        tokenizer_mod.skip_ws(tc_arr, &tcp);
        if (tcp < tc_arr.len and tc_arr[tcp] == ',') tcp += 1;
    }
}

fn find_tool_call_order(tc_arr: []const u8, target_id: []const u8) ?usize {
    var tcp: usize = 1;
    var idx: usize = 0;
    while (tcp < tc_arr.len and idx < 32) : (idx += 1) {
        tokenizer_mod.skip_ws(tc_arr, &tcp);
        if (tcp >= tc_arr.len or tc_arr[tcp] == ']') break;
        const s = tcp;
        tokenizer_mod.skip_json_value(tc_arr, &tcp);
        const tc_obj = tc_arr[s..tcp];
        var id_b: [128]u8 = undefined;
        if (extract_string_field(tc_obj, "id", &id_b)) |id_val| {
            if (std.mem.eql(u8, id_val, target_id)) return idx;
        }
        tokenizer_mod.skip_ws(tc_arr, &tcp);
        if (tcp < tc_arr.len and tc_arr[tcp] == ',') tcp += 1;
    }
    return null;
}

/// Look up JSON schema `"type"` for `(func_name, param_key)` in request's `tools` array.
fn lookup_param_schema_type(tools_json: []const u8, func_name: []const u8, param_key: []const u8) ?[]const u8 {
    if (tools_json.len < 2 or tools_json[0] != '[') return null;
    var tp: usize = 1;
    var t_iter: u32 = 0;
    while (tp < tools_json.len and t_iter < 256) : (t_iter += 1) {
        tokenizer_mod.skip_ws(tools_json, &tp);
        if (tp >= tools_json.len or tools_json[tp] == ']') break;
        const ts = tp;
        tokenizer_mod.skip_json_value(tools_json, &tp);
        const tool_obj = tools_json[ts..tp];
        const fn_obj = extract_raw_field(tool_obj, "function") orelse tool_obj;
        var nb: [256]u8 = undefined;
        if (extract_string_field(fn_obj, "name", &nb)) |nm| {
            if (std.mem.eql(u8, nm, func_name)) {
                if (extract_raw_field(fn_obj, "parameters")) |params_obj| {
                    if (extract_raw_field(params_obj, "properties")) |props_obj| {
                        if (extract_raw_field(props_obj, param_key)) |prop_schema| {
                            if (extract_raw_field(prop_schema, "type")) |type_raw| {
                                if (type_raw.len >= 2 and type_raw[0] == '"' and type_raw[type_raw.len - 1] == '"') {
                                    return type_raw[1 .. type_raw.len - 1];
                                }
                            }
                        }
                    }
                }
                return null;
            }
        }
        tokenizer_mod.skip_ws(tools_json, &tp);
        if (tp < tools_json.len and tools_json[tp] == ',') tp += 1;
    }
    return null;
}

/// Returns true if `s` is a valid non-string JSON literal (null, bool, number, balanced object/array).
fn is_valid_json_nonstring(s: []const u8) bool {
    if (s.len == 0) return false;
    if (std.mem.eql(u8, s, "true") or std.mem.eql(u8, s, "false") or std.mem.eql(u8, s, "null")) return true;
    if (s[0] == '{' or s[0] == '[') {
        var stack_buf: [4096]u8 = undefined;
        var fba = std.heap.FixedBufferAllocator.init(&stack_buf);
        return std.json.Scanner.validate(fba.allocator(), s) catch false;
    }
    // Check strict JSON number: -?(0|[1-9][0-9]*)(.[0-9]+)?([eE][+-]?[0-9]+)?
    var i: usize = 0;
    if (s[i] == '-') {
        i += 1;
        if (i >= s.len) return false;
    }
    if (s[i] == '0') {
        i += 1;
    } else if (s[i] >= '1' and s[i] <= '9') {
        i += 1;
        while (i < s.len and s[i] >= '0' and s[i] <= '9') : (i += 1) {}
    } else {
        return false;
    }
    if (i < s.len and s[i] == '.') {
        i += 1;
        if (i >= s.len or s[i] < '0' or s[i] > '9') return false;
        while (i < s.len and s[i] >= '0' and s[i] <= '9') : (i += 1) {}
    }
    if (i < s.len and (s[i] == 'e' or s[i] == 'E')) {
        i += 1;
        if (i < s.len and (s[i] == '+' or s[i] == '-')) i += 1;
        if (i >= s.len or s[i] < '0' or s[i] > '9') return false;
        while (i < s.len and s[i] >= '0' and s[i] <= '9') : (i += 1) {}
    }
    return i == s.len;
}

// --- Low-Level Socket, UTF-8 & Iterative JSON Helpers ---

fn send_all(sock: tiger.SOCKET, data: []const u8) bool {
    var sent: usize = 0;
    while (sent < data.len) {
        const chunk: i32 = @intCast(@min(data.len - sent, 65536));
        const n = tiger.send(sock, data[sent..].ptr, chunk, 0);
        if (n <= 0) return false;
        sent += @intCast(n);
    }
    return true;
}

fn send_json_response(sock: tiger.SOCKET, status_code: u16, body: []const u8) void {
    const status_text: []const u8 = switch (status_code) {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        else => "OK",
    };
    var hdr_buf: [512]u8 = undefined;
    const hdr = std.fmt.bufPrint(&hdr_buf, "HTTP/1.1 {d} {s}\r\n" ++
        "Content-Type: application/json; charset=utf-8\r\n" ++
        "Access-Control-Allow-Origin: *\r\n" ++
        "Access-Control-Allow-Headers: Authorization, Content-Type, X-API-Key, HTTP-Referer, X-Title\r\n" ++
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" ++
        "Content-Length: {d}\r\nConnection: close\r\n\r\n", .{ status_code, status_text, body.len }) catch return;
    _ = send_all(sock, hdr);
    _ = send_all(sock, body);
}

fn send_error_json(sock: tiger.SOCKET, status_code: u16, message: []const u8, err_type: []const u8, buf: []u8) void {
    var bw = tiger.ByteWriter.init(buf);
    bw.append_slice("{\"error\":{\"message\":");
    bw.append_json_escaped(message);
    bw.append_slice(",\"type\":");
    bw.append_json_escaped(err_type);
    bw.append_slice("}}");
    send_json_response(sock, status_code, bw.slice());
}

fn send_sse_headers(sock: tiger.SOCKET) bool {
    return send_all(sock, "HTTP/1.1 200 OK\r\n" ++
        "Content-Type: text/event-stream; charset=utf-8\r\n" ++
        "Cache-Control: no-cache\r\n" ++
        "Access-Control-Allow-Origin: *\r\n" ++
        "Access-Control-Allow-Headers: Authorization, Content-Type, X-API-Key, HTTP-Referer, X-Title\r\n" ++
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" ++
        "Connection: close\r\n\r\n");
}

fn valid_utf8_prefix_len(s: []const u8) usize {
    const n = s.len;
    if (n == 0) return 0;
    const check = @min(n, 3);
    var back: usize = 1;
    while (back <= check) : (back += 1) {
        const c = s[n - back];
        if ((c & 0x80) == 0) return n;
        if ((c & 0xC0) == 0xC0) {
            const expected: usize = if ((c & 0xE0) == 0xC0) 2 else if ((c & 0xF0) == 0xE0) 3 else if ((c & 0xF8) == 0xF0) 4 else 1;
            return if (back < expected) (n - back) else n;
        }
    }
    return n;
}

fn fill_random_hex(state: *u64, out: []u8) void {
    const hex = "0123456789abcdef";
    for (out) |*dst| {
        state.* ^= state.* >> 12;
        state.* ^= state.* << 25;
        state.* ^= state.* >> 27;
        const v = state.* *% 0x2545F4914F6CDD1D;
        dst.* = hex[@intCast((v >> 60) & 0x0f)];
    }
}

fn trim_ascii_ws(s: []const u8) []const u8 {
    var a: usize = 0;
    var b: usize = s.len;
    while (a < b and (s[a] == ' ' or s[a] == '\t' or s[a] == '\r' or s[a] == '\n')) : (a += 1) {}
    while (b > a and (s[b - 1] == ' ' or s[b - 1] == '\t' or s[b - 1] == '\r' or s[b - 1] == '\n')) : (b -= 1) {}
    return s[a..b];
}

fn eql_ignore_case(a: []const u8, b: []const u8) bool {
    if (a.len != b.len) return false;
    for (a, b) |ca, cb| {
        const la = if (ca >= 'A' and ca <= 'Z') ca + 32 else ca;
        const lb = if (cb >= 'A' and cb <= 'Z') cb + 32 else cb;
        if (la != lb) return false;
    }
    return true;
}

fn contains_ignore_case(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (eql_ignore_case(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

fn has_non_empty_json_array(arr: []const u8) bool {
    if (arr.len < 2 or arr[0] != '[') return false;
    var pos: usize = 1;
    tokenizer_mod.skip_ws(arr, &pos);
    return pos < arr.len and arr[pos] != ']';
}

fn parse_json_i64_opt(data: []const u8, pos: *usize) ?i64 {
    tokenizer_mod.skip_ws(data, pos);
    if (pos.* + 4 <= data.len and std.mem.eql(u8, data[pos.* .. pos.* + 4], "null")) {
        pos.* += 4;
        return null;
    }
    const start = pos.*;
    tokenizer_mod.skip_json_value(data, pos);
    const raw = trim_ascii_ws(data[start..pos.*]);
    if (raw.len == 0) return null;
    return std.fmt.parseInt(i64, raw, 10) catch blk: {
        const f = std.fmt.parseFloat(f64, raw) catch break :blk null;
        if (!std.math.isFinite(f) or f < -9.0e18 or f > 9.0e18) break :blk null;
        break :blk @intFromFloat(f);
    };
}

fn parse_json_f64_opt(data: []const u8, pos: *usize) ?f64 {
    tokenizer_mod.skip_ws(data, pos);
    if (pos.* + 4 <= data.len and std.mem.eql(u8, data[pos.* .. pos.* + 4], "null")) {
        pos.* += 4;
        return null;
    }
    const start = pos.*;
    tokenizer_mod.skip_json_value(data, pos);
    const raw = trim_ascii_ws(data[start..pos.*]);
    if (raw.len == 0) return null;
    return std.fmt.parseFloat(f64, raw) catch null;
}

fn parse_json_bool(data: []const u8, pos: *usize) bool {
    return parse_json_bool_opt(data, pos) orelse false;
}

fn parse_json_bool_opt(data: []const u8, pos: *usize) ?bool {
    tokenizer_mod.skip_ws(data, pos);
    if (pos.* + 4 <= data.len and std.mem.eql(u8, data[pos.* .. pos.* + 4], "true")) {
        pos.* += 4;
        return true;
    }
    if (pos.* + 5 <= data.len and std.mem.eql(u8, data[pos.* .. pos.* + 5], "false")) {
        pos.* += 5;
        return false;
    }
    tokenizer_mod.skip_json_value(data, pos);
    return null;
}

test "qwen4_server JSON, chunked, UTF-8, and image_url safety checks" {
    // Strict JSON non-string check rejects shell/broken brackets and accepts valid JSON
    try std.testing.expect(!is_valid_json_nonstring("[ -f foo ]"));
    try std.testing.expect(!is_valid_json_nonstring("{hello"));
    try std.testing.expect(!is_valid_json_nonstring("{]"));
    try std.testing.expect(is_valid_json_nonstring("{\"a\":1,\"b\":[true,null]}"));
    try std.testing.expect(is_valid_json_nonstring("[1, 2, 3]"));
    try std.testing.expect(is_valid_json_nonstring("42"));

    // parse_json_i64_opt rejects out-of-range floats and NaN/Inf
    for ([_][]const u8{ "1e30", "NaN", "Infinity", "-1e30" }) |bad| {
        var p: usize = 0;
        try std.testing.expect(parse_json_i64_opt(bad, &p) == null);
    }

    // Overflowing chunk size returns false instead of wrapping
    try std.testing.expect(!chunked_body_complete("ffffffffffffffff\r\nabc\r\n0\r\n\r\n"));
    try std.testing.expect(chunked_body_complete("3\r\nabc\r\n0\r\n\r\n"));

    // UTF-8 prefix alignment avoids splitting multi-byte codepoints
    const s = "Hello \xE4\xBD\xA0\xE5\xA5\xBD"; // "Hello 你好"
    try std.testing.expectEqual(@as(usize, 9), valid_utf8_prefix_len(s[0..10]));

    // HTTP image_url rejects local/UNC paths
    var ids: [32]i32 = undefined;
    var enc: Q4PromptEncoder = .{ .tok = undefined, .scratch = undefined, .out_ids = &ids };
    enc.emit_image_url("C:\\Windows\\win.ini");
    try std.testing.expect(enc.vision_err);
    enc.vision_err = false;
    enc.emit_image_url("\\\\attacker\\share\\a.png");
    try std.testing.expect(enc.vision_err);
}

fn parse_stop_field(data: []const u8, pos: *usize, stops: *StopList) void {
    tokenizer_mod.skip_ws(data, pos);
    var tmp: [stop_sequence_max_bytes]u8 = undefined;
    if (pos.* < data.len and data[pos.*] == '"') {
        if (tokenizer_mod.parse_json_string(data, pos, &tmp)) |s| stops.add(s);
    } else if (pos.* < data.len and data[pos.*] == '[') {
        pos.* += 1;
        var iter: u32 = 0;
        while (pos.* < data.len and iter < 32) : (iter += 1) {
            tokenizer_mod.skip_ws(data, pos);
            if (pos.* < data.len and data[pos.*] == ']') {
                pos.* += 1;
                break;
            }
            if (data[pos.*] == '"') {
                if (tokenizer_mod.parse_json_string(data, pos, &tmp)) |s| stops.add(s);
            } else {
                tokenizer_mod.skip_json_value(data, pos);
            }
            tokenizer_mod.skip_ws(data, pos);
            if (pos.* < data.len and data[pos.*] == ',') pos.* += 1;
        }
    } else {
        tokenizer_mod.skip_json_value(data, pos);
    }
}

fn extract_raw_field(obj: []const u8, target_key: []const u8) ?[]const u8 {
    var pos: usize = 0;
    tokenizer_mod.skip_ws(obj, &pos);
    if (pos >= obj.len or obj[pos] != '{') return null;
    pos += 1;
    var kbuf: [128]u8 = undefined;
    var iter: u32 = 0;
    while (pos < obj.len and iter < 64) : (iter += 1) {
        tokenizer_mod.skip_ws(obj, &pos);
        if (pos >= obj.len or obj[pos] == '}') break;
        const k = tokenizer_mod.parse_json_string(obj, &pos, &kbuf) orelse break;
        tokenizer_mod.skip_ws(obj, &pos);
        if (pos < obj.len and obj[pos] == ':') pos += 1;
        tokenizer_mod.skip_ws(obj, &pos);
        const vs = pos;
        tokenizer_mod.skip_json_value(obj, &pos);
        if (std.mem.eql(u8, k, target_key)) return obj[vs..pos];
        tokenizer_mod.skip_ws(obj, &pos);
        if (pos < obj.len and obj[pos] == ',') pos += 1;
    }
    return null;
}

fn extract_string_field(obj: []const u8, target_key: []const u8, out_buf: []u8) ?[]const u8 {
    const raw = extract_raw_field(obj, target_key) orelse return null;
    if (raw.len < 2 or raw[0] != '"') return null;
    var p: usize = 0;
    return tokenizer_mod.parse_json_string(raw, &p, out_buf);
}

fn extract_bool_field(obj: []const u8, target_key: []const u8) ?bool {
    const raw = trim_ascii_ws(extract_raw_field(obj, target_key) orelse return null);
    if (std.mem.eql(u8, raw, "true")) return true;
    if (std.mem.eql(u8, raw, "false")) return false;
    return null;
}

fn extract_text_or_parts_field(obj: []const u8, target_key: []const u8, out_buf: []u8) ?[]const u8 {
    const raw = extract_raw_field(obj, target_key) orelse return null;
    if (raw.len == 0 or std.mem.eql(u8, raw, "null")) return null;
    if (raw[0] == '"') {
        var p: usize = 0;
        return tokenizer_mod.parse_json_string(raw, &p, out_buf);
    }
    if (raw[0] == '[') {
        var w = tiger.ByteWriter.init(out_buf);
        var ap: usize = 1;
        var iter: u32 = 0;
        while (ap < raw.len and iter < 64) : (iter += 1) {
            tokenizer_mod.skip_ws(raw, &ap);
            if (ap >= raw.len or raw[ap] == ']') break;
            if (raw[ap] == '"') {
                const rem = w.buffer[w.length..];
                if (tokenizer_mod.parse_json_string(raw, &ap, rem)) |ps| w.length += ps.len;
            } else if (raw[ap] == '{') {
                const ps = ap;
                tokenizer_mod.skip_json_value(raw, &ap);
                if (extract_raw_field(raw[ps..ap], "text")) |t_raw| {
                    if (t_raw.len >= 2 and t_raw[0] == '"') {
                        var tp: usize = 0;
                        const rem = w.buffer[w.length..];
                        if (tokenizer_mod.parse_json_string(t_raw, &tp, rem)) |ts| w.length += ts.len;
                    }
                }
            } else {
                tokenizer_mod.skip_json_value(raw, &ap);
            }
            tokenizer_mod.skip_ws(raw, &ap);
            if (ap < raw.len and raw[ap] == ',') ap += 1;
        }
        return w.slice();
    }
    return null;
}
