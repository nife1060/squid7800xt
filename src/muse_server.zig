// TigerStyle Zero-Malloc Winsock2 OpenAI + llama.cpp HTTP/SSE Server for Muse Glimmer 1.5!
// Supports:
//   - /health, /v1/health, /props, /v1/props, /slots, /v1/slots, /v1/models, /models
//   - /v1/chat/completions, /chat/completions (streaming SSE & non-streaming JSON)
//   - Official Muse Glimmer 1.5 chat_template.jinja protocol:
//     * reasoning_content split (to=self vs to=user / to=commentary)
//     * OpenAI tools -> Muse <atem:function_calls> schemas + valid recipients
//     * Multi-part content arrays, assistant tool_calls, and role="tool" (<tool_output>)
//     * Streaming & non-streaming <atem:function_calls> parser with schema-aware JSON typing
//   - Live KV + SWA/DFlash Prefill-Snapshot prefix caching (cached_tokens + timings + console logs)
//   - Zero-weight-edit --abliterate / --abliterate-clamped

const std = @import("std");
const engine_mod = @import("engine.zig");
const http = @import("http_common.zig");
const mc = @import("muse_constants.zig");
const muse_engine = @import("muse_engine.zig");
const muse_tokenizer = @import("muse_tokenizer.zig");
const tiger = @import("tiger.zig");
const tokenizer_mod = @import("tokenizer.zig");

pub const ServerConfig = struct {
    host: []const u8 = "127.0.0.1",
    port: u16 = 8000,
    model_name: []const u8 = "muse-glimmer-1.5-30b",
    api_key: []const u8 = "",
    default_effort: []const u8 = "xhigh",
    default_mtp: u32 = mc.dflash_draft_tokens,
    default_temperature: f32 = 0.0,
    context_tokens_max: u32 = 262144,
};

const max_tool_calls: usize = 32;

const ParsedToolCall = struct {
    id_hex: [16]u8 = @splat('0'),
    name_offset: usize = 0,
    name_len: usize = 0,
    args_offset: usize = 0,
    args_len: usize = 0,
};

const MuseOutputParser = struct {
    tok: *const muse_tokenizer.MuseTokenizer,
    tools_json: []const u8,
    // Optional streaming socket (null for non-streaming)
    sock: tiger.SOCKET = tiger.INVALID_SOCKET,
    model_name: []const u8 = "",
    id_str: []const u8 = "",
    created: i64 = 0,
    sse_buf: []u8 = &.{},
    stream: bool = false,
    sent_role: bool = false,
    ok: bool = true,

    // Message header state
    in_header: bool = true,
    in_reasoning: bool = false,
    in_tool_recipient: bool = false,
    hdr_buf: [128]u8 = undefined,
    hdr_len: usize = 0,
    utf8_pending: [16]u8 = undefined,
    utf8_pending_len: usize = 0,

    // Accumulated buffers
    content_writer: tiger.ByteWriter,
    reasoning_writer: tiger.ByteWriter,
    tool_raw_writer: tiger.ByteWriter,
    tool_store_writer: tiger.ByteWriter,
    tool_calls: [max_tool_calls]ParsedToolCall = undefined,
    tool_call_count: usize = 0,
    prng: u64 = 0x9E3779B97F4A7C15,

    fn ensure_role_sent(self: *MuseOutputParser) bool {
        if (!self.stream or self.sent_role) return true;
        if (!http.send_chat_sse_delta(self.sock, self.sse_buf, self.id_str, self.created, self.model_name, .role, "assistant", null, null)) {
            self.ok = false;
            return false;
        }
        self.sent_role = true;
        return true;
    }

    fn emit_text_chunk(self: *MuseOutputParser, chunk: []const u8) void {
        if (chunk.len == 0 or !self.ok) return;
        if (self.in_reasoning) {
            _ = self.reasoning_writer.try_append_slice(chunk);
        } else {
            _ = self.content_writer.try_append_slice(chunk);
        }
        if (self.stream) {
            if (!self.ensure_role_sent()) return;
            const kind: http.DeltaKind = if (self.in_reasoning) .reasoning else .content;
            if (!http.send_chat_sse_delta(self.sock, self.sse_buf, self.id_str, self.created, self.model_name, kind, chunk, null, null)) {
                self.ok = false;
            }
        }
    }

    fn flush_utf8(self: *MuseOutputParser) void {
        if (self.utf8_pending_len == 0) return;
        const chunk = self.utf8_pending[0..self.utf8_pending_len];
        self.utf8_pending_len = 0;
        self.emit_text_chunk(chunk);
    }

    fn flush_pending_tool_raw(self: *MuseOutputParser) void {
        if (!self.in_tool_recipient) return;
        const raw = self.tool_raw_writer.slice();
        if (raw.len > 0) {
            self.parse_atem_block(raw);
        }
        self.tool_raw_writer.length = 0;
        self.in_tool_recipient = false;
    }

    fn on_token(ctx_raw: *anyopaque, token_id: i32) bool {
        const self: *MuseOutputParser = @ptrCast(@alignCast(ctx_raw));
        if (!self.ok) return false;

        if (token_id == mc.eot_token_id or token_id == mc.eos_token_id) {
            self.flush_utf8();
            self.flush_pending_tool_raw();
            return false;
        }
        if (token_id == mc.eom_token_id or token_id == mc.start_token_id) {
            self.flush_utf8();
            self.flush_pending_tool_raw();
            self.in_header = true;
            self.hdr_len = 0;
            return true;
        }
        if (token_id == mc.message_token_id) {
            const hdr = http.trim_ascii_ws(self.hdr_buf[0..self.hdr_len]);
            self.in_reasoning = (std.mem.indexOf(u8, hdr, "to=self") != null);
            self.in_tool_recipient = false;
            if (!self.in_reasoning) {
                if (std.mem.indexOf(u8, hdr, "to=")) |ti| {
                    const rcpt = http.trim_ascii_ws(hdr[ti + 3 ..]);
                    if (rcpt.len > 0 and !std.mem.eql(u8, rcpt, "user") and !std.mem.eql(u8, rcpt, "commentary") and !std.mem.eql(u8, rcpt, "self")) {
                        self.in_tool_recipient = true;
                        self.tool_raw_writer.length = 0;
                    }
                }
            }
            self.in_header = false;
            self.hdr_len = 0;
            return true;
        }

        const bytes = self.tok.decode_token_bytes(token_id, true);
        if (bytes.len == 0) return true;

        if (self.in_header) {
            const take = @min(bytes.len, self.hdr_buf.len - self.hdr_len);
            @memcpy(self.hdr_buf[self.hdr_len .. self.hdr_len + take], bytes[0..take]);
            self.hdr_len += take;
            return true;
        }

        if (self.in_tool_recipient) {
            _ = self.tool_raw_writer.try_append_slice(bytes);
            return true;
        }

        // UTF-8 safe streaming buffer
        var combined: [256]u8 = undefined;
        var comb_len: usize = 0;
        if (self.utf8_pending_len > 0) {
            @memcpy(combined[0..self.utf8_pending_len], self.utf8_pending[0..self.utf8_pending_len]);
            comb_len = self.utf8_pending_len;
            self.utf8_pending_len = 0;
        }
        const copy_len = @min(bytes.len, combined.len - comb_len);
        @memcpy(combined[comb_len .. comb_len + copy_len], bytes[0..copy_len]);
        comb_len += copy_len;

        const valid_len = http.valid_utf8_prefix_len(combined[0..comb_len]);
        const rem = comb_len - valid_len;
        if (rem > 0 and rem <= self.utf8_pending.len) {
            @memcpy(self.utf8_pending[0..rem], combined[valid_len..comb_len]);
            self.utf8_pending_len = rem;
        }
        if (valid_len > 0) self.emit_text_chunk(combined[0..valid_len]);
        return self.ok;
    }

    fn finish(self: *MuseOutputParser) void {
        self.flush_utf8();
        self.flush_pending_tool_raw();
        // Also fallback-parse if model emitted <atem:function_calls> inside content without to=<tool> header
        if (self.tool_call_count == 0 and std.mem.indexOf(u8, self.content_writer.slice(), "<atem:invoke") != null) {
            self.parse_atem_block(self.content_writer.slice());
        }
    }

    fn parse_atem_block(self: *MuseOutputParser, raw: []const u8) void {
        const inv_open = "<atem:invoke ";
        const inv_close = "</atem:invoke>";
        var pos: usize = 0;
        while (pos < raw.len and self.tool_call_count < max_tool_calls) {
            const idx = std.mem.indexOfPos(u8, raw, pos, inv_open) orelse break;
            const gt_idx = std.mem.indexOfScalarPos(u8, raw, idx + inv_open.len, '>') orelse break;
            const attr_slice = raw[idx + inv_open.len .. gt_idx];
            var fn_name_buf: [256]u8 = undefined;
            const fn_name = extract_xml_attr(attr_slice, "name", &fn_name_buf) orelse {
                pos = gt_idx + 1;
                continue;
            };
            const body_start = gt_idx + 1;
            const body_end = std.mem.indexOfPos(u8, raw, body_start, inv_close) orelse raw.len;
            const body = raw[body_start..body_end];

            const saved_len = self.tool_store_writer.length;
            var tc: ParsedToolCall = .{};
            http.fill_random_hex(&self.prng, &tc.id_hex);
            tc.name_offset = self.tool_store_writer.length;
            if (!self.tool_store_writer.try_append_slice(fn_name)) {
                self.tool_store_writer.length = saved_len;
                break;
            }
            tc.name_len = fn_name.len;
            tc.args_offset = self.tool_store_writer.length;
            if (!self.tool_store_writer.try_append_byte('{')) {
                self.tool_store_writer.length = saved_len;
                break;
            }

            const p_open = "<atem:parameter ";
            const p_close = "</atem:parameter>";
            var ppos: usize = 0;
            var n_params: usize = 0;
            while (ppos < body.len) {
                const pi = std.mem.indexOfPos(u8, body, ppos, p_open) orelse break;
                const pgt = std.mem.indexOfScalarPos(u8, body, pi + p_open.len, '>') orelse break;
                var pk_buf: [256]u8 = undefined;
                const pk = extract_xml_attr(body[pi + p_open.len .. pgt], "name", &pk_buf) orelse {
                    ppos = pgt + 1;
                    continue;
                };
                const v_start = pgt + 1;
                const v_end = std.mem.indexOfPos(u8, body, v_start, p_close) orelse body.len;
                const p_val = body[v_start..v_end];

                if (pk.len > 0) {
                    if (n_params > 0 and !self.tool_store_writer.try_append_byte(',')) {
                        self.tool_store_writer.length = saved_len;
                        return;
                    }
                    if (!self.tool_store_writer.try_append_json_escaped(pk) or !self.tool_store_writer.try_append_byte(':')) {
                        self.tool_store_writer.length = saved_len;
                        return;
                    }
                    const schema_type = lookup_param_schema_type(self.tools_json, fn_name, pk);
                    const force_string = (schema_type != null and std.mem.eql(u8, schema_type.?, "string"));
                    const trimmed = http.trim_ascii_ws(p_val);
                    const val_ok = if (!force_string and is_valid_json_nonstring(trimmed))
                        self.tool_store_writer.try_append_slice(trimmed)
                    else
                        self.tool_store_writer.try_append_json_escaped(p_val);
                    if (!val_ok) {
                        self.tool_store_writer.length = saved_len;
                        return;
                    }
                    n_params += 1;
                }
                ppos = if (v_end < body.len) (v_end + p_close.len) else body.len;
            }

            if (!self.tool_store_writer.try_append_byte('}')) {
                self.tool_store_writer.length = saved_len;
                break;
            }
            tc.args_len = self.tool_store_writer.length - tc.args_offset;
            const tc_idx = self.tool_call_count;
            self.tool_calls[tc_idx] = tc;
            self.tool_call_count += 1;

            if (self.stream and self.ok) {
                if (self.ensure_role_sent()) {
                    const nm = self.tool_store_writer.buffer[tc.name_offset .. tc.name_offset + tc.name_len];
                    const ag = self.tool_store_writer.buffer[tc.args_offset .. tc.args_offset + tc.args_len];
                    if (!http.send_chat_sse_tool_call_item(self.sock, self.sse_buf, self.id_str, self.created, self.model_name, tc_idx, &tc.id_hex, nm, ag)) {
                        self.ok = false;
                    }
                }
            }
            pos = if (body_end < raw.len) (body_end + inv_close.len) else raw.len;
        }
    }
};

pub fn run(eng: *muse_engine.MuseEngine, tok: *const muse_tokenizer.MuseTokenizer, cfg: ServerConfig) void {
    var wsa: tiger.WSAData = std.mem.zeroes(tiger.WSAData);
    tiger.assert(tiger.WSAStartup(0x0202, &wsa) == 0);
    defer _ = tiger.WSACleanup();

    var listeners = http.ListenerSet.bind(cfg.host, cfg.port);
    if (listeners.count == 0) {
        tiger.print_stderr("[muse_server] Failed to bind {s}:{d}\n", .{ cfg.host, cfg.port });
        return;
    }
    defer listeners.close();

    tiger.print_stdout(
        "[muse_server] Listening on http://{s}:{d}/v1 | model={s} | ctx={d} | mtp={d} | effort={s} | abliterate={s} | prefix_cache={s} | adaptive_spec={s}\n",
        .{
            cfg.host,
            cfg.port,
            cfg.model_name,
            cfg.context_tokens_max,
            cfg.default_mtp,
            cfg.default_effort,
            if (eng.weights.ablation.loaded) "on" else "off",
            if (eng.prefix_cache_enabled) "on" else "off",
            if (eng.adaptive_spec) "on" else "off",
        },
    );

    const req_buf = tiger.alloc_host_zeroed(u8, 16 * 1024 * 1024);
    defer tiger.free_host_slice(u8, req_buf);
    const chunk_buf = tiger.alloc_host_zeroed(u8, 16 * 1024 * 1024);
    defer tiger.free_host_slice(u8, chunk_buf);
    const resp_buf = tiger.alloc_host_zeroed(u8, 4 * 1024 * 1024);
    defer tiger.free_host_slice(u8, resp_buf);
    const sse_buf = tiger.alloc_host_zeroed(u8, 512 * 1024);
    defer tiger.free_host_slice(u8, sse_buf);
    const prompt_str_buf = tiger.alloc_host_zeroed(u8, 8 * 1024 * 1024);
    defer tiger.free_host_slice(u8, prompt_str_buf);
    const reason_buf = tiger.alloc_host_zeroed(u8, 1 * 1024 * 1024);
    defer tiger.free_host_slice(u8, reason_buf);
    const content_buf = tiger.alloc_host_zeroed(u8, 1 * 1024 * 1024);
    defer tiger.free_host_slice(u8, content_buf);
    const tool_raw_buf = tiger.alloc_host_zeroed(u8, 512 * 1024);
    defer tiger.free_host_slice(u8, tool_raw_buf);
    const tool_store_buf = tiger.alloc_host_zeroed(u8, 1 * 1024 * 1024);
    defer tiger.free_host_slice(u8, tool_store_buf);
    const scratch1 = tiger.alloc_host_zeroed(u8, 2 * 1024 * 1024);
    defer tiger.free_host_slice(u8, scratch1);
    const scratch2 = tiger.alloc_host_zeroed(u8, 1 * 1024 * 1024);
    defer tiger.free_host_slice(u8, scratch2);
    const prompt_ids = tiger.alloc_host_zeroed(i32, cfg.context_tokens_max);
    defer tiger.free_host_slice(i32, prompt_ids);
    const out_ids = tiger.alloc_host_zeroed(i32, 32768);
    defer tiger.free_host_slice(i32, out_ids);

    var tok_scratch = tokenizer_mod.TokenizerScratch.init();
    defer tok_scratch.deinit();

    var req_seq: u64 = 1;
    while (true) {
        const sock = listeners.accept_next();
        if (sock == tiger.INVALID_SOCKET) continue;
        defer _ = tiger.closesocket(sock);

        const req = http.read_http_request(sock, req_buf, chunk_buf) orelse continue;

        if (cfg.api_key.len > 0 and !check_auth(req, cfg.api_key)) {
            http.send_error_json(sock, 401, "Unauthorized", "authentication_error", resp_buf);
            continue;
        }

        if (std.mem.eql(u8, req.method, "OPTIONS")) {
            http.send_cors_preflight(sock);
            continue;
        }

        if (std.mem.eql(u8, req.path, "/") or std.mem.eql(u8, req.path, "/health") or std.mem.eql(u8, req.path, "/v1/health")) {
            http.send_json_response(sock, 200, "{\"status\":\"ok\"}");
            continue;
        }

        if (std.mem.eql(u8, req.path, "/props") or std.mem.eql(u8, req.path, "/v1/props")) {
            var w = tiger.ByteWriter.init(resp_buf);
            w.append_fmt("{{\"default_generation_settings\":{{\"n_ctx\":{d}}},\"total_slots\":1,\"modalities\":{{\"vision\":false,\"audio\":false}}}}", .{cfg.context_tokens_max});
            http.send_json_response(sock, 200, w.slice());
            continue;
        }

        if (std.mem.eql(u8, req.path, "/slots") or std.mem.eql(u8, req.path, "/v1/slots")) {
            var w = tiger.ByteWriter.init(resp_buf);
            w.append_fmt("[{{\"id\":0,\"n_ctx\":{d},\"is_processing\":false,\"n_past\":{d}}}]", .{ cfg.context_tokens_max, eng.pos });
            http.send_json_response(sock, 200, w.slice());
            continue;
        }

        if (std.mem.eql(u8, req.path, "/v1/models") or std.mem.eql(u8, req.path, "/models")) {
            var w = tiger.ByteWriter.init(resp_buf);
            w.append_slice("{\"object\":\"list\",\"data\":[{\"id\":");
            w.append_json_escaped(cfg.model_name);
            w.append_slice(",\"object\":\"model\",\"created\":1766900000,\"owned_by\":\"meta-models\"}]}");
            http.send_json_response(sock, 200, w.slice());
            continue;
        }

        if (std.mem.eql(u8, req.path, "/v1/chat/completions") or std.mem.eql(u8, req.path, "/chat/completions")) {
            const body = req.body;
            const stream = http.extract_bool_field(body, "stream") orelse false;

            var max_tokens: u32 = 4096;
            if (http.extract_raw_field(body, "max_completion_tokens") orelse http.extract_raw_field(body, "max_tokens")) |raw_m| {
                var p: usize = 0;
                if (http.parse_json_i64_opt(raw_m, &p)) |mv| {
                    max_tokens = @intCast(@min(@max(mv, 1), 32768));
                }
            }
            var temp: f32 = cfg.default_temperature;
            if (http.extract_raw_field(body, "temperature")) |raw_t| {
                var p: usize = 0;
                if (http.parse_json_f64_opt(raw_t, &p)) |tv| {
                    temp = @floatCast(@max(tv, 0.0));
                }
            }
            var effort_buf: [32]u8 = undefined;
            const effort = http.extract_string_field(body, "reasoning_effort", &effort_buf) orelse cfg.default_effort;
            const tools_json = http.extract_raw_field(body, "tools") orelse "";

            eng.sample_params.temperature = temp;
            eng.sample_params.seed = @truncate(req_seq *% 2654435761);

            var pw = tiger.ByteWriter.init(prompt_str_buf);
            render_chat_body(&pw, body, tools_json, effort, scratch1, scratch2);

            const n_prompt = tok.encode_into(pw.slice(), true, &tok_scratch, prompt_ids);
            if (n_prompt == 0 or n_prompt + 32 >= cfg.context_tokens_max) {
                http.send_error_json(sock, 400, "Invalid or too-long prompt", "invalid_request_error", resp_buf);
                continue;
            }

            const cur_seq = req_seq;
            var id_buf: [64]u8 = undefined;
            const id_str = std.fmt.bufPrint(&id_buf, "chatcmpl-muse-{d}", .{cur_seq}) catch "chatcmpl-muse";
            req_seq += 1;
            const created: i64 = @intCast(@divTrunc(tiger.clock_monotonic_ns(), 1_000_000_000) + 1766900000);

            var parser: MuseOutputParser = .{
                .tok = tok,
                .tools_json = tools_json,
                .sock = sock,
                .model_name = cfg.model_name,
                .id_str = id_str,
                .created = created,
                .sse_buf = sse_buf,
                .stream = stream,
                .content_writer = tiger.ByteWriter.init(content_buf),
                .reasoning_writer = tiger.ByteWriter.init(reason_buf),
                .tool_raw_writer = tiger.ByteWriter.init(tool_raw_buf),
                .tool_store_writer = tiger.ByteWriter.init(tool_store_buf),
                .prng = cur_seq *% 0x9E3779B97F4A7C15 ^ 0xA0761D6478BD642F,
            };

            if (stream) {
                if (!http.send_sse_headers(sock)) continue;
            }

            const st = eng.generate(prompt_ids[0..n_prompt], max_tokens, cfg.default_mtp, out_ids, MuseOutputParser.on_token, @ptrCast(&parser));
            parser.finish();

            const finish_reason: []const u8 = if (parser.tool_call_count > 0)
                "tool_calls"
            else if (st.generated_tokens >= max_tokens)
                "length"
            else
                "stop";

            const usage_stats: engine_mod.GenerateStats = .{
                .prompt_tokens = st.prompt_tokens,
                .cached_tokens = st.cached_tokens,
                .generated_tokens = st.generated_tokens,
                .prefill_ms = st.prefill_ms,
                .decode_ms = st.decode_ms,
            };

            if (stream) {
                if (parser.ok) {
                    _ = http.send_chat_sse_delta(sock, sse_buf, id_str, created, cfg.model_name, .empty, "", finish_reason, usage_stats);
                    _ = http.send_all(sock, "data: [DONE]\n\n");
                }
            } else {
                var w = tiger.ByteWriter.init(resp_buf);
                w.append_slice("{\"id\":");
                w.append_json_escaped(id_str);
                w.append_fmt(",\"object\":\"chat.completion\",\"created\":{d},\"model\":", .{created});
                w.append_json_escaped(cfg.model_name);
                w.append_slice(",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
                if (parser.content_writer.slice().len == 0 and parser.tool_call_count > 0) {
                    w.append_slice("null");
                } else {
                    w.append_json_escaped(parser.content_writer.slice());
                }
                if (parser.reasoning_writer.slice().len > 0) {
                    w.append_slice(",\"reasoning_content\":");
                    w.append_json_escaped(parser.reasoning_writer.slice());
                }
                if (parser.tool_call_count > 0) {
                    w.append_slice(",\"tool_calls\":[");
                    for (0..parser.tool_call_count) |ti| {
                        if (ti > 0) w.append_byte(',');
                        const tc = parser.tool_calls[ti];
                        const nm = parser.tool_store_writer.buffer[tc.name_offset .. tc.name_offset + tc.name_len];
                        const ag = parser.tool_store_writer.buffer[tc.args_offset .. tc.args_offset + tc.args_len];
                        w.append_slice("{\"id\":\"call_");
                        w.append_slice(&tc.id_hex);
                        w.append_slice("\",\"type\":\"function\",\"function\":{\"name\":");
                        w.append_json_escaped(nm);
                        w.append_slice(",\"arguments\":");
                        w.append_json_escaped(ag);
                        w.append_slice("}}");
                    }
                    w.append_byte(']');
                }
                w.append_slice("},\"finish_reason\":");
                w.append_json_escaped(finish_reason);
                const dec_toks_j: f64 = @floatFromInt(st.generated_tokens -| 1);
                const tps_j: f64 = if (st.decode_ms > 0.0) (dec_toks_j * 1000.0 / st.decode_ms) else 0.0;
                w.append_fmt(
                    "}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}},\"timings\":{{\"prompt_n\":{d},\"prompt_ms\":{d:.2},\"predicted_n\":{d},\"predicted_ms\":{d:.2},\"predicted_per_second\":{d:.2},\"cache_n\":{d}}}}}",
                    .{
                        st.prompt_tokens,
                        st.generated_tokens,
                        st.prompt_tokens + st.generated_tokens,
                        st.cached_tokens,
                        st.prompt_tokens - st.cached_tokens,
                        st.prefill_ms,
                        st.generated_tokens,
                        st.decode_ms,
                        tps_j,
                        st.cached_tokens,
                    },
                );
                http.send_json_response(sock, 200, w.slice());
            }

            const dec_toks: f64 = @floatFromInt(st.generated_tokens -| 1);
            const tps: f64 = if (st.decode_ms > 0.0) (dec_toks * 1000.0 / st.decode_ms) else 0.0;
            const spec_toks: f64 = @floatFromInt(st.total_accepted + st.spec_steps);
            const al: f64 = if (st.spec_steps > 0) (spec_toks / @as(f64, @floatFromInt(st.spec_steps))) else 0.0;
            tiger.print_stdout(
                "[muse_server] req#{d} prompt={d} (cached={d}) gen={d} tools={d} | prefill={d:.0}ms | decode={d:.2} tok/s | spec={d} (AL={d:.2}, lookup={d}) b1={d} | temp={d:.2}\n",
                .{ cur_seq, st.prompt_tokens, st.cached_tokens, st.generated_tokens, parser.tool_call_count, st.prefill_ms, tps, st.spec_steps, al, st.lookup_steps, st.b1_steps, temp },
            );
            continue;
        }

        http.send_error_json(sock, 404, "Not found", "not_found_error", resp_buf);
    }
}

fn check_auth(req: http.ParsedHttp, api_key: []const u8) bool {
    if (req.x_api_key) |k| {
        if (std.mem.eql(u8, k, api_key)) return true;
    }
    if (req.auth_header) |h| {
        if (std.mem.eql(u8, h, api_key)) return true;
        if (h.len > 7 and http.eql_ignore_case(h[0..7], "bearer ") and
            std.mem.eql(u8, http.trim_ascii_ws(h[7..]), api_key))
        {
            return true;
        }
    }
    return false;
}

fn write_esc_header(w: *tiger.ByteWriter, s: []const u8) void {
    var i: usize = 0;
    while (i < s.len) {
        if (i + 1 < s.len and s[i] == '<' and s[i + 1] == '|') {
            _ = w.try_append_slice("< |");
            i += 2;
        } else if (s[i] == '\r' or s[i] == '\n') {
            _ = w.try_append_byte(' ');
            i += 1;
        } else {
            _ = w.try_append_byte(s[i]);
            i += 1;
        }
    }
}

fn write_esc_attr(w: *tiger.ByteWriter, s: []const u8) void {
    var i: usize = 0;
    while (i < s.len) : (i += 1) {
        const c = s[i];
        switch (c) {
            '&' => _ = w.try_append_slice("&amp;"),
            '"' => _ = w.try_append_slice("&quot;"),
            '\'' => _ = w.try_append_slice("&#39;"),
            '<' => _ = w.try_append_slice("&lt;"),
            '>' => _ = w.try_append_slice("&gt;"),
            '\r', '\n' => _ = w.try_append_byte(' '),
            else => _ = w.try_append_byte(c),
        }
    }
}

fn extract_xml_attr(attrs: []const u8, key: []const u8, out_buf: []u8) ?[]const u8 {
    var pos: usize = 0;
    while (pos < attrs.len) {
        const ki = std.mem.indexOfPos(u8, attrs, pos, key) orelse return null;
        var p = ki + key.len;
        while (p < attrs.len and (attrs[p] == ' ' or attrs[p] == '\t')) : (p += 1) {}
        if (p < attrs.len and attrs[p] == '=') {
            p += 1;
            while (p < attrs.len and (attrs[p] == ' ' or attrs[p] == '\t')) : (p += 1) {}
            if (p < attrs.len and (attrs[p] == '"' or attrs[p] == '\'')) {
                const q = attrs[p];
                p += 1;
                const start = p;
                while (p < attrs.len and attrs[p] != q) : (p += 1) {}
                const raw_val = attrs[start..p];
                var w = tiger.ByteWriter.init(out_buf);
                var i: usize = 0;
                while (i < raw_val.len) {
                    if (std.mem.startsWith(u8, raw_val[i..], "&amp;")) {
                        _ = w.try_append_byte('&');
                        i += 5;
                    } else if (std.mem.startsWith(u8, raw_val[i..], "&quot;")) {
                        _ = w.try_append_byte('"');
                        i += 6;
                    } else if (std.mem.startsWith(u8, raw_val[i..], "&#39;")) {
                        _ = w.try_append_byte('\'');
                        i += 5;
                    } else if (std.mem.startsWith(u8, raw_val[i..], "&lt;")) {
                        _ = w.try_append_byte('<');
                        i += 4;
                    } else if (std.mem.startsWith(u8, raw_val[i..], "&gt;")) {
                        _ = w.try_append_byte('>');
                        i += 4;
                    } else {
                        _ = w.try_append_byte(raw_val[i]);
                        i += 1;
                    }
                }
                return w.slice();
            }
        }
        pos = ki + 1;
    }
    return null;
}

fn extract_content_text(msg_obj: []const u8, out_buf: []u8) []const u8 {
    const raw = http.extract_raw_field(msg_obj, "content") orelse return "";
    if (raw.len == 0 or std.mem.eql(u8, raw, "null")) return "";
    if (raw[0] == '"') {
        var p: usize = 0;
        return tokenizer_mod.parse_json_string(raw, &p, out_buf) orelse "";
    }
    if (raw[0] == '[') {
        var w = tiger.ByteWriter.init(out_buf);
        var ap: usize = 1;
        var iter: u32 = 0;
        while (ap < raw.len and iter < 128) : (iter += 1) {
            tokenizer_mod.skip_ws(raw, &ap);
            if (ap >= raw.len or raw[ap] == ']') break;
            if (raw[ap] == '"') {
                const rem = w.buffer[w.length..];
                if (tokenizer_mod.parse_json_string(raw, &ap, rem)) |ps| w.length += ps.len;
            } else if (raw[ap] == '{') {
                const ps = ap;
                tokenizer_mod.skip_json_value(raw, &ap);
                const part = raw[ps..ap];
                if (http.extract_raw_field(part, "text")) |t_raw| {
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
    return "";
}

fn has_non_empty_json_array(arr: []const u8) bool {
    if (arr.len < 2 or arr[0] != '[') return false;
    var pos: usize = 1;
    tokenizer_mod.skip_ws(arr, &pos);
    return pos < arr.len and arr[pos] != ']';
}

fn render_tool_defs_block(w: *tiger.ByteWriter, tools_json: []const u8, first_fn_out: *[128]u8, first_fn_len: *usize) void {
    first_fn_len.* = 0;
    _ = w.try_append_slice("In this environment you have access to a set of tools you can use to answer the user's question.\n\n");
    _ = w.try_append_slice("You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n");
    _ = w.try_append_slice("<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n");
    _ = w.try_append_slice("String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n");
    _ = w.try_append_slice("Here are the functions available in JSONSchema format:\n");
    _ = w.try_append_slice("// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas");

    var tp: usize = 1;
    var iter: u32 = 0;
    while (tp < tools_json.len and iter < 256) : (iter += 1) {
        tokenizer_mod.skip_ws(tools_json, &tp);
        if (tp >= tools_json.len or tools_json[tp] == ']') break;
        const ts = tp;
        tokenizer_mod.skip_json_value(tools_json, &tp);
        const tool_obj = tools_json[ts..tp];
        const fn_obj = http.extract_raw_field(tool_obj, "function") orelse tool_obj;

        var nm_buf: [256]u8 = undefined;
        const nm = http.extract_string_field(fn_obj, "name", &nm_buf) orelse "";
        if (nm.len > 0) {
            if (first_fn_len.* == 0) {
                const take = @min(nm.len, first_fn_out.len);
                @memcpy(first_fn_out[0..take], nm[0..take]);
                first_fn_len.* = take;
            }
            var desc_buf: [16384]u8 = undefined;
            const desc = http.extract_string_field(fn_obj, "description", &desc_buf) orelse "";
            const params_raw = http.extract_raw_field(fn_obj, "parameters") orelse "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";

            _ = w.try_append_slice("\n{\"name\": ");
            _ = w.try_append_json_escaped(nm);
            _ = w.try_append_slice(", \"description\": ");
            _ = w.try_append_json_escaped(desc);
            _ = w.try_append_slice(", \"parameters\": ");
            muse_tokenizer.MuseTokenizer.write_escaped(w, params_raw);
            _ = w.try_append_byte('}');
        }
        tokenizer_mod.skip_ws(tools_json, &tp);
        if (tp < tools_json.len and tools_json[tp] == ',') tp += 1;
    }

    _ = w.try_append_slice("\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n");
    _ = w.try_append_slice("(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n");
    _ = w.try_append_slice("to=example_tool_name_1.example_function_name_1\n\n<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\n");
    _ = w.try_append_slice("to=example_tool_name_2.example_function_name_2\n\n<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\n");
    _ = w.try_append_slice("Tool Use Constraints:\nYou can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.");
}

fn render_atem_tool_calls(w: *tiger.ByteWriter, tc_arr: []const u8, end_token: []const u8, scratch: []u8) void {
    // Count total tool calls so last one gets `end_token` and earlier ones get `<|eom|>`
    var slices: [32][]const u8 = undefined;
    var count: usize = 0;
    var tcp: usize = 1;
    while (tcp < tc_arr.len and count < slices.len) {
        tokenizer_mod.skip_ws(tc_arr, &tcp);
        if (tcp >= tc_arr.len or tc_arr[tcp] == ']') break;
        const s = tcp;
        tokenizer_mod.skip_json_value(tc_arr, &tcp);
        slices[count] = tc_arr[s..tcp];
        count += 1;
        tokenizer_mod.skip_ws(tc_arr, &tcp);
        if (tcp < tc_arr.len and tc_arr[tcp] == ',') tcp += 1;
    }

    for (0..count) |idx| {
        const tc_obj = slices[idx];
        const fn_obj = http.extract_raw_field(tc_obj, "function") orelse tc_obj;
        var fn_buf: [256]u8 = undefined;
        const fname = http.extract_string_field(fn_obj, "name", &fn_buf) orelse continue;

        _ = w.try_append_slice("<|start|>assistant to=");
        write_esc_header(w, fname);
        _ = w.try_append_slice("<|message|><atem:function_calls>\n<atem:invoke name=\"");
        write_esc_attr(w, fname);
        _ = w.try_append_slice("\">\n");

        if (http.extract_raw_field(fn_obj, "arguments")) |args_raw| {
            var args_obj: []const u8 = "";
            if (args_raw.len >= 2 and args_raw[0] == '"') {
                var ap: usize = 0;
                if (tokenizer_mod.parse_json_string(args_raw, &ap, scratch)) |u| args_obj = http.trim_ascii_ws(u);
            } else {
                args_obj = http.trim_ascii_ws(args_raw);
            }
            if (args_obj.len >= 2 and args_obj[0] == '{') {
                var p: usize = 1;
                var iter: u32 = 0;
                var pk_buf: [256]u8 = undefined;
                while (p < args_obj.len and iter < 128) : (iter += 1) {
                    tokenizer_mod.skip_ws(args_obj, &p);
                    if (p >= args_obj.len or args_obj[p] == '}') break;
                    const pk = tokenizer_mod.parse_json_string(args_obj, &p, &pk_buf) orelse break;
                    tokenizer_mod.skip_ws(args_obj, &p);
                    if (p < args_obj.len and args_obj[p] == ':') p += 1;
                    tokenizer_mod.skip_ws(args_obj, &p);
                    const vs = p;
                    tokenizer_mod.skip_json_value(args_obj, &p);
                    const v_raw = http.trim_ascii_ws(args_obj[vs..p]);

                    _ = w.try_append_slice("<atem:parameter name=\"");
                    write_esc_attr(w, pk);
                    _ = w.try_append_slice("\">");
                    if (v_raw.len >= 2 and v_raw[0] == '"') {
                        var vp: usize = 0;
                        // Unescape using second half of scratch
                        const half = scratch.len / 2;
                        if (tokenizer_mod.parse_json_string(v_raw, &vp, scratch[half..])) |vstr| {
                            muse_tokenizer.MuseTokenizer.write_escaped(w, vstr);
                        }
                    } else {
                        muse_tokenizer.MuseTokenizer.write_escaped(w, v_raw);
                    }
                    _ = w.try_append_slice("</atem:parameter>\n");

                    tokenizer_mod.skip_ws(args_obj, &p);
                    if (p < args_obj.len and args_obj[p] == ',') p += 1;
                }
            }
        }
        _ = w.try_append_slice("</atem:invoke>\n</atem:function_calls>");
        _ = w.try_append_slice(if (idx + 1 == count) end_token else "<|eom|>");
    }
}

fn resolve_tool_name_by_id(msg_slices: []const []const u8, target_id: []const u8, out_buf: *[256]u8) ?[]const u8 {
    for (msg_slices) |m| {
        const tc_arr = http.extract_raw_field(m, "tool_calls") orelse continue;
        if (!has_non_empty_json_array(tc_arr)) continue;
        var tcp: usize = 1;
        var iter: u32 = 0;
        while (tcp < tc_arr.len and iter < 32) : (iter += 1) {
            tokenizer_mod.skip_ws(tc_arr, &tcp);
            if (tcp >= tc_arr.len or tc_arr[tcp] == ']') break;
            const s = tcp;
            tokenizer_mod.skip_json_value(tc_arr, &tcp);
            const tc_obj = tc_arr[s..tcp];
            var id_b: [128]u8 = undefined;
            if (http.extract_string_field(tc_obj, "id", &id_b)) |idv| {
                if (std.mem.eql(u8, idv, target_id)) {
                    const fn_obj = http.extract_raw_field(tc_obj, "function") orelse tc_obj;
                    return http.extract_string_field(fn_obj, "name", out_buf);
                }
            }
            tokenizer_mod.skip_ws(tc_arr, &tcp);
            if (tcp < tc_arr.len and tc_arr[tcp] == ',') tcp += 1;
        }
    }
    return null;
}

fn render_chat_body(
    w: *tiger.ByteWriter,
    body: []const u8,
    tools_json: []const u8,
    effort: []const u8,
    scratch1: []u8,
    scratch2: []u8,
) void {
    const strength = muse_tokenizer.MuseTokenizer.effort_to_strength(effort);
    const msgs_raw = http.extract_raw_field(body, "messages") orelse {
        muse_tokenizer.MuseTokenizer.render_single_user_prompt(w, "Hello", effort);
        return;
    };
    if (msgs_raw.len < 2 or msgs_raw[0] != '[') {
        muse_tokenizer.MuseTokenizer.render_single_user_prompt(w, "Hello", effort);
        return;
    }

    // Collect all message object slices (supports up to 1024 turns)
    var msg_slices: [1024][]const u8 = undefined;
    var msg_count: usize = 0;
    var mp: usize = 1;
    while (mp < msgs_raw.len and msg_count < msg_slices.len) {
        tokenizer_mod.skip_ws(msgs_raw, &mp);
        if (mp >= msgs_raw.len or msgs_raw[mp] == ']') break;
        const ms = mp;
        tokenizer_mod.skip_json_value(msgs_raw, &mp);
        if (msgs_raw[ms] == '{') {
            msg_slices[msg_count] = msgs_raw[ms..mp];
            msg_count += 1;
        }
        tokenizer_mod.skip_ws(msgs_raw, &mp);
        if (mp < msgs_raw.len and msgs_raw[mp] == ',') mp += 1;
    }

    // Check if message 0 is system/developer
    var start_idx: usize = 0;
    var sys_instr: []const u8 = "";
    if (msg_count > 0) {
        var r0_b: [64]u8 = undefined;
        const r0 = http.extract_string_field(msg_slices[0], "role", &r0_b) orelse "";
        if (std.mem.eql(u8, r0, "system") or std.mem.eql(u8, r0, "developer")) {
            sys_instr = extract_content_text(msg_slices[0], scratch1);
            start_idx = 1;
        }
    }

    // 1. System prompt (matches Muse Glimmer 1.5 chat_template.jinja)
    _ = w.try_append_slice("<|begin_of_text|><|start|>system<|message|>");
    _ = w.try_append_slice("You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\n");
    if (sys_instr.len > 0) {
        muse_tokenizer.MuseTokenizer.write_escaped(w, sys_instr);
        _ = w.try_append_slice("\n\n");
    }

    const has_tools = has_non_empty_json_array(tools_json);
    var first_fn_buf: [128]u8 = undefined;
    var first_fn_len: usize = 0;
    if (has_tools) {
        render_tool_defs_block(w, tools_json, &first_fn_buf, &first_fn_len);
        _ = w.try_append_slice("\n\n");
    }

    _ = w.try_append_slice("Reasoning strength: ");
    _ = w.try_append_slice(strength);
    _ = w.try_append_slice(".\n\nUse the appropriate recipient for each message:\n\n- \"self\": private reasoning and tool planning.\n- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");
    if (has_tools) {
        _ = w.try_append_slice("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    _ = w.try_append_slice("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: \"self\", \"commentary\"");
    if (has_tools and first_fn_len > 0) {
        _ = w.try_append_slice(", \"[func_name] (e.g., ");
        write_esc_header(w, first_fn_buf[0..first_fn_len]);
        _ = w.try_append_slice(")\"");
    }
    _ = w.try_append_slice(", \"user\".<|eot|>");

    // 2. Conversation turns
    var mi: usize = start_idx;
    while (mi < msg_count) : (mi += 1) {
        const obj = msg_slices[mi];
        var role_b: [64]u8 = undefined;
        const role = http.extract_string_field(obj, "role", &role_b) orelse "user";
        var next_same_role = false;
        if (mi + 1 < msg_count) {
            var nr_b: [64]u8 = undefined;
            const nr = http.extract_string_field(msg_slices[mi + 1], "role", &nr_b) orelse "";
            next_same_role = std.mem.eql(u8, role, nr);
        }
        const end_tok: []const u8 = if (next_same_role) "<|eom|>" else "<|eot|>";

        if (std.mem.eql(u8, role, "user")) {
            const cont = extract_content_text(obj, scratch2);
            _ = w.try_append_slice("<|start|>user<|message|>");
            muse_tokenizer.MuseTokenizer.write_escaped(w, cont);
            _ = w.try_append_slice("<|eot|>");
        } else if (std.mem.eql(u8, role, "system") or std.mem.eql(u8, role, "developer")) {
            const cont = extract_content_text(obj, scratch2);
            _ = w.try_append_slice("<|start|>");
            _ = w.try_append_slice(role);
            _ = w.try_append_slice("<|message|>");
            muse_tokenizer.MuseTokenizer.write_escaped(w, cont);
            _ = w.try_append_slice("<|eot|>");
        } else if (std.mem.eql(u8, role, "tool")) {
            var tname_b: [256]u8 = undefined;
            var tname = http.extract_string_field(obj, "name", &tname_b);
            if (tname == null) {
                var tid_b: [128]u8 = undefined;
                if (http.extract_string_field(obj, "tool_call_id", &tid_b)) |tidv| {
                    tname = resolve_tool_name_by_id(msg_slices[0..mi], tidv, &tname_b) orelse tidv;
                }
            }
            const nm = tname orelse "tool";
            const cont = extract_content_text(obj, scratch2);
            _ = w.try_append_slice("<|start|>tool ");
            write_esc_header(w, nm);
            _ = w.try_append_slice("<|message|><tool_output name=\"");
            write_esc_attr(w, nm);
            _ = w.try_append_slice("\">\n");
            muse_tokenizer.MuseTokenizer.write_escaped(w, cont);
            _ = w.try_append_slice("\n</tool_output><|eot|>");
        } else if (std.mem.eql(u8, role, "assistant")) {
            const r_text = http.extract_string_field(obj, "reasoning_content", scratch2) orelse
                http.extract_string_field(obj, "reasoning", scratch2) orelse "";
            if (r_text.len > 0) {
                _ = w.try_append_slice("<|start|>assistant to=self<|message|>");
                muse_tokenizer.MuseTokenizer.write_escaped(w, r_text);
                _ = w.try_append_slice("<|eom|>");
            }
            const cont = extract_content_text(obj, scratch2);
            const tc_arr = http.extract_raw_field(obj, "tool_calls") orelse "";
            if (has_non_empty_json_array(tc_arr)) {
                if (cont.len > 0) {
                    _ = w.try_append_slice("<|start|>assistant to=commentary<|message|>");
                    muse_tokenizer.MuseTokenizer.write_escaped(w, cont);
                    _ = w.try_append_slice("<|eom|>");
                }
                render_atem_tool_calls(w, tc_arr, end_tok, scratch2);
            } else if (cont.len > 0 or r_text.len == 0) {
                _ = w.try_append_slice("<|start|>assistant to=user<|message|>");
                muse_tokenizer.MuseTokenizer.write_escaped(w, cont);
                _ = w.try_append_slice("<|eot|>");
            }
        } else {
            const cont = extract_content_text(obj, scratch2);
            _ = w.try_append_slice("<|start|>");
            _ = w.try_append_slice(role);
            _ = w.try_append_slice("<|message|>");
            muse_tokenizer.MuseTokenizer.write_escaped(w, cont);
            _ = w.try_append_slice("<|eot|>");
        }
    }

    _ = w.try_append_slice("<|start|>assistant");
}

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
        const fn_obj = http.extract_raw_field(tool_obj, "function") orelse tool_obj;
        var nb: [256]u8 = undefined;
        if (http.extract_string_field(fn_obj, "name", &nb)) |nm| {
            if (std.mem.eql(u8, nm, func_name)) {
                if (http.extract_raw_field(fn_obj, "parameters")) |params_obj| {
                    if (http.extract_raw_field(params_obj, "properties")) |props_obj| {
                        if (http.extract_raw_field(props_obj, param_key)) |prop_schema| {
                            if (http.extract_raw_field(prop_schema, "type")) |type_raw| {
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

fn is_valid_json_nonstring(s: []const u8) bool {
    if (s.len == 0) return false;
    if (std.mem.eql(u8, s, "true") or std.mem.eql(u8, s, "false") or std.mem.eql(u8, s, "null")) return true;
    if (s[0] == '{' or s[0] == '[') {
        var stack_buf: [4096]u8 = undefined;
        var fba = std.heap.FixedBufferAllocator.init(&stack_buf);
        return std.json.Scanner.validate(fba.allocator(), s) catch false;
    }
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
