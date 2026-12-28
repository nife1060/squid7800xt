// TigerStyle Zero-Malloc Winsock2 OpenAI + llama.cpp HTTP/SSE Server for Muse Glimmer 1.5!
// Supports /health, /v1/models, /models, /v1/chat/completions (streaming & non-streaming),
// reasoning_content split (to=self vs to=user/commentary), and --abliterate!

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

const MuseStreamState = struct {
    sock: tiger.SOCKET,
    tok: *const muse_tokenizer.MuseTokenizer,
    model_name: []const u8,
    id_str: []const u8,
    created: i64,
    in_header: bool = true,
    in_reasoning: bool = false,
    hdr_buf: [128]u8 = undefined,
    hdr_len: usize = 0,
    sent_role: bool = false,
    sse_buf: []u8,
    ok: bool = true,

    fn on_token(ctx_raw: *anyopaque, token_id: i32) bool {
        const self: *MuseStreamState = @ptrCast(@alignCast(ctx_raw));
        if (!self.ok) return false;

        if (token_id == mc.eot_token_id or token_id == mc.eos_token_id) return false;
        if (token_id == mc.eom_token_id or token_id == mc.start_token_id) {
            self.in_header = true;
            self.hdr_len = 0;
            return true;
        }
        if (token_id == mc.message_token_id) {
            const hdr = self.hdr_buf[0..self.hdr_len];
            self.in_reasoning = (std.mem.indexOf(u8, hdr, "to=self") != null);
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

        if (!self.sent_role) {
            if (!http.send_chat_sse_delta(self.sock, self.sse_buf, self.id_str, self.created, self.model_name, .role, "assistant", null, null)) {
                self.ok = false;
                return false;
            }
            self.sent_role = true;
        }
        const kind: http.DeltaKind = if (self.in_reasoning) .reasoning else .content;
        if (!http.send_chat_sse_delta(self.sock, self.sse_buf, self.id_str, self.created, self.model_name, kind, bytes, null, null)) {
            self.ok = false;
        }
        return self.ok;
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
        "[muse_server] Listening on http://{s}:{d}/v1 | model={s} | ctx={d} | mtp={d} | effort={s} | abliterate={s}\n",
        .{
            cfg.host,
            cfg.port,
            cfg.model_name,
            cfg.context_tokens_max,
            cfg.default_mtp,
            cfg.default_effort,
            if (eng.weights.ablation.loaded) "on" else "off",
        },
    );

    const req_buf = tiger.alloc_host_zeroed(u8, 4 * 1024 * 1024);
    defer tiger.free_host_slice(u8, req_buf);
    const chunk_buf = tiger.alloc_host_zeroed(u8, 4 * 1024 * 1024);
    defer tiger.free_host_slice(u8, chunk_buf);
    const resp_buf = tiger.alloc_host_zeroed(u8, 4 * 1024 * 1024);
    defer tiger.free_host_slice(u8, resp_buf);
    const sse_buf = tiger.alloc_host_zeroed(u8, 256 * 1024);
    defer tiger.free_host_slice(u8, sse_buf);
    const prompt_str_buf = tiger.alloc_host_zeroed(u8, 4 * 1024 * 1024);
    defer tiger.free_host_slice(u8, prompt_str_buf);
    const prompt_ids = tiger.alloc_host_zeroed(i32, cfg.context_tokens_max);
    defer tiger.free_host_slice(i32, prompt_ids);
    const out_ids = tiger.alloc_host_zeroed(i32, 32768);
    defer tiger.free_host_slice(i32, out_ids);

    var scratch = tokenizer_mod.TokenizerScratch.init();
    defer scratch.deinit();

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

        if (std.mem.eql(u8, req.path, "/health") or std.mem.eql(u8, req.path, "/v1/health")) {
            http.send_json_response(sock, 200, "{\"status\":\"ok\"}");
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

            var max_tokens: u32 = 2048;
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

            eng.sample_params.temperature = temp;
            eng.sample_params.seed = @truncate(req_seq *% 2654435761);

            var pw = tiger.ByteWriter.init(prompt_str_buf);
            render_chat_body(&pw, body, effort);

            const n_prompt = tok.encode_into(pw.slice(), true, &scratch, prompt_ids);
            if (n_prompt == 0 or n_prompt + 32 >= cfg.context_tokens_max) {
                http.send_error_json(sock, 400, "Invalid or too-long prompt", "invalid_request_error", resp_buf);
                continue;
            }

            var id_buf: [64]u8 = undefined;
            const id_str = std.fmt.bufPrint(&id_buf, "chatcmpl-muse-{d}", .{req_seq}) catch "chatcmpl-muse";
            req_seq += 1;
            const created: i64 = @intCast(@divTrunc(tiger.clock_monotonic_ns(), 1_000_000_000) + 1766900000);

            if (stream) {
                if (!http.send_sse_headers(sock)) continue;
                var st_state: MuseStreamState = .{
                    .sock = sock,
                    .tok = tok,
                    .model_name = cfg.model_name,
                    .id_str = id_str,
                    .created = created,
                    .sse_buf = sse_buf,
                };
                const st = eng.generate(prompt_ids[0..n_prompt], max_tokens, cfg.default_mtp, out_ids, MuseStreamState.on_token, @ptrCast(&st_state));
                const usage_stats: engine_mod.GenerateStats = .{
                    .prompt_tokens = st.prompt_tokens,
                    .generated_tokens = st.generated_tokens,
                    .prefill_ms = st.prefill_ms,
                    .decode_ms = st.decode_ms,
                };
                _ = http.send_chat_sse_delta(sock, sse_buf, id_str, created, cfg.model_name, .empty, "", "stop", usage_stats);
                _ = http.send_all(sock, "data: [DONE]\n\n");
            } else {
                const st = eng.generate(prompt_ids[0..n_prompt], max_tokens, cfg.default_mtp, out_ids, null, null);
                const reason_buf = tiger.alloc_host_zeroed(u8, 512 * 1024);
                defer tiger.free_host_slice(u8, reason_buf);
                const content_buf = tiger.alloc_host_zeroed(u8, 512 * 1024);
                defer tiger.free_host_slice(u8, content_buf);
                var rw = tiger.ByteWriter.init(reason_buf);
                var cw = tiger.ByteWriter.init(content_buf);
                split_muse_output(tok, out_ids[0..st.generated_tokens], &rw, &cw);

                var w = tiger.ByteWriter.init(resp_buf);
                w.append_slice("{\"id\":");
                w.append_json_escaped(id_str);
                w.append_fmt(",\"object\":\"chat.completion\",\"created\":{d},\"model\":", .{created});
                w.append_json_escaped(cfg.model_name);
                w.append_slice(",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
                w.append_json_escaped(cw.slice());
                if (rw.slice().len > 0) {
                    w.append_slice(",\"reasoning_content\":");
                    w.append_json_escaped(rw.slice());
                }
                w.append_fmt(
                    "}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}",
                    .{ st.prompt_tokens, st.generated_tokens, st.prompt_tokens + st.generated_tokens },
                );
                http.send_json_response(sock, 200, w.slice());
            }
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

fn split_muse_output(tok: *const muse_tokenizer.MuseTokenizer, ids: []const i32, rw: *tiger.ByteWriter, cw: *tiger.ByteWriter) void {
    var in_hdr = true;
    var in_reason = false;
    var hdr_buf: [128]u8 = undefined;
    var hdr_len: usize = 0;

    for (ids) |id| {
        if (id == mc.eot_token_id or id == mc.eos_token_id) break;
        if (id == mc.eom_token_id or id == mc.start_token_id) {
            in_hdr = true;
            hdr_len = 0;
            continue;
        }
        if (id == mc.message_token_id) {
            in_reason = (std.mem.indexOf(u8, hdr_buf[0..hdr_len], "to=self") != null);
            in_hdr = false;
            hdr_len = 0;
            continue;
        }
        const b = tok.decode_token_bytes(id, true);
        if (b.len == 0) continue;
        if (in_hdr) {
            const take = @min(b.len, hdr_buf.len - hdr_len);
            @memcpy(hdr_buf[hdr_len .. hdr_len + take], b[0..take]);
            hdr_len += take;
        } else if (in_reason) {
            rw.append_slice(b);
        } else {
            cw.append_slice(b);
        }
    }
}

fn find_matching_brace(s: []const u8, open_pos: usize) ?usize {
    var depth: usize = 0;
    var in_str = false;
    var esc = false;
    var i = open_pos;
    while (i < s.len) : (i += 1) {
        const c = s[i];
        if (in_str) {
            if (esc) {
                esc = false;
            } else if (c == '\\') {
                esc = true;
            } else if (c == '"') {
                in_str = false;
            }
        } else {
            if (c == '"') {
                in_str = true;
            } else if (c == '{') {
                depth += 1;
            } else if (c == '}') {
                depth -= 1;
                if (depth == 0) return i;
            }
        }
    }
    return null;
}

fn render_chat_body(w: *tiger.ByteWriter, body: []const u8, effort: []const u8) void {
    const strength = muse_tokenizer.MuseTokenizer.effort_to_strength(effort);
    const msgs_start = std.mem.indexOf(u8, body, "\"messages\"") orelse {
        muse_tokenizer.MuseTokenizer.render_single_user_prompt(w, "Hello", effort);
        return;
    };
    const arr_open = std.mem.indexOfScalarPos(u8, body, msgs_start, '[') orelse return;

    var sys_buf: [65536]u8 = undefined;
    var sys_w = tiger.ByteWriter.init(&sys_buf);
    const turns_buf = tiger.alloc_host_zeroed(u8, 2 * 1024 * 1024);
    defer tiger.free_host_slice(u8, turns_buf);
    var tw = tiger.ByteWriter.init(turns_buf);
    const cont_b = tiger.alloc_host_zeroed(u8, 512 * 1024);
    defer tiger.free_host_slice(u8, cont_b);

    var pos: usize = arr_open + 1;
    var msg_idx: usize = 0;
    while (pos < body.len) {
        while (pos < body.len and (body[pos] == ' ' or body[pos] == '\n' or body[pos] == '\r' or body[pos] == '\t' or body[pos] == ',')) : (pos += 1) {}
        if (pos >= body.len or body[pos] == ']') break;
        if (body[pos] != '{') break;
        const obj_end = find_matching_brace(body, pos) orelse break;
        const obj = body[pos .. obj_end + 1];
        pos = obj_end + 1;

        var role_b: [64]u8 = undefined;
        const role = http.extract_string_field(obj, "role", &role_b) orelse "user";
        const content = http.extract_string_field(obj, "content", cont_b) orelse "";

        if (msg_idx == 0 and (std.mem.eql(u8, role, "system") or std.mem.eql(u8, role, "developer"))) {
            muse_tokenizer.MuseTokenizer.write_escaped(&sys_w, content);
        } else if (std.mem.eql(u8, role, "user")) {
            tw.append_slice("<|start|>user<|message|>");
            muse_tokenizer.MuseTokenizer.write_escaped(&tw, content);
            tw.append_slice("<|eot|>");
        } else if (std.mem.eql(u8, role, "assistant")) {
            tw.append_slice("<|start|>assistant to=user<|message|>");
            muse_tokenizer.MuseTokenizer.write_escaped(&tw, content);
            tw.append_slice("<|eot|>");
        } else {
            tw.append_slice("<|start|>");
            tw.append_slice(role);
            tw.append_slice("<|message|>");
            muse_tokenizer.MuseTokenizer.write_escaped(&tw, content);
            tw.append_slice("<|eot|>");
        }
        msg_idx += 1;
    }

    w.append_slice("<|begin_of_text|><|start|>system<|message|>");
    w.append_slice("You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\n");
    if (sys_w.slice().len > 0) {
        w.append_slice(sys_w.slice());
        w.append_slice("\n\n");
    }
    w.append_slice("Reasoning strength: ");
    w.append_slice(strength);
    w.append_slice(".\n\nUse the appropriate recipient for each message:\n\n- \"self\": private reasoning and tool planning.\n- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>");
    w.append_slice(tw.slice());
    w.append_slice("<|start|>assistant");
}
