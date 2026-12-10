// TigerStyle OpenAI-Compatible HTTP/1.1 + SSE Server for Qwen4-35B-A3B (ChatML + <think> split).
// Supports: GET /health, GET /v1/models, POST /v1/chat/completions (stream & non-stream), POST /v1/completions.

const std = @import("std");
const engine_mod = @import("engine.zig");
const q4c = @import("qwen4_constants.zig");
const q4e = @import("qwen4_engine.zig");
const q4t = @import("qwen4_tokenizer.zig");
const server_mod = @import("server.zig");
const tiger = @import("tiger.zig");
const tokenizer_mod = @import("tokenizer.zig");

const req_buf_bytes: usize = 4 * 1024 * 1024;
const render_buf_bytes: usize = 4 * 1024 * 1024;
const resp_buf_bytes: usize = 4 * 1024 * 1024;
const scratch_bytes: usize = 2 * 1024 * 1024;

fn send_all(sock: tiger.SOCKET, data: []const u8) bool {
    var off: usize = 0;
    while (off < data.len) {
        const chunk: i32 = @intCast(@min(data.len - off, 65536));
        const n = tiger.send(sock, data[off..].ptr, chunk, 0);
        if (n <= 0) return false;
        off += @intCast(n);
    }
    return true;
}

fn send_json(sock: tiger.SOCKET, status: []const u8, body: []const u8) void {
    var hdr: [512]u8 = undefined;
    const h = std.fmt.bufPrint(&hdr, "HTTP/1.1 {s}\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{ status, body.len }) catch return;
    _ = send_all(sock, h);
    _ = send_all(sock, body);
}

fn find_json_field(obj: []const u8, key: []const u8) ?[]const u8 {
    var pat_buf: [128]u8 = undefined;
    const pat = std.fmt.bufPrint(&pat_buf, "\"{s}\"", .{key}) catch return null;
    var i: usize = 0;
    while (std.mem.indexOfPos(u8, obj, i, pat)) |p| {
        var c = p + pat.len;
        tokenizer_mod.skip_ws(obj, &c);
        if (c < obj.len and obj[c] == ':') {
            c += 1;
            tokenizer_mod.skip_ws(obj, &c);
            const start = c;
            tokenizer_mod.skip_json_value(obj, &c);
            return obj[start..c];
        }
        i = p + pat.len;
    }
    return null;
}

fn extract_str(obj: []const u8, key: []const u8, scratch: []u8) ?[]const u8 {
    const raw = find_json_field(obj, key) orelse return null;
    if (raw.len < 2 or raw[0] != '"') return null;
    var p: usize = 0;
    return tokenizer_mod.parse_json_string(raw, &p, scratch);
}

fn render_chatml_messages(messages_json: []const u8, out: *tiger.ByteWriter, scratch: []u8, thinking: bool) void {
    if (messages_json.len < 2 or messages_json[0] != '[') return;
    var pos: usize = 1;
    var iter: u32 = 0;
    while (pos < messages_json.len and iter < 512) : (iter += 1) {
        tokenizer_mod.skip_ws(messages_json, &pos);
        if (pos >= messages_json.len or messages_json[pos] == ']') break;
        if (messages_json[pos] != '{') {
            tokenizer_mod.skip_json_value(messages_json, &pos);
            tokenizer_mod.skip_ws(messages_json, &pos);
            if (pos < messages_json.len and messages_json[pos] == ',') pos += 1;
            continue;
        }
        const obj_s = pos;
        tokenizer_mod.skip_json_value(messages_json, &pos);
        const obj = messages_json[obj_s..pos];
        var role_b: [32]u8 = undefined;
        const role = extract_str(obj, "role", &role_b) orelse "user";
        const content = extract_str(obj, "content", scratch) orelse "";
        out.append_slice("<|im_start|>");
        out.append_slice(role);
        out.append_byte('\n');
        out.append_slice(content);
        out.append_slice("<|im_end|>\n");
        tokenizer_mod.skip_ws(messages_json, &pos);
        if (pos < messages_json.len and messages_json[pos] == ',') pos += 1;
    }
    out.append_slice("<|im_start|>assistant\n");
    if (!thinking) out.append_slice("<think></think>\n");
}

const StreamState = struct {
    sock: tiger.SOCKET,
    tok: *const q4t.Qwen4Tokenizer,
    model_name: []const u8,
    in_think: bool = false,
    sse_buf: [16384]u8 = undefined,

    fn on_token(ctx_raw: *anyopaque, token_id: i32) bool {
        const self: *StreamState = @ptrCast(@alignCast(ctx_raw));
        if (token_id == q4c.think_open_id) {
            self.in_think = true;
            return true;
        }
        if (token_id == q4c.think_close_id) {
            self.in_think = false;
            return true;
        }
        const bytes = self.tok.decode_token_bytes(token_id, false);
        if (bytes.len == 0) return true;

        var w = tiger.ByteWriter.init(&self.sse_buf);
        w.append_slice("data: {\"id\":\"chatcmpl-qwen4\",\"object\":\"chat.completion.chunk\",\"model\":");
        w.append_json_escaped(self.model_name);
        w.append_slice(",\"choices\":[{\"index\":0,\"delta\":{");
        w.append_slice(if (self.in_think) "\"reasoning_content\":" else "\"content\":");
        w.append_json_escaped(bytes);
        w.append_slice("},\"finish_reason\":null}]}\n\n");
        return send_all(self.sock, w.slice());
    }
};

const CollectState = struct {
    tok: *const q4t.Qwen4Tokenizer,
    content: *tiger.ByteWriter,
    reasoning: *tiger.ByteWriter,
    in_think: bool = false,

    fn on_token(ctx_raw: *anyopaque, token_id: i32) bool {
        const self: *CollectState = @ptrCast(@alignCast(ctx_raw));
        if (token_id == q4c.think_open_id) {
            self.in_think = true;
            return true;
        }
        if (token_id == q4c.think_close_id) {
            self.in_think = false;
            return true;
        }
        const bytes = self.tok.decode_token_bytes(token_id, false);
        if (bytes.len > 0) {
            if (self.in_think) self.reasoning.append_slice(bytes) else self.content.append_slice(bytes);
        }
        return true;
    }
};

fn parse_ipv4(host: []const u8) u32 {
    if (std.mem.eql(u8, host, "0.0.0.0")) return 0;
    if (std.mem.eql(u8, host, "localhost")) return 0x0100007F; // 127.0.0.1 in network byte order
    var octets: [4]u8 = .{ 127, 0, 0, 1 };
    var it = std.mem.splitScalar(u8, host, '.');
    var i: usize = 0;
    while (it.next()) |part| : (i += 1) {
        if (i >= 4) break;
        octets[i] = std.fmt.parseInt(u8, part, 10) catch 0;
    }
    return @as(u32, octets[0]) | (@as(u32, octets[1]) << 8) | (@as(u32, octets[2]) << 16) | (@as(u32, octets[3]) << 24);
}

pub fn run(eng: *q4e.Qwen4Engine, tok: *const q4t.Qwen4Tokenizer, cfg: server_mod.ServerConfig) void {
    var wsa: tiger.WSAData = std.mem.zeroes(tiger.WSAData);
    tiger.assert(tiger.WSAStartup(0x0202, &wsa) == 0);
    defer _ = tiger.WSACleanup();

    const sock = tiger.socket(tiger.AF_INET, tiger.SOCK_STREAM, tiger.IPPROTO_TCP);
    tiger.assert(sock != tiger.INVALID_SOCKET);
    defer _ = tiger.closesocket(sock);

    var reuse: i32 = 1;
    _ = tiger.setsockopt(sock, tiger.SOL_SOCKET, tiger.SO_REUSEADDR, @ptrCast(&reuse), @sizeOf(i32));

    var addr: tiger.SockaddrIn = std.mem.zeroes(tiger.SockaddrIn);
    addr.sin_family = tiger.AF_INET;
    addr.sin_port = tiger.htons(cfg.port);
    addr.sin_addr = parse_ipv4(cfg.host);
    if (tiger.bind(sock, @ptrCast(&addr), @sizeOf(tiger.SockaddrIn)) != 0 or tiger.listen(sock, 16) != 0) {
        tiger.print_stderr("[qwen4_srv] bind/listen on {s}:{d} failed\n", .{ cfg.host, cfg.port });
        return;
    }

    const req_buf = tiger.alloc_host_zeroed(u8, req_buf_bytes);
    const render_buf = tiger.alloc_host_zeroed(u8, render_buf_bytes);
    const resp_buf = tiger.alloc_host_zeroed(u8, resp_buf_bytes);
    const content_buf = tiger.alloc_host_zeroed(u8, resp_buf_bytes / 2);
    const reason_buf = tiger.alloc_host_zeroed(u8, resp_buf_bytes / 2);
    const scratch = tiger.alloc_host_zeroed(u8, scratch_bytes);
    const prompt_toks = tiger.alloc_host_zeroed(i32, 131_072);
    var tok_scratch = tokenizer_mod.TokenizerScratch.init();
    defer {
        tiger.free_host_slice(u8, req_buf);
        tiger.free_host_slice(u8, render_buf);
        tiger.free_host_slice(u8, resp_buf);
        tiger.free_host_slice(u8, content_buf);
        tiger.free_host_slice(u8, reason_buf);
        tiger.free_host_slice(u8, scratch);
        tiger.free_host_slice(i32, prompt_toks);
        tok_scratch.deinit();
    }

    tiger.print_stdout("[qwen4_srv] OpenAI HTTP/SSE server listening on http://{s}:{d}/v1 (model={s}, ctx={d}, mtp={d})\n", .{
        cfg.host, cfg.port, cfg.model_name, cfg.context_tokens_max, cfg.default_mtp,
    });

    while (true) {
        const client = tiger.accept(sock, null, null);
        if (client == tiger.INVALID_SOCKET) continue;
        defer _ = tiger.closesocket(client);

        var total: usize = 0;
        var hdr_end: ?usize = null;
        var content_len: usize = 0;
        while (total < req_buf.len) {
            const n = tiger.recv(client, req_buf[total..].ptr, @intCast(@min(req_buf.len - total, 65536)), 0);
            if (n <= 0) break;
            total += @intCast(n);
            if (hdr_end == null) {
                if (std.mem.indexOf(u8, req_buf[0..total], "\r\n\r\n")) |he| {
                    hdr_end = he + 4;
                    const hdrs = req_buf[0..he];
                    if (std.mem.indexOf(u8, hdrs, "Content-Length:")) |cl| {
                        var p = cl + 15;
                        while (p < hdrs.len and (hdrs[p] == ' ' or hdrs[p] == '\t')) : (p += 1) {}
                        var e = p;
                        while (e < hdrs.len and hdrs[e] >= '0' and hdrs[e] <= '9') : (e += 1) {}
                        content_len = std.fmt.parseInt(usize, hdrs[p..e], 10) catch 0;
                    } else if (std.mem.indexOf(u8, hdrs, "content-length:")) |cl| {
                        var p = cl + 15;
                        while (p < hdrs.len and (hdrs[p] == ' ' or hdrs[p] == '\t')) : (p += 1) {}
                        var e = p;
                        while (e < hdrs.len and hdrs[e] >= '0' and hdrs[e] <= '9') : (e += 1) {}
                        content_len = std.fmt.parseInt(usize, hdrs[p..e], 10) catch 0;
                    }
                }
            }
            if (hdr_end) |he| {
                if (total >= he + content_len) break;
            }
        }
        if (hdr_end == null) continue;
        const req_line_end = std.mem.indexOf(u8, req_buf[0..total], "\r\n") orelse continue;
        const req_line = req_buf[0..req_line_end];
        const body = req_buf[hdr_end.?..@min(total, hdr_end.? + content_len)];

        if (std.mem.startsWith(u8, req_line, "OPTIONS ")) {
            _ = send_all(client, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\nConnection: close\r\n\r\n");
            continue;
        }
        if (std.mem.indexOf(u8, req_line, " /health ") != null) {
            send_json(client, "200 OK", "{\"status\":\"ok\"}");
            continue;
        }
        if (std.mem.indexOf(u8, req_line, " /v1/models ") != null) {
            var mw = tiger.ByteWriter.init(resp_buf);
            mw.append_slice("{\"object\":\"list\",\"data\":[{\"id\":");
            mw.append_json_escaped(cfg.model_name);
            mw.append_slice(",\"object\":\"model\",\"owned_by\":\"squid7800xt\"}]}");
            send_json(client, "200 OK", mw.slice());
            continue;
        }

        const is_chat = std.mem.indexOf(u8, req_line, "/chat/completions") != null;
        const is_cmpl = !is_chat and std.mem.indexOf(u8, req_line, "/completions") != null;
        if (!is_chat and !is_cmpl) {
            send_json(client, "404 Not Found", "{\"error\":\"not found\"}");
            continue;
        }

        var max_toks: u32 = 1024;
        if (find_json_field(body, "max_tokens") orelse find_json_field(body, "max_completion_tokens")) |mt| {
            max_toks = std.fmt.parseInt(u32, mt, 10) catch 1024;
        }
        var temp: f32 = cfg.default_temperature;
        if (find_json_field(body, "temperature")) |tf| {
            temp = std.fmt.parseFloat(f32, tf) catch cfg.default_temperature;
        }
        var stream = false;
        if (find_json_field(body, "stream")) |sf| {
            stream = std.mem.eql(u8, sf, "true");
        }
        const thinking = !std.mem.eql(u8, cfg.default_effort, "none") and !std.mem.eql(u8, cfg.default_effort, "off");

        var rw = tiger.ByteWriter.init(render_buf);
        if (is_chat) {
            const msgs = find_json_field(body, "messages") orelse "[]";
            render_chatml_messages(msgs, &rw, scratch, thinking);
        } else {
            const pstr = extract_str(body, "prompt", scratch) orelse "";
            rw.append_slice(pstr);
        }

        const n_prompt = tok.encode_into(rw.slice(), true, &tok_scratch, prompt_toks);
        if (n_prompt == 0 or n_prompt + 16 >= eng.ctx_cap) {
            send_json(client, "400 Bad Request", "{\"error\":\"prompt empty or exceeds context\"}");
            continue;
        }
        const gen_lim: u32 = @min(max_toks, eng.ctx_cap - @as(u32, @intCast(n_prompt)) - 8);
        eng.sample_params = .{ .temperature = temp, .seed = @truncate(tiger.clock_monotonic_ns()) };

        if (stream and is_chat) {
            _ = send_all(client, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n");
            var ss: StreamState = .{ .sock = client, .tok = tok, .model_name = cfg.model_name, .in_think = thinking };
            const st = eng.generate(prompt_toks[0..n_prompt], gen_lim, cfg.default_mtp, &.{}, StreamState.on_token, @ptrCast(&ss));
            const finish = if (st.last_token_id == q4c.eos_token_id) "stop" else "length";
            var ew = tiger.ByteWriter.init(resp_buf);
            ew.append_slice("data: {\"id\":\"chatcmpl-qwen4\",\"object\":\"chat.completion.chunk\",\"model\":");
            ew.append_json_escaped(cfg.model_name);
            ew.append_slice(",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"");
            ew.append_slice(finish);
            ew.append_slice("\"}]}\n\ndata: [DONE]\n\n");
            _ = send_all(client, ew.slice());
        } else {
            var cw = tiger.ByteWriter.init(content_buf);
            var rcw = tiger.ByteWriter.init(reason_buf);
            var cs: CollectState = .{ .tok = tok, .content = &cw, .reasoning = &rcw, .in_think = thinking };
            const st = eng.generate(prompt_toks[0..n_prompt], gen_lim, cfg.default_mtp, &.{}, CollectState.on_token, @ptrCast(&cs));
            const finish = if (st.last_token_id == q4c.eos_token_id) "stop" else "length";
            var ow = tiger.ByteWriter.init(resp_buf);
            if (is_chat) {
                ow.append_slice("{\"id\":\"chatcmpl-qwen4\",\"object\":\"chat.completion\",\"model\":");
                ow.append_json_escaped(cfg.model_name);
                ow.append_slice(",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
                ow.append_json_escaped(cw.slice());
                if (rcw.length > 0) {
                    ow.append_slice(",\"reasoning_content\":");
                    ow.append_json_escaped(rcw.slice());
                }
                ow.append_slice("},\"finish_reason\":\"");
                ow.append_slice(finish);
                var ubuf: [128]u8 = undefined;
                const ustr = std.fmt.bufPrint(&ubuf, "\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}", .{
                    st.prompt_tokens, st.generated_tokens, st.prompt_tokens + st.generated_tokens,
                }) catch "";
                ow.append_slice(ustr);
            } else {
                ow.append_slice("{\"id\":\"cmpl-qwen4\",\"object\":\"text_completion\",\"model\":");
                ow.append_json_escaped(cfg.model_name);
                ow.append_slice(",\"choices\":[{\"index\":0,\"text\":");
                ow.append_json_escaped(cw.slice());
                ow.append_slice(",\"finish_reason\":\"");
                ow.append_slice(finish);
                ow.append_slice("\"}]}");
            }
            send_json(client, "200 OK", ow.slice());
        }
    }
}
