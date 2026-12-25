// Shared zero-allocation Winsock2 HTTP/1.1 + SSE, auth, StopList, UTF-8, and JSON helpers
// used by both Inkling (server.zig) and Qwen4 (qwen4_server.zig) OpenAI/llama.cpp servers.

const std = @import("std");
const engine_mod = @import("engine.zig");
const tiger = @import("tiger.zig");
const tokenizer_mod = @import("tokenizer.zig");

pub const max_stop_sequences: usize = 16;
pub const stop_sequence_max_bytes: usize = 128;
pub const default_socket_timeout_ms: u32 = 30_000;

pub const StopList = struct {
    buf: [max_stop_sequences][stop_sequence_max_bytes]u8 = undefined,
    lens: [max_stop_sequences]usize = @splat(0),
    count: usize = 0,
    max_len: usize = 0,

    pub fn add(self: *StopList, seq: []const u8) void {
        if (seq.len == 0 or seq.len > stop_sequence_max_bytes or self.count >= max_stop_sequences) return;
        @memcpy(self.buf[self.count][0..seq.len], seq);
        self.lens[self.count] = seq.len;
        if (seq.len > self.max_len) self.max_len = seq.len;
        self.count += 1;
    }

    pub fn find_first(self: *const StopList, haystack: []const u8) ?usize {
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

// --- Dual-Stack Winsock2 Listener & Client Socket Setup ---

pub const ListenerSet = struct {
    socks: [2]tiger.SOCKET = .{ tiger.INVALID_SOCKET, tiger.INVALID_SOCKET },
    count: usize = 0,

    pub fn bind(host: []const u8, port: u16) ListenerSet {
        var set: ListenerSet = .{};
        const is_loopback = std.mem.eql(u8, host, "127.0.0.1") or std.mem.eql(u8, host, "localhost");
        const is_wildcard = std.mem.eql(u8, host, "0.0.0.0") or std.mem.eql(u8, host, "::") or std.mem.eql(u8, host, "*");
        const is_ipv6_lit = std.mem.indexOfScalar(u8, host, ':') != null;

        if (is_loopback) {
            // Bind both 127.0.0.1 and [::1] so IPv6-first Windows clients (Node/Bun/fetch) & IPv4 both work.
            const s4 = bind_ipv4("127.0.0.1", port);
            if (s4 != tiger.INVALID_SOCKET) {
                set.socks[set.count] = s4;
                set.count += 1;
            }
            const s6 = bind_ipv6("::1", false, port);
            if (s6 != tiger.INVALID_SOCKET) {
                set.socks[set.count] = s6;
                set.count += 1;
            }
        } else if (is_wildcard) {
            // Try dual-stack [::] (accepts both IPv6 and IPv4), fall back to IPv4 0.0.0.0.
            const s6 = bind_ipv6("::", true, port);
            if (s6 != tiger.INVALID_SOCKET) {
                set.socks[set.count] = s6;
                set.count += 1;
            } else {
                const s4 = bind_ipv4("0.0.0.0", port);
                if (s4 != tiger.INVALID_SOCKET) {
                    set.socks[set.count] = s4;
                    set.count += 1;
                }
            }
        } else if (is_ipv6_lit) {
            const s6 = bind_ipv6(host, false, port);
            if (s6 != tiger.INVALID_SOCKET) {
                set.socks[set.count] = s6;
                set.count += 1;
            }
        } else {
            const s4 = bind_ipv4(host, port);
            if (s4 != tiger.INVALID_SOCKET) {
                set.socks[set.count] = s4;
                set.count += 1;
            }
        }
        return set;
    }

    pub fn close(self: *ListenerSet) void {
        for (self.socks[0..self.count]) |s| _ = tiger.closesocket(s);
        self.count = 0;
    }

    pub fn accept_next(self: *const ListenerSet) tiger.SOCKET {
        var client: tiger.SOCKET = tiger.INVALID_SOCKET;
        if (self.count == 1) {
            client = tiger.accept(self.socks[0], null, null);
        } else if (self.count == 2) {
            var pfds: [2]tiger.WSAPOLLFD = .{
                .{ .fd = self.socks[0], .events = tiger.POLLRDNORM, .revents = 0 },
                .{ .fd = self.socks[1], .events = tiger.POLLRDNORM, .revents = 0 },
            };
            const prc = tiger.WSAPoll(&pfds, 2, 5000);
            if (prc <= 0) return tiger.INVALID_SOCKET;
            for (pfds) |p| {
                if ((p.revents & tiger.POLLRDNORM) != 0) {
                    client = tiger.accept(p.fd, null, null);
                    break;
                }
            }
        }
        if (client != tiger.INVALID_SOCKET) {
            configure_client_socket(client, default_socket_timeout_ms);
        }
        return client;
    }
};

pub fn configure_client_socket(sock: tiger.SOCKET, timeout_ms: u32) void {
    var one: i32 = 1;
    var tmo: u32 = timeout_ms;
    _ = tiger.setsockopt(sock, tiger.IPPROTO_TCP, tiger.TCP_NODELAY, @ptrCast(&one), @sizeOf(i32));
    _ = tiger.setsockopt(sock, tiger.SOL_SOCKET, tiger.SO_RCVTIMEO, @ptrCast(&tmo), @sizeOf(u32));
    _ = tiger.setsockopt(sock, tiger.SOL_SOCKET, tiger.SO_SNDTIMEO, @ptrCast(&tmo), @sizeOf(u32));
}

fn bind_ipv4(ip_str: []const u8, port: u16) tiger.SOCKET {
    const s = tiger.socket(tiger.AF_INET, tiger.SOCK_STREAM, tiger.IPPROTO_TCP);
    if (s == tiger.INVALID_SOCKET) return tiger.INVALID_SOCKET;
    var one: i32 = 1;
    _ = tiger.setsockopt(s, tiger.SOL_SOCKET, tiger.SO_REUSEADDR, @ptrCast(&one), @sizeOf(i32));
    var addr: tiger.SockaddrIn = .{
        .sin_family = tiger.AF_INET,
        .sin_port = tiger.htons(port),
        .sin_addr = 0,
    };
    if (!std.mem.eql(u8, ip_str, "0.0.0.0")) {
        var host_z: [64]u8 = @splat(0);
        const hlen = @min(ip_str.len, host_z.len - 1);
        @memcpy(host_z[0..hlen], ip_str[0..hlen]);
        if (tiger.inet_pton(tiger.AF_INET, @ptrCast(&host_z), @ptrCast(&addr.sin_addr)) != 1) {
            _ = tiger.closesocket(s);
            return tiger.INVALID_SOCKET;
        }
    }
    if (tiger.bind(s, @ptrCast(&addr), @sizeOf(tiger.SockaddrIn)) != 0 or tiger.listen(s, 64) != 0) {
        _ = tiger.closesocket(s);
        return tiger.INVALID_SOCKET;
    }
    return s;
}

fn bind_ipv6(ip_str: []const u8, dual_stack: bool, port: u16) tiger.SOCKET {
    const s = tiger.socket(tiger.AF_INET6, tiger.SOCK_STREAM, tiger.IPPROTO_TCP);
    if (s == tiger.INVALID_SOCKET) return tiger.INVALID_SOCKET;
    var one: i32 = 1;
    var v6only: i32 = if (dual_stack) 0 else 1;
    _ = tiger.setsockopt(s, tiger.SOL_SOCKET, tiger.SO_REUSEADDR, @ptrCast(&one), @sizeOf(i32));
    _ = tiger.setsockopt(s, tiger.IPPROTO_IPV6, tiger.IPV6_V6ONLY, @ptrCast(&v6only), @sizeOf(i32));
    var addr6: tiger.SockaddrIn6 = .{
        .sin6_family = tiger.AF_INET6,
        .sin6_port = tiger.htons(port),
    };
    if (!std.mem.eql(u8, ip_str, "::")) {
        var host_z: [64]u8 = @splat(0);
        const hlen = @min(ip_str.len, host_z.len - 1);
        @memcpy(host_z[0..hlen], ip_str[0..hlen]);
        if (tiger.inet_pton(tiger.AF_INET6, @ptrCast(&host_z), @ptrCast(&addr6.sin6_addr)) != 1) {
            _ = tiger.closesocket(s);
            return tiger.INVALID_SOCKET;
        }
    }
    if (tiger.bind(s, @ptrCast(&addr6), @sizeOf(tiger.SockaddrIn6)) != 0 or tiger.listen(s, 64) != 0) {
        _ = tiger.closesocket(s);
        return tiger.INVALID_SOCKET;
    }
    return s;
}

// --- HTTP/1.1 Request Reader (64 KiB Header Cap, Content-Length, Chunked, Expect: 100-continue) ---

pub const ParsedHttp = struct {
    method: []const u8,
    path: []const u8,
    query: []const u8,
    auth_header: ?[]const u8,
    x_api_key: ?[]const u8,
    body: []const u8,
};

pub fn decode_chunked_body(raw: []const u8, out_buf: []u8) ?[]const u8 {
    var pos: usize = 0;
    var out_len: usize = 0;
    var iter: u32 = 0;
    while (pos < raw.len and iter < 65536) : (iter += 1) {
        const crlf_rel = std.mem.indexOf(u8, raw[pos..], "\r\n") orelse return null;
        var line = raw[pos .. pos + crlf_rel];
        if (std.mem.indexOfScalar(u8, line, ';')) |semi| line = line[0..semi];
        line = trim_ascii_ws(line);
        const chunk_sz = std.fmt.parseInt(usize, line, 16) catch return null;
        pos += crlf_rel + 2;
        if (chunk_sz == 0) {
            if ((pos + 2 <= raw.len and raw[pos] == '\r' and raw[pos + 1] == '\n') or
                std.mem.indexOfPos(u8, raw, pos, "\r\n\r\n") != null)
            {
                return out_buf[0..out_len];
            }
            return null;
        }
        if (chunk_sz > raw.len - pos or raw.len - pos - chunk_sz < 2) return null;
        if (chunk_sz > out_buf.len - out_len) return null;
        @memcpy(out_buf[out_len .. out_len + chunk_sz], raw[pos .. pos + chunk_sz]);
        out_len += chunk_sz;
        pos += chunk_sz + 2; // skip trailing \r\n
    }
    return null;
}

pub fn read_http_request(sock: tiger.SOCKET, buffer: []u8, chunk_buf: []u8) ?ParsedHttp {
    var received: usize = 0;
    var header_end: ?usize = null;

    var recv_iter: u32 = 0;
    while (header_end == null and recv_iter < 4096) : (recv_iter += 1) {
        if (received >= 65536) return null;
        const space: i32 = @intCast(@min(8192, buffer.len - received));
        const n = tiger.recv(sock, buffer[received..].ptr, space, 0);
        if (n <= 0) return null;
        received += @intCast(n);
        header_end = std.mem.indexOf(u8, buffer[0..received], "\r\n\r\n");
    }
    const hdr_end = header_end orelse return null;
    if (hdr_end >= 65536) return null;
    const hdr_block = buffer[0..hdr_end];

    const line_end = std.mem.indexOf(u8, hdr_block, "\r\n") orelse hdr_block.len;
    const req_line = hdr_block[0..line_end];
    const sp1 = std.mem.indexOfScalar(u8, req_line, ' ') orelse return null;
    const sp2_rel = std.mem.indexOfScalar(u8, req_line[sp1 + 1 ..], ' ') orelse return null;
    const method = req_line[0..sp1];
    const full_path = req_line[sp1 + 1 .. sp1 + 1 + sp2_rel];
    var path = full_path;
    var query: []const u8 = "";
    if (std.mem.indexOfScalar(u8, full_path, '?')) |q| {
        path = full_path[0..q];
        query = full_path[q + 1 ..];
    }
    while (path.len > 1 and path[path.len - 1] == '/') path = path[0 .. path.len - 1];

    var content_len: usize = 0;
    var is_chunked: bool = false;
    var auth_header: ?[]const u8 = null;
    var x_api_key: ?[]const u8 = null;
    var expect_continue: bool = false;

    var pos: usize = if (line_end + 2 <= hdr_block.len) line_end + 2 else hdr_block.len;
    var hdr_iter: u32 = 0;
    while (pos < hdr_block.len and hdr_iter < 128) : (hdr_iter += 1) {
        const next_rel = std.mem.indexOf(u8, hdr_block[pos..], "\r\n");
        const line = if (next_rel) |nr| hdr_block[pos .. pos + nr] else hdr_block[pos..];
        if (std.mem.indexOfScalar(u8, line, ':')) |colon| {
            const hname = trim_ascii_ws(line[0..colon]);
            const hval = trim_ascii_ws(line[colon + 1 ..]);
            if (eql_ignore_case(hname, "content-length")) {
                content_len = std.fmt.parseInt(usize, hval, 10) catch return null;
            } else if (eql_ignore_case(hname, "transfer-encoding")) {
                if (contains_ignore_case(hval, "chunked")) is_chunked = true;
            } else if (eql_ignore_case(hname, "authorization")) {
                auth_header = hval;
            } else if (eql_ignore_case(hname, "x-api-key")) {
                x_api_key = hval;
            } else if (eql_ignore_case(hname, "expect") and contains_ignore_case(hval, "100-continue")) {
                expect_continue = true;
            }
        }
        if (next_rel) |nr| {
            pos = pos + nr + 2;
        } else break;
    }

    if (expect_continue) {
        _ = send_all(sock, "HTTP/1.1 100 Continue\r\n\r\n");
    }

    const body_start = hdr_end + 4;
    if (is_chunked) {
        var chunk_iter: u32 = 0;
        while (chunk_iter < 65536) : (chunk_iter += 1) {
            if (decode_chunked_body(buffer[body_start..received], chunk_buf)) |decoded| {
                return .{
                    .method = method,
                    .path = path,
                    .query = query,
                    .auth_header = auth_header,
                    .x_api_key = x_api_key,
                    .body = decoded,
                };
            }
            if (received >= buffer.len) return null;
            const space: i32 = @intCast(@min(65536, buffer.len - received));
            const n = tiger.recv(sock, buffer[received..].ptr, space, 0);
            if (n <= 0) break;
            received += @intCast(n);
        }
        if (decode_chunked_body(buffer[body_start..received], chunk_buf)) |decoded| {
            return .{ .method = method, .path = path, .query = query, .auth_header = auth_header, .x_api_key = x_api_key, .body = decoded };
        }
        return null;
    }

    if (content_len > buffer.len - body_start) return null;
    var body_iter: u32 = 0;
    while (received - body_start < content_len and body_iter < 65536) : (body_iter += 1) {
        const need = content_len - (received - body_start);
        const space: i32 = @intCast(@min(65536, need));
        const n = tiger.recv(sock, buffer[received..].ptr, space, 0);
        if (n <= 0) return null;
        received += @intCast(n);
    }
    if (received - body_start < content_len) return null;

    return .{
        .method = method,
        .path = path,
        .query = query,
        .auth_header = auth_header,
        .x_api_key = x_api_key,
        .body = buffer[body_start .. body_start + content_len],
    };
}

// --- HTTP / SSE Response Emitters ---

pub fn send_all(sock: tiger.SOCKET, data: []const u8) bool {
    var sent: usize = 0;
    while (sent < data.len) {
        const chunk: i32 = @intCast(@min(data.len - sent, 65536));
        const n = tiger.send(sock, data[sent..].ptr, chunk, 0);
        if (n <= 0) return false;
        sent += @intCast(n);
    }
    return true;
}

pub fn send_cors_preflight(sock: tiger.SOCKET) void {
    _ = send_all(sock, "HTTP/1.1 204 No Content\r\n" ++
        "Access-Control-Allow-Origin: *\r\n" ++
        "Access-Control-Allow-Headers: Authorization, Content-Type, X-API-Key, HTTP-Referer, X-Title\r\n" ++
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" ++
        "Content-Length: 0\r\nConnection: close\r\n\r\n");
}

pub fn send_json_response(sock: tiger.SOCKET, status_code: u16, body: []const u8) void {
    const status_text: []const u8 = switch (status_code) {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        413 => "Payload Too Large",
        500 => "Internal Server Error",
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

pub fn send_error_json(sock: tiger.SOCKET, status_code: u16, message: []const u8, err_type: []const u8, buf: []u8) void {
    var bw = tiger.ByteWriter.init(buf);
    if (!bw.try_append_slice("{\"error\":{\"message\":") or
        !bw.try_append_json_escaped(message) or
        !bw.try_append_slice(",\"type\":") or
        !bw.try_append_json_escaped(err_type) or
        !bw.try_append_slice("}}")) return;
    send_json_response(sock, status_code, bw.slice());
}

pub fn send_sse_headers(sock: tiger.SOCKET) bool {
    return send_all(sock, "HTTP/1.1 200 OK\r\n" ++
        "Content-Type: text/event-stream; charset=utf-8\r\n" ++
        "Cache-Control: no-cache\r\n" ++
        "Access-Control-Allow-Origin: *\r\n" ++
        "Access-Control-Allow-Headers: Authorization, Content-Type, X-API-Key, HTTP-Referer, X-Title\r\n" ++
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" ++
        "Connection: close\r\n\r\n");
}

pub const DeltaKind = enum { role, content, reasoning, empty };

pub fn send_chat_sse_delta(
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
    var ok = bw.try_append_slice("data: {\"id\":") and
        bw.try_append_json_escaped(req_id) and
        bw.try_append_fmt(",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":", .{created}) and
        bw.try_append_json_escaped(req_model) and
        bw.try_append_slice(",\"choices\":[{\"index\":0,\"delta\":{");
    if (ok) {
        ok = switch (kind) {
            .role => bw.try_append_slice("\"role\":") and bw.try_append_json_escaped(text),
            .content => bw.try_append_slice("\"content\":") and bw.try_append_json_escaped(text),
            .reasoning => bw.try_append_slice("\"reasoning_content\":") and bw.try_append_json_escaped(text),
            .empty => true,
        };
    }
    ok = ok and bw.try_append_slice("},\"finish_reason\":");
    if (ok) {
        ok = if (finish_reason) |fr| bw.try_append_json_escaped(fr) else bw.try_append_slice("null");
    }
    ok = ok and bw.try_append_slice("}]");
    if (ok) {
        if (usage) |st| {
            const dec_toks: f64 = @floatFromInt(if (st.generated_tokens > 0) st.generated_tokens - 1 else 0);
            const tps: f64 = if (st.decode_ms > 0.0) (dec_toks * 1000.0 / st.decode_ms) else 0.0;
            ok = bw.try_append_fmt(",\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}},\"timings\":{{\"prompt_n\":{d},\"prompt_ms\":{d:.2},\"predicted_n\":{d},\"predicted_ms\":{d:.2},\"predicted_per_second\":{d:.2},\"cache_n\":{d}}}", .{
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
    }
    ok = ok and bw.try_append_slice("}\n\n");
    if (!ok) return false;
    return send_all(sock, bw.slice());
}

pub fn send_chat_sse_tool_call_item(
    sock: tiger.SOCKET,
    sse_buf: []u8,
    req_id: []const u8,
    created: i64,
    req_model: []const u8,
    index: usize,
    id_hex: []const u8,
    tname: []const u8,
    targs: []const u8,
) bool {
    var bw = tiger.ByteWriter.init(sse_buf);
    const ok = bw.try_append_slice("data: {\"id\":") and
        bw.try_append_json_escaped(req_id) and
        bw.try_append_fmt(",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":", .{created}) and
        bw.try_append_json_escaped(req_model) and
        bw.try_append_fmt(",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{d},\"id\":\"call_", .{index}) and
        bw.try_append_slice(id_hex) and
        bw.try_append_slice("\",\"type\":\"function\",\"function\":{\"name\":") and
        bw.try_append_json_escaped(tname) and
        bw.try_append_slice(",\"arguments\":") and
        bw.try_append_json_escaped(targs) and
        bw.try_append_slice("}}]},\"finish_reason\":null}]}\n\n");
    if (!ok) return false;
    return send_all(sock, bw.slice());
}

// --- UTF-8, PRNG, ASCII & Iterative JSON Helpers ---

pub fn valid_utf8_prefix_len(s: []const u8) usize {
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

pub fn fill_random_hex(state: *u64, out: []u8) void {
    const hex = "0123456789abcdef";
    for (out) |*dst| {
        state.* ^= state.* >> 12;
        state.* ^= state.* << 25;
        state.* ^= state.* >> 27;
        const v = state.* *% 0x2545F4914F6CDD1D;
        dst.* = hex[@intCast((v >> 60) & 0x0f)];
    }
}

pub fn trim_ascii_ws(s: []const u8) []const u8 {
    var a: usize = 0;
    var b: usize = s.len;
    while (a < b and (s[a] == ' ' or s[a] == '\t' or s[a] == '\r' or s[a] == '\n')) : (a += 1) {}
    while (b > a and (s[b - 1] == ' ' or s[b - 1] == '\t' or s[b - 1] == '\r' or s[b - 1] == '\n')) : (b -= 1) {}
    return s[a..b];
}

pub fn eql_ignore_case(a: []const u8, b: []const u8) bool {
    if (a.len != b.len) return false;
    for (a, b) |ca, cb| {
        const la = if (ca >= 'A' and ca <= 'Z') ca + 32 else ca;
        const lb = if (cb >= 'A' and cb <= 'Z') cb + 32 else cb;
        if (la != lb) return false;
    }
    return true;
}

pub fn contains_ignore_case(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (eql_ignore_case(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

pub fn parse_json_i64_opt(data: []const u8, pos: *usize) ?i64 {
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

pub fn parse_json_f64_opt(data: []const u8, pos: *usize) ?f64 {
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

pub fn parse_json_bool(data: []const u8, pos: *usize) bool {
    return parse_json_bool_opt(data, pos) orelse false;
}

pub fn parse_json_bool_opt(data: []const u8, pos: *usize) ?bool {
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

pub fn parse_stop_field(data: []const u8, pos: *usize, stops: *StopList) void {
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

pub fn extract_raw_field(obj: []const u8, target_key: []const u8) ?[]const u8 {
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
        if (pos >= obj.len or obj[pos] != ':') break;
        pos += 1;
        tokenizer_mod.skip_ws(obj, &pos);
        const start = pos;
        tokenizer_mod.skip_json_value(obj, &pos);
        if (std.mem.eql(u8, k, target_key)) return obj[start..pos];
        tokenizer_mod.skip_ws(obj, &pos);
        if (pos < obj.len and obj[pos] == ',') pos += 1;
    }
    return null;
}

pub fn extract_string_field(obj: []const u8, target_key: []const u8, out_buf: []u8) ?[]const u8 {
    const raw = extract_raw_field(obj, target_key) orelse return null;
    if (raw.len < 2 or raw[0] != '"') return null;
    var p: usize = 0;
    return tokenizer_mod.parse_json_string(raw, &p, out_buf);
}

pub fn extract_bool_field(obj: []const u8, target_key: []const u8) ?bool {
    const raw = trim_ascii_ws(extract_raw_field(obj, target_key) orelse return null);
    if (std.mem.eql(u8, raw, "true")) return true;
    if (std.mem.eql(u8, raw, "false")) return false;
    return null;
}

test "http_common chunked, UTF-8, StopList, and JSON number helpers" {
    var out: [16]u8 = undefined;
    try std.testing.expect(decode_chunked_body("ffffffffffffffff\r\nabc\r\n0\r\n\r\n", &out) == null);
    try std.testing.expect(decode_chunked_body("3\r\nabc\r\n0\r\n", &out) == null);
    const ok = decode_chunked_body("3\r\nabc\r\n0\r\n\r\n", &out) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("abc", ok);

    for ([_][]const u8{ "1e30", "NaN", "Infinity", "-1e30" }) |bad| {
        var p: usize = 0;
        try std.testing.expect(parse_json_i64_opt(bad, &p) == null);
    }

    const s = "Hello \xE4\xBD\xA0\xE5\xA5\xBD"; // "Hello 你好"
    try std.testing.expectEqual(@as(usize, 9), valid_utf8_prefix_len(s[0..10]));

    var stops: StopList = .{};
    stops.add("END");
    stops.add("STOP");
    try std.testing.expectEqual(@as(?usize, 4), stops.find_first("abc END STOP"));
}
