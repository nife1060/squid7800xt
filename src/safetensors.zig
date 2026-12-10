// TigerStyle Win32 mmap Safetensors loader.
// Static fixed-capacity tensor directory (2048 tensors, 4096-slot FNV-1a open-addressed table).
// Zero recursion, zero heap allocations, bounded loops, paired offset & size assertions.

const std = @import("std");
const tiger = @import("tiger.zig");

pub const tensor_count_max: u32 = 2048;
pub const hash_slot_count: u32 = 4096;
pub const header_bytes_max: u64 = 16 * 1024 * 1024;

comptime {
    if ((hash_slot_count & (hash_slot_count - 1)) != 0) {
        @compileError("hash_slot_count must be a power of two");
    }
    if (hash_slot_count < tensor_count_max * 2) {
        @compileError("hash_slot_count must provide <= 50% load factor");
    }
}

pub const TensorInfo = struct {
    name_offset: u32 = 0,
    name_length: u16 = 0,
    data_offset: u64 = 0,
    byte_length: u64 = 0,
};

pub const SafetensorsFile = struct {
    file_handle: tiger.HANDLE = null,
    mapping_handle: tiger.HANDLE = null,
    mapped_ptr: ?[*]const u8 = null,
    file_bytes: u64 = 0,
    data_base_offset: u64 = 0,
    header_bytes: u64 = 0,
    tensor_count: u32 = 0,
    tensors: [tensor_count_max]TensorInfo = @splat(.{}),
    hash_table: [hash_slot_count]u16 = @splat(empty_slot),

    const empty_slot: u16 = 0xffff;

    pub fn open_file(self: *SafetensorsFile, path_z: [*:0]const u8) bool {
        tiger.assert(self.mapped_ptr == null);
        tiger.assert(self.file_handle == null);

        const fh = tiger.CreateFileA(
            path_z,
            tiger.GENERIC_READ,
            tiger.FILE_SHARE_READ,
            null,
            tiger.OPEN_EXISTING,
            tiger.FILE_ATTRIBUTE_NORMAL,
            null,
        );
        if (fh == null or fh == tiger.INVALID_HANDLE_VALUE) return false;

        var size_i64: i64 = 0;
        if (tiger.GetFileSizeEx(fh, &size_i64) == 0 or size_i64 <= 8) {
            _ = tiger.CloseHandle(fh);
            return false;
        }
        const file_bytes: u64 = @intCast(size_i64);

        const mh = tiger.CreateFileMappingA(fh, null, tiger.PAGE_READONLY, 0, 0, null);
        if (mh == null) {
            _ = tiger.CloseHandle(fh);
            return false;
        }

        const mapped_raw = tiger.MapViewOfFile(mh, tiger.FILE_MAP_READ, 0, 0, 0);
        if (mapped_raw == null) {
            _ = tiger.CloseHandle(mh);
            _ = tiger.CloseHandle(fh);
            return false;
        }

        const base: [*]const u8 = @ptrCast(mapped_raw.?);
        const header_len: u64 = std.mem.readInt(u64, base[0..8], .little);
        tiger.assert(header_len > 0);
        tiger.assert(header_len <= header_bytes_max);
        tiger.assert(8 + header_len <= file_bytes);

        self.file_handle = fh;
        self.mapping_handle = mh;
        self.mapped_ptr = base;
        self.file_bytes = file_bytes;
        self.header_bytes = header_len;
        self.data_base_offset = 8 + header_len;
        self.tensor_count = 0;
        @memset(&self.hash_table, empty_slot);

        self.parse_header(base[8 .. 8 + @as(usize, @intCast(header_len))]);
        tiger.assert(self.tensor_count > 0);
        return true;
    }

    pub fn close_file(self: *SafetensorsFile) void {
        if (self.mapped_ptr) |base| {
            _ = tiger.UnmapViewOfFile(@ptrCast(base));
            self.mapped_ptr = null;
        }
        if (self.mapping_handle) |mh| {
            _ = tiger.CloseHandle(mh);
            self.mapping_handle = null;
        }
        if (self.file_handle) |fh| {
            _ = tiger.CloseHandle(fh);
            self.file_handle = null;
        }
        self.file_bytes = 0;
        self.tensor_count = 0;
    }

    pub fn lookup_optional(self: *const SafetensorsFile, name: []const u8) ?*const TensorInfo {
        tiger.assert(self.mapped_ptr != null);
        tiger.assert(name.len > 0);
        const header_slice: []const u8 = self.mapped_ptr.?[8 .. 8 + @as(usize, @intCast(self.header_bytes))];
        const hash: u64 = tiger.hash_bytes_u64(name);
        const mask: u32 = hash_slot_count - 1;
        var slot: u32 = @intCast(hash & mask);

        var probe: u32 = 0;
        while (probe < hash_slot_count) : (probe += 1) {
            const index: u16 = self.hash_table[slot];
            if (index == empty_slot) break;
            tiger.assert(index < self.tensor_count);
            const info: *const TensorInfo = &self.tensors[index];
            const entry_name = header_slice[info.name_offset .. info.name_offset + info.name_length];
            if (std.mem.eql(u8, entry_name, name)) {
                return info;
            }
            slot = (slot + 1) & mask;
        }
        return null;
    }

    pub fn lookup(self: *const SafetensorsFile, name: []const u8) *const TensorInfo {
        if (self.lookup_optional(name)) |info| return info;
        tiger.print_stderr("[safetensors] Missing tensor: {s}\n", .{name});
        @panic("Safetensors tensor not found");
    }

    pub fn data_slice(self: *const SafetensorsFile, info: *const TensorInfo) []const u8 {
        tiger.assert(self.mapped_ptr != null);
        const start: u64 = self.data_base_offset + info.data_offset;
        const end: u64 = start + info.byte_length;
        tiger.assert(end >= start);
        tiger.assert(end <= self.file_bytes);
        return self.mapped_ptr.?[@intCast(start)..@intCast(end)];
    }

    pub fn data_ptr(self: *const SafetensorsFile, info: *const TensorInfo) *const anyopaque {
        const bytes = self.data_slice(info);
        tiger.assert(bytes.len == info.byte_length);
        return @ptrCast(bytes.ptr);
    }

    fn insert_tensor(self: *SafetensorsFile, header: []const u8, info: TensorInfo) void {
        tiger.assert(self.tensor_count < tensor_count_max);
        tiger.assert(info.name_length > 0);
        const index: u16 = @intCast(self.tensor_count);
        self.tensors[index] = info;
        self.tensor_count += 1;

        const name = header[info.name_offset .. info.name_offset + info.name_length];
        const mask: u32 = hash_slot_count - 1;
        var slot: u32 = @intCast(tiger.hash_bytes_u64(name) & mask);
        var probe: u32 = 0;
        while (probe < hash_slot_count) : (probe += 1) {
            if (self.hash_table[slot] == empty_slot) {
                self.hash_table[slot] = index;
                return;
            }
            slot = (slot + 1) & mask;
        }
        @panic("Safetensors hash table full");
    }

    fn parse_header(self: *SafetensorsFile, header: []const u8) void {
        tiger.assert(header.len >= 2);
        var pos: usize = 0;
        skip_ws(header, &pos);
        tiger.assert(pos < header.len and header[pos] == '{');
        pos += 1;

        var entry_iteration: u32 = 0;
        const max_entries: u32 = tensor_count_max + 16;
        while (pos < header.len and entry_iteration < max_entries) : (entry_iteration += 1) {
            skip_ws(header, &pos);
            if (pos < header.len and header[pos] == '}') break;

            const key_span = parse_raw_json_string(header, &pos);
            skip_ws(header, &pos);
            tiger.assert(pos < header.len and header[pos] == ':');
            pos += 1;
            skip_ws(header, &pos);

            const key_name = header[key_span.start .. key_span.start + key_span.length];
            if (std.mem.eql(u8, key_name, "__metadata__")) {
                skip_json_value(header, &pos);
            } else {
                tiger.assert(pos < header.len and header[pos] == '{');
                pos += 1;
                var start_off: u64 = 0;
                var end_off: u64 = 0;
                var saw_offsets: bool = false;

                var field_iter: u32 = 0;
                while (pos < header.len and field_iter < 32) : (field_iter += 1) {
                    skip_ws(header, &pos);
                    if (pos < header.len and header[pos] == '}') {
                        pos += 1;
                        break;
                    }
                    const fk_span = parse_raw_json_string(header, &pos);
                    const fk_name = header[fk_span.start .. fk_span.start + fk_span.length];
                    skip_ws(header, &pos);
                    tiger.assert(pos < header.len and header[pos] == ':');
                    pos += 1;
                    skip_ws(header, &pos);

                    if (std.mem.eql(u8, fk_name, "data_offsets")) {
                        tiger.assert(pos < header.len and header[pos] == '[');
                        pos += 1;
                        start_off = parse_u64(header, &pos);
                        skip_ws(header, &pos);
                        tiger.assert(pos < header.len and header[pos] == ',');
                        pos += 1;
                        end_off = parse_u64(header, &pos);
                        skip_ws(header, &pos);
                        tiger.assert(pos < header.len and header[pos] == ']');
                        pos += 1;
                        saw_offsets = true;
                    } else {
                        skip_json_value(header, &pos);
                    }
                    skip_ws(header, &pos);
                    if (pos < header.len and header[pos] == ',') pos += 1;
                }

                tiger.assert(saw_offsets);
                tiger.assert(end_off >= start_off);
                tiger.assert(self.data_base_offset + end_off <= self.file_bytes);

                self.insert_tensor(header, .{
                    .name_offset = @intCast(key_span.start),
                    .name_length = @intCast(key_span.length),
                    .data_offset = start_off,
                    .byte_length = end_off - start_off,
                });
            }

            skip_ws(header, &pos);
            if (pos < header.len and header[pos] == ',') pos += 1;
        }
    }
};

const Span = struct {
    start: usize,
    length: usize,
};

inline fn skip_ws(data: []const u8, pos: *usize) void {
    while (pos.* < data.len) {
        const c = data[pos.*];
        if (c == ' ' or c == '\t' or c == '\n' or c == '\r') {
            pos.* += 1;
        } else {
            break;
        }
    }
}

fn parse_raw_json_string(data: []const u8, pos: *usize) Span {
    skip_ws(data, pos);
    tiger.assert(pos.* < data.len and data[pos.*] == '"');
    pos.* += 1;
    const start = pos.*;
    while (pos.* < data.len) {
        const c = data[pos.*];
        if (c == '\\') {
            pos.* += 2;
            continue;
        }
        if (c == '"') {
            const end = pos.*;
            pos.* += 1;
            return .{ .start = start, .length = end - start };
        }
        pos.* += 1;
    }
    @panic("Unterminated JSON string in safetensors header");
}

fn parse_u64(data: []const u8, pos: *usize) u64 {
    skip_ws(data, pos);
    tiger.assert(pos.* < data.len);
    var value: u64 = 0;
    var digits: u32 = 0;
    while (pos.* < data.len and digits < 20) : (digits += 1) {
        const c = data[pos.*];
        if (c < '0' or c > '9') break;
        value = value * 10 + @as(u64, c - '0');
        pos.* += 1;
    }
    tiger.assert(digits > 0);
    return value;
}

fn skip_json_value(data: []const u8, pos: *usize) void {
    skip_ws(data, pos);
    tiger.assert(pos.* < data.len);
    const first = data[pos.*];
    if (first == '"') {
        _ = parse_raw_json_string(data, pos);
        return;
    }
    if (first == '{' or first == '[') {
        var depth: i32 = 0;
        while (pos.* < data.len) {
            const c = data[pos.*];
            if (c == '"') {
                _ = parse_raw_json_string(data, pos);
                continue;
            }
            if (c == '{' or c == '[') {
                depth += 1;
            } else if (c == '}' or c == ']') {
                depth -= 1;
                pos.* += 1;
                if (depth == 0) return;
                continue;
            }
            pos.* += 1;
        }
        @panic("Unterminated JSON container in safetensors header");
    }
    while (pos.* < data.len) {
        const c = data[pos.*];
        if (c == ',' or c == '}' or c == ']' or c == ' ' or c == '\t' or c == '\n' or c == '\r') break;
        pos.* += 1;
    }
}

// ============================================================================
// Multi-Shard Safetensors Loader (supports 125K+ tensors across up to 64 shards,
// e.g. RadixArk/Qwen4-35B-A3B-NVFP4 with 11 shards / 124,267 tensors, plus
// single-file checkpoints like DFlash2).
// ============================================================================

pub const TensorDtype = enum(u8) {
    unknown = 0,
    bf16 = 1,
    f16 = 2,
    f32 = 3,
    f8_e4m3 = 4,
    u8 = 5,
    i32 = 6,
    i64 = 7,

    pub fn name(self: TensorDtype) []const u8 {
        return switch (self) {
            .unknown => "UNKNOWN",
            .bf16 => "BF16",
            .f16 => "F16",
            .f32 => "F32",
            .f8_e4m3 => "F8_E4M3",
            .u8 => "U8",
            .i32 => "I32",
            .i64 => "I64",
        };
    }
};

fn parse_dtype(s: []const u8) TensorDtype {
    if (std.mem.eql(u8, s, "BF16")) return .bf16;
    if (std.mem.eql(u8, s, "F16")) return .f16;
    if (std.mem.eql(u8, s, "F32")) return .f32;
    if (std.mem.eql(u8, s, "F8_E4M3")) return .f8_e4m3;
    if (std.mem.eql(u8, s, "U8")) return .u8;
    if (std.mem.eql(u8, s, "I32")) return .i32;
    if (std.mem.eql(u8, s, "I64")) return .i64;
    return .unknown;
}

pub const ShardedTensorInfo = struct {
    shard_index: u16 = 0,
    dtype: TensorDtype = .unknown,
    ndim: u8 = 0,
    name_offset: u32 = 0,
    name_length: u16 = 0,
    shape: [4]u32 = .{ 0, 0, 0, 0 },
    data_offset: u64 = 0,
    byte_length: u64 = 0,
};

pub const ShardHandle = struct {
    path_buf: [1024]u8 = @splat(0),
    path_len: u16 = 0,
    file_handle: tiger.HANDLE = null,
    mapping_handle: tiger.HANDLE = null,
    mapped_ptr: ?[*]const u8 = null,
    file_bytes: u64 = 0,
    header_bytes: u64 = 0,
    data_base_offset: u64 = 0,

    pub fn path_z(self: *const ShardHandle) [*:0]const u8 {
        return @ptrCast(&self.path_buf);
    }

    pub fn map(self: *ShardHandle) bool {
        if (self.mapped_ptr != null) return true;
        tiger.assert(self.path_len > 0);
        const fh = tiger.CreateFileA(
            self.path_z(),
            tiger.GENERIC_READ,
            tiger.FILE_SHARE_READ,
            null,
            tiger.OPEN_EXISTING,
            tiger.FILE_ATTRIBUTE_NORMAL,
            null,
        );
        if (fh == null or fh == tiger.INVALID_HANDLE_VALUE) return false;

        var size_i64: i64 = 0;
        if (tiger.GetFileSizeEx(fh, &size_i64) == 0 or size_i64 <= 8) {
            _ = tiger.CloseHandle(fh);
            return false;
        }
        const file_bytes: u64 = @intCast(size_i64);

        const mh = tiger.CreateFileMappingA(fh, null, tiger.PAGE_READONLY, 0, 0, null);
        if (mh == null) {
            _ = tiger.CloseHandle(fh);
            return false;
        }
        const mapped_raw = tiger.MapViewOfFile(mh, tiger.FILE_MAP_READ, 0, 0, 0);
        if (mapped_raw == null) {
            _ = tiger.CloseHandle(mh);
            _ = tiger.CloseHandle(fh);
            return false;
        }
        const base: [*]const u8 = @ptrCast(mapped_raw.?);
        const header_len: u64 = std.mem.readInt(u64, base[0..8], .little);
        tiger.assert(header_len > 0 and 8 + header_len <= file_bytes);

        self.file_handle = fh;
        self.mapping_handle = mh;
        self.mapped_ptr = base;
        self.file_bytes = file_bytes;
        self.header_bytes = header_len;
        self.data_base_offset = 8 + header_len;
        return true;
    }

    pub fn unmap(self: *ShardHandle) void {
        if (self.mapped_ptr) |base| {
            _ = tiger.UnmapViewOfFile(@ptrCast(base));
            self.mapped_ptr = null;
        }
        if (self.mapping_handle) |mh| {
            _ = tiger.CloseHandle(mh);
            self.mapping_handle = null;
        }
        if (self.file_handle) |fh| {
            _ = tiger.CloseHandle(fh);
            self.file_handle = null;
        }
    }
};

pub const ShardedSafetensors = struct {
    pub const max_shards: u32 = 64;
    pub const max_tensors: u32 = 262_144;
    pub const hash_slots: u32 = 524_288;
    pub const name_arena_bytes: usize = 16 * 1024 * 1024; // 16 MiB flat tensor names (~125K * ~70B = 8.8 MiB)
    const empty_slot: u32 = std.math.maxInt(u32);

    shards: [max_shards]ShardHandle = @splat(.{}),
    shard_count: u32 = 0,
    tensors: []ShardedTensorInfo = &.{},
    tensor_count: u32 = 0,
    hash_table: []u32 = &.{},
    name_arena: []u8 = &.{},
    name_arena_used: usize = 0,

    pub fn open_dir(self: *ShardedSafetensors, model_dir: []const u8, keep_mapped: bool) bool {
        tiger.assert(model_dir.len > 0);
        tiger.assert(self.tensors.len == 0);

        self.tensors = tiger.alloc_host_zeroed(ShardedTensorInfo, max_tensors);
        self.hash_table = tiger.alloc_host_zeroed(u32, hash_slots);
        @memset(self.hash_table, empty_slot);
        self.name_arena = tiger.alloc_host_zeroed(u8, name_arena_bytes);
        self.name_arena_used = 0;
        self.tensor_count = 0;
        self.shard_count = 0;

        // Try model.safetensors.index.json first; else fall back to single-file checkpoints.
        var idx_path_buf: [1024]u8 = undefined;
        const idx_s = std.fmt.bufPrint(idx_path_buf[0 .. idx_path_buf.len - 1], "{s}/model.safetensors.index.json", .{model_dir}) catch return false;
        idx_path_buf[idx_s.len] = 0;
        const idx_path_z: [*:0]const u8 = @ptrCast(&idx_path_buf);
        if (self.discover_shards_from_index(model_dir, idx_path_z)) {
            // Discovered shards in index order.
        } else {
            const single_candidates = [_][]const u8{
                "model.safetensors",
                "model-00001-of-00001.safetensors",
            };
            var found = false;
            for (single_candidates) |cand| {
                var pbuf: [1024]u8 = undefined;
                const ps = std.fmt.bufPrint(pbuf[0 .. pbuf.len - 1], "{s}/{s}", .{ model_dir, cand }) catch continue;
                pbuf[ps.len] = 0;
                const pz: [*:0]const u8 = @ptrCast(&pbuf);
                if (file_exists(pz)) {
                    self.register_shard_path(model_dir, cand);
                    found = true;
                    break;
                }
            }
            if (!found) {
                self.close();
                return false;
            }
        }

        tiger.assert(self.shard_count > 0);
        var si: u32 = 0;
        while (si < self.shard_count) : (si += 1) {
            if (!self.shards[si].map()) {
                tiger.print_stderr("[safetensors] Failed to map shard {d}: {s}\n", .{ si, self.shards[si].path_buf[0..self.shards[si].path_len] });
                self.close();
                return false;
            }
            const sh = &self.shards[si];
            const hdr = sh.mapped_ptr.?[8 .. 8 + @as(usize, @intCast(sh.header_bytes))];
            self.parse_shard_header(@intCast(si), sh.data_base_offset, sh.file_bytes, hdr);
            if (!keep_mapped) {
                sh.unmap();
            }
        }
        return self.tensor_count > 0;
    }

    pub fn close(self: *ShardedSafetensors) void {
        var si: u32 = 0;
        while (si < self.shard_count) : (si += 1) {
            self.shards[si].unmap();
        }
        self.shard_count = 0;
        self.tensor_count = 0;
        if (self.tensors.len > 0) {
            tiger.free_host_slice(ShardedTensorInfo, self.tensors);
            self.tensors = &.{};
        }
        if (self.hash_table.len > 0) {
            tiger.free_host_slice(u32, self.hash_table);
            self.hash_table = &.{};
        }
        if (self.name_arena.len > 0) {
            tiger.free_host_slice(u8, self.name_arena);
            self.name_arena = &.{};
        }
        self.name_arena_used = 0;
    }

    pub fn lookup_optional(self: *const ShardedSafetensors, name: []const u8) ?*const ShardedTensorInfo {
        tiger.assert(name.len > 0);
        const mask: u32 = hash_slots - 1;
        var slot: u32 = @intCast(tiger.hash_bytes_u64(name) & mask);
        var probe: u32 = 0;
        while (probe < hash_slots) : (probe += 1) {
            const idx = self.hash_table[slot];
            if (idx == empty_slot) return null;
            const info = &self.tensors[idx];
            const entry_name = self.name_arena[info.name_offset .. info.name_offset + info.name_length];
            if (std.mem.eql(u8, entry_name, name)) return info;
            slot = (slot + 1) & mask;
        }
        return null;
    }

    pub fn lookup(self: *const ShardedSafetensors, name: []const u8) *const ShardedTensorInfo {
        if (self.lookup_optional(name)) |info| return info;
        tiger.print_stderr("[safetensors] Missing sharded tensor: {s}\n", .{name});
        @panic("ShardedSafetensors tensor not found");
    }

    pub fn ensure_shard_mapped(self: *ShardedSafetensors, shard_index: u32) bool {
        tiger.assert(shard_index < self.shard_count);
        return self.shards[shard_index].map();
    }

    pub fn unmap_shard(self: *ShardedSafetensors, shard_index: u32) void {
        tiger.assert(shard_index < self.shard_count);
        self.shards[shard_index].unmap();
    }

    pub fn data_slice(self: *ShardedSafetensors, info: *const ShardedTensorInfo) []const u8 {
        const sh = &self.shards[info.shard_index];
        tiger.assert(sh.map());
        const start = sh.data_base_offset + info.data_offset;
        const end = start + info.byte_length;
        tiger.assert(end >= start and end <= sh.file_bytes);
        return sh.mapped_ptr.?[@intCast(start)..@intCast(end)];
    }

    fn file_exists(path_z: [*:0]const u8) bool {
        const fh = tiger.CreateFileA(
            path_z,
            tiger.GENERIC_READ,
            tiger.FILE_SHARE_READ,
            null,
            tiger.OPEN_EXISTING,
            tiger.FILE_ATTRIBUTE_NORMAL,
            null,
        );
        if (fh == null or fh == tiger.INVALID_HANDLE_VALUE) return false;
        _ = tiger.CloseHandle(fh);
        return true;
    }

    fn register_shard_path(self: *ShardedSafetensors, model_dir: []const u8, filename: []const u8) void {
        // Deduplicate by full path.
        var full_buf: [1024]u8 = undefined;
        const full = std.fmt.bufPrint(&full_buf, "{s}/{s}", .{ model_dir, filename }) catch @panic("Shard path too long");
        var i: u32 = 0;
        while (i < self.shard_count) : (i += 1) {
            if (std.mem.eql(u8, self.shards[i].path_buf[0..self.shards[i].path_len], full)) return;
        }
        tiger.assert(self.shard_count < max_shards);
        var sh = &self.shards[self.shard_count];
        @memcpy(sh.path_buf[0..full.len], full);
        sh.path_buf[full.len] = 0;
        sh.path_len = @intCast(full.len);
        self.shard_count += 1;
    }

    fn discover_shards_from_index(self: *ShardedSafetensors, model_dir: []const u8, idx_path_z: [*:0]const u8) bool {
        const fh = tiger.CreateFileA(
            idx_path_z,
            tiger.GENERIC_READ,
            tiger.FILE_SHARE_READ,
            null,
            tiger.OPEN_EXISTING,
            tiger.FILE_ATTRIBUTE_NORMAL,
            null,
        );
        if (fh == null or fh == tiger.INVALID_HANDLE_VALUE) return false;
        defer _ = tiger.CloseHandle(fh);

        var size_i64: i64 = 0;
        if (tiger.GetFileSizeEx(fh, &size_i64) == 0 or size_i64 <= 2) return false;
        const fsize: usize = @intCast(size_i64);
        const mh = tiger.CreateFileMappingA(fh, null, tiger.PAGE_READONLY, 0, 0, null);
        if (mh == null) return false;
        defer _ = tiger.CloseHandle(mh);
        const raw = tiger.MapViewOfFile(mh, tiger.FILE_MAP_READ, 0, 0, 0);
        if (raw == null) return false;
        defer _ = tiger.UnmapViewOfFile(raw.?);

        const data: []const u8 = @as([*]const u8, @ptrCast(raw.?))[0..fsize];
        const wm_needle = "\"weight_map\"";
        const wm_pos = std.mem.indexOf(u8, data, wm_needle) orelse return false;
        var pos: usize = wm_pos + wm_needle.len;
        skip_ws(data, &pos);
        if (pos >= data.len or data[pos] != ':') return false;
        pos += 1;
        skip_ws(data, &pos);
        if (pos >= data.len or data[pos] != '{') return false;
        pos += 1;

        var iter: u32 = 0;
        while (pos < data.len and iter < max_tensors) : (iter += 1) {
            skip_ws(data, &pos);
            if (pos < data.len and data[pos] == '}') break;
            _ = parse_raw_json_string(data, &pos); // tensor name
            skip_ws(data, &pos);
            if (pos >= data.len or data[pos] != ':') break;
            pos += 1;
            const val_span = parse_raw_json_string(data, &pos);
            const shard_file = data[val_span.start .. val_span.start + val_span.length];
            self.register_shard_path(model_dir, shard_file);
            skip_ws(data, &pos);
            if (pos < data.len and data[pos] == ',') pos += 1;
        }

        // Sort discovered shards lexicographically for deterministic ordering.
        var a: u32 = 1;
        while (a < self.shard_count) : (a += 1) {
            const cur = self.shards[a];
            const cur_s = cur.path_buf[0..cur.path_len];
            var b: u32 = a;
            while (b > 0) : (b -= 1) {
                const prev_s = self.shards[b - 1].path_buf[0..self.shards[b - 1].path_len];
                if (std.mem.order(u8, prev_s, cur_s) != .gt) break;
                self.shards[b] = self.shards[b - 1];
            }
            self.shards[b] = cur;
        }
        return self.shard_count > 0;
    }

    fn insert_sharded_tensor(self: *ShardedSafetensors, name: []const u8, info_in: ShardedTensorInfo) void {
        tiger.assert(self.tensor_count < max_tensors);
        tiger.assert(name.len > 0 and name.len <= std.math.maxInt(u16));
        tiger.assert(self.name_arena_used + name.len <= self.name_arena.len);

        const name_off: u32 = @intCast(self.name_arena_used);
        @memcpy(self.name_arena[name_off .. name_off + name.len], name);
        self.name_arena_used += name.len;

        var info = info_in;
        info.name_offset = name_off;
        info.name_length = @intCast(name.len);

        const idx: u32 = self.tensor_count;
        self.tensors[idx] = info;
        self.tensor_count += 1;

        const mask: u32 = hash_slots - 1;
        var slot: u32 = @intCast(tiger.hash_bytes_u64(name) & mask);
        var probe: u32 = 0;
        while (probe < hash_slots) : (probe += 1) {
            if (self.hash_table[slot] == empty_slot) {
                self.hash_table[slot] = idx;
                return;
            }
            slot = (slot + 1) & mask;
        }
        @panic("ShardedSafetensors hash table full");
    }

    fn parse_shard_header(self: *ShardedSafetensors, shard_index: u16, data_base: u64, file_bytes: u64, header: []const u8) void {
        tiger.assert(header.len >= 2);
        var pos: usize = 0;
        skip_ws(header, &pos);
        tiger.assert(pos < header.len and header[pos] == '{');
        pos += 1;

        var iter: u32 = 0;
        while (pos < header.len and iter < max_tensors) : (iter += 1) {
            skip_ws(header, &pos);
            if (pos < header.len and header[pos] == '}') break;

            const key_span = parse_raw_json_string(header, &pos);
            skip_ws(header, &pos);
            tiger.assert(pos < header.len and header[pos] == ':');
            pos += 1;
            skip_ws(header, &pos);

            const key_name = header[key_span.start .. key_span.start + key_span.length];
            if (std.mem.eql(u8, key_name, "__metadata__")) {
                skip_json_value(header, &pos);
            } else {
                tiger.assert(pos < header.len and header[pos] == '{');
                pos += 1;
                var start_off: u64 = 0;
                var end_off: u64 = 0;
                var saw_offsets: bool = false;
                var dtype: TensorDtype = .unknown;
                var shape: [4]u32 = .{ 0, 0, 0, 0 };
                var ndim: u8 = 0;

                var fiter: u32 = 0;
                while (pos < header.len and fiter < 32) : (fiter += 1) {
                    skip_ws(header, &pos);
                    if (pos < header.len and header[pos] == '}') {
                        pos += 1;
                        break;
                    }
                    const fk_span = parse_raw_json_string(header, &pos);
                    const fk_name = header[fk_span.start .. fk_span.start + fk_span.length];
                    skip_ws(header, &pos);
                    tiger.assert(pos < header.len and header[pos] == ':');
                    pos += 1;
                    skip_ws(header, &pos);

                    if (std.mem.eql(u8, fk_name, "data_offsets")) {
                        tiger.assert(pos < header.len and header[pos] == '[');
                        pos += 1;
                        start_off = parse_u64(header, &pos);
                        skip_ws(header, &pos);
                        tiger.assert(pos < header.len and header[pos] == ',');
                        pos += 1;
                        end_off = parse_u64(header, &pos);
                        skip_ws(header, &pos);
                        tiger.assert(pos < header.len and header[pos] == ']');
                        pos += 1;
                        saw_offsets = true;
                    } else if (std.mem.eql(u8, fk_name, "dtype")) {
                        const ds = parse_raw_json_string(header, &pos);
                        dtype = parse_dtype(header[ds.start .. ds.start + ds.length]);
                    } else if (std.mem.eql(u8, fk_name, "shape")) {
                        tiger.assert(pos < header.len and header[pos] == '[');
                        pos += 1;
                        ndim = 0;
                        while (pos < header.len) {
                            skip_ws(header, &pos);
                            if (pos < header.len and header[pos] == ']') {
                                pos += 1;
                                break;
                            }
                            const dim_val = parse_u64(header, &pos);
                            if (ndim < 4) shape[ndim] = @intCast(dim_val);
                            ndim += 1;
                            skip_ws(header, &pos);
                            if (pos < header.len and header[pos] == ',') pos += 1;
                        }
                    } else {
                        skip_json_value(header, &pos);
                    }
                    skip_ws(header, &pos);
                    if (pos < header.len and header[pos] == ',') pos += 1;
                }

                tiger.assert(saw_offsets and end_off >= start_off and data_base + end_off <= file_bytes);
                self.insert_sharded_tensor(key_name, .{
                    .shard_index = shard_index,
                    .dtype = dtype,
                    .ndim = ndim,
                    .shape = shape,
                    .data_offset = start_off,
                    .byte_length = end_off - start_off,
                });
            }
            skip_ws(header, &pos);
            if (pos < header.len and header[pos] == ',') pos += 1;
        }
    }
};
