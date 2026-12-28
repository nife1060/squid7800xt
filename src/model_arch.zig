// Model architecture detection from <model_dir>/config.json.
// Selects between compiled architecture backends (Inkling-2-Mini, Qwen4-MoE)
// with zero runtime abstraction overhead inside hot inference loops.

const std = @import("std");
const tiger = @import("tiger.zig");

pub const ModelArch = enum(u8) {
    inkling2 = 0,
    qwen4_moe = 1,
    muse_glimmer = 2,

    pub fn name(self: ModelArch) []const u8 {
        return switch (self) {
            .inkling2 => "inkling2",
            .qwen4_moe => "qwen4_moe",
            .muse_glimmer => "muse_glimmer",
        };
    }

    pub fn default_model_name(self: ModelArch) []const u8 {
        return switch (self) {
            .inkling2 => "inkling-2-mini",
            .qwen4_moe => "qwen4-35b-a3b",
            .muse_glimmer => "muse-glimmer-1.5-30b",
        };
    }
};

pub fn detect(model_dir: []const u8) ModelArch {
    tiger.assert(model_dir.len > 0);
    var path_buf: [1024]u8 = undefined;
    const path_s = std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/config.json", .{model_dir}) catch return .inkling2;
    path_buf[path_s.len] = 0;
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
    if (fh == null or fh == tiger.INVALID_HANDLE_VALUE) return .inkling2;
    defer _ = tiger.CloseHandle(fh);

    var size_i64: i64 = 0;
    if (tiger.GetFileSizeEx(fh, &size_i64) == 0 or size_i64 <= 0) return .inkling2;
    const read_len: usize = @min(@as(usize, @intCast(size_i64)), 65536);

    const buf = tiger.alloc_host_zeroed(u8, read_len);
    defer tiger.free_host_slice(u8, buf);

    var total: usize = 0;
    while (total < read_len) {
        var got: u32 = 0;
        const want: u32 = @intCast(read_len - total);
        if (tiger.ReadFile(fh, buf.ptr + total, want, &got, null) == 0 or got == 0) break;
        total += got;
    }
    const text = buf[0..total];

    // Check top-level model_type / architectures markers.
    if (std.mem.indexOf(u8, text, "\"muse_glimmer\"") != null or
        std.mem.indexOf(u8, text, "\"muse_glimmer_text\"") != null or
        std.mem.indexOf(u8, text, "\"MuseGlimmerForConditionalGeneration\"") != null)
    {
        return .muse_glimmer;
    }
    if (std.mem.indexOf(u8, text, "\"qwen4_moe\"") != null or
        std.mem.indexOf(u8, text, "\"qwen4_moe_text\"") != null or
        std.mem.indexOf(u8, text, "\"Qwen4MoeForConditionalGeneration\"") != null)
    {
        return .qwen4_moe;
    }
    return .inkling2;
}
