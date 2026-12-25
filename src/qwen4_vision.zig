// TigerStyle Qwen4-35B-A3B Vision Encoder (`Qwen4MoeVisionModel`) + Zero-Dependency Win32 WIC Image Loader.
//
// Features:
//   - Zero external libraries: decodes PNG/JPEG/WebP/BMP/GIF/TIFF via Windows 11 built-in WIC (ole32.dll + windowscodecs.dll),
//     supporting both local file paths and base64 `data:image/...;base64,...` URLs.
//   - Exact Qwen4 `smart_resize` (`factor=32`, `min_pixels=65536`, `max_pixels=4_194_304`), HighQualityCubic scaling,
//     [-1, 1] normalization, and `(bh, bw, mh, mw)` block-merge `(C=3, T=2, P=16, P=16)` patch packing.
//   - Exact BF16 weights (`333` tensors, `~852 MiB`) stored in zero-copy GPU-accessible pinned DDR5 (0 bytes permanent VRAM!),
//     preserving 100% of RX 7800 XT VRAM for the LLM's Dynamic LRU Hot-Expert Cache.
//   - Hand-tuned RDNA 3 Vulkan 1.4 compute shaders:
//       * `qwen4_vision_gemm.comp`: Wave32 WMMA (`VK_KHR_cooperative_matrix`) BF16 GEMM with fused bias/residual/GELU-tanh/GELU-erf
//       * `qwen4_vision.comp`: Wave64 bilinear 2D pos_embed, LayerNorm, 2D Axial Vision RoPE, and 4-query FlashAttention (`head_dim=72`).

const std = @import("std");
const kernels = @import("kernels.zig");
const q4c = @import("qwen4_constants.zig");
const safetensors = @import("safetensors.zig");
const tiger = @import("tiger.zig");
const vk = @import("vulkan.zig");

const spv_qwen4_vision align(4) = @embedFile("spv_qwen4_vision");
const spv_qwen4_vision_gemm align(4) = @embedFile("spv_qwen4_vision_gemm");

// --- Win32 COM / WIC Minimal Bindings (Zero External Dependencies) ---

const GUID = extern struct {
    data1: u32,
    data2: u16,
    data3: u16,
    data4: [8]u8,
};

const CLSID_WICImagingFactory: GUID = .{
    .data1 = 0xcacaf262,
    .data2 = 0x9370,
    .data3 = 0x4615,
    .data4 = .{ 0xa1, 0x3b, 0x9f, 0x55, 0x39, 0xda, 0x4c, 0x0a },
};
const IID_IWICImagingFactory: GUID = .{
    .data1 = 0xec5ec8a9,
    .data2 = 0xc395,
    .data3 = 0x4314,
    .data4 = .{ 0x9c, 0x77, 0x54, 0xd7, 0xa9, 0x35, 0xff, 0x70 },
};
const GUID_WICPixelFormat24bppRGB: GUID = .{
    .data1 = 0x6fddc324,
    .data2 = 0x4e03,
    .data3 = 0x4bfe,
    .data4 = .{ 0xb1, 0x85, 0x3d, 0x77, 0x76, 0x8d, 0xc9, 0x0d },
};

const CLSCTX_INPROC_SERVER: u32 = 1;
const COINIT_MULTITHREADED: u32 = 0;
const WICDecodeMetadataCacheOnLoad: u32 = 1;
const WICBitmapDitherTypeNone: u32 = 0;
const WICBitmapPaletteTypeCustom: u32 = 0;
const WICBitmapInterpolationModeHighQualityCubic: u32 = 4;

const ComObj = extern struct {
    lpVtbl: [*]const usize,
};

const PFN_CoInitializeEx = *const fn (?*anyopaque, u32) callconv(.winapi) i32;
const PFN_CoCreateInstance = *const fn (*const GUID, ?*anyopaque, u32, *const GUID, *?*ComObj) callconv(.winapi) i32;

const PFN_Release = *const fn (*ComObj) callconv(.winapi) u32;
const PFN_CreateStream = *const fn (*ComObj, *?*ComObj) callconv(.winapi) i32;
const PFN_CreateDecoderFromStream = *const fn (*ComObj, *ComObj, ?*const GUID, u32, *?*ComObj) callconv(.winapi) i32;
const PFN_CreateFormatConverter = *const fn (*ComObj, *?*ComObj) callconv(.winapi) i32;
const PFN_CreateBitmapScaler = *const fn (*ComObj, *?*ComObj) callconv(.winapi) i32;
const PFN_StreamInitFromMemory = *const fn (*ComObj, [*]const u8, u32) callconv(.winapi) i32;
const PFN_DecoderGetFrame = *const fn (*ComObj, u32, *?*ComObj) callconv(.winapi) i32;
const PFN_BitmapGetSize = *const fn (*ComObj, *u32, *u32) callconv(.winapi) i32;
const PFN_BitmapCopyPixels = *const fn (*ComObj, ?*const anyopaque, u32, u32, [*]u8) callconv(.winapi) i32;
const PFN_ScalerInit = *const fn (*ComObj, *ComObj, u32, u32, u32) callconv(.winapi) i32;
const PFN_ConverterInit = *const fn (*ComObj, *ComObj, *const GUID, u32, ?*anyopaque, f64, u32) callconv(.winapi) i32;

inline fn com_release(obj: ?*ComObj) void {
    if (obj) |o| {
        const f: PFN_Release = @ptrFromInt(o.lpVtbl[2]);
        _ = f(o);
    }
}

var g_ole32_ready: bool = false;
var g_co_init_ex: ?PFN_CoInitializeEx = null;
var g_co_create_inst: ?PFN_CoCreateInstance = null;

fn ensure_ole32() bool {
    if (g_ole32_ready) return true;
    const mod = tiger.LoadLibraryA("ole32.dll") orelse return false;
    const p_init = tiger.GetProcAddress(mod, "CoInitializeEx") orelse return false;
    const p_create = tiger.GetProcAddress(mod, "CoCreateInstance") orelse return false;
    g_co_init_ex = @ptrCast(p_init);
    g_co_create_inst = @ptrCast(p_create);
    _ = g_co_init_ex.?(null, COINIT_MULTITHREADED);
    g_ole32_ready = true;
    return true;
}

// --- Smart Resize & Base64 Decoding ---

pub const SmartSize = struct {
    height: u32,
    width: u32,
    grid_h: u32,
    grid_w: u32,
    n_patches: u32,
    n_merged: u32,
};

/// Exact Qwen2VL/Qwen4 `smart_resize`:
///   1. Both H and W divisible by `factor` (32 = patch_size 16 * merge_size 2).
///   2. Total pixels H*W clamped to [min_pixels, max_pixels].
///   3. Aspect ratio preserved as closely as possible.
pub fn smart_resize(orig_h: u32, orig_w: u32, max_pixels_override: u32) ?SmartSize {
    if (orig_h == 0 or orig_w == 0) return null;
    const hi: f64 = @floatFromInt(@max(orig_h, orig_w));
    const lo: f64 = @floatFromInt(@min(orig_h, orig_w));
    if (hi / lo > 200.0) return null;

    const factor_f: f64 = @floatFromInt(q4c.vis_factor);
    const min_px: f64 = @floatFromInt(q4c.vis_min_pixels);
    const max_px: f64 = @floatFromInt(if (max_pixels_override > 0) max_pixels_override else q4c.vis_max_pixels);
    const hf: f64 = @floatFromInt(orig_h);
    const wf: f64 = @floatFromInt(orig_w);

    var h_bar: f64 = @max(factor_f, @round(hf / factor_f) * factor_f);
    var w_bar: f64 = @max(factor_f, @round(wf / factor_f) * factor_f);

    if (h_bar * w_bar > max_px) {
        const beta = @sqrt((hf * wf) / max_px);
        h_bar = @max(factor_f, @floor(hf / beta / factor_f) * factor_f);
        w_bar = @max(factor_f, @floor(wf / beta / factor_f) * factor_f);
    } else if (h_bar * w_bar < min_px) {
        const beta = @sqrt(min_px / (hf * wf));
        h_bar = @ceil(hf * beta / factor_f) * factor_f;
        w_bar = @ceil(wf * beta / factor_f) * factor_f;
    }

    const h: u32 = @intFromFloat(h_bar);
    const w: u32 = @intFromFloat(w_bar);
    tiger.assert(h >= q4c.vis_factor and w >= q4c.vis_factor);
    tiger.assert((h % q4c.vis_factor) == 0 and (w % q4c.vis_factor) == 0);
    const gh = h / q4c.vis_patch_size;
    const gw = w / q4c.vis_patch_size;
    return .{
        .height = h,
        .width = w,
        .grid_h = gh,
        .grid_w = gw,
        .n_patches = gh * gw,
        .n_merged = (gh * gw) / (q4c.vis_spatial_merge_size * q4c.vis_spatial_merge_size),
    };
}

fn b64_val(c: u8) i8 {
    if (c >= 'A' and c <= 'Z') return @intCast(c - 'A');
    if (c >= 'a' and c <= 'z') return @intCast(c - 'a' + 26);
    if (c >= '0' and c <= '9') return @intCast(c - '0' + 52);
    if (c == '+' or c == '-') return 62;
    if (c == '/' or c == '_') return 63;
    return -1;
}

pub fn decode_base64_alloc(b64: []const u8) ?[]u8 {
    const cap = (b64.len / 4) * 3 + 4;
    const out = tiger.alloc_host_zeroed(u8, cap);
    var out_len: usize = 0;
    var acc: u32 = 0;
    var bits: u5 = 0;
    for (b64) |c| {
        if (c == '=' or c == ' ' or c == '\r' or c == '\n' or c == '\t') continue;
        const v = b64_val(c);
        if (v < 0) continue;
        acc = (acc << 6) | @as(u32, @intCast(v));
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            if (out_len < out.len) {
                out[out_len] = @truncate(acc >> bits);
                out_len += 1;
            }
        }
    }
    if (out_len == 0) {
        tiger.free_host_slice(u8, out);
        return null;
    }
    // Caller must free with free_decoded_bytes(slice, cap) or we track exact slice?
    // Return exact sub-slice and free via tiger.free_host_slice using cap -> better: return OwnedBytes!
    return out[0..out_len];
}

pub const OwnedBytes = struct {
    buf: []u8 = &.{},
    len: usize = 0,

    pub fn slice(self: *const OwnedBytes) []const u8 {
        return self.buf[0..self.len];
    }

    pub fn deinit(self: *OwnedBytes) void {
        if (self.buf.len > 0) {
            tiger.free_host_slice(u8, self.buf);
            self.buf = &.{};
            self.len = 0;
        }
    }
};

pub fn decode_base64_owned(b64: []const u8) ?OwnedBytes {
    const cap = (b64.len / 4) * 3 + 4;
    const out = tiger.alloc_host_zeroed(u8, cap);
    var out_len: usize = 0;
    var acc: u32 = 0;
    var bits: u5 = 0;
    for (b64) |c| {
        if (c == '=' or c == ' ' or c == '\r' or c == '\n' or c == '\t') continue;
        const v = b64_val(c);
        if (v < 0) continue;
        acc = (acc << 6) | @as(u32, @intCast(v));
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            if (out_len < out.len) {
                out[out_len] = @truncate(acc >> bits);
                out_len += 1;
            }
        }
    }
    if (out_len == 0) {
        tiger.free_host_slice(u8, out);
        return null;
    }
    return .{ .buf = out, .len = out_len };
}

pub fn read_file_owned(path: []const u8) ?OwnedBytes {
    if (path.len == 0 or path.len >= 1020) return null;
    var pbuf: [1024]u8 = undefined;
    @memcpy(pbuf[0..path.len], path);
    pbuf[path.len] = 0;
    const fh = tiger.CreateFileA(
        @ptrCast(&pbuf),
        tiger.GENERIC_READ,
        tiger.FILE_SHARE_READ,
        null,
        tiger.OPEN_EXISTING,
        tiger.FILE_ATTRIBUTE_NORMAL,
        null,
    );
    if (fh == null or fh == tiger.INVALID_HANDLE_VALUE) return null;
    defer _ = tiger.CloseHandle(fh);

    var fsize_i64: i64 = 0;
    if (tiger.GetFileSizeEx(fh, &fsize_i64) == 0 or fsize_i64 <= 0 or fsize_i64 > 256 * 1024 * 1024) return null;
    const fsize: usize = @intCast(fsize_i64);
    const buf = tiger.alloc_host_zeroed(u8, fsize);
    var total_read: usize = 0;
    while (total_read < fsize) {
        const chunk: u32 = @intCast(@min(fsize - total_read, 16 * 1024 * 1024));
        var got: u32 = 0;
        if (tiger.ReadFile(fh, buf.ptr + total_read, chunk, &got, null) == 0 or got == 0) {
            tiger.free_host_slice(u8, buf);
            return null;
        }
        total_read += got;
    }
    return .{ .buf = buf, .len = fsize };
}

pub const DecodedImage = struct {
    rgb: []u8 = &.{}, // [height * width * 3] u8 RGB
    size: SmartSize = .{ .height = 0, .width = 0, .grid_h = 0, .grid_w = 0, .n_patches = 0, .n_merged = 0 },
    orig_h: u32 = 0,
    orig_w: u32 = 0,
    content_hash: u64 = 0,

    pub fn deinit(self: *DecodedImage) void {
        if (self.rgb.len > 0) {
            tiger.free_host_slice(u8, self.rgb);
            self.rgb = &.{};
        }
    }
};

/// Decodes PNG/JPEG/WebP/BMP/GIF/TIFF bytes via Windows 11 WIC, smart-resizes to Qwen4 factor=32,
/// and returns contiguous 24-bit RGB pixels.
pub fn decode_image_bytes(img_bytes: []const u8, max_pixels_override: u32) ?DecodedImage {
    if (img_bytes.len < 8 or img_bytes.len > 256 * 1024 * 1024) return null;
    if (!ensure_ole32()) return null;

    var factory: ?*ComObj = null;
    const hr_f = g_co_create_inst.?(&CLSID_WICImagingFactory, null, CLSCTX_INPROC_SERVER, &IID_IWICImagingFactory, &factory);
    if (hr_f < 0 or factory == null) {
        tiger.print_stderr("[vision] CoCreateInstance(WICImagingFactory) failed hr=0x{x}\n", .{@as(u32, @bitCast(hr_f))});
        return null;
    }
    defer com_release(factory);

    // 1. IWICImagingFactory::CreateStream (vtable slot 14)
    var stream: ?*ComObj = null;
    const f_create_stream: PFN_CreateStream = @ptrFromInt(factory.?.lpVtbl[14]);
    if (f_create_stream(factory.?, &stream) < 0 or stream == null) return null;
    defer com_release(stream);

    // 2. IWICStream::InitializeFromMemory (vtable slot 16)
    const f_init_mem: PFN_StreamInitFromMemory = @ptrFromInt(stream.?.lpVtbl[16]);
    if (f_init_mem(stream.?, img_bytes.ptr, @intCast(img_bytes.len)) < 0) return null;

    // 3. IWICImagingFactory::CreateDecoderFromStream (vtable slot 4)
    var decoder: ?*ComObj = null;
    const f_create_dec: PFN_CreateDecoderFromStream = @ptrFromInt(factory.?.lpVtbl[4]);
    if (f_create_dec(factory.?, stream.?, null, WICDecodeMetadataCacheOnLoad, &decoder) < 0 or decoder == null) return null;
    defer com_release(decoder);

    // 4. IWICBitmapDecoder::GetFrame(0) (vtable slot 13)
    var frame: ?*ComObj = null;
    const f_get_frame: PFN_DecoderGetFrame = @ptrFromInt(decoder.?.lpVtbl[13]);
    if (f_get_frame(decoder.?, 0, &frame) < 0 or frame == null) return null;
    defer com_release(frame);

    // 5. IWICBitmapSource::GetSize (vtable slot 3)
    var orig_w: u32 = 0;
    var orig_h: u32 = 0;
    const f_get_size: PFN_BitmapGetSize = @ptrFromInt(frame.?.lpVtbl[3]);
    if (f_get_size(frame.?, &orig_w, &orig_h) < 0) return null;

    const sz = smart_resize(orig_h, orig_w, max_pixels_override) orelse return null;

    // 6. Scale to (sz.width, sz.height) with HighQualityCubic if dimensions changed
    var src_for_conv: *ComObj = frame.?;
    var scaler: ?*ComObj = null;
    defer com_release(scaler);
    if (orig_w != sz.width or orig_h != sz.height) {
        const f_create_scaler: PFN_CreateBitmapScaler = @ptrFromInt(factory.?.lpVtbl[11]);
        if (f_create_scaler(factory.?, &scaler) < 0 or scaler == null) return null;
        const f_scaler_init: PFN_ScalerInit = @ptrFromInt(scaler.?.lpVtbl[8]);
        if (f_scaler_init(scaler.?, frame.?, sz.width, sz.height, WICBitmapInterpolationModeHighQualityCubic) < 0) return null;
        src_for_conv = scaler.?;
    }

    // 7. Convert to 24bppRGB via IWICFormatConverter (vtable slot 10 -> Initialize slot 8)
    var conv: ?*ComObj = null;
    const f_create_conv: PFN_CreateFormatConverter = @ptrFromInt(factory.?.lpVtbl[10]);
    if (f_create_conv(factory.?, &conv) < 0 or conv == null) return null;
    defer com_release(conv);

    const f_conv_init: PFN_ConverterInit = @ptrFromInt(conv.?.lpVtbl[8]);
    if (f_conv_init(conv.?, src_for_conv, &GUID_WICPixelFormat24bppRGB, WICBitmapDitherTypeNone, null, 0.0, WICBitmapPaletteTypeCustom) < 0) return null;

    // 8. CopyPixels (vtable slot 7)
    const stride: u32 = sz.width * 3;
    const total_bytes: usize = @as(usize, stride) * sz.height;
    const rgb = tiger.alloc_host_zeroed(u8, total_bytes);
    const f_copy: PFN_BitmapCopyPixels = @ptrFromInt(conv.?.lpVtbl[7]);
    if (f_copy(conv.?, null, stride, @intCast(total_bytes), rgb.ptr) < 0) {
        tiger.free_host_slice(u8, rgb);
        return null;
    }

    return .{
        .rgb = rgb,
        .size = sz,
        .orig_h = orig_h,
        .orig_w = orig_w,
        .content_hash = tiger.hash_bytes_u64(img_bytes),
    };
}

/// Decodes either a `data:image/...;base64,...` URI, `file:///...` URI, or local filesystem path.
pub fn decode_image_source(src: []const u8, max_pixels_override: u32) ?DecodedImage {
    if (src.len == 0) return null;
    if (std.mem.startsWith(u8, src, "data:")) {
        const comma = std.mem.indexOfScalar(u8, src, ',') orelse return null;
        const b64 = src[comma + 1 ..];
        var raw = decode_base64_owned(b64) orelse return null;
        defer raw.deinit();
        return decode_image_bytes(raw.slice(), max_pixels_override);
    }
    var path = src;
    if (std.mem.startsWith(u8, path, "file:///")) {
        path = path[8..];
    } else if (std.mem.startsWith(u8, path, "file://")) {
        path = path[7..];
    }
    var raw = read_file_owned(path) orelse return null;
    defer raw.deinit();
    return decode_image_bytes(raw.slice(), max_pixels_override);
}

inline fn f32_to_f16_bits(x: f32) u16 {
    const h: f16 = @floatCast(x);
    return @bitCast(h);
}

inline fn bf16_to_f32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

/// Packs contiguous RGB `[H, W, 3]` u8 into Qwen4 `[N_patches, 1536]` FP16 patches:
///   - Patch sequence order: `(bh, bw, mh, mw)` with `spatial_merge_size = 2`
///   - Within each patch: `(C=3, T=2, P=16, P=16)` C-order, frame duplicated across T=2
///   - Normalized with `mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5]` -> `val = rgb * (2/255) - 1`.
pub fn pack_rgb_to_patches_f16(img: *const DecodedImage, dst_f16: [*]u16) void {
    const gh = img.size.grid_h;
    const gw = img.size.grid_w;
    const width = img.size.width;
    const m = q4c.vis_spatial_merge_size;
    const ps = q4c.vis_patch_size;
    const block_h = gh / m;
    const block_w = gw / m;

    // Precompute 256-entry u8 -> f16 normalized LUT!
    var norm_lut: [256]u16 = undefined;
    for (0..256) |v| {
        const f: f32 = (@as(f32, @floatFromInt(v)) / 255.0 - 0.5) / 0.5;
        norm_lut[v] = f32_to_f16_bits(f);
    }

    var p_idx: usize = 0;
    var bh: u32 = 0;
    while (bh < block_h) : (bh += 1) {
        var bw: u32 = 0;
        while (bw < block_w) : (bw += 1) {
            var mh: u32 = 0;
            while (mh < m) : (mh += 1) {
                var mw: u32 = 0;
                while (mw < m) : (mw += 1) {
                    const r = bh * m + mh;
                    const c = bw * m + mw;
                    const y0 = r * ps;
                    const x0 = c * ps;
                    const out_row = dst_f16 + p_idx * q4c.vis_patch_dim;

                    // Layout: [C=3][T=2][dy=16][dx=16]
                    var ch: u32 = 0;
                    while (ch < 3) : (ch += 1) {
                        const c_base0: usize = (@as(usize, ch) * 2 + 0) * (ps * ps);
                        const c_base1: usize = (@as(usize, ch) * 2 + 1) * (ps * ps);
                        var dy: u32 = 0;
                        while (dy < ps) : (dy += 1) {
                            const src_row_off = (@as(usize, y0 + dy) * width + x0) * 3 + ch;
                            const dst_off0 = c_base0 + @as(usize, dy) * ps;
                            const dst_off1 = c_base1 + @as(usize, dy) * ps;
                            var dx: u32 = 0;
                            while (dx < ps) : (dx += 1) {
                                const h16 = norm_lut[img.rgb[src_row_off + dx * 3]];
                                out_row[dst_off0 + dx] = h16;
                                out_row[dst_off1 + dx] = h16;
                            }
                        }
                    }
                    p_idx += 1;
                }
            }
        }
    }
    tiger.assert(p_idx == img.size.n_patches);
}

// --- GPU Vision Encoder (`Qwen4Vision`) ---

const VisionOpsPC = extern struct {
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    N: u32,
    grid_h: u32,
    grid_w: u32,
    mode: u32,
};

const VisionGemmPC = extern struct {
    x_h_addr: u64,
    w_addr: u64,
    bias_addr: u64,
    y_addr: u64,
    M: u32,
    N: u32,
    K: u32,
    epilogue: u32,
};

const VisBlockAddrs = struct {
    norm1_w: u64 = 0, // [1152] F32
    norm1_b: u64 = 0, // [1152] F32
    norm2_w: u64 = 0, // [1152] F32
    norm2_b: u64 = 0, // [1152] F32
    qkv_w: u64 = 0, // [3456, 1152] BF16
    qkv_b: u64 = 0, // [3456] F32
    proj_w: u64 = 0, // [1152, 1152] BF16
    proj_b: u64 = 0, // [1152] F32
    fc1_w: u64 = 0, // [4304, 1152] BF16
    fc1_b: u64 = 0, // [4304] F32
    fc2_w: u64 = 0, // [1152, 4304] BF16
    fc2_b: u64 = 0, // [1152] F32
};

pub const EncodedImage = struct {
    grid_t: u32 = 1,
    grid_h: u32 = 0,
    grid_w: u32 = 0,
    n_merged: u32 = 0,
    content_hash: u64 = 0,
    embeds_f32: []f32 = &.{}, // [n_merged * 2048] F32 host slice

    pub fn deinit(self: *EncodedImage) void {
        if (self.embeds_f32.len > 0) {
            tiger.free_host_slice(f32, self.embeds_f32);
            self.embeds_f32 = &.{};
        }
    }
};

pub const Qwen4Vision = struct {
    ctx: *const vk.Context = undefined,
    model_dir_buf: [512]u8 = @splat(0),
    model_dir_len: usize = 0,
    available: bool = false,
    loaded: bool = false,

    // Single pinned DDR5 weight buffer (~856 MiB, 0 bytes VRAM!)
    weights_buf: vk.GpuBuffer = .{},
    patch_embed_w: u64 = 0, // [1152, 1536] BF16
    patch_embed_b: u64 = 0, // [1152] F32
    pos_embed_w: u64 = 0, // [2304, 1152] BF16
    blocks: [q4c.vis_depth]VisBlockAddrs = @splat(.{}),
    merger_norm_w: u64 = 0, // [1152] F32
    merger_norm_b: u64 = 0, // [1152] F32
    merger_fc1_w: u64 = 0, // [4608, 4608] BF16
    merger_fc1_b: u64 = 0, // [4608] F32
    merger_fc2_w: u64 = 0, // [2048, 4608] BF16
    merger_fc2_b: u64 = 0, // [2048] F32

    pipe_ops: kernels.PipePair = .{},
    pipe_gemm: kernels.PipePair = .{},

    // 16-slot LRU encoded image cache keyed by source-string FNV-1a hash (0 ms ViT on multi-turn follow-ups!)
    cache_keys: [16]u64 = @splat(0),
    cache_imgs: [16]EncodedImage = @splat(.{}),
    cache_lru: [16]u64 = @splat(0),
    cache_tick: u64 = 0,

    /// Fast check whether the checkpoint directory contains vision weights (`model.visual.*`).
    pub fn probe(self: *Qwen4Vision, ctx: *const vk.Context, model_dir: []const u8) bool {
        self.ctx = ctx;
        const copy_len = @min(model_dir.len, self.model_dir_buf.len - 1);
        @memcpy(self.model_dir_buf[0..copy_len], model_dir[0..copy_len]);
        self.model_dir_buf[copy_len] = 0;
        self.model_dir_len = copy_len;

        // Check config.json for "qwen4_moe_vision" and presence of shard 6 or model.safetensors.index.json
        var pbuf: [1024]u8 = undefined;
        const ps = std.fmt.bufPrint(pbuf[0 .. pbuf.len - 1], "{s}/model.safetensors.index.json", .{model_dir}) catch return false;
        pbuf[ps.len] = 0;
        const fh = tiger.CreateFileA(@ptrCast(&pbuf), tiger.GENERIC_READ, tiger.FILE_SHARE_READ, null, tiger.OPEN_EXISTING, tiger.FILE_ATTRIBUTE_NORMAL, null);
        if (fh != null and fh != tiger.INVALID_HANDLE_VALUE) {
            _ = tiger.CloseHandle(fh);
            self.available = true;
            return true;
        }
        return false;
    }

    pub fn ensure_loaded(self: *Qwen4Vision) bool {
        if (self.loaded) return true;
        if (!self.available or self.model_dir_len == 0) return false;
        return self.load(self.ctx, self.model_dir_buf[0..self.model_dir_len]);
    }

    pub fn load(self: *Qwen4Vision, ctx: *const vk.Context, model_dir: []const u8) bool {
        if (self.loaded) return true;
        self.ctx = ctx;
        const copy_len = @min(model_dir.len, self.model_dir_buf.len - 1);
        @memcpy(self.model_dir_buf[0..copy_len], model_dir[0..copy_len]);
        self.model_dir_buf[copy_len] = 0;
        self.model_dir_len = copy_len;

        const t0 = tiger.clock_monotonic_ns();
        var st: safetensors.ShardedSafetensors = .{};
        if (!st.open_dir(model_dir, false)) {
            tiger.print_stderr("[vision] Failed to open safetensors in {s}\n", .{model_dir});
            return false;
        }
        defer st.close();

        // Check that model.visual.patch_embed.proj.weight exists
        const pe_info = st.lookup_optional("model.visual.patch_embed.proj.weight") orelse {
            tiger.print_stderr("[vision] Checkpoint has no model.visual.* weights.\n", .{});
            return false;
        };
        tiger.assert(st.ensure_shard_mapped(pe_info.shard_index));

        // Exact pinned DDR5 weight buffer sizing (256-byte aligned per tensor; 2D weights BF16, 1D biases/norms F32):
        //   patch_embed_w: 1152*1536*2, patch_embed_b: 1152*4, pos_embed_w: 2304*1152*2
        //   27 blocks: qkv_w(3456*1152*2), proj_w(1152*1152*2), fc1_w(4304*1152*2), fc2_w(1152*4304*2)
        //              + 1D F32 norms/biases
        //   merger: norm_w/b(1152*4), fc1_w(4608*4608*2), fc1_b(4608*4), fc2_w(2048*4608*2), fc2_b(2048*4)
        // Total is ~855 MiB -> allocate 872 MiB single pinned host buffer (0 VRAM!).
        const total_cap: u64 = 872 * 1024 * 1024;
        self.weights_buf = ctx.create_host_buffer(total_cap, false, true);
        var cursor: u64 = 0;

        const Loader = struct {
            st: *safetensors.ShardedSafetensors,
            buf: *const vk.GpuBuffer,
            cursor: *u64,

            fn align256(v: u64) u64 {
                return (v + 255) & ~@as(u64, 255);
            }

            fn copy_bf16(l: *@This(), name: []const u8, expected_elems: u64) u64 {
                const info = l.st.lookup(name);
                const src = l.st.data_slice(info);
                tiger.assert(src.len == expected_elems * 2);
                const off = align256(l.cursor.*);
                tiger.assert(off + src.len <= l.buf.size);
                @memcpy(l.buf.mapped.?[@intCast(off)..@intCast(off + src.len)], src);
                l.cursor.* = off + src.len;
                return l.buf.address + off;
            }

            fn copy_bf16_as_f32(l: *@This(), name: []const u8, expected_elems: u64) u64 {
                const info = l.st.lookup(name);
                const src = l.st.data_slice(info);
                tiger.assert(src.len == expected_elems * 2);
                const dst_bytes = expected_elems * 4;
                const off = align256(l.cursor.*);
                tiger.assert(off + dst_bytes <= l.buf.size);
                const dst_f32: [*]f32 = @ptrCast(@alignCast(l.buf.mapped.? + @as(usize, @intCast(off))));
                var i: usize = 0;
                while (i < expected_elems) : (i += 1) {
                    const bits = std.mem.readInt(u16, src[i * 2 ..][0..2], .little);
                    dst_f32[i] = bf16_to_f32(bits);
                }
                l.cursor.* = off + dst_bytes;
                return l.buf.address + off;
            }
        };

        var ld: Loader = .{ .st = &st, .buf = &self.weights_buf, .cursor = &cursor };

        self.patch_embed_w = ld.copy_bf16("model.visual.patch_embed.proj.weight", @as(u64, q4c.vis_hidden_dim) * q4c.vis_patch_dim);
        self.patch_embed_b = ld.copy_bf16_as_f32("model.visual.patch_embed.proj.bias", q4c.vis_hidden_dim);
        self.pos_embed_w = ld.copy_bf16("model.visual.pos_embed.weight", @as(u64, q4c.vis_num_pos_embed) * q4c.vis_hidden_dim);

        var name_buf: [128]u8 = undefined;
        var l: u32 = 0;
        while (l < q4c.vis_depth) : (l += 1) {
            var blk = &self.blocks[l];
            blk.norm1_w = ld.copy_bf16_as_f32(std.fmt.bufPrint(&name_buf, "model.visual.blocks.{d}.norm1.weight", .{l}) catch unreachable, q4c.vis_hidden_dim);
            blk.norm1_b = ld.copy_bf16_as_f32(std.fmt.bufPrint(&name_buf, "model.visual.blocks.{d}.norm1.bias", .{l}) catch unreachable, q4c.vis_hidden_dim);
            blk.norm2_w = ld.copy_bf16_as_f32(std.fmt.bufPrint(&name_buf, "model.visual.blocks.{d}.norm2.weight", .{l}) catch unreachable, q4c.vis_hidden_dim);
            blk.norm2_b = ld.copy_bf16_as_f32(std.fmt.bufPrint(&name_buf, "model.visual.blocks.{d}.norm2.bias", .{l}) catch unreachable, q4c.vis_hidden_dim);

            blk.qkv_w = ld.copy_bf16(std.fmt.bufPrint(&name_buf, "model.visual.blocks.{d}.attn.qkv.weight", .{l}) catch unreachable, @as(u64, 3 * q4c.vis_hidden_dim) * q4c.vis_hidden_dim);
            blk.qkv_b = ld.copy_bf16_as_f32(std.fmt.bufPrint(&name_buf, "model.visual.blocks.{d}.attn.qkv.bias", .{l}) catch unreachable, 3 * q4c.vis_hidden_dim);
            blk.proj_w = ld.copy_bf16(std.fmt.bufPrint(&name_buf, "model.visual.blocks.{d}.attn.proj.weight", .{l}) catch unreachable, @as(u64, q4c.vis_hidden_dim) * q4c.vis_hidden_dim);
            blk.proj_b = ld.copy_bf16_as_f32(std.fmt.bufPrint(&name_buf, "model.visual.blocks.{d}.attn.proj.bias", .{l}) catch unreachable, q4c.vis_hidden_dim);

            blk.fc1_w = ld.copy_bf16(std.fmt.bufPrint(&name_buf, "model.visual.blocks.{d}.mlp.linear_fc1.weight", .{l}) catch unreachable, @as(u64, q4c.vis_intermediate_dim) * q4c.vis_hidden_dim);
            blk.fc1_b = ld.copy_bf16_as_f32(std.fmt.bufPrint(&name_buf, "model.visual.blocks.{d}.mlp.linear_fc1.bias", .{l}) catch unreachable, q4c.vis_intermediate_dim);
            blk.fc2_w = ld.copy_bf16(std.fmt.bufPrint(&name_buf, "model.visual.blocks.{d}.mlp.linear_fc2.weight", .{l}) catch unreachable, @as(u64, q4c.vis_hidden_dim) * q4c.vis_intermediate_dim);
            blk.fc2_b = ld.copy_bf16_as_f32(std.fmt.bufPrint(&name_buf, "model.visual.blocks.{d}.mlp.linear_fc2.bias", .{l}) catch unreachable, q4c.vis_hidden_dim);
        }

        self.merger_norm_w = ld.copy_bf16_as_f32("model.visual.merger.norm.weight", q4c.vis_hidden_dim);
        self.merger_norm_b = ld.copy_bf16_as_f32("model.visual.merger.norm.bias", q4c.vis_hidden_dim);
        self.merger_fc1_w = ld.copy_bf16("model.visual.merger.linear_fc1.weight", @as(u64, q4c.vis_merger_dim) * q4c.vis_merger_dim);
        self.merger_fc1_b = ld.copy_bf16_as_f32("model.visual.merger.linear_fc1.bias", q4c.vis_merger_dim);
        self.merger_fc2_w = ld.copy_bf16("model.visual.merger.linear_fc2.weight", @as(u64, q4c.vis_out_hidden_dim) * q4c.vis_merger_dim);
        self.merger_fc2_b = ld.copy_bf16_as_f32("model.visual.merger.linear_fc2.bias", q4c.vis_out_hidden_dim);

        tiger.assert(ctx.has_coop_matrix);
        self.pipe_ops = kernels.PipePair.create(ctx, @sizeOf(VisionOpsPC), spv_qwen4_vision, 64);
        self.pipe_gemm = kernels.PipePair.create(ctx, @sizeOf(VisionGemmPC), spv_qwen4_vision_gemm, 32);

        self.available = true;
        self.loaded = true;
        const ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t0)) / 1_000_000.0;
        tiger.print_stdout("[vision] Loaded 27-layer Qwen4MoeVisionModel BF16 ({d:.1} MiB pinned DDR5, 0 MiB VRAM) in {d:.1} ms\n", .{
            @as(f64, @floatFromInt(cursor)) / (1024.0 * 1024.0),
            ms,
        });
        return true;
    }

    pub fn deinit(self: *Qwen4Vision) void {
        for (&self.cache_imgs) |*ci| ci.deinit();
        self.cache_keys = @splat(0);
        self.cache_lru = @splat(0);
        self.cache_tick = 0;
        if (self.loaded) {
            self.pipe_ops.destroy(self.ctx);
            self.pipe_gemm.destroy(self.ctx);
            self.ctx.destroy_buffer(&self.weights_buf);
            self.loaded = false;
        }
    }

    inline fn dispatch_ops(self: *const Qwen4Vision, cmd: vk.VkCommandBuffer, pc: VisionOpsPC, gx: u32, gy: u32) void {
        self.ctx.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, self.pipe_ops.pipe);
        self.ctx.vkCmdPushConstants(cmd, self.pipe_ops.layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, @sizeOf(VisionOpsPC), &pc);
        self.ctx.vkCmdDispatch(cmd, gx, gy, 1);
    }

    inline fn dispatch_gemm(self: *const Qwen4Vision, cmd: vk.VkCommandBuffer, pc: VisionGemmPC) void {
        self.ctx.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, self.pipe_gemm.pipe);
        self.ctx.vkCmdPushConstants(cmd, self.pipe_gemm.layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, @sizeOf(VisionGemmPC), &pc);
        self.ctx.vkCmdDispatch(cmd, (pc.N + 63) / 64, (pc.M + 63) / 64, 1);
    }

    /// Runs the full 27-layer ViT + 2x2 Spatial Merger on pre-packed FP16 patches `[n_patches, 1536]`.
    /// Allocates temporary activation scratch (VRAM preferred, pinned host fallback) and frees it immediately!
    pub fn encode_patches_f16(
        self: *Qwen4Vision,
        patches_f16: []const u16,
        grid_h: u32,
        grid_w: u32,
        content_hash: u64,
    ) ?EncodedImage {
        if (!self.ensure_loaded()) return null;
        const n_patches: u32 = grid_h * grid_w;
        const n_merged: u32 = n_patches / (q4c.vis_spatial_merge_size * q4c.vis_spatial_merge_size);
        tiger.assert(patches_f16.len == @as(usize, n_patches) * q4c.vis_patch_dim);

        const t0 = tiger.clock_monotonic_ns();
        const align256 = struct {
            fn f(v: u64) u64 {
                return (v + 255) & ~@as(u64, 255);
            }
        }.f;

        // Temporary scratch layout (aliased across stages -> ~17.5 MiB per 1024 patches!):
        //   hidden   [N, 1152] F32
        //   normed   [N, 1152] F16 (also merger_in [N/4, 4608] F16!)
        //   work     max(N*4304, N*3456, (N/4)*4608) F16 -> N*4304 F16 (also aliases qkv & merger_mid!)
        //   attn_out [N, 1152] F16
        const hidden_bytes = align256(@as(u64, n_patches) * q4c.vis_hidden_dim * 4);
        const normed_bytes = align256(@as(u64, n_patches) * q4c.vis_hidden_dim * 2);
        const work_bytes = align256(@as(u64, n_patches) * q4c.vis_intermediate_dim * 2);
        const attn_bytes = align256(@as(u64, n_patches) * q4c.vis_hidden_dim * 2);
        const total_scratch = hidden_bytes + normed_bytes + work_bytes + attn_bytes;

        const patches_bytes: u64 = @as(u64, n_patches) * q4c.vis_patch_dim * 2;
        const out_bytes: u64 = @as(u64, n_merged) * q4c.vis_out_hidden_dim * 4;

        // Host I/O staging buffers (patches input + merged embeddings output)
        var in_buf = self.ctx.create_host_buffer(patches_bytes, false, true);
        defer self.ctx.destroy_buffer(&in_buf);
        @memcpy(in_buf.mapped.?[0..@intCast(patches_bytes)], std.mem.sliceAsBytes(patches_f16));

        var out_buf = self.ctx.create_host_buffer(out_bytes, true, true);
        defer self.ctx.destroy_buffer(&out_buf);

        // Prefer VRAM for scratch (faster bandwidth), seamlessly fall back to pinned host if VRAM is full!
        var scratch_buf = self.ctx.try_create_buffer(total_scratch, self.ctx.mem_type_vram_only, false) orelse
            self.ctx.create_host_buffer(total_scratch, false, false);
        defer self.ctx.destroy_buffer(&scratch_buf);

        const hidden_addr = scratch_buf.address;
        const normed_addr = hidden_addr + hidden_bytes;
        const work_addr = normed_addr + normed_bytes;
        const attn_addr = work_addr + work_bytes;

        const cmd = self.ctx.imm_cmd;
        const bi: vk.VkCommandBufferBeginInfo = .{ .flags = vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
        tiger.assert_vk(self.ctx.vkResetCommandBuffer(cmd, 0));
        tiger.assert_vk(self.ctx.vkBeginCommandBuffer(cmd, &bi));

        // 1. Patch Embed: [N, 1536] F16 @ [1152, 1536]^T + bias -> hidden [N, 1152] F32
        self.dispatch_gemm(cmd, .{
            .x_h_addr = in_buf.address,
            .w_addr = self.patch_embed_w,
            .bias_addr = self.patch_embed_b,
            .y_addr = hidden_addr,
            .M = n_patches,
            .N = q4c.vis_hidden_dim,
            .K = q4c.vis_patch_dim,
            .epilogue = 0,
        });
        self.ctx.cmd_compute_barrier(cmd);

        // 2. Bilinear 2D pos_embed add into hidden
        self.dispatch_ops(cmd, .{
            .a0 = hidden_addr,
            .a1 = self.pos_embed_w,
            .a2 = 0,
            .a3 = 0,
            .N = n_patches,
            .grid_h = grid_h,
            .grid_w = grid_w,
            .mode = 0,
        }, n_patches, 1);
        self.ctx.cmd_compute_barrier(cmd);

        // 3. 27 ViT Transformer Blocks
        var l: u32 = 0;
        while (l < q4c.vis_depth) : (l += 1) {
            const blk = &self.blocks[l];

            // norm1 -> normed [N, 1152] F16
            self.dispatch_ops(cmd, .{
                .a0 = hidden_addr,
                .a1 = blk.norm1_w,
                .a2 = blk.norm1_b,
                .a3 = normed_addr,
                .N = n_patches,
                .grid_h = grid_h,
                .grid_w = grid_w,
                .mode = 1,
            }, n_patches, 1);
            self.ctx.cmd_compute_barrier(cmd);

            // qkv -> work [N, 3456] F16
            self.dispatch_gemm(cmd, .{
                .x_h_addr = normed_addr,
                .w_addr = blk.qkv_w,
                .bias_addr = blk.qkv_b,
                .y_addr = work_addr,
                .M = n_patches,
                .N = 3 * q4c.vis_hidden_dim,
                .K = q4c.vis_hidden_dim,
                .epilogue = 1,
            });
            self.ctx.cmd_compute_barrier(cmd);

            // 2D Axial Vision RoPE on Q & K in-place
            self.dispatch_ops(cmd, .{
                .a0 = work_addr,
                .a1 = 0,
                .a2 = 0,
                .a3 = 0,
                .N = n_patches,
                .grid_h = grid_h,
                .grid_w = grid_w,
                .mode = 2,
            }, q4c.vis_num_heads, n_patches);
            self.ctx.cmd_compute_barrier(cmd);

            // Bidirectional Full FlashAttention -> attn_out [N, 1152] F16
            self.dispatch_ops(cmd, .{
                .a0 = work_addr,
                .a1 = attn_addr,
                .a2 = 0,
                .a3 = 0,
                .N = n_patches,
                .grid_h = grid_h,
                .grid_w = grid_w,
                .mode = 3,
            }, q4c.vis_num_heads, (n_patches + 3) / 4);
            self.ctx.cmd_compute_barrier(cmd);

            // attn.proj + residual add into hidden [N, 1152] F32
            self.dispatch_gemm(cmd, .{
                .x_h_addr = attn_addr,
                .w_addr = blk.proj_w,
                .bias_addr = blk.proj_b,
                .y_addr = hidden_addr,
                .M = n_patches,
                .N = q4c.vis_hidden_dim,
                .K = q4c.vis_hidden_dim,
                .epilogue = 2,
            });
            self.ctx.cmd_compute_barrier(cmd);

            // norm2 -> normed [N, 1152] F16
            self.dispatch_ops(cmd, .{
                .a0 = hidden_addr,
                .a1 = blk.norm2_w,
                .a2 = blk.norm2_b,
                .a3 = normed_addr,
                .N = n_patches,
                .grid_h = grid_h,
                .grid_w = grid_w,
                .mode = 1,
            }, n_patches, 1);
            self.ctx.cmd_compute_barrier(cmd);

            // mlp.linear_fc1 + gelu_pytorch_tanh -> work [N, 4304] F16
            self.dispatch_gemm(cmd, .{
                .x_h_addr = normed_addr,
                .w_addr = blk.fc1_w,
                .bias_addr = blk.fc1_b,
                .y_addr = work_addr,
                .M = n_patches,
                .N = q4c.vis_intermediate_dim,
                .K = q4c.vis_hidden_dim,
                .epilogue = 3,
            });
            self.ctx.cmd_compute_barrier(cmd);

            // mlp.linear_fc2 + residual add into hidden [N, 1152] F32
            self.dispatch_gemm(cmd, .{
                .x_h_addr = work_addr,
                .w_addr = blk.fc2_w,
                .bias_addr = blk.fc2_b,
                .y_addr = hidden_addr,
                .M = n_patches,
                .N = q4c.vis_hidden_dim,
                .K = q4c.vis_intermediate_dim,
                .epilogue = 2,
            });
            self.ctx.cmd_compute_barrier(cmd);
        }

        // 4. Spatial Merger (use_postshuffle_norm=false):
        //    a) merger.norm on [N, 1152] -> normed [N, 1152] F16 (which IS [N/4, 4608] F16!)
        self.dispatch_ops(cmd, .{
            .a0 = hidden_addr,
            .a1 = self.merger_norm_w,
            .a2 = self.merger_norm_b,
            .a3 = normed_addr,
            .N = n_patches,
            .grid_h = grid_h,
            .grid_w = grid_w,
            .mode = 1,
        }, n_patches, 1);
        self.ctx.cmd_compute_barrier(cmd);

        //    b) merger.linear_fc1 [N/4, 4608] -> [N/4, 4608] F16 with exact erf GELU!
        self.dispatch_gemm(cmd, .{
            .x_h_addr = normed_addr,
            .w_addr = self.merger_fc1_w,
            .bias_addr = self.merger_fc1_b,
            .y_addr = work_addr,
            .M = n_merged,
            .N = q4c.vis_merger_dim,
            .K = q4c.vis_merger_dim,
            .epilogue = 4,
        });
        self.ctx.cmd_compute_barrier(cmd);

        //    c) merger.linear_fc2 [N/4, 4608] -> out_buf [N/4, 2048] F32!
        self.dispatch_gemm(cmd, .{
            .x_h_addr = work_addr,
            .w_addr = self.merger_fc2_w,
            .bias_addr = self.merger_fc2_b,
            .y_addr = out_buf.address,
            .M = n_merged,
            .N = q4c.vis_out_hidden_dim,
            .K = q4c.vis_merger_dim,
            .epilogue = 0,
        });
        self.ctx.cmd_full_barrier(cmd);

        tiger.assert_vk(self.ctx.vkEndCommandBuffer(cmd));
        self.ctx.submit_and_wait(cmd);

        const embeds = tiger.alloc_host_zeroed(f32, @as(usize, n_merged) * q4c.vis_out_hidden_dim);
        @memcpy(std.mem.sliceAsBytes(embeds), out_buf.mapped.?[0..@intCast(out_bytes)]);

        const ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t0)) / 1_000_000.0;
        tiger.print_stdout("[vision] Encoded grid=({d}x{d}) -> {d} patches -> {d} LLM tokens in {d:.1} ms (scratch={d:.1} MiB)\n", .{
            grid_h,
            grid_w,
            n_patches,
            n_merged,
            ms,
            @as(f64, @floatFromInt(total_scratch)) / (1024.0 * 1024.0),
        });

        return .{
            .grid_t = 1,
            .grid_h = grid_h,
            .grid_w = grid_w,
            .n_merged = n_merged,
            .content_hash = content_hash,
            .embeds_f32 = embeds,
        };
    }

    pub fn encode_image_source(self: *Qwen4Vision, src: []const u8, max_pixels_override: u32) ?EncodedImage {
        var img = decode_image_source(src, max_pixels_override) orelse return null;
        defer img.deinit();
        const patches = tiger.alloc_host_zeroed(u16, @as(usize, img.size.n_patches) * q4c.vis_patch_dim);
        defer tiger.free_host_slice(u16, patches);
        pack_rgb_to_patches_f16(&img, patches.ptr);
        return self.encode_patches_f16(patches, img.size.grid_h, img.size.grid_w, img.content_hash);
    }

    /// LRU-cached `encode_image_source`: borrowed pointers remain valid while <= 16 unique images are active.
    pub fn encode_image_source_cached(self: *Qwen4Vision, src: []const u8, max_pixels_override: u32) ?*const EncodedImage {
        var key = tiger.hash_bytes_u64(src);
        key = (key ^ max_pixels_override) *% 0x100000001b3;
        if (key == 0) key = 1;
        for (self.cache_keys, 0..) |k, i| {
            if (k == key and self.cache_imgs[i].n_merged > 0) {
                self.cache_tick += 1;
                self.cache_lru[i] = self.cache_tick;
                return &self.cache_imgs[i];
            }
        }
        const encoded = self.encode_image_source(src, max_pixels_override) orelse return null;
        var slot: usize = 0;
        var oldest: u64 = self.cache_lru[0];
        for (self.cache_lru, 0..) |t, i| {
            if (t < oldest) {
                oldest = t;
                slot = i;
            }
        }
        self.cache_tick += 1;
        self.cache_imgs[slot].deinit();
        self.cache_imgs[slot] = encoded;
        self.cache_keys[slot] = key;
        self.cache_lru[slot] = self.cache_tick;
        return &self.cache_imgs[slot];
    }
};
