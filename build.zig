const std = @import("std");

const ShaderSpec = struct {
    name: []const u8,
    src: []const u8,
    out: []const u8,
};

const shaders = [_]ShaderSpec{
    .{ .name = "spv_bench_read_bw", .src = "shaders/bench_read_bw.comp", .out = "bench_read_bw.spv" },
    .{ .name = "spv_bench_nvfp4_gemv", .src = "shaders/bench_nvfp4_gemv.comp", .out = "bench_nvfp4_gemv.spv" },
    .{ .name = "spv_bench_wmma", .src = "shaders/bench_wmma.comp", .out = "bench_wmma.spv" },
    .{ .name = "spv_pack_bf16_nvfp4", .src = "shaders/pack_bf16_nvfp4.comp", .out = "pack_bf16_nvfp4.spv" },
    .{ .name = "spv_pack_mxfp8_nvfp4", .src = "shaders/pack_mxfp8_nvfp4.comp", .out = "pack_mxfp8_nvfp4.spv" },
    .{ .name = "spv_pack_dspark", .src = "shaders/pack_dspark.comp", .out = "pack_dspark.spv" },
    .{ .name = "spv_embed_norm", .src = "shaders/embed_norm.comp", .out = "embed_norm.spv" },
    .{ .name = "spv_depth_norm", .src = "shaders/depth_norm.comp", .out = "depth_norm.spv" },
    .{ .name = "spv_controller_nvfp4", .src = "shaders/controller_nvfp4.comp", .out = "controller_nvfp4.spv" },
    .{ .name = "spv_linear_nvfp4", .src = "shaders/linear_nvfp4.comp", .out = "linear_nvfp4.spv" },
    .{ .name = "spv_linear_fp8", .src = "shaders/linear_fp8.comp", .out = "linear_fp8.spv" },
    .{ .name = "spv_linear_i8", .src = "shaders/linear_i8.comp", .out = "linear_i8.spv" },
    .{ .name = "spv_linear_bf16", .src = "shaders/linear_bf16.comp", .out = "linear_bf16.spv" },
    .{ .name = "spv_kv_sconv", .src = "shaders/kv_sconv.comp", .out = "kv_sconv.spv" },
    .{ .name = "spv_attn_prep_store", .src = "shaders/attn_prep_store.comp", .out = "attn_prep_store.spv" },
    .{ .name = "spv_attn_tile", .src = "shaders/attn_tile.comp", .out = "attn_tile.spv" },
    .{ .name = "spv_attn_merge_gate", .src = "shaders/attn_merge_gate.comp", .out = "attn_merge_gate.spv" },
    .{ .name = "spv_post_res", .src = "shaders/post_res.comp", .out = "post_res.spv" },
    .{ .name = "spv_route_topk", .src = "shaders/route_topk.comp", .out = "route_topk.spv" },
    .{ .name = "spv_moe_up", .src = "shaders/moe_up.comp", .out = "moe_up.spv" },
    .{ .name = "spv_moe_down", .src = "shaders/moe_down.comp", .out = "moe_down.spv" },
    .{ .name = "spv_lm_head_argmax", .src = "shaders/lm_head_argmax.comp", .out = "lm_head_argmax.spv" },
    .{ .name = "spv_dspark_commit", .src = "shaders/dspark_commit.comp", .out = "dspark_commit.spv" },
    .{ .name = "spv_dspark_ops", .src = "shaders/dspark_ops.comp", .out = "dspark_ops.spv" },
    .{ .name = "spv_dspark_attn", .src = "shaders/dspark_attn.comp", .out = "dspark_attn.spv" },
    .{ .name = "spv_dspark_markov", .src = "shaders/dspark_markov.comp", .out = "dspark_markov.spv" },
    .{ .name = "spv_linear_wmma_nvfp4", .src = "shaders/linear_wmma_nvfp4.comp", .out = "linear_wmma_nvfp4.spv" },
    .{ .name = "spv_linear_wmma_fp8", .src = "shaders/linear_wmma_fp8.comp", .out = "linear_wmma_fp8.spv" },
    .{ .name = "spv_linear_wmma_i8", .src = "shaders/linear_wmma_i8.comp", .out = "linear_wmma_i8.spv" },
    .{ .name = "spv_linear_wmma_i8_128", .src = "shaders/linear_wmma_i8_128.comp", .out = "linear_wmma_i8_128.spv" },
    .{ .name = "spv_moe_prefill_b64", .src = "shaders/moe_prefill_b64.comp", .out = "moe_prefill_b64.spv" },
    .{ .name = "spv_qwen4_ops", .src = "shaders/qwen4_ops.comp", .out = "qwen4_ops.spv" },
    .{ .name = "spv_qwen4_hc_up_mix", .src = "shaders/qwen4_hc_up_mix.comp", .out = "qwen4_hc_up_mix.spv" },
    .{ .name = "spv_qwen4_hc_up_mix_wmma", .src = "shaders/qwen4_hc_up_mix_wmma.comp", .out = "qwen4_hc_up_mix_wmma.spv" },
    .{ .name = "spv_qwen4_ple", .src = "shaders/qwen4_ple.comp", .out = "qwen4_ple.spv" },
    .{ .name = "spv_qwen4_gdn", .src = "shaders/qwen4_gdn.comp", .out = "qwen4_gdn.spv" },
    .{ .name = "spv_qwen4_gdn_prep", .src = "shaders/qwen4_gdn_prep.comp", .out = "qwen4_gdn_prep.spv" },
    .{ .name = "spv_qwen4_gdn_state_fast", .src = "shaders/qwen4_gdn_state_fast.comp", .out = "qwen4_gdn_state_fast.spv" },
    .{ .name = "spv_qwen4_route_topk", .src = "shaders/qwen4_route_topk.comp", .out = "qwen4_route_topk.spv" },
    .{ .name = "spv_qwen4_moe_up", .src = "shaders/qwen4_moe_up.comp", .out = "qwen4_moe_up.spv" },
    .{ .name = "spv_qwen4_moe_down", .src = "shaders/qwen4_moe_down.comp", .out = "qwen4_moe_down.spv" },
    .{ .name = "spv_qwen4_qsa_prep", .src = "shaders/qwen4_qsa_prep.comp", .out = "qwen4_qsa_prep.spv" },
    .{ .name = "spv_qwen4_qsa_attn", .src = "shaders/qwen4_qsa_attn.comp", .out = "qwen4_qsa_attn.spv" },
    .{ .name = "spv_qwen4_moe_prefill_b64", .src = "shaders/qwen4_moe_prefill_b64.comp", .out = "qwen4_moe_prefill_b64.spv" },
    .{ .name = "spv_qwen4_moe_wmma", .src = "shaders/qwen4_moe_wmma.comp", .out = "qwen4_moe_wmma.spv" },
    .{ .name = "spv_qwen4_dflash", .src = "shaders/qwen4_dflash.comp", .out = "qwen4_dflash.spv" },
    .{ .name = "spv_qwen4_dflash_lm_top16", .src = "shaders/qwen4_dflash_lm_top16.comp", .out = "qwen4_dflash_lm_top16.spv" },
    .{ .name = "spv_qwen4_spec_commit", .src = "shaders/qwen4_spec_commit.comp", .out = "qwen4_spec_commit.spv" },
    .{ .name = "spv_qwen4_vision", .src = "shaders/qwen4_vision.comp", .out = "qwen4_vision.spv" },
    .{ .name = "spv_qwen4_vision_gemm", .src = "shaders/qwen4_vision_gemm.comp", .out = "qwen4_vision_gemm.spv" },
    .{ .name = "spv_muse_linear_wmma_nvfp4_b16", .src = "shaders/muse_linear_wmma_nvfp4_b16.comp", .out = "muse_linear_wmma_nvfp4_b16.spv" },
    .{ .name = "spv_muse_linear_wmma_nvfp4_b16_n32", .src = "shaders/muse_linear_wmma_nvfp4_b16_n32.comp", .out = "muse_linear_wmma_nvfp4_b16_n32.spv" },
    .{ .name = "spv_muse_linear_wmma_nvfp4_b16_k128", .src = "shaders/muse_linear_wmma_nvfp4_b16_k128.comp", .out = "muse_linear_wmma_nvfp4_b16_k128.spv" },
    .{ .name = "spv_muse_ops", .src = "shaders/muse_ops.comp", .out = "muse_ops.spv" },
    .{ .name = "spv_muse_attn", .src = "shaders/muse_attn.comp", .out = "muse_attn.spv" },
    .{ .name = "spv_muse_lm_head_nvfp4", .src = "shaders/muse_lm_head_nvfp4.comp", .out = "muse_lm_head_nvfp4.spv" },
    .{ .name = "spv_muse_dflash", .src = "shaders/muse_dflash.comp", .out = "muse_dflash.spv" },
};

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize: std.builtin.Optimize = b.option(
        std.builtin.Optimize,
        "optimize",
        "Optimization mode: fast (default), safe, small, debug",
    ) orelse switch (b.graph.release_mode) {
        .off, .any, .fast => .fast,
        .safe => .safe,
        .small => .small,
    };

    const glslang_bin = b.option(
        []const u8,
        "glslang",
        "Path to glslang shader compiler",
    ) orelse "tools/glslang/bin/glslang.exe";

    const root_module = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });

    for (shaders) |sh| {
        const cmd = b.addSystemCommand(&.{
            glslang_bin,
            "--quiet",
            "-V",
            "--target-env",
            "vulkan1.4",
            "-Ishaders",
            "-o",
        });
        const spv = cmd.addOutputFileArg(sh.out);
        cmd.addFileArg(b.path(sh.src));
        cmd.addFileInput(b.path("shaders/common.glsl"));
        cmd.addFileInput(b.path("shaders/nvfp4_scale_search.glsl"));
        root_module.addAnonymousImport(sh.name, .{ .root_source_file = spv });
    }

    root_module.linkSystemLibrary("kernel32", .{});
    root_module.linkSystemLibrary("ws2_32", .{});

    const exe = b.addExecutable(.{
        .name = "squid7800xt",
        .root_module = root_module,
    });
    b.installArtifact(exe);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();
    const run_step = b.step("run", "Run squid7800xt");
    run_step.dependOn(&run_cmd.step);

    const unit_tests = b.addTest(.{ .root_module = root_module });
    const run_tests = b.addRunArtifact(unit_tests);
    const test_step = b.step("test", "Run unit tests");
    test_step.dependOn(&run_tests.step);
}
