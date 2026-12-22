const std = @import("std");
const zon = @import("build.zig.zon");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const test_model = b.option(
        []const u8,
        "test-model",
        "Path to Qwen3-4B-Instruct-2507 Q4_K_M; tests that need it are skipped without it",
    );

    const mlx_prefix = b.option(
        []const u8,
        "mlx",
        "Add the MLX backend, using the mlx-c installed at this prefix, such as /opt/homebrew",
    );

    const options = b.addOptions();
    options.addOption(bool, "mlx", mlx_prefix != null);
    options.addOption([]const u8, "version", zon.version);
    options.addOption([]const u8, "commit", gitCommit(b));

    const test_options = b.addOptions();
    test_options.addOption(?[]const u8, "model_path", test_model);

    const zlama = b.addModule("zlama", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });
    zlama.addOptions("build_options", options);
    if (mlx_prefix) |prefix| {
        const include: std.Build.LazyPath = .{ .cwd_relative = b.pathJoin(&.{ prefix, "include" }) };
        const lib: std.Build.LazyPath = .{ .cwd_relative = b.pathJoin(&.{ prefix, "lib" }) };
        const header = b.addTranslateC(.{
            .root_source_file = .{ .cwd_relative = b.pathJoin(&.{ prefix, "include/mlx/c/mlx.h" }) },
            .target = target,
            .optimize = optimize,
        });
        header.addIncludePath(include);
        zlama.addImport("mlx_c", header.createModule());
        zlama.addLibraryPath(lib);
        zlama.addRPath(lib);
        zlama.linkSystemLibrary("mlxc", .{});
        zlama.link_libc = true;
    }

    // Zig's own x86-64 backend cannot assemble the AVX-VNNI instructions that the kernels use, so
    // every artifact is built with LLVM, including debug and test builds.
    const exe = b.addExecutable(.{
        .name = "zlama",
        .use_llvm = true,
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "zlama", .module = zlama }},
        }),
    });
    b.installArtifact(exe);

    const run = b.addRunArtifact(exe);
    if (b.args) |args| run.addArgs(args);
    b.step("run", "Run zlama").dependOn(&run.step);

    const test_step = b.step("test", "Run all tests");
    // No test runs the program itself, so at least compile it.
    test_step.dependOn(&exe.step);
    const unit = b.addTest(.{ .name = "unit", .root_module = zlama, .use_llvm = true });
    const run_unit = b.addRunArtifact(unit);
    // It reads tests/reference, so an earlier result does not hold after a change there.
    run_unit.has_side_effects = true;
    test_step.dependOn(&run_unit.step);

    const names = [_][]const u8{ "gguf_damaged", "model_loading", "no_alloc", "vocabulary", "kernels_diff", "engine", "speculative", "mlx" };
    for (names[0 .. names.len - @intFromBool(mlx_prefix == null)]) |name| {
        const module = b.createModule(.{
            .root_source_file = b.path(b.fmt("tests/{s}.zig", .{name})),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "zlama", .module = zlama }},
        });
        module.addOptions("test_options", test_options);
        const t = b.addTest(.{ .name = name, .root_module = module, .use_llvm = true });
        test_step.dependOn(&b.addRunArtifact(t).step);
    }
}

/// The commit being built, with "-dirty" if the working tree differs from it. Untracked files count
/// too, because a new source file changes the program as much as an edited one.
fn gitCommit(b: *std.Build) []const u8 {
    const root = b.pathFromRoot(".");
    var code: u8 = undefined;
    const head = b.runAllowFail(&.{ "git", "-C", root, "rev-parse", "HEAD" }, &code, .ignore) catch
        return "unknown";
    const changes = b.runAllowFail(&.{ "git", "-C", root, "status", "--porcelain" }, &code, .ignore) catch
        return "unknown";
    return b.fmt("{s}{s}", .{
        std.mem.trim(u8, head, " \n"),
        if (changes.len > 0) "-dirty" else "",
    });
}
