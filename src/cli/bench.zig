//! The `bench` command. It measures the same things as the pinned `llama-bench`, by the definitions
//! in specs/001-qwen3-cpu-inference/research.md, section R10.

const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const args = @import("args.zig");
const Diagnostic = @import("../Diagnostic.zig");
const mlx = @import("mlx.zig");
const Model = @import("../model.zig").Model;
const runtime = @import("../runtime.zig");
const session = @import("../session.zig");
const Token = @import("../tokenizer.zig").Token;

pub const Kind = enum { prompt, generation };

pub const Test = struct {
    kind: Kind,
    tokens: u32,
    threads: u32,
    /// One value for each repetition.
    tokens_per_second: []const f64,
    mean: f64,
    stddev: f64,

    pub fn init(kind: Kind, tokens: u32, threads: u32, samples: []const f64) Test {
        const mean = meanOf(samples);
        return .{
            .kind = kind,
            .tokens = tokens,
            .threads = threads,
            .tokens_per_second = samples,
            .mean = mean,
            .stddev = deviation(samples, mean),
        };
    }
};

/// The JSON output. The field names are part of contracts/cli.md.
pub const Report = struct {
    zlama_commit: []const u8,
    build_mode: []const u8,
    cpu_features: []const []const u8,
    cpu: []const u8,
    model_file: []const u8,
    /// The size of the weights, like `model_size` in llama-bench.
    model_bytes: u64,
    scalar: bool,
    /// How the cache is stored, and the tokens in it before each test.
    cache_type: []const u8,
    depth: u32,
    /// What did the calculations: "cpu", or for example "MLX on Metal, f16".
    backend: []const u8,
    tests: []const Test,

    pub fn writeJson(report: Report, out: *std.Io.Writer) !void {
        try std.json.Stringify.value(report, .{ .whitespace = .indent_2 }, out);
        try out.writeByte('\n');
    }

    pub fn writeText(report: Report, out: *std.Io.Writer) !void {
        try out.print("zlama:    {s}, {s}, ", .{ report.zlama_commit, report.build_mode });
        if (std.mem.eql(u8, report.backend, "cpu")) {
            try out.print("{s} kernels\n", .{if (report.scalar) "scalar" else "SIMD"});
        } else try out.print("{s}\n", .{report.backend});
        try out.print("cpu:      {s} (", .{report.cpu});
        for (report.cpu_features, 0..) |feature, i| {
            try out.print("{s}{s}", .{ if (i > 0) " " else "", feature });
        }
        try out.print(")\nmodel:    {s}, {d:.2} GiB\ncache:    {s}, {d} tokens before each test\n\n", .{ report.model_file, session.gib(report.model_bytes), report.cache_type, report.depth });
        try out.print("{s:<12}{s:>8}{s:>9}{s:>13}{s:>20}\n", .{ "test", "tokens", "threads", "repetitions", "tokens/s" });
        for (report.tests) |t| {
            try out.print("{s:<12}{d:>8}{d:>9}{d:>13}{d:>11.2} ± {d:.2}\n", .{
                @tagName(t.kind), t.tokens, t.threads, t.tokens_per_second.len, t.mean, t.stddev,
            });
        }
    }
};

pub fn run(
    io: std.Io,
    gpa: std.mem.Allocator,
    options: args.Bench,
    model: *Model,
    diag: *Diagnostic,
) !args.ExitCode {
    if (options.backend == .mlx) {
        if (!mlx.available) return mlx.missing(diag);
        var engine = mlx.open(gpa, model, options.mlx_precision, diag) catch |err| return mlx.exitCode(err);
        defer engine.deinit();
        var name: [64]u8 = undefined;
        return runTests(io, gpa, options, model, .{
            .engine = &engine,
            // MLX decides itself how many threads to use.
            .threads = @as([2]usize, .{ 0, 0 }),
            .scalar = false,
            .name = std.fmt.bufPrint(&name, "MLX on {s}, {t}", .{ engine.deviceName(), engine.precision }) catch unreachable,
        }, diag);
    }
    var engine = runtime.Runtime.init(io, gpa, model, .{
        .threads = options.threads,
        .threads_batch = options.threads_batch,
        .scalar = options.scalar,
    }, diag) catch |err| return switch (err) {
        error.TooManyThreads => .usage,
        error.OutOfMemory => .out_of_memory,
    };
    defer engine.deinit();
    return runTests(io, gpa, options, model, .{
        .engine = &engine,
        .threads = [2]usize{ engine.threads_batch, engine.threads },
        .scalar = !engine.kernels.use_packed,
        .name = "cpu",
    }, diag);
}

/// `backend` holds the engine, the threads for prompts and for generation, and what to report.
fn runTests(
    io: std.Io,
    gpa: std.mem.Allocator,
    options: args.Bench,
    model: *const Model,
    backend: anytype,
    diag: *Diagnostic,
) !args.ExitCode {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var tests: std.ArrayList(Test) = .empty;
    for ([_]Kind{ .prompt, .generation }, [_]u32{ options.prompt_tokens, options.gen_tokens }) |kind, tokens| {
        if (tokens == 0) continue;
        const samples = try arena.alloc(f64, options.repetitions);
        measure(io, gpa, model, backend.engine, options, kind, tokens, samples, diag) catch |err| return switch (@as(anyerror, err)) {
            error.ContextTooLarge, error.UnsupportedCache => .usage,
            error.OutOfMemory => .out_of_memory,
            error.Interrupted => .interrupted,
            else => .failure,
        };
        try tests.append(arena, .init(kind, tokens, @intCast(if (kind == .prompt) backend.threads[0] else backend.threads[1]), samples));
    }

    var cpu_buffer: [4096]u8 = undefined;
    const report: Report = .{
        .zlama_commit = build_options.commit,
        .build_mode = @tagName(builtin.mode),
        .cpu_features = &cpu_features,
        .cpu = cpuName(io, &cpu_buffer),
        .model_file = options.model,
        .model_bytes = model.weightBytes(),
        .scalar = backend.scalar,
        .cache_type = if (options.backend == .mlx) "backend" else @tagName(options.cache_type orelse .f16),
        .depth = options.depth,
        .backend = backend.name,
        .tests = tests.items,
    };
    var buffer: [4096]u8 = undefined;
    var file_writer = std.Io.File.stdout().writer(io, &buffer);
    const out = &file_writer.interface;
    try if (options.json) report.writeJson(out) else report.writeText(out);
    try out.flush();
    return .success;
}

/// Fills `samples` with speeds in tokens per second. Creating the session, the warm-up and choosing
/// tokens are not timed.
fn measure(
    io: std.Io,
    gpa: std.mem.Allocator,
    model: *const Model,
    engine: anytype,
    options: args.Bench,
    kind: Kind,
    tokens: u32,
    samples: []f64,
    diag: *Diagnostic,
) !void {
    // Like llama-bench, each test has a context that is just large enough.
    if (@TypeOf(engine) == *runtime.Runtime) {
        var session_options: session.Options = .on(engine);
        session_options.context = tokens + options.depth;
        session_options.cache_format = options.cache_type orelse .f16;
        var s: session.Session = try .init(gpa, model, engine.kernels, session_options, diag);
        defer s.deinit(gpa);
        return time(io, gpa, model, &s, kind, options.depth, tokens, samples, diag);
    }
    var s: mlx.backend.Session = try .init(gpa, engine, .{ .context = tokens + options.depth }, diag);
    defer s.deinit();
    return time(io, gpa, model, &s, kind, options.depth, tokens, samples, diag);
}

fn time(
    io: std.Io,
    gpa: std.mem.Allocator,
    model: *const Model,
    s: anytype,
    kind: Kind,
    depth: u32,
    tokens: u32,
    samples: []f64,
    diag: *Diagnostic,
) !void {

    // The values do not affect the speed, so a fixed seed keeps runs repeatable.
    var prng: std.Random.DefaultPrng = .init(0);
    const input = gpa.alloc(Token, tokens) catch
        return diag.fail(error.OutOfMemory, "there is not enough memory", .{});
    defer gpa.free(input);
    for (input) |*token| token.* = prng.random().uintLessThan(Token, model.settings.vocabulary);

    // llama-bench warms up with the whole prompt, or with one generated token.
    try process(s, kind, depth, if (kind == .prompt) input else input[0..1]);
    for (samples) |*sample| {
        const start = std.Io.Clock.awake.now(io);
        try process(s, kind, depth, input);
        const elapsed: f64 = @floatFromInt(@max(1, start.untilNow(io, .awake).nanoseconds));
        sample.* = @as(f64, @floatFromInt(tokens)) * std.time.ns_per_s / elapsed;
    }
}

/// Processes `input` after `depth` tokens: all at once as a prompt, or one token at a time. The cache for
/// the earlier tokens is not calculated, because its values do not affect the speed.
fn process(s: anytype, kind: Kind, depth: u32, input: []const Token) !void {
    s.position = depth;
    switch (kind) {
        .prompt => _ = try s.process(input),
        .generation => for (0..input.len) |i| {
            _ = try s.process(input[i..][0..1]);
        },
    }
}

fn meanOf(samples: []const f64) f64 {
    if (samples.len == 0) return 0;
    var sum: f64 = 0;
    for (samples) |sample| sum += sample;
    return sum / @as(f64, @floatFromInt(samples.len));
}

/// The sample standard deviation, and 0 for a single value, as in llama-bench.
fn deviation(samples: []const f64, mean: f64) f64 {
    if (samples.len < 2) return 0;
    var squares: f64 = 0;
    for (samples) |sample| squares += (sample - mean) * (sample - mean);
    return @sqrt(squares / @as(f64, @floatFromInt(samples.len - 1)));
}

/// The vector extensions that the program was built to use.
const cpu_features = blk: {
    var names: []const []const u8 = &.{};
    if (builtin.cpu.arch == .x86_64) {
        for ([_]std.Target.x86.Feature{ .avx2, .fma, .f16c, .avxvnni, .avx512f, .avx512vnni }) |feature| {
            if (std.Target.x86.featureSetHas(builtin.cpu.features, feature)) names = names ++ .{@tagName(feature)};
        }
    }
    break :blk names[0..names.len].*;
};

/// The processor's name according to Linux. The result may point into `buffer`.
fn cpuName(io: std.Io, buffer: []u8) []const u8 {
    const info = std.Io.Dir.cwd().readFile(io, "/proc/cpuinfo", buffer) catch return "unknown";
    return parseCpuName(info) orelse "unknown";
}

fn parseCpuName(info: []const u8) ?[]const u8 {
    var lines = std.mem.splitScalar(u8, info, '\n');
    while (lines.next()) |line| {
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        if (std.mem.eql(u8, std.mem.trim(u8, line[0..colon], " \t"), "model name"))
            return std.mem.trim(u8, line[colon + 1 ..], " \t");
    }
    return null;
}

test "mean and standard deviation" {
    const t: Test = .init(.prompt, 512, 1, &.{ 2, 4, 4, 4, 5, 5, 7, 9 });
    try std.testing.expectApproxEqAbs(5, t.mean, 1e-12);
    try std.testing.expectApproxEqAbs(@sqrt(32.0 / 7.0), t.stddev, 1e-12);

    const single: Test = .init(.prompt, 512, 1, &.{3});
    try std.testing.expectEqual(3, single.mean);
    try std.testing.expectEqual(0, single.stddev);
}

test "the processor's name" {
    try std.testing.expectEqualStrings("Example CPU: 9", parseCpuName("processor\t: 0\nmodel\t\t: 1\nmodel name\t: Example CPU: 9\n").?);
    try std.testing.expectEqual(null, parseCpuName("processor\t: 0\n"));
}

const example: Report = .{
    .zlama_commit = "abc-dirty",
    .build_mode = "ReleaseFast",
    .cpu_features = &.{ "avx2", "avxvnni" },
    .cpu = "Example CPU",
    .model_file = "a \"b\".gguf",
    .model_bytes = 1 << 30,
    .scalar = true,
    .cache_type = "f16",
    .depth = 0,
    .backend = "cpu",
    .tests = &.{
        .{ .kind = .prompt, .tokens = 512, .threads = 14, .tokens_per_second = &.{ 1.5, 2.5 }, .mean = 2, .stddev = 0.7 },
        .{ .kind = .generation, .tokens = 128, .threads = 6, .tokens_per_second = &.{4}, .mean = 4, .stddev = 0 },
    },
};

test "JSON has the fields of the contract" {
    const gpa = std.testing.allocator;
    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    try example.writeJson(&out.writer);

    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, out.written(), .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    try expectKeys(root, &.{ "zlama_commit", "build_mode", "cpu_features", "cpu", "model_file", "model_bytes", "scalar", "cache_type", "depth", "backend", "tests" });
    try std.testing.expectEqualStrings("a \"b\".gguf", root.get("model_file").?.string);
    try std.testing.expectEqual(1 << 30, root.get("model_bytes").?.integer);
    try std.testing.expect(root.get("scalar").?.bool);
    try std.testing.expectEqualStrings("avxvnni", root.get("cpu_features").?.array.items[1].string);

    const tests = root.get("tests").?.array.items;
    try std.testing.expectEqual(2, tests.len);
    try expectKeys(tests[0].object, &.{ "kind", "tokens", "threads", "tokens_per_second", "mean", "stddev" });
    try std.testing.expectEqualStrings("prompt", tests[0].object.get("kind").?.string);
    try std.testing.expectEqualStrings("generation", tests[1].object.get("kind").?.string);
    try std.testing.expectEqual(2, tests[0].object.get("tokens_per_second").?.array.items.len);
}

fn expectKeys(object: std.json.ObjectMap, expected: []const []const u8) !void {
    try std.testing.expectEqual(expected.len, object.count());
    for (expected, object.keys()) |name, key| try std.testing.expectEqualStrings(name, key);
}

test "the text report names every setting" {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    try example.writeText(&out.writer);
    for ([_][]const u8{ "abc-dirty", "ReleaseFast", "scalar", "Example CPU", "avx2 avxvnni", "1.00 GiB", "2.00 ± 0.70" }) |part| {
        try std.testing.expect(std.mem.indexOf(u8, out.written(), part) != null);
    }
}
