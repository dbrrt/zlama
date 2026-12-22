//! A whole tiny model with quantised weights: the threaded engine with fast kernels must agree with
//! the scalar calculations on one thread, however the tokens are divided into batches.

const std = @import("std");
const zlama = @import("zlama");
const builder = @import("gguf_builder.zig");
const formats = zlama.formats;
const Session = zlama.session.Session;
const gpa = std.testing.allocator;

const vocabulary = 261; // Not a multiple of 8, so some rows stay unpacked.
const width = 256;
const ff_width = 512;
const heads = 4;
const kv_heads = 2;
const head_size = 64;

fn metadata(arena: std.mem.Allocator, comptime family: []const u8) ![]const builder.Metadata {
    const names = try arena.alloc([]const u8, vocabulary);
    for (names, 0..) |*name, i| name.* = try std.fmt.allocPrint(arena, "t{d}", .{i});
    const base = [_]builder.Metadata{
        .{ .key = "general.architecture", .value = .{ .string = family } },
        .{ .key = family ++ ".block_count", .value = .{ .u32 = 2 } },
        .{ .key = family ++ ".context_length", .value = .{ .u32 = 128 } },
        .{ .key = family ++ ".embedding_length", .value = .{ .u32 = width } },
        .{ .key = family ++ ".feed_forward_length", .value = .{ .u32 = ff_width } },
        .{ .key = family ++ ".attention.head_count", .value = .{ .u32 = heads } },
        .{ .key = family ++ ".attention.head_count_kv", .value = .{ .u32 = kv_heads } },
        .{ .key = family ++ ".attention.key_length", .value = .{ .u32 = head_size } },
        .{ .key = family ++ ".attention.value_length", .value = .{ .u32 = head_size } },
        .{ .key = family ++ ".rope.freq_base", .value = .{ .f32 = 10000 } },
        .{ .key = family ++ ".attention.layer_norm_rms_epsilon", .value = .{ .f32 = 1e-5 } },
        .{ .key = "tokenizer.ggml.tokens", .value = .{ .strings = names } },
    };
    if (comptime std.mem.eql(u8, family, "qwen3")) return arena.dupe(builder.Metadata, &base);
    return arena.dupe(builder.Metadata, &(base ++ [_]builder.Metadata{
        .{ .key = family ++ ".rope.scaling.type", .value = .{ .string = "yarn" } },
        .{ .key = family ++ ".rope.scaling.factor", .value = .{ .f32 = 4 } },
        .{ .key = family ++ ".rope.scaling.original_context_length", .value = .{ .u32 = 32 } },
        .{ .key = family ++ ".attention.temperature_scale", .value = .{ .f32 = 0.1 } },
    }));
}

fn tensors(arena: std.mem.Allocator, format: formats.Format, format_id: u32, head_norms: bool) ![]const builder.Tensor {
    var list: std.ArrayList(builder.Tensor) = .empty;
    const T = struct {
        fn vector(a: std.mem.Allocator, l: *std.ArrayList(builder.Tensor), name: []const u8, len: u64) !void {
            try l.append(a, .{ .name = name, .dims = try a.dupe(u64, &.{len}), .size = len * 4 });
        }
    };
    try list.append(arena, matrix(arena, "token_embd.weight", width, vocabulary, format, format_id));
    try T.vector(arena, &list, "output_norm.weight", width);
    for (0..2) |l| {
        const Part = struct { []const u8, u64, u64 };
        for ([_]Part{
            .{ "attn_q", width, heads * head_size },    .{ "attn_k", width, kv_heads * head_size },
            .{ "attn_v", width, kv_heads * head_size }, .{ "attn_output", heads * head_size, width },
            .{ "ffn_gate", width, ff_width },           .{ "ffn_up", width, ff_width },
            .{ "ffn_down", ff_width, width },
        }) |part| {
            const name = try std.fmt.allocPrint(arena, "blk.{d}.{s}.weight", .{ l, part[0] });
            try list.append(arena, matrix(arena, name, part[1], part[2], format, format_id));
        }
        for ([_][]const u8{ "attn_norm", "ffn_norm" }) |part|
            try T.vector(arena, &list, try std.fmt.allocPrint(arena, "blk.{d}.{s}.weight", .{ l, part }), width);
        if (head_norms) for ([_][]const u8{ "attn_q_norm", "attn_k_norm" }) |part|
            try T.vector(arena, &list, try std.fmt.allocPrint(arena, "blk.{d}.{s}.weight", .{ l, part }), head_size);
    }
    return list.items;
}

fn matrix(arena: std.mem.Allocator, name: []const u8, cols: u64, rows: u64, format: formats.Format, id: u32) builder.Tensor {
    return .{
        .name = name,
        .dims = arena.dupe(u64, &.{ cols, rows }) catch unreachable,
        .format = id,
        .size = cols / format.blockLen() * rows * format.blockBytes(),
    };
}

/// Fills every tensor with random blocks whose values are small enough for a stable model.
fn randomise(model: *const zlama.model.Model, seed: u64) void {
    var prng: std.Random.DefaultPrng = .init(seed);
    const random = prng.random();
    for (model.file.tensors.values()) |t| {
        const data: []u8 = @constCast(t.data);
        random.bytes(data);
        switch (t.format.?) {
            .f32 => for (std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(data)))) |*v| {
                v.* = 0.5 + random.float(f32);
            },
            .q4_k => for (std.mem.bytesAsSlice(formats.Q4K, @as([]align(2) u8, @alignCast(data)))) |*b| {
                b.d = 1e-4;
                b.dmin = 7.5e-4;
            },
            .q6_k => for (std.mem.bytesAsSlice(formats.Q6K, @as([]align(2) u8, @alignCast(data)))) |*b| {
                b.d = 2e-5;
            },
            .q5_k => for (std.mem.bytesAsSlice(formats.Q5K, @as([]align(2) u8, @alignCast(data)))) |*b| {
                b.d = 5e-5;
                b.dmin = 7.5e-4;
            },
            .q8_0 => for (std.mem.bytesAsSlice(formats.Q8_0, @as([]align(2) u8, @alignCast(data)))) |*b| {
                b.d = 6e-4;
            },
            .f16 => unreachable,
        }
    }
}

fn compare(comptime family: []const u8, format: formats.Format, format_id: u32) !void {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const bytes = try (builder.File{
        .metadata = try metadata(a, family),
        .tensors = try tensors(a, format, format_id, comptime std.mem.eql(u8, family, "qwen3")),
    }).write(a);
    var diag: zlama.Diagnostic = .{};
    errdefer std.debug.print("{s}: {s}\n", .{ family, diag.message() });
    var model: zlama.model.Model = try .load(gpa, bytes, &diag);
    defer model.deinit();
    randomise(&model, 3);

    var tokens: [100]zlama.tokenizer.Token = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i * 37 % vocabulary);

    const expected = try a.alloc(f32, tokens.len * vocabulary);
    {
        var s: Session = try .init(gpa, &model, &zlama.kernels.Kernels.scalar, .{}, &diag);
        defer s.deinit(gpa);
        for (tokens, 0..) |token, i| @memcpy(expected[i * vocabulary ..][0..vocabulary], try s.process(&.{token}));
    }

    var runtime: zlama.runtime.Runtime = try .init(std.testing.io, gpa, &model, .{ .threads = 1, .threads_batch = @min(4, try std.Thread.getCpuCount()) }, &diag);
    defer runtime.deinit();
    for ([_]u32{ 1, 7, 64 }) |batch| {
        var options: zlama.session.Options = .on(&runtime);
        options.batch = batch;
        options.score_rows = batch;
        var s: Session = try .init(gpa, &model, runtime.kernels, options, &diag);
        defer s.deinit(gpa);
        while (s.position < tokens.len) {
            const at = s.position;
            const part = tokens[at..@min(tokens.len, at + batch)];
            const scores = try s.processAll(part);
            for (expected[at * vocabulary ..][0..scores.len], scores) |e, v| {
                // The largest scores are about 2. A rounding difference in the exponential can move a
                // quantised activation by one step of 127, which gives differences of up to 0.018.
                try std.testing.expectApproxEqAbs(e, v, 0.03);
            }
        }
    }
}

test "threads, batches and fast kernels do not change the scores" {
    const Case = struct { family: enum { qwen3, mistral3 }, format: formats.Format, id: u32 };
    const cases = [_]Case{
        .{ .family = .qwen3, .format = .q4_k, .id = 12 },
        .{ .family = .mistral3, .format = .q4_k, .id = 12 },
        .{ .family = .mistral3, .format = .q5_k, .id = 13 },
        .{ .family = .mistral3, .format = .q6_k, .id = 14 },
        .{ .family = .mistral3, .format = .q8_0, .id = 8 },
    };
    // The cases are independent, so they run at the same time.
    const Run = struct {
        fn run(case: Case, result: *anyerror!void) void {
            result.* = switch (case.family) {
                inline else => |family| compare(@tagName(family), case.format, case.id),
            };
        }
    };
    var results: [cases.len]anyerror!void = @splat({});
    var threads: [cases.len]std.Thread = undefined;
    var started: usize = 0;
    defer for (threads[0..started]) |t| t.join();
    for (cases, &threads, &results) |case, *t, *result| {
        t.* = try .spawn(.{}, Run.run, .{ case, result });
        started += 1;
    }
    for (threads[0..started]) |t| t.join();
    started = 0;
    for (cases, results) |case, result| result catch |err| {
        std.debug.print("failed: {t} {t}\n", .{ case.family, case.format });
        return err;
    };
}
