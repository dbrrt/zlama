//! A whole tiny model with quantised weights: the threaded engine with fast kernels must agree with
//! the scalar calculations on one thread, however the tokens are divided into batches.

const std = @import("std");
const zlama = @import("zlama");
const random_model = @import("random_model.zig");
const formats = zlama.formats;
const Session = zlama.session.Session;
const gpa = std.testing.allocator;

const vocabulary = random_model.vocabulary;

fn compare(comptime family: []const u8, format: formats.Format, format_id: u32, cache: zlama.session.CacheFormat) !void {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var diag: zlama.Diagnostic = .{};
    errdefer std.debug.print("{s}: {s}\n", .{ family, diag.message() });
    var model = try random_model.load(a, family, format, format_id, 3, &diag);
    defer model.deinit();

    var tokens: [100]zlama.tokenizer.Token = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i * 37 % vocabulary);

    const expected = try a.alloc(f32, tokens.len * vocabulary);
    {
        var s: Session = try .init(gpa, &model, &zlama.kernels.Kernels.scalar, .{ .cache_format = cache }, &diag);
        defer s.deinit(gpa);
        for (tokens, 0..) |token, i| @memcpy(expected[i * vocabulary ..][0..vocabulary], try s.process(&.{token}));
    }

    var runtime: zlama.runtime.Runtime = try .init(std.testing.io, gpa, &model, .{ .threads = 1, .threads_batch = @min(4, try std.Thread.getCpuCount()) }, &diag);
    defer runtime.deinit();
    for ([_]u32{ 1, 7, 64 }) |batch| {
        var options: zlama.session.Options = .on(&runtime);
        options.batch = batch;
        options.score_rows = batch;
        options.cache_format = cache;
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
    const Case = struct { family: enum { qwen3, mistral3 }, format: formats.Format, id: u32, cache: zlama.session.CacheFormat = .f16 };
    const cases = [_]Case{
        .{ .family = .qwen3, .format = .q4_k, .id = 12 },
        .{ .family = .mistral3, .format = .q4_k, .id = 12 },
        .{ .family = .mistral3, .format = .q5_k, .id = 13 },
        .{ .family = .mistral3, .format = .q6_k, .id = 14 },
        .{ .family = .mistral3, .format = .q8_0, .id = 8 },
        .{ .family = .qwen3, .format = .q4_k, .id = 12, .cache = .q8_0 },
        .{ .family = .mistral3, .format = .q8_0, .id = 8, .cache = .q8_0 },
    };
    // The cases are independent, so they run at the same time.
    const Run = struct {
        fn run(case: Case, result: *anyerror!void) void {
            result.* = switch (case.family) {
                inline else => |family| compare(@tagName(family), case.format, case.id, case.cache),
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
