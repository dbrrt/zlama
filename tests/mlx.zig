//! The MLX backend against zlama's own scalar calculations. Only part of builds with `-Dmlx`.
//!
//! The CPU engine rounds activations to 8 bits for quantised weights, and MLX does not. So the
//! expected scores come from a copy of the model with all weights written out as F32.

const std = @import("std");
const zlama = @import("zlama");
const random_model = @import("random_model.zig");
const Format = zlama.formats.Format;
const gpa = std.testing.allocator;
const vocabulary = random_model.vocabulary;

fn writeOut(from: *const zlama.model.Model, to: *const zlama.model.Model) void {
    for (from.file.tensors.values(), to.file.tensors.values()) |source, target| {
        const out: []f32 = @alignCast(std.mem.bytesAsSlice(f32, @constCast(target.data)));
        const cols: u32 = @intCast(source.dims[0]);
        const rows: u32 = @intCast(out.len / cols);
        const matrix: zlama.model.Matrix = .{ .format = source.format.?, .rows = rows, .cols = cols, .data = source.data };
        for (0..rows) |row| zlama.kernels.decodeRow(matrix, row, out[row * cols ..][0..cols]);
    }
}

/// The largest difference of any score, over several ways to divide the tokens into batches.
fn largestDifference(comptime family: []const u8, format: Format, id: u32, precision: zlama.mlx.Precision) !f32 {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var diag: zlama.Diagnostic = .{};
    errdefer std.debug.print("{s}\n", .{diag.message()});
    var model = try random_model.load(arena.allocator(), family, format, id, 7, &diag);
    defer model.deinit();
    var exact = try random_model.load(arena.allocator(), family, .f32, 0, 7, &diag);
    defer exact.deinit();
    writeOut(&model, &exact);

    // Beyond the original context of 32, where Mistral 3 sharpens attention.
    var tokens: [90]zlama.tokenizer.Token = undefined;
    var prng: std.Random.DefaultPrng = .init(3);
    for (&tokens) |*t| t.* = prng.random().uintLessThan(u32, vocabulary);
    var reference: zlama.session.Session = try .init(gpa, &exact, &zlama.kernels.Kernels.scalar, .{}, &diag);
    defer reference.deinit(gpa);
    const expected = try arena.allocator().alloc(f32, tokens.len * vocabulary);
    for (tokens, 0..) |token, i| @memcpy(expected[i * vocabulary ..][0..vocabulary], try reference.process(&.{token}));

    var engine: zlama.mlx.Engine = try .init(gpa, &model, precision, &diag);
    defer engine.deinit();
    var largest: f32 = 0;
    for ([_]u32{ 1, 7, 64 }) |batch| {
        var s: zlama.mlx.Session = try .init(gpa, &engine, .{ .batch = batch, .score_rows = 9 }, &diag);
        defer s.deinit();
        var turn: usize = 0;
        while (s.position < tokens.len) : (turn += 1) {
            // Prompts of more than one batch, single tokens, and a few tokens with scores for each of
            // them, as proposals need them. 9 is more than the kernels for Q6_K multiply directly.
            const count = @min(tokens.len - s.position, switch (turn % 4) {
                0 => batch + 3,
                1 => 1,
                2 => 4,
                else => 9,
            });
            const part = tokens[s.position..][0..count];
            const rows = if (count <= s.score_rows) count else 1;
            const scores = if (rows == count) try s.processAll(part) else try s.process(part);
            for (expected[(s.position - rows) * vocabulary ..][0 .. rows * vocabulary], scores) |e, v| {
                // `@max` would drop NaN.
                if (!std.math.isFinite(v)) return error.ScoreIsNotFinite;
                largest = @max(largest, @abs(e - v));
            }
        }
    }
    return largest;
}

test "MLX gives the scores of the exact weights" {
    const cases = [_]struct { Format, u32 }{ .{ .q4_k, 12 }, .{ .q5_k, 13 }, .{ .q8_0, 8 }, .{ .q6_k, 14 } };
    inline for (.{ "qwen3", "mistral3" }) |family| for (cases) |case| {
        const format, const id = case;
        for ([_]zlama.mlx.Precision{ .f32, .f16 }) |precision| {
            // The largest scores are about 2. The largest differences seen are 0.0014 in F32, from the
            // F16 cache and different roundings, and 0.007 in F16.
            const limit: f32 = switch (precision) {
                .f32 => 0.003,
                .f16 => 0.015,
            };
            const difference = try largestDifference(family, format, id, precision);
            errdefer std.debug.print("{s} {t} {t}: {d}\n", .{ family, format, precision, difference });
            // Written so that NaN fails too.
            try std.testing.expect(difference <= limit);
        }
    };
}

test "a session can start again, and stops when asked" {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var diag: zlama.Diagnostic = .{};
    var model = try random_model.load(arena.allocator(), "qwen3", .q4_k, 12, 7, &diag);
    defer model.deinit();
    var engine: zlama.mlx.Engine = try .init(gpa, &model, .f32, &diag);
    defer engine.deinit();
    var cancel: std.atomic.Value(bool) = .init(false);
    var s: zlama.mlx.Session = try .init(gpa, &engine, .{ .context = 8, .cancel = &cancel }, &diag);
    defer s.deinit();

    const first = try arena.allocator().dupe(f32, try s.process(&.{ 1, 2, 3 }));
    _ = try s.process(&.{ 4, 5, 6, 7, 8 });
    s.position = 0;
    try std.testing.expectEqualSlices(f32, first, try s.process(&.{ 1, 2, 3 }));

    cancel.store(true, .monotonic);
    try std.testing.expectError(error.Interrupted, s.process(&.{4}));
    try std.testing.expectEqual(3, s.position);
    try std.testing.expectError(error.ContextTooLarge, zlama.mlx.Session.init(gpa, &engine, .{ .context = 129 }, &diag));
}

test "the cache keeps its memory" {
    const c = zlama.mlx.c;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var diag: zlama.Diagnostic = .{};
    var model = try random_model.load(arena.allocator(), "qwen3", .q4_k, 12, 7, &diag);
    defer model.deinit();
    var engine: zlama.mlx.Engine = try .init(gpa, &model, .f16, &diag);
    defer engine.deinit();
    var s: zlama.mlx.Session = try .init(gpa, &engine, .{ .context = 100 }, &diag);
    defer s.deinit();

    // Only the address counts, so the element type does not matter. C has no F16 everywhere.
    const places = try arena.allocator().alloc([*c]const u16, s.caches.len);
    for (places, s.caches) |*place, cache| place.* = c.mlx_array_data_uint16(cache);
    _ = try s.process(&.{ 1, 2, 3 });
    const before = try settledMemory(&engine);
    var moves: usize = 0;
    for (0..90) |i| {
        _ = try s.process(&.{@intCast(i)});
        for (places, s.caches) |*place, cache| {
            const now = c.mlx_array_data_uint16(cache);
            if (now != place.*) moves += 1;
            place.* = now;
        }
    }
    try std.testing.expectEqual(before, try settledMemory(&engine));
    // A copy for every token would be 360 moves. On Metal, about one update in 1200 copies the cache,
    // when MLX has not yet freed the buffers of the previous token; see `Session.store`.
    try std.testing.expect(moves <= 8);
}

/// Metal gives back the buffers of a graph only after its last command has ended, which can be later
/// than the result.
fn settledMemory(engine: *const zlama.mlx.Engine) !u64 {
    try std.testing.expectEqual(0, zlama.mlx.c.mlx_synchronize(engine.stream));
    return activeMemory();
}

fn activeMemory() !u64 {
    var bytes: usize = 0;
    try std.testing.expectEqual(0, zlama.mlx.c.mlx_get_active_memory(&bytes));
    return bytes;
}

test "the memory for weights and cache is known in advance" {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var diag: zlama.Diagnostic = .{};
    // Vectors, quantised matrices and periods; then matrices in F32.
    inline for (.{ .{ "mistral3", .q5_k, 13 }, .{ "qwen3", .q6_k, 14 }, .{ "qwen3", .f32, 0 } }) |case| {
        const family, const format, const id = case;
        var model = try random_model.load(arena.allocator(), family, format, id, 7, &diag);
        defer model.deinit();
        for ([_]zlama.mlx.Precision{ .f16, .f32 }) |precision| {
            const start = try activeMemory();
            var engine: zlama.mlx.Engine = try .init(gpa, &model, precision, &diag);
            defer engine.deinit();
            const loaded = try activeMemory();
            var s: zlama.mlx.Session = try .init(gpa, &engine, .{ .context = 100 }, &diag);
            defer s.deinit();
            const reserved = try activeMemory();
            // MLX rounds each of about 40 arrays up, on Metal to pages of 16 KiB.
            const rounding = 40 * 16 * 1024;
            try expectWithin(zlama.mlx.Engine.weightBytes(&model, precision, engine.on_gpu), loaded - start, rounding);
            try expectWithin(zlama.mlx.Session.cacheBytes(&model, 100), reserved - loaded, rounding);
        }
    }
}

fn expectWithin(predicted: u64, actual: u64, rounding: u64) !void {
    errdefer std.debug.print("predicted {d}, actual {d}\n", .{ predicted, actual });
    try std.testing.expect(actual >= predicted and actual - predicted <= rounding);
}

test "what does not fit in the GPU's memory is refused" {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var diag: zlama.Diagnostic = .{};
    var model = try random_model.load(arena.allocator(), "qwen3", .q4_k, 12, 7, &diag);
    defer model.deinit();
    const start = try activeMemory();
    // Q4_K takes the same memory everywhere.
    const weights = zlama.mlx.Engine.weightBytes(&model, .f16, false);
    try std.testing.expectError(error.OutOfMemory, zlama.mlx.checkMemory(start + weights - 1, weights, "the weights need", "", &diag));
    try zlama.mlx.checkMemory(start + weights, weights, "the weights need", "", &diag);

    var engine: zlama.mlx.Engine = try .init(gpa, &model, .f16, &diag);
    defer engine.deinit();
    engine.memory_limit = try activeMemory() + zlama.mlx.Session.cacheBytes(&model, 100) - 1;
    const before = try activeMemory();
    try std.testing.expectError(error.OutOfMemory, zlama.mlx.Session.init(gpa, &engine, .{ .context = 100 }, &diag));
    try std.testing.expect(std.mem.endsWith(u8, diag.message(), "available to the GPU; try a smaller --context"));
    try std.testing.expectEqual(before, try activeMemory());
    var s: zlama.mlx.Session = try .init(gpa, &engine, .{ .context = 99 }, &diag);
    s.deinit();
}

const Generator = zlama.speculative.GeneratorFor(zlama.mlx.Session);

/// How far the generated tokens are from the best ones, measured by the scores that the model gives
/// when it processes one token at a time.
const Choices = struct {
    /// The largest amount by which a generated token scored below the best one.
    largest_gap: f32 = 0,
    proposed: usize = 0,
    accepted: usize = 0,
    repeats_proposed: usize = 0,
};

fn generateWithDraft(target: *zlama.mlx.Engine, draft: ?*zlama.mlx.Engine, proposals: u32, lookup: u32, diag: *zlama.Diagnostic) !Choices {
    // Beyond the original context of 32, where Mistral 3 sharpens attention.
    const context = 48;
    const prompt = [_]zlama.tokenizer.Token{ 5, 100, 42, 7, 260 };
    var history: [context + 1]zlama.tokenizer.Token = undefined;
    var s: zlama.mlx.Session = try .init(gpa, target, .{ .context = context, .score_rows = @max(proposals, lookup) + 1 }, diag);
    defer s.deinit();
    var d: ?zlama.mlx.Session = if (draft) |engine| try .init(gpa, engine, .{ .context = context }, diag) else null;
    defer if (d) |*session| session.deinit();
    var g: Generator = .init(&s, if (d) |*session| .{ .session = session, .proposals = proposals, .min_probability = 0 } else null, lookup, &history);
    _ = try g.start(&prompt);
    while (!g.isFull()) _ = try g.next();
    try std.testing.expectEqual(context + 1, g.len);

    var check: zlama.mlx.Session = try .init(gpa, target, .{ .context = context }, diag);
    defer check.deinit();
    var result: Choices = .{ .proposed = g.proposed, .accepted = g.accepted, .repeats_proposed = g.repeats_proposed };
    var scores = try check.process(&prompt);
    for (history[prompt.len..], prompt.len..) |token, position| {
        result.largest_gap = @max(result.largest_gap, std.mem.max(f32, scores) - scores[token]);
        if (position < context) scores = try check.process(&.{token});
    }
    return result;
}

test "a draft model only proposes: every token is one that the model would choose itself" {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var diag: zlama.Diagnostic = .{};
    errdefer std.debug.print("{s}\n", .{diag.message()});
    // Q4_K takes the kernels of MLX. On Metal, Q6_K takes those of our own.
    const Precision = zlama.mlx.Precision;
    inline for (.{ .{ "mistral3", .q4_k, 12, Precision.f32 }, .{ "qwen3", .q6_k, 14, Precision.f16 } }) |case| {
        const family, const format, const id, const precision = case;
        var model = try random_model.load(arena.allocator(), family, format, id, 3, &diag);
        defer model.deinit();
        var other = try random_model.load(arena.allocator(), family, format, id, 4, &diag);
        defer other.deinit();
        var engine: zlama.mlx.Engine = try .init(gpa, &model, precision, &diag);
        defer engine.deinit();
        var other_engine: zlama.mlx.Engine = try .init(gpa, &other, precision, &diag);
        defer other_engine.deinit();

        // Without a draft model, every token is the best one.
        try std.testing.expectEqual(0, (try generateWithDraft(&engine, null, 0, 0, &diag)).largest_gap);
        // The scores of a batch differ from those of single tokens by rounding, so a token can be
        // chosen that is not the best one by twice that difference. The limits are those of "MLX
        // gives the scores of the exact weights". In this test, no such token has been seen.
        const limit: f32 = switch (precision) {
            .f32 => 0.003,
            .f16 => 0.015,
        };
        // The same model proposes good tokens. A model with other weights proposes mostly bad ones.
        const runs = [_]struct { *zlama.mlx.Engine, u32 }{ .{ &engine, 4 }, .{ &other_engine, 2 } };
        for (runs) |run| {
            const draft, const proposals = run;
            const choices = try generateWithDraft(&engine, draft, proposals, 0, &diag);
            errdefer std.debug.print("{s} {t} {t}, {d} proposals: gap {d}, accepted {d} of {d}\n", .{
                family, format, precision, proposals, choices.largest_gap, choices.accepted, choices.proposed,
            });
            try std.testing.expect(choices.largest_gap <= limit);
            if (draft == &engine) {
                try std.testing.expect(choices.accepted > 0 and choices.accepted * 10 >= choices.proposed * 9);
            } else try std.testing.expect(choices.accepted * 2 < choices.proposed);
        }
        // Proposals from repeats in the text, which `tests/speculative.zig` tests on the CPU.
        const repeats = try generateWithDraft(&engine, null, 0, 8, &diag);
        try std.testing.expect(repeats.repeats_proposed > 0 and repeats.largest_gap <= limit);
    }
}
