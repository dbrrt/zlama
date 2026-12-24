//! Prompt reuse and saved sessions must not change the scores, and damaged files must be refused.

const std = @import("std");
const zlama = @import("zlama");
const random_model = @import("random_model.zig");
const Session = zlama.session.Session;
const Token = zlama.tokenizer.Token;
const gpa = std.testing.allocator;
const io = std.testing.io;

const context = 100;

fn load(arena: std.mem.Allocator, seed: u64, diag: *zlama.Diagnostic) !zlama.model.Model {
    return random_model.load(arena, "mistral3", .q4_k, 12, seed, diag);
}

fn tokensOf(comptime n: usize, factor: usize) [n]Token {
    var tokens: [n]Token = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i * factor % random_model.vocabulary);
    return tokens;
}

test "a prompt that continues or changes the text gives the same tokens as a new one" {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var diag: zlama.Diagnostic = .{};
    var model = try load(arena.allocator(), 3, &diag);
    defer model.deinit();
    const kernels = &zlama.kernels.Kernels.best;
    const Generator = zlama.speculative.Generator;
    var prompts: [4][40]Token = @splat(tokensOf(40, 37));
    prompts[1][30] = 7;
    prompts[2][0] = 9;

    for ([_]zlama.session.CacheFormat{ .f16, .q8_0 }) |format| for ([_]bool{ false, true }) |with_draft| {
        const options: zlama.session.Options = .{ .context = context, .score_rows = 9, .cache_format = format };
        var kept: Session = try .init(gpa, &model, kernels, options, &diag);
        defer kept.deinit(gpa);
        var kept_draft: Session = try .init(gpa, &model, kernels, options, &diag);
        defer kept_draft.deinit(gpa);
        var history: [context + 1]Token = undefined;
        var g: Generator = .init(&kept, if (with_draft) .{ .session = &kept_draft, .proposals = 3, .min_probability = 0 } else null, 8, &history);
        for (&prompts, [_]usize{ 40, 33, 40, 12 }, [_]usize{ 0, 30, 0, 0 }) |*prompt, len, reused| {
            var fresh: Session = try .init(gpa, &model, kernels, options, &diag);
            defer fresh.deinit(gpa);
            var new_history: [context + 1]Token = undefined;
            var new: Generator = .init(&fresh, null, 0, &new_history);
            _ = try g.start(prompt[0..len]);
            _ = try new.start(prompt[0..len]);
            try std.testing.expectEqual(reused, g.reused);
            while (g.len < 70) _ = try g.next();
            while (new.len < 70) _ = try new.next();
            try std.testing.expectEqualSlices(Token, new_history[0..70], history[0..70]);
        }
    };
}

test "a saved session goes on with the same scores" {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var diag: zlama.Diagnostic = .{};
    errdefer std.debug.print("{s}\n", .{diag.message()});
    var model = try load(arena.allocator(), 3, &diag);
    defer model.deinit();
    var other = try load(arena.allocator(), 4, &diag);
    defer other.deinit();
    const kernels = &zlama.kernels.Kernels.best;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buffer: [128]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buffer, ".zig-cache/tmp/{s}/session", .{&tmp.sub_path});

    for ([_]zlama.session.CacheFormat{ .f16, .q8_0 }) |format| {
        const options: zlama.session.Options = .{ .context = context, .cache_format = format };
        var a: Session = try .init(gpa, &model, kernels, options, &diag);
        defer a.deinit(gpa);
        const tokens = tokensOf(45, 11);
        _ = try a.process(tokens[0..43]);
        try zlama.saved.save(io, path, &a, &tokens, 43, &diag);

        var b: Session = try .init(gpa, &model, kernels, options, &diag);
        defer b.deinit(gpa);
        var history: [context + 1]Token = undefined;
        try std.testing.expectEqual(45, try zlama.saved.load(io, path, &b, &history, &diag));
        try std.testing.expectEqual(43, b.position);
        try std.testing.expectEqualSlices(Token, &tokens, history[0..45]);
        var c: Session = try .init(gpa, &model, kernels, options, &diag);
        defer c.deinit(gpa);
        c.copyCache(&a, 43);
        const expected = try a.process(tokens[43..]);
        try std.testing.expectEqualSlices(f32, expected, try b.process(tokens[43..]));
        try std.testing.expectEqualSlices(f32, expected, try c.process(tokens[43..]));

        // Refused: another model, another format, and every kind of damage.
        const Case = struct { model: *zlama.model.Model, format: zlama.session.CacheFormat, context: u32 = context };
        for ([_]Case{
            .{ .model = &other, .format = format },
            .{ .model = &model, .format = if (format == .f16) .q8_0 else .f16 },
            .{ .model = &model, .format = format, .context = 44 },
        }) |case| {
            var s: Session = try .init(gpa, case.model, kernels, .{ .context = case.context, .cache_format = case.format }, &diag);
            defer s.deinit(gpa);
            try std.testing.expectError(error.SessionFile, zlama.saved.load(io, path, &s, &history, &diag));
        }
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited);
        defer gpa.free(bytes);
        var d: Session = try .init(gpa, &model, kernels, options, &diag);
        defer d.deinit(gpa);
        for ([_]usize{ 0, 7, 40, 60, 200, bytes.len - 1 }) |len| {
            try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = bytes[0..len] });
            try std.testing.expectError(error.SessionFile, zlama.saved.load(io, path, &d, &history, &diag));
        }
        for (0..60) |i| {
            const original = bytes[i];
            defer bytes[i] = original;
            bytes[i] ^= 0xFF;
            try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = bytes });
            // A changed token can be valid.
            _ = zlama.saved.load(io, path, &d, &history, &diag) catch continue;
            try std.testing.expect(d.position <= context);
        }
    }
    diag = .{};
    var s: Session = try .init(gpa, &model, kernels, .{ .context = context }, &diag);
    defer s.deinit(gpa);
    var history: [context + 1]Token = undefined;
    try std.testing.expectEqual(0, try zlama.saved.load(io, "/nonexistent/session", &s, &history, &diag));
}

test "drawn tokens do not depend on proposals" {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var diag: zlama.Diagnostic = .{};
    var model = try load(arena.allocator(), 3, &diag);
    defer model.deinit();
    const kernels = &zlama.kernels.Kernels.best;
    const prompt = tokensOf(9, 5);
    var texts: [3][context + 1]Token = undefined;
    for (&texts, [_]u32{ 0, 0, 3 }, [_]bool{ false, true, false }) |*text, lookup, with_draft| {
        var s: Session = try .init(gpa, &model, kernels, .{ .context = context, .score_rows = 33 }, &diag);
        defer s.deinit(gpa);
        var d: Session = try .init(gpa, &model, kernels, .{ .context = context }, &diag);
        defer d.deinit(gpa);
        // Cold enough that the text repeats itself at times.
        var sampler: zlama.sampling.Sampler = try .init(gpa, .{ .temperature = 0.3, .top_k = 5, .seed = 9 }, random_model.vocabulary);
        defer sampler.deinit(gpa);
        var g: zlama.speculative.Generator = .init(&s, if (with_draft) .{ .session = &d, .proposals = 4, .min_probability = 0 } else null, lookup, text);
        g.longest_lookup = if (lookup > 0) 32 else 0;
        g.sampler = &sampler;
        _ = try g.start(&prompt);
        while (!g.isFull()) _ = try g.next();
    }
    try std.testing.expectEqualSlices(Token, &texts[0], &texts[1]);
    try std.testing.expectEqualSlices(Token, &texts[0], &texts[2]);
}
