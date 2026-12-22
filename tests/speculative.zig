//! A draft model must not change the generated tokens, whether its proposals are good or bad.

const std = @import("std");
const zlama = @import("zlama");
const random_model = @import("random_model.zig");
const Generator = zlama.speculative.Generator;
const Session = zlama.session.Session;
const Token = zlama.tokenizer.Token;
const gpa = std.testing.allocator;

const context = 100;
const prompt = [_]Token{ 5, 100, 42, 7, 260 };

/// Generates until the context is full.
fn generate(target: *Session, draft: ?Generator.Draft, lookup: u32, out: *std.ArrayList(Token)) !Generator {
    var history: [context + 1]Token = undefined;
    var g: Generator = .init(target, draft, lookup, &history);
    try out.append(gpa, try g.start(&prompt));
    while (!g.isFull()) try out.appendSlice(gpa, try g.next());
    g.history = &.{};
    return g;
}

/// Runs `run(shared, case, &diag)` for all cases at the same time, because they are slow and independent.
fn together(cases: anytype, shared: anytype, comptime run: anytype) !void {
    const Thread = struct {
        fn main(s: @TypeOf(shared), case: @TypeOf(cases[0]), result: *anyerror!void) void {
            var diag: zlama.Diagnostic = .{};
            result.* = run(s, case, &diag);
            if (result.*) |_| {} else |_| std.debug.print("failed: {any} {s}\n", .{ case, diag.message() });
        }
    };
    var results: [cases.len]anyerror!void = @splat({});
    {
        var threads: [cases.len]std.Thread = undefined;
        var started: usize = 0;
        defer for (threads[0..started]) |t| t.join();
        for (cases, &threads, &results) |case, *t, *result| {
            t.* = try .spawn(.{}, Thread.main, .{ shared, case, result });
            started += 1;
        }
    }
    for (results) |result| try result;
}

test "a draft model does not change the output" {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var diag: zlama.Diagnostic = .{};
    errdefer std.debug.print("{s}\n", .{diag.message()});
    const kernels = &zlama.kernels.Kernels.best;
    var target = try random_model.load(arena.allocator(), "mistral3", .q4_k, 12, 3, &diag);
    defer target.deinit();
    var other = try random_model.load(arena.allocator(), "mistral3", .q4_k, 12, 4, &diag);
    defer other.deinit();

    var expected: std.ArrayList(Token) = .empty;
    defer expected.deinit(gpa);
    {
        var s: Session = try .init(gpa, &target, kernels, .{ .context = context }, &diag);
        defer s.deinit(gpa);
        _ = try generate(&s, null, 0, &expected);
        try std.testing.expectEqual(context - prompt.len + 1, expected.items.len);
    }
    const Shared = struct { target: *zlama.model.Model, other: *zlama.model.Model, expected: []const Token };
    const Case = struct { same: bool, proposals: u32 };
    const cases = [_]Case{
        // The same model proposes only good tokens. A model with other weights proposes mostly bad ones.
        .{ .same = true, .proposals = 1 },  .{ .same = true, .proposals = 4 },  .{ .same = true, .proposals = 7 },
        .{ .same = false, .proposals = 1 }, .{ .same = false, .proposals = 4 }, .{ .same = false, .proposals = 7 },
    };
    try together(cases, Shared{ .target = &target, .other = &other, .expected = expected.items }, struct {
        fn run(shared: Shared, case: Case, d_diag: *zlama.Diagnostic) !void {
            const best = &zlama.kernels.Kernels.best;
            for ([_]f32{ 0, 0.02 }) |min_probability| {
                var s: Session = try .init(gpa, shared.target, best, .{ .context = context, .score_rows = case.proposals + 1 }, d_diag);
                defer s.deinit(gpa);
                var d: Session = try .init(gpa, if (case.same) shared.target else shared.other, best, .{ .context = context }, d_diag);
                defer d.deinit(gpa);
                var actual: std.ArrayList(Token) = .empty;
                defer actual.deinit(gpa);
                const g = try generate(&s, .{ .session = &d, .proposals = case.proposals, .min_probability = min_probability }, 0, &actual);
                try std.testing.expectEqualSlices(Token, shared.expected, actual.items);
                if (case.same) try std.testing.expectEqual(g.proposed, g.accepted);
                if (case.same and min_probability == 0) try std.testing.expect(g.accepted > 0);
                if (!case.same and min_probability == 0) try std.testing.expect(g.accepted < g.proposed);
            }
        }
    }.run);
}

test "proposals from repeats do not change the output" {
    const Counts = struct { proposed: std.atomic.Value(usize) = .init(0), accepted: std.atomic.Value(usize) = .init(0) };
    var counts: Counts = .{};
    try together([_]u64{ 0, 1, 2, 3, 4, 5 }, &counts, struct {
        fn run(shared: *Counts, seed: u64, diag: *zlama.Diagnostic) !void {
            const kernels = &zlama.kernels.Kernels.best;
            var arena: std.heap.ArenaAllocator = .init(gpa);
            defer arena.deinit();
            var target = try random_model.load(arena.allocator(), "mistral3", .q4_k, 12, seed, diag);
            defer target.deinit();
            var other = try random_model.load(arena.allocator(), "mistral3", .q4_k, 12, seed + 100, diag);
            defer other.deinit();
            var expected: std.ArrayList(Token) = .empty;
            defer expected.deinit(gpa);
            for ([_]u32{ 0, 3, 8 }) |lookup| for ([_]bool{ false, true }) |with_draft| {
                var s: Session = try .init(gpa, &target, kernels, .{ .context = context, .score_rows = @max(lookup, 4) + 1 }, diag);
                defer s.deinit(gpa);
                var d: Session = try .init(gpa, &other, kernels, .{ .context = context }, diag);
                defer d.deinit(gpa);
                var actual: std.ArrayList(Token) = .empty;
                defer actual.deinit(gpa);
                const draft: ?Generator.Draft = if (with_draft) .{ .session = &d, .proposals = 4, .min_probability = 0 } else null;
                const g = try generate(&s, draft, lookup, &actual);
                if (expected.items.len == 0) try expected.appendSlice(gpa, actual.items);
                try std.testing.expectEqualSlices(Token, expected.items, actual.items);
                _ = shared.proposed.fetchAdd(g.repeats_proposed, .monotonic);
                _ = shared.accepted.fetchAdd(g.repeats_accepted, .monotonic);
            };
        }
    }.run);
    // Otherwise this has tested nothing.
    const accepted = counts.accepted.load(.monotonic);
    try std.testing.expect(accepted > 0 and accepted < counts.proposed.load(.monotonic));
}

test "models with different vocabularies are refused" {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var diag: zlama.Diagnostic = .{};
    var a = try random_model.load(arena.allocator(), "mistral3", .q4_k, 12, 3, &diag);
    defer a.deinit();
    var b = try random_model.load(arena.allocator(), "qwen3", .q4_k, 12, 3, &diag);
    defer b.deinit();
    // The family does not matter if the tokens are the same.
    try zlama.speculative.checkVocabularies(&a, &b, &diag);
    // Changes the text of the last token, "t260".
    const list = b.file.metadata.get("tokenizer.ggml.tokens").?.array.bytes;
    @constCast(list)[list.len - 1] = '1';
    try std.testing.expectError(error.Incompatible, zlama.speculative.checkVocabularies(&a, &b, &diag));
    try std.testing.expectEqualStrings("token 260 is 't261' in the draft model and 't260' in the model; both need the same vocabulary", diag.message());
}
