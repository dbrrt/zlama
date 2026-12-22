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
fn generate(target: *Session, draft: ?Generator.Draft, out: *std.ArrayList(Token)) !Generator {
    var history: [context + 1]Token = undefined;
    var g: Generator = .init(target, draft, &history);
    try out.append(gpa, try g.start(&prompt));
    while (!g.isFull()) try out.appendSlice(gpa, try g.next());
    g.history = &.{};
    return g;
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
        _ = try generate(&s, null, &expected);
        try std.testing.expectEqual(context - prompt.len + 1, expected.items.len);
    }
    // The same model proposes only good tokens. A model with other weights proposes mostly bad ones.
    for ([_]*zlama.model.Model{ &target, &other }) |model| for ([_]u32{ 1, 4, 7 }) |proposals| for ([_]f32{ 0, 0.02 }) |min_probability| {
        var s: Session = try .init(gpa, &target, kernels, .{ .context = context, .score_rows = proposals + 1 }, &diag);
        defer s.deinit(gpa);
        var d: Session = try .init(gpa, model, kernels, .{ .context = context }, &diag);
        defer d.deinit(gpa);
        var actual: std.ArrayList(Token) = .empty;
        defer actual.deinit(gpa);
        const g = try generate(&s, .{ .session = &d, .proposals = proposals, .min_probability = min_probability }, &actual);
        try std.testing.expectEqualSlices(Token, expected.items, actual.items);
        if (model == &target) try std.testing.expectEqual(g.proposed, g.accepted);
        if (model == &target and min_probability == 0) try std.testing.expect(g.accepted > 0);
        if (model == &other and min_probability == 0) try std.testing.expect(g.accepted < g.proposed);
    };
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
