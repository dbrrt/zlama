//! The `verify` command: compares zlama with reference data from llama.cpp, by the rules in
//! specs/001-qwen3-cpu-inference/contracts/reference-data.md.

const std = @import("std");
const args = @import("args.zig");
const Diagnostic = @import("../Diagnostic.zig");
const mlx = @import("mlx.zig");
const Model = @import("../model.zig").Model;
const runtime = @import("../runtime.zig");
const session = @import("../session.zig");
const tokenizer = @import("../tokenizer.zig");
const Token = tokenizer.Token;
const quoted = Diagnostic.quoted;

const max_reference_bytes = 1 << 30;

/// One of the highest-scoring tokens in the reference.
pub const Candidate = struct { Token, f32 };

const Header = struct {
    format: u32,
    llama_cpp_commit: []const u8,
    model_name: []const u8,
    model_sha256: []const u8,
    top_k: u32,
    near_tie_tolerance: f32,
    /// The largest accepted root mean square of the score differences.
    score_difference_limit: f32,
};

const Prompt = struct {
    id: []const u8,
    text: []const u8,
    parse_special: bool,
    prompt_tokens: []const Token,
    output_tokens: []const Token,
    top: []const []const Candidate,
    /// For each candidate, the smallest distance to the best score in any of the reference's
    /// equivalent calculations.
    gaps: []const []const f32,
};

pub const Reference = struct {
    header: Header,
    prompts: []const Prompt,

    /// `arena` owns the result.
    pub fn parse(arena: std.mem.Allocator, text: []const u8) !Reference {
        var lines = std.mem.tokenizeScalar(u8, text, '\n');
        const header = try std.json.parseFromSliceLeaky(Header, arena, lines.next() orelse return error.EmptyReference, .{});
        if (header.format != 1) return error.UnknownReferenceFormat;
        var prompts: std.ArrayList(Prompt) = .empty;
        while (lines.next()) |line| {
            const prompt = try std.json.parseFromSliceLeaky(Prompt, arena, line, .{});
            if (prompt.prompt_tokens.len == 0 or prompt.output_tokens.len == 0 or
                prompt.top.len != prompt.output_tokens.len or prompt.gaps.len != prompt.top.len) return error.InconsistentReference;
            for (prompt.top, prompt.gaps, prompt.output_tokens) |top, gaps, output| {
                if (top.len == 0 or gaps.len != top.len or top[0][0] != output) return error.InconsistentReference;
            }
            try prompts.append(arena, prompt);
        }
        if (prompts.items.len == 0) return error.EmptyReference;
        return .{ .header = header, .prompts = prompts.items };
    }
};

pub const Outcome = enum { match, near_tie, mismatch };

/// Judges zlama's choice against the reference's candidates, the first of which is its own choice.
pub fn judge(top: []const Candidate, gaps: []const f32, choice: Token, tolerance: f32) Outcome {
    if (choice == top[0][0]) return .match;
    for (top, gaps) |candidate, gap| {
        if (candidate[0] == choice) return if (gap <= tolerance) .near_tie else .mismatch;
    }
    return .mismatch;
}

fn referenceScore(top: []const Candidate, token: Token) ?f32 {
    for (top) |candidate| if (candidate[0] == token) return candidate[1];
    return null;
}

pub fn run(
    io: std.Io,
    gpa: std.mem.Allocator,
    options: args.Verify,
    model: *Model,
    diag: *Diagnostic,
) !args.ExitCode {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const path = options.reference.?;
    const text = std.Io.Dir.cwd().readFileAlloc(io, path, arena.allocator(), .limited(max_reference_bytes)) catch |err|
        return diag.fail(args.ExitCode.failure, "cannot read {f}: {t}", .{ quoted(path), err });
    const reference = Reference.parse(arena.allocator(), text) catch |err|
        return diag.fail(args.ExitCode.failure, "{f} is not valid reference data: {t}", .{ quoted(path), err });
    if (try unknownId(reference, options.only)) |id|
        return diag.fail(args.ExitCode.usage, "the reference data has no prompt {f}", .{quoted(id)});
    if (!hashMatches(model.file.bytes, reference.header.model_sha256))
        return diag.fail(args.ExitCode.failure, "the reference data is for another model file ({f})", .{quoted(reference.header.model_name)});

    var vocabulary: tokenizer.Tokenizer = try .init(gpa, &model.file, diag);
    defer vocabulary.deinit();

    var buffer: [4096]u8 = undefined;
    var file_writer = std.Io.File.stdout().writer(io, &buffer);
    const out = &file_writer.interface;
    if (options.backend == .mlx) {
        if (!mlx.available) return mlx.missing(diag);
        var engine = mlx.open(gpa, model, options.mlx_precision, diag) catch |err| return mlx.exitCode(err);
        defer engine.deinit();
        var total: Totals = .{};
        for (reference.prompts) |prompt| {
            if (options.only) |only| if (!isListed(only, prompt.id)) continue;
            var s = mlx.backend.Session.init(gpa, &engine, .{ .context = contextFor(prompt) }, diag) catch |err| return mlx.exitCode(err);
            defer s.deinit();
            total.add(try checkPrompt(gpa, &vocabulary, &s, prompt, reference.header.near_tie_tolerance, out));
            try out.flush();
        }
        return report(total, reference.header, out);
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

    var total: Totals = .{};
    for (reference.prompts) |prompt| {
        if (options.only) |only| if (!isListed(only, prompt.id)) continue;
        var session_options: session.Options = .on(&engine);
        session_options.context = contextFor(prompt);
        session_options.cache_format = options.cache_type orelse .f16;
        var s = session.Session.init(gpa, model, engine.kernels, session_options, diag) catch |err| return switch (err) {
            error.ContextTooLarge, error.UnsupportedCache => .failure,
            error.OutOfMemory => .out_of_memory,
        };
        defer s.deinit(gpa);
        const result = try checkPrompt(gpa, &vocabulary, &s, prompt, reference.header.near_tie_tolerance, out);
        total.add(result);
        try out.flush();
    }
    return report(total, reference.header, out);
}

fn contextFor(prompt: Prompt) u32 {
    return @intCast(prompt.prompt_tokens.len + prompt.output_tokens.len);
}

fn report(total: Totals, header: Header, out: *std.Io.Writer) !args.ExitCode {
    const difference = total.scoreDifference();
    const limit = header.score_difference_limit;
    const failed = total.failed() or difference > limit;
    try out.print("\n{s}: {d} prompts, {d} positions, {d} mismatches, {d} near-ties, {d} tokenisation differences\n", .{
        if (failed) "FAIL" else "PASS",
        total.prompts,
        total.positions,
        total.mismatches,
        total.near_ties,
        total.token_differences,
    });
    try out.print("score differences over the reference's candidates: root mean square {d:.3} (limit {d:.3}{s}), largest {d:.2}\n", .{
        difference, limit, if (difference > limit) ", EXCEEDED" else "", total.largest_difference,
    });
    try out.flush();
    return if (failed) .mismatch else .success;
}

const Totals = struct {
    prompts: usize = 0,
    positions: usize = 0,
    mismatches: usize = 0,
    near_ties: usize = 0,
    token_differences: usize = 0,
    compared_scores: usize = 0,
    squared_differences: f64 = 0,
    largest_difference: f64 = 0,

    fn add(total: *Totals, other: Totals) void {
        inline for (@typeInfo(Totals).@"struct".fields) |field| {
            const to = &@field(total, field.name);
            const from = @field(other, field.name);
            if (comptime std.mem.eql(u8, field.name, "largest_difference")) {
                to.* = @max(to.*, from);
            } else to.* += from;
        }
    }

    fn scoreDifference(total: Totals) f64 {
        return @sqrt(total.squared_differences / @as(f64, @floatFromInt(@max(1, total.compared_scores))));
    }

    fn failed(total: Totals) bool {
        return total.mismatches > 0 or total.token_differences > 0;
    }
};

fn checkPrompt(
    gpa: std.mem.Allocator,
    vocabulary: *const tokenizer.Tokenizer,
    s: anytype,
    prompt: Prompt,
    tolerance: f32,
    out: *std.Io.Writer,
) !Totals {
    var tokens: std.ArrayList(Token) = .empty;
    defer tokens.deinit(gpa);
    if (vocabulary.start_token) |token| try tokens.append(gpa, token);
    try vocabulary.encode(gpa, prompt.text, if (prompt.parse_special) .recognise else .ignore, &tokens);

    var result: Totals = .{ .prompts = 1, .positions = prompt.output_tokens.len };
    var worst_position: usize = 0;
    if (firstDifference(tokens.items, prompt.prompt_tokens)) |at| {
        result.token_differences = 1;
        try out.print("  {s}: tokens differ from position {d}\n", .{ prompt.id, at });
    }

    // The reference's own tokens are used from here on, so one difference does not hide others.
    var scores = try s.process(prompt.prompt_tokens);
    for (prompt.output_tokens, prompt.top, prompt.gaps, 0..) |expected, top, gaps, i| {
        if (i > 0) scores = try s.process(prompt.output_tokens[i - 1 ..][0..1]);
        for (top) |candidate| {
            if (candidate[0] >= scores.len) return error.InconsistentReference;
            const difference = @abs(@as(f64, scores[candidate[0]]) - candidate[1]);
            result.compared_scores += 1;
            result.squared_differences += difference * difference;
            if (difference > result.largest_difference) {
                result.largest_difference = difference;
                worst_position = i;
            }
        }
        const choice = session.greedy(scores);
        const outcome = judge(top, gaps, choice, tolerance);
        switch (outcome) {
            .match => continue,
            .near_tie => result.near_ties += 1,
            .mismatch => result.mismatches += 1,
        }
        try out.print("  {s}: {s} at position {d}: reference {d} ({d:.4}), zlama {d} (", .{
            prompt.id, if (outcome == .near_tie) "near-tie" else "MISMATCH", i, expected, top[0][1], choice,
        });
        if (referenceScore(top, choice)) |score| try out.print("{d:.4}", .{score}) else try out.writeAll("not listed");
        try out.print(" in the reference); zlama's scores: {d:.4} and {d:.4}\n", .{ scores[expected], scores[choice] });
    }
    try out.print("{s}: tokens {s}, {d} positions, {d} mismatches, {d} near-ties, score difference {d:.3}, largest {d:.2} at position {d}\n", .{
        prompt.id,                if (result.token_differences == 0) "ok" else "DIFFER", result.positions, result.mismatches, result.near_ties,
        result.scoreDifference(), result.largest_difference,                             worst_position,
    });
    return result;
}

fn firstDifference(a: []const Token, b: []const Token) ?usize {
    return std.mem.indexOfDiff(Token, a, b);
}

fn isListed(list: []const u8, id: []const u8) bool {
    var ids = std.mem.splitScalar(u8, list, ',');
    while (ids.next()) |listed| if (std.mem.eql(u8, listed, id)) return true;
    return false;
}

/// An id in `only` that is not in the data. Skipping it silently would look like a pass.
fn unknownId(reference: Reference, only: ?[]const u8) !?[]const u8 {
    var ids = std.mem.splitScalar(u8, only orelse return null, ',');
    next: while (ids.next()) |id| {
        for (reference.prompts) |prompt| if (std.mem.eql(u8, prompt.id, id)) continue :next;
        return id;
    }
    return null;
}

fn hashMatches(bytes: []const u8, expected: []const u8) bool {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    return std.ascii.eqlIgnoreCase(&std.fmt.bytesToHex(digest, .lower), expected);
}

/// Whether the model is absent, in which case the verification is skipped and does not pass.
pub fn modelIsMissing(io: std.Io, path: []const u8) bool {
    std.Io.Dir.cwd().access(io, path, .{}) catch |err| return err == error.FileNotFound;
    return false;
}

const example =
    \\{"format": 1, "llama_cpp_commit": "c", "model_name": "m", "model_sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "top_k": 3, "near_tie_tolerance": 0.25, "score_difference_limit": 0.5}
    \\{"id": "a", "text": "x", "parse_special": false, "prompt_tokens": [5], "output_tokens": [7, 8], "top": [[[7, 2.0], [9, 1.75], [4, 1.5]], [[8, 1.0], [7, 0.5], [6, 0.0]]], "gaps": [[0, 0.25, 0.5], [0, 0.125, 1.0]]}
;

test "judging choices" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const reference: Reference = try .parse(arena.allocator(), example);
    const top = reference.prompts[0].top[0];
    const gaps = reference.prompts[0].gaps[0];
    const tolerance = reference.header.near_tie_tolerance;
    try std.testing.expectEqual(.match, judge(top, gaps, 7, tolerance));
    // Exactly at the tolerance, and beyond it
    try std.testing.expectEqual(.near_tie, judge(top, gaps, 9, tolerance));
    try std.testing.expectEqual(.mismatch, judge(top, gaps, 4, tolerance));
    // Outside the listed scores, however large the tolerance
    try std.testing.expectEqual(.mismatch, judge(top, gaps, 100, 1000));
    // Where the reference itself is unsure, its smallest gap counts and not the one in `top`
    try std.testing.expectEqual(.near_tie, judge(reference.prompts[0].top[1], reference.prompts[0].gaps[1], 7, tolerance));
    // A tolerance of zero still accepts equal scores
    try std.testing.expectEqual(.near_tie, judge(&.{ .{ 1, 3 }, .{ 2, 3 } }, &.{ 0, 0 }, 2, 0));
}

test "reference files are checked" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expectError(error.EmptyReference, Reference.parse(a, ""));
    try std.testing.expectError(error.EmptyReference, Reference.parse(a, example[0..std.mem.indexOfScalar(u8, example, '\n').?]));
    const other_format = try std.mem.replaceOwned(u8, a, example, "\"format\": 1", "\"format\": 2");
    try std.testing.expectError(error.UnknownReferenceFormat, Reference.parse(a, other_format));
    const not_best = try std.mem.replaceOwned(u8, a, example, "[7, 8]", "[9, 8]");
    try std.testing.expectError(error.InconsistentReference, Reference.parse(a, not_best));

    const reference: Reference = try .parse(a, example);
    try std.testing.expect(hashMatches("abc", reference.header.model_sha256));
    try std.testing.expect(!hashMatches("abd", reference.header.model_sha256));
    try std.testing.expectEqualStrings("b", (try unknownId(reference, "a,b")).?);
    try std.testing.expectEqual(null, try unknownId(reference, "a"));
}

test "token differences and failure" {
    try std.testing.expectEqual(null, firstDifference(&.{ 1, 2 }, &.{ 1, 2 }));
    try std.testing.expectEqual(1, firstDifference(&.{ 1, 3 }, &.{ 1, 2 }));
    try std.testing.expectEqual(2, firstDifference(&.{ 1, 2 }, &.{ 1, 2, 3 }));
    try std.testing.expect(!(Totals{ .near_ties = 1 }).failed());
    try std.testing.expect((Totals{ .mismatches = 1 }).failed());
    try std.testing.expect((Totals{ .token_differences = 1 }).failed());
    try std.testing.expectApproxEqAbs(2, (Totals{ .compared_scores = 3, .squared_differences = 12 }).scoreDifference(), 1e-12);
}

test "a missing model" {
    try std.testing.expect(modelIsMissing(std.testing.io, "/nonexistent/model.gguf"));
    try std.testing.expect(!modelIsMissing(std.testing.io, "/"));
}

test "all local reference data is valid" {
    const io = std.testing.io;
    var dir = try std.Io.Dir.cwd().openDir(io, "tests/reference", .{ .iterate = true });
    defer dir.close(io);
    var files: usize = 0;
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        // The prompts are the input for the reference data.
        if (!std.mem.endsWith(u8, entry.name, ".jsonl") or std.mem.startsWith(u8, entry.name, "prompts")) continue;
        errdefer std.debug.print("in tests/reference/{s}\n", .{entry.name});
        var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
        defer arena.deinit();
        const text = try dir.readFileAlloc(io, entry.name, arena.allocator(), .limited(max_reference_bytes));
        const reference = try Reference.parse(arena.allocator(), text);
        // Without a limit, no difference in the scores would be accepted.
        try std.testing.expect(reference.header.score_difference_limit > 0);
        files += 1;
    }
    // The data is not committed, so a fresh checkout has none.
    if (files == 0) return error.SkipZigTest;
}
