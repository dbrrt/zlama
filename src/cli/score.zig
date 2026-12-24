//! The `score` command: how well the model predicts a text. It shows what a faster but less exact
//! setting, such as `--cache-type q8_0`, costs in quality.

const std = @import("std");
const args = @import("args.zig");
const Diagnostic = @import("../Diagnostic.zig");
const generate = @import("generate.zig");
const Model = @import("../model.zig").Model;
const runtime = @import("../runtime.zig");
const session = @import("../session.zig");
const tokenizer = @import("../tokenizer.zig");
const Token = tokenizer.Token;

/// Each token in a batch needs scores for the whole vocabulary.
const batch = 64;

pub fn run(io: std.Io, gpa: std.mem.Allocator, options: args.Score, model: *Model, diag: *Diagnostic) !args.ExitCode {
    var vocabulary: tokenizer.Tokenizer = try .init(gpa, &model.file, diag);
    defer vocabulary.deinit();
    const path = options.file.?;
    const text = generate.readText(io, gpa, path) catch |err|
        return diag.fail(args.ExitCode.failure, "cannot read {f}: {t}", .{ Diagnostic.quoted(path), err });
    defer gpa.free(text);
    var tokens: std.ArrayList(Token) = .empty;
    defer tokens.deinit(gpa);
    if (vocabulary.start_token) |token| try tokens.append(gpa, token);
    try vocabulary.encode(gpa, text, .ignore, &tokens);
    if (tokens.items.len < 2) return diag.fail(args.ExitCode.usage, "the text is too short", .{});

    var engine = runtime.Runtime.init(io, gpa, model, .{
        .threads = options.threads,
        .threads_batch = options.threads_batch,
        .scalar = options.scalar,
    }, diag) catch |err| return switch (err) {
        error.TooManyThreads => .usage,
        error.OutOfMemory => .out_of_memory,
    };
    defer engine.deinit();
    var session_options: session.Options = .on(&engine);
    session_options.context = std.math.cast(u32, tokens.items.len) orelse std.math.maxInt(u32);
    session_options.cache_format = options.cache_type orelse .f16;
    session_options.batch = batch;
    session_options.score_rows = batch;
    var s = session.Session.init(gpa, model, engine.kernels, session_options, diag) catch |err| return switch (err) {
        error.ContextTooLarge, error.UnsupportedCache => .usage,
        error.OutOfMemory => .out_of_memory,
    };
    defer s.deinit(gpa);

    var total: f64 = 0;
    const known = tokens.items[0 .. tokens.items.len - 1];
    while (s.position < known.len) {
        const at = s.position;
        const part = known[at..@min(known.len, at + s.score_rows)];
        const scores = try s.processAll(part);
        const width = scores.len / part.len;
        for (0..part.len) |i| total += surprise(scores[i * width ..][0..width], tokens.items[at + i + 1]);
    }
    const mean = total / @as(f64, @floatFromInt(known.len));
    var buffer: [256]u8 = undefined;
    var writer = std.Io.File.stdout().writer(io, &buffer);
    try writer.interface.print("tokens: {d}\nmean negative log-likelihood: {d:.5}\nperplexity: {d:.4}\n", .{ known.len, mean, @exp(mean) });
    try writer.interface.flush();
    return .success;
}

/// The negative logarithm of the probability of `token`.
fn surprise(scores: []const f32, token: Token) f64 {
    const highest = std.mem.max(f32, scores);
    var sum: f64 = 0;
    for (scores) |score| sum += @exp(@as(f64, score) - highest);
    return @log(sum) + highest - scores[token];
}

test "surprise" {
    // Probabilities 1/4, 1/2 and 1/4, with any offset.
    const scores = [_]f32{ 100, 100 + @log(2.0), 100 };
    try std.testing.expectApproxEqAbs(@log(4.0), surprise(&scores, 0), 1e-5);
    try std.testing.expectApproxEqAbs(@log(2.0), surprise(&scores, 1), 1e-5);
}
