//! The `generate` command, as defined in specs/001-qwen3-cpu-inference/contracts/cli.md.

const std = @import("std");
const args = @import("args.zig");
const chat = @import("../chat.zig");
const Diagnostic = @import("../Diagnostic.zig");
const mlx = @import("mlx.zig");
const Model = @import("../model.zig").Model;
const runtime = @import("../runtime.zig");
const session = @import("../session.zig");
const tokenizer = @import("../tokenizer.zig");
const Token = tokenizer.Token;

const max_prompt_bytes = 64 << 20;

var interrupted: std.atomic.Value(bool) = .init(false);

fn onInterrupt(_: std.posix.SIG) callconv(.c) void {
    interrupted.store(true, .monotonic);
}

/// Lets Ctrl-C stop the generation cleanly. A second Ctrl-C ends the program at once.
fn catchInterrupt() void {
    std.posix.sigaction(.INT, &.{
        .handler = .{ .handler = onInterrupt },
        .mask = std.posix.sigemptyset(),
        .flags = std.posix.SA.RESETHAND,
    }, null);
}

const StopReason = enum { end, limit, context, interrupted };

pub fn run(
    io: std.Io,
    gpa: std.mem.Allocator,
    options: args.Generate,
    model: *Model,
    diag: *Diagnostic,
) !args.ExitCode {
    var vocabulary: tokenizer.Tokenizer = try .init(gpa, &model.file, diag);
    defer vocabulary.deinit();

    const file_text = if (options.file) |path| readPrompt(io, gpa, path) catch |err|
        return diag.fail(args.ExitCode.failure, "cannot read the prompt from {f}: {t}", .{ Diagnostic.quoted(path), err }) else null;
    defer if (file_text) |text| gpa.free(text);
    const text = file_text orelse options.prompt.?;
    if (text.len == 0) return diag.fail(args.ExitCode.usage, "the prompt is empty", .{});

    var prompt: std.ArrayList(Token) = .empty;
    defer prompt.deinit(gpa);
    if (vocabulary.start_token) |token| try prompt.append(gpa, token);
    if (options.chat) {
        try chat.encode(gpa, model.settings.architecture, &vocabulary, .{ .system = options.system, .user = text }, &prompt, diag);
    } else {
        try vocabulary.encode(gpa, text, .recognise, &prompt);
    }

    if (options.backend == .mlx) {
        if (!mlx.available) return mlx.missing(diag);
        var engine = mlx.open(gpa, model, options.mlx_precision, diag) catch |err| return mlx.exitCode(err);
        defer engine.deinit();
        var s = mlx.backend.Session.init(gpa, &engine, .{ .context = options.context, .cancel = &interrupted }, diag) catch |err| return mlx.exitCode(err);
        defer s.deinit();
        return answer(io, &s, &vocabulary, prompt.items, options.max_tokens, diag);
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
    var session_options: session.Options = .on(&engine);
    session_options.context = options.context;
    session_options.cancel = &interrupted;
    const required = session.Session.requiredBytes(model, session_options);
    if (runtime.availableMemory(io)) |available| {
        if (required > available and (options.context orelse 0) <= model.settings.context_limit)
            return diag.fail(args.ExitCode.out_of_memory, "this needs {d:.2} GiB of memory but only {d:.2} GiB is available; try a smaller --context", .{ session.gib(required), session.gib(available) });
    }
    var s = session.Session.init(gpa, model, engine.kernels, session_options, diag) catch |err| return switch (err) {
        error.ContextTooLarge => .usage,
        error.OutOfMemory => .out_of_memory,
    };
    defer s.deinit(gpa);
    return answer(io, &s, &vocabulary, prompt.items, options.max_tokens, diag);
}

/// Processes the prompt, prints what follows it, and then the speed. `s` is a session of any backend.
fn answer(
    io: std.Io,
    s: anytype,
    vocabulary: *const tokenizer.Tokenizer,
    prompt: []const Token,
    max_tokens: ?u32,
    diag: *Diagnostic,
) !args.ExitCode {
    if (prompt.len > s.context)
        return diag.fail(args.ExitCode.out_of_memory, "the prompt has {d} tokens, which do not fit in the context of {d}", .{ prompt.len, s.context });

    // Nothing below this line allocates memory, except inside MLX.
    var buffer: [4096]u8 = undefined;
    var file_writer = std.Io.File.stdout().writer(io, &buffer);
    const out = &file_writer.interface;

    catchInterrupt();
    const start = std.Io.Clock.awake.now(io);
    var prompt_time: std.Io.Duration = .zero;
    var count: u32 = 0;
    const reason = generate(io, s, vocabulary, prompt, max_tokens, out, start, &prompt_time, &count) catch |err| switch (err) {
        error.Interrupted => StopReason.interrupted,
        else => return err,
    };
    try out.flush();
    const total = start.untilNow(io, .awake);

    // The first new token comes from processing the prompt, so it does not count as generated.
    std.debug.print("\n\nstopped: {t}\nprompt: {d} tokens", .{ reason, prompt.len });
    printSpeed(prompt.len, prompt_time);
    std.debug.print("\ngenerated: {d} tokens", .{count});
    if (prompt_time.nanoseconds > 0)
        printSpeed(count -| 1, .{ .nanoseconds = total.nanoseconds - prompt_time.nanoseconds });
    std.debug.print("\n", .{});
    return if (reason == .interrupted) .interrupted else .success;
}

fn generate(
    io: std.Io,
    s: anytype,
    vocabulary: *const tokenizer.Tokenizer,
    prompt: []const Token,
    max_tokens: ?u32,
    out: *std.Io.Writer,
    start: std.Io.Timestamp,
    prompt_time: *std.Io.Duration,
    count: *u32,
) !StopReason {
    var stream: tokenizer.TextStream = .{};
    // Also runs after an interrupt, so that text held back is not lost.
    defer stream.finish(out) catch {};

    var scores = try s.process(prompt);
    prompt_time.* = start.untilNow(io, .awake);
    while (true) {
        const token = session.greedy(scores);
        if (vocabulary.isEnd(token)) return .end;
        try stream.write(vocabulary.printable(token), out);
        try out.flush();
        count.* += 1;
        if (count.* == max_tokens) return .limit;
        if (s.position == s.context) return .context;
        scores = try s.process(&.{token});
    }
}

fn printSpeed(tokens: usize, time: std.Io.Duration) void {
    if (tokens == 0 or time.nanoseconds <= 0) return;
    const seconds = @as(f64, @floatFromInt(time.nanoseconds)) / std.time.ns_per_s;
    std.debug.print(" in {d:.2} s ({d:.2} tokens/s)", .{ seconds, @as(f64, @floatFromInt(tokens)) / seconds });
}

fn readPrompt(io: std.Io, gpa: std.mem.Allocator, path: []const u8) ![]u8 {
    if (!std.mem.eql(u8, path, "-"))
        return std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(max_prompt_bytes));
    var buffer: [4096]u8 = undefined;
    var reader = std.Io.File.stdin().reader(io, &buffer);
    return reader.interface.allocRemaining(gpa, .limited(max_prompt_bytes));
}
