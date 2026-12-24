//! Generates one answer and passes its text on, for `generate`, `chat` and `serve`.

const std = @import("std");
const Output = @import("../output.zig").Output;
const tokenizer = @import("../tokenizer.zig");
const Token = tokenizer.Token;

pub const StopReason = enum { end, stop, limit, context, interrupted };

pub const Answer = struct {
    reason: StopReason = .interrupted,
    /// The tokens whose text belongs to the answer.
    count: u32 = 0,
    prompt_tokens: usize,
    /// The part of the prompt that was already in the cache.
    reused: usize = 0,
    prompt_time: std.Io.Duration = .zero,
    total_time: std.Io.Duration = .zero,

    pub fn printSpeed(a: Answer) void {
        std.debug.print("stopped: {t}\nprompt: {d} tokens", .{ a.reason, a.prompt_tokens });
        if (a.reused > 0) std.debug.print(", {d} of them already processed", .{a.reused});
        speed(a.prompt_tokens - a.reused, a.prompt_time);
        std.debug.print("\ngenerated: {d} tokens", .{a.count});
        // The first new token comes from processing the prompt, so it does not count as generated.
        if (a.prompt_time.nanoseconds > 0)
            speed(a.count -| 1, .{ .nanoseconds = a.total_time.nanoseconds - a.prompt_time.nanoseconds });
        std.debug.print("\n", .{});
    }

    fn speed(tokens: usize, time: std.Io.Duration) void {
        if (tokens == 0 or time.nanoseconds <= 0) return;
        const seconds = @as(f64, @floatFromInt(time.nanoseconds)) / std.time.ns_per_s;
        std.debug.print(" in {d:.2} s ({d:.2} tokens/s)", .{ seconds, @as(f64, @floatFromInt(tokens)) / seconds });
    }
};

/// Answers `prompt`, which must fit in the context. Calls `sink.flush()` whenever there may be new text.
/// Allocates nothing, except inside MLX. An interrupt is a normal end.
pub fn run(
    io: std.Io,
    generator: anytype,
    vocabulary: *const tokenizer.Tokenizer,
    prompt: []const Token,
    max_tokens: ?u32,
    output: *Output,
    sink: anytype,
) !Answer {
    const start = std.Io.Clock.awake.now(io);
    var a: Answer = .{ .prompt_tokens = prompt.len };
    a.reason = generate(io, generator, vocabulary, prompt, max_tokens, output, sink, start, &a) catch |err| switch (err) {
        error.Interrupted => .interrupted,
        else => return err,
    };
    // Also after an interrupt, so that text held back is not lost.
    try output.finish();
    try sink.flush();
    a.total_time = start.untilNow(io, .awake);
    return a;
}

fn generate(
    io: std.Io,
    generator: anytype,
    vocabulary: *const tokenizer.Tokenizer,
    prompt: []const Token,
    max_tokens: ?u32,
    output: *Output,
    sink: anytype,
    start: std.Io.Timestamp,
    a: *Answer,
) !StopReason {
    const first = try generator.start(prompt);
    a.prompt_time = start.untilNow(io, .awake);
    a.reused = generator.reused;
    var tokens: []const Token = &.{first};
    while (true) {
        for (tokens) |token| {
            if (vocabulary.isEnd(token)) return .end;
            a.count += 1;
            if (try output.write(vocabulary.printable(token))) return .stop;
            if (a.count == max_tokens) return .limit;
        }
        try sink.flush();
        if (generator.isFull()) return .context;
        tokens = try generator.next();
    }
}

/// Lets Ctrl-C stop an answer. A second Ctrl-C ends the program at once.
pub const Interrupt = struct {
    pub var flag: std.atomic.Value(bool) = .init(false);

    fn set(_: std.posix.SIG) callconv(.c) void {
        flag.store(true, .monotonic);
    }

    pub fn catchNext() void {
        flag.store(false, .monotonic);
        handle(.{ .handler = set }, std.posix.SA.RESETHAND);
    }

    /// Ctrl-C ends the program again.
    pub fn release() void {
        handle(.{ .handler = std.posix.SIG.DFL }, 0);
    }

    fn handle(handler: @FieldType(std.posix.Sigaction, "handler"), flags: anytype) void {
        std.posix.sigaction(.INT, &.{ .handler = handler, .mask = std.posix.sigemptyset(), .flags = flags }, null);
    }
};
