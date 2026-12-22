//! The `generate` command, as defined in specs/001-qwen3-cpu-inference/contracts/cli.md.

const std = @import("std");
const args = @import("args.zig");
const chat = @import("../chat.zig");
const Diagnostic = @import("../Diagnostic.zig");
const gguf = @import("../gguf.zig");
const mlx = @import("mlx.zig");
const Model = @import("../model.zig").Model;
const runtime = @import("../runtime.zig");
const session = @import("../session.zig");
const speculative = @import("../speculative.zig");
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

const default_draft_tokens = 4;
/// In percent. Without a limit, most proposals for prose are wrong and cost more than they save.
const default_min_probability = 60;
const default_lookup_tokens = 8;
/// With the last token, these are as many as the Metal kernels for Q6_K multiply directly
/// (`max_direct` in src/mlx/q6k.zig). One more is much slower; see specs/006-mlx-backend/plan.md.
const default_mlx_lookup_tokens = 7;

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

    var draft_file: ?gguf.MappedFile = null;
    defer if (draft_file) |file| file.close();
    var draft_model: ?Model = null;
    defer if (draft_model) |*m| m.deinit();
    const draft_tokens = if (options.draft_model == null) 0 else options.draft_tokens orelse default_draft_tokens;
    if (options.draft_model) |path| {
        draft_file = gguf.MappedFile.open(io, path, diag) catch |err| return switch (err) {
            error.CannotReadModel => .failure,
            error.MalformedModel => .bad_model,
        };
        draft_model = try Model.load(gpa, draft_file.?.bytes, diag);
        draft_model.?.is_mapped = true;
        speculative.checkVocabularies(model, &draft_model.?, diag) catch return .bad_model;
    }
    // Both contexts hold the same tokens.
    const draft_context = options.context orelse @min(session.default_context, model.settings.context_limit);
    const lookup_tokens: u32 = options.lookup_tokens orelse switch (options.backend) {
        .cpu => default_lookup_tokens,
        .mlx => default_mlx_lookup_tokens,
    };
    const score_rows = @max(draft_tokens, lookup_tokens) + 1;

    if (options.backend == .mlx) {
        if (!mlx.available) return mlx.missing(diag);
        const Session = mlx.backend.Session;
        var engine = mlx.open(gpa, model, options.mlx_precision, diag) catch |err| return mlx.exitCode(err);
        defer engine.deinit();
        var draft_engine: ?mlx.backend.Engine = null;
        defer if (draft_engine) |*e| e.deinit();
        if (draft_model) |*m| draft_engine = mlx.init(gpa, m, options.mlx_precision, diag) catch |err| return mlx.exitCode(err);

        var s = Session.init(gpa, &engine, .{ .context = options.context, .score_rows = score_rows, .cancel = &interrupted }, diag) catch |err| return mlx.exitCode(err);
        defer s.deinit();
        var draft: ?Session = null;
        defer if (draft) |*d| d.deinit();
        if (draft_engine) |*e| draft = Session.init(gpa, e, .{ .context = draft_context, .cancel = &interrupted }, diag) catch |err| return mlx.exitCode(err);
        return generateWith(Session, io, gpa, &s, if (draft) |*d| d else null, options, draft_tokens, lookup_tokens, &vocabulary, prompt.items, diag);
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
    if (draft_model) |*m| engine.add(io, m, diag) catch return .out_of_memory;

    var session_options: session.Options = .on(&engine);
    session_options.context = options.context;
    session_options.cancel = &interrupted;
    var draft_options = session_options;
    session_options.score_rows = score_rows;
    var required = session.Session.requiredBytes(model, session_options);
    if (draft_model) |*m| {
        draft_options.context = draft_context;
        required += session.Session.requiredBytes(m, draft_options);
    }
    if (runtime.availableMemory(io)) |available| {
        if (required > available and (options.context orelse 0) <= model.settings.context_limit)
            return diag.fail(args.ExitCode.out_of_memory, "this needs {d:.2} GiB of memory but only {d:.2} GiB is available; try a smaller --context", .{ session.gib(required), session.gib(available) });
    }
    var s = session.Session.init(gpa, model, engine.kernels, session_options, diag) catch |err| return switch (err) {
        error.ContextTooLarge => .usage,
        error.OutOfMemory => .out_of_memory,
    };
    defer s.deinit(gpa);
    var draft: ?session.Session = null;
    defer if (draft) |*d| d.deinit(gpa);
    if (draft_model) |*m| draft = session.Session.init(gpa, m, engine.kernels, draft_options, diag) catch |err| return switch (err) {
        error.ContextTooLarge => .usage,
        error.OutOfMemory => .out_of_memory,
    };
    return generateWith(session.Session, io, gpa, &s, if (draft) |*d| d else null, options, draft_tokens, lookup_tokens, &vocabulary, prompt.items, diag);
}

/// Generates with sessions of any backend. `draft` proposes at most `draft_tokens` tokens at once, and
/// a repeat in the text at most `lookup_tokens`.
fn generateWith(
    comptime Session: type,
    io: std.Io,
    gpa: std.mem.Allocator,
    s: *Session,
    draft: ?*Session,
    options: args.Generate,
    draft_tokens: u32,
    lookup_tokens: u32,
    vocabulary: *const tokenizer.Tokenizer,
    prompt: []const Token,
    diag: *Diagnostic,
) !args.ExitCode {
    if (prompt.len > s.context) return promptTooLong(prompt.len, s.context, diag);
    const history = gpa.alloc(Token, s.context + 1) catch
        return diag.fail(args.ExitCode.out_of_memory, "there is not enough memory", .{});
    defer gpa.free(history);
    var generator: speculative.GeneratorFor(Session) = .init(s, if (draft) |d| .{
        .session = d,
        .proposals = @min(draft_tokens, s.score_rows - 1),
        .min_probability = @as(f32, @floatFromInt(options.draft_min_probability orelse default_min_probability)) / 100,
    } else null, @min(lookup_tokens, s.score_rows - 1), history);
    const code = try answer(io, &generator, vocabulary, prompt, options.max_tokens);
    if (draft != null) std.debug.print("draft: {d} of {d} proposed tokens accepted\n", .{ generator.accepted, generator.proposed });
    if (generator.repeats_proposed > 0) std.debug.print("repeats: {d} of {d} proposed tokens accepted\n", .{ generator.repeats_accepted, generator.repeats_proposed });
    return code;
}

fn promptTooLong(tokens: usize, context: usize, diag: *Diagnostic) args.ExitCode {
    return diag.fail(args.ExitCode.out_of_memory, "the prompt has {d} tokens, which do not fit in the context of {d}", .{ tokens, context });
}

/// Processes the prompt, prints what follows it, and then the speed.
fn answer(
    io: std.Io,
    generator: anytype,
    vocabulary: *const tokenizer.Tokenizer,
    prompt: []const Token,
    max_tokens: ?u32,
) !args.ExitCode {
    // Nothing below this line allocates memory, except inside MLX.
    var buffer: [4096]u8 = undefined;
    var file_writer = std.Io.File.stdout().writer(io, &buffer);
    const out = &file_writer.interface;

    catchInterrupt();
    const start = std.Io.Clock.awake.now(io);
    var prompt_time: std.Io.Duration = .zero;
    var count: u32 = 0;
    const reason = generate(io, generator, vocabulary, prompt, max_tokens, out, start, &prompt_time, &count) catch |err| switch (err) {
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
    generator: anytype,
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

    const first = try generator.start(prompt);
    prompt_time.* = start.untilNow(io, .awake);
    var tokens: []const Token = &.{first};
    while (true) {
        for (tokens) |token| {
            if (vocabulary.isEnd(token)) return .end;
            try stream.write(vocabulary.printable(token), out);
            count.* += 1;
            if (count.* == max_tokens) return .limit;
        }
        try out.flush();
        if (generator.isFull()) return .context;
        tokens = try generator.next();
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
