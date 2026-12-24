//! Command-line options, as defined in specs/001-qwen3-cpu-inference/contracts/cli.md.

const std = @import("std");
const CacheFormat = @import("../session.zig").CacheFormat;
const Diagnostic = @import("../Diagnostic.zig");

pub const ExitCode = enum(u8) {
    success = 0,
    mismatch = 1,
    usage = 2,
    bad_model = 3,
    out_of_memory = 4,
    failure = 5,
    skipped = 77,
    interrupted = 130,
};

pub const Command = union(enum) {
    help,
    version,
    generate: Generate,
    chat: Chat,
    serve: Serve,
    score: Score,
    bench: Bench,
    verify: Verify,
};

/// Links an option's names to the struct field that stores its value.
const Option = struct {
    short: ?[]const u8 = null,
    long: []const u8,
    field: []const u8,
    /// Smallest and largest accepted value of a number.
    min: u32 = 1,
    max: u32 = 1 << 24,
};

const max_threads = 1024;

const common_options = [_]Option{
    .{ .short = "-m", .long = "--model", .field = "model" },
    .{ .short = "-t", .long = "--threads", .field = "threads", .max = max_threads },
    .{ .short = "-tb", .long = "--threads-batch", .field = "threads_batch", .max = max_threads },
    .{ .long = "--scalar", .field = "scalar" },
    .{ .long = "--backend", .field = "backend" },
    .{ .long = "--mlx-precision", .field = "mlx_precision" },
    .{ .long = "--cache-type", .field = "cache_type" },
};

pub const Backend = enum { cpu, mlx };

/// The type of the numbers between the weights; see `mlx/backend.zig`.
pub const MlxPrecision = enum { f16, f32 };

/// Refuses options that would have no effect, for all commands.
fn checkBackend(options: anytype, diag: *Diagnostic) error{Usage}!void {
    switch (options.backend) {
        .cpu => if (options.mlx_precision != null)
            return diag.fail(error.Usage, "--mlx-precision requires --backend mlx", .{}),
        .mlx => if (options.scalar or options.threads != null or options.threads_batch != null or options.cache_type != null)
            return diag.fail(error.Usage, "--scalar, --threads, --threads-batch and --cache-type have no effect with --backend mlx", .{}),
    }
}

pub const Generate = struct {
    model: []const u8 = "",
    threads: ?u32 = null,
    threads_batch: ?u32 = null,
    scalar: bool = false,
    backend: Backend = .cpu,
    mlx_precision: ?MlxPrecision = null,
    cache_type: ?CacheFormat = null,
    prompt: ?[]const u8 = null,
    /// "-" means standard input.
    file: ?[]const u8 = null,
    chat: bool = false,
    system: ?[]const u8 = null,
    max_tokens: ?u32 = null,
    context: ?u32 = null,
    draft_model: ?[]const u8 = null,
    draft_tokens: ?u32 = null,
    /// In percent.
    draft_min_probability: ?u32 = null,
    lookup_tokens: ?u32 = null,
    /// 0 always takes the best token.
    temperature: f32 = 0,
    top_k: u32 = 40,
    top_p: f32 = 0.95,
    min_p: f32 = 0.05,
    seed: ?u32 = null,
    stop: ?[]const u8 = null,
    /// The file that keeps the conversation.
    session: ?[]const u8 = null,

    const options = answer_options ++ [_]Option{
        .{ .short = "-p", .long = "--prompt", .field = "prompt" },
        .{ .short = "-f", .long = "--file", .field = "file" },
        .{ .long = "--chat", .field = "chat" },
        .{ .long = "--system", .field = "system" },
        .{ .long = "--session", .field = "session" },
    };

    /// What `chat` and `serve` have too.
    const answer_options = common_options ++ [_]Option{
        .{ .short = "-n", .long = "--max-tokens", .field = "max_tokens" },
        .{ .short = "-c", .long = "--context", .field = "context" },
        .{ .long = "--draft-model", .field = "draft_model" },
        .{ .long = "--draft-tokens", .field = "draft_tokens", .max = 32 },
        .{ .long = "--draft-min-probability", .field = "draft_min_probability", .min = 0, .max = 100 },
        .{ .long = "--lookup-tokens", .field = "lookup_tokens", .min = 0, .max = 32 },
        .{ .long = "--temperature", .field = "temperature", .max = 10 },
        .{ .long = "--top-k", .field = "top_k", .min = 0 },
        .{ .long = "--top-p", .field = "top_p", .max = 1 },
        .{ .long = "--min-p", .field = "min_p", .max = 1 },
        .{ .long = "--seed", .field = "seed", .min = 0, .max = std.math.maxInt(u32) },
        .{ .long = "--stop", .field = "stop" },
    };

    fn check(g: Generate, diag: *Diagnostic) error{Usage}!void {
        if (g.prompt == null and g.file == null)
            return diag.fail(error.Usage, "a prompt is required: use --prompt or --file", .{});
        if (g.prompt != null and g.file != null)
            return diag.fail(error.Usage, "--prompt and --file cannot be used together", .{});
        if (g.system != null and !g.chat)
            return diag.fail(error.Usage, "--system requires --chat", .{});
        try g.checkAnswer(diag);
    }

    fn checkAnswer(g: Generate, diag: *Diagnostic) error{Usage}!void {
        if (g.stop) |stop| if (stop.len == 0)
            return diag.fail(error.Usage, "--stop is empty", .{});
        if (g.session != null and g.backend == .mlx)
            return diag.fail(error.Usage, "--session does not work with --backend mlx", .{});
        if (g.draft_model == null and (g.draft_tokens != null or g.draft_min_probability != null))
            return diag.fail(error.Usage, "--draft-tokens and --draft-min-probability require --draft-model", .{});
    }
};

/// A conversation in the terminal.
pub const Chat = struct {
    generate: Generate = .{ .chat = true },

    const options = Generate.answer_options ++ [_]Option{
        .{ .long = "--system", .field = "system" },
        .{ .long = "--session", .field = "session" },
    };

    fn check(c: Chat, diag: *Diagnostic) error{Usage}!void {
        return c.generate.checkAnswer(diag);
    }
};

pub const Serve = struct {
    generate: Generate = .{ .chat = true },
    host: []const u8 = "127.0.0.1",
    port: u32 = 8080,
    /// Conversations that stay in memory.
    slots: u32 = 1,

    const options = Generate.answer_options ++ [_]Option{
        .{ .long = "--host", .field = "host" },
        .{ .long = "--port", .field = "port", .min = 0, .max = 65535 },
        .{ .long = "--slots", .field = "slots", .max = 64 },
    };

    fn check(s: Serve, diag: *Diagnostic) error{Usage}!void {
        return s.generate.checkAnswer(diag);
    }
};

/// How well a model predicts a text.
pub const Score = struct {
    model: []const u8 = "",
    threads: ?u32 = null,
    threads_batch: ?u32 = null,
    scalar: bool = false,
    backend: Backend = .cpu,
    mlx_precision: ?MlxPrecision = null,
    cache_type: ?CacheFormat = null,
    file: ?[]const u8 = null,

    const options = common_options ++ [_]Option{
        .{ .short = "-f", .long = "--file", .field = "file" },
    };

    fn check(s: Score, diag: *Diagnostic) error{Usage}!void {
        if (s.file == null) return diag.fail(error.Usage, "--file is required", .{});
        if (s.backend == .mlx) return diag.fail(error.Usage, "score does not work with --backend mlx", .{});
    }
};

pub const Bench = struct {
    model: []const u8 = "",
    threads: ?u32 = null,
    threads_batch: ?u32 = null,
    scalar: bool = false,
    backend: Backend = .cpu,
    mlx_precision: ?MlxPrecision = null,
    cache_type: ?CacheFormat = null,
    prompt_tokens: u32 = 512,
    gen_tokens: u32 = 128,
    repetitions: u32 = 5,
    /// The tokens that are taken to be in the context before each test.
    depth: u32 = 0,
    json: bool = false,

    const options = common_options ++ [_]Option{
        .{ .long = "--depth", .field = "depth", .min = 0 },
        .{ .long = "--prompt-tokens", .field = "prompt_tokens", .min = 0 },
        .{ .long = "--gen-tokens", .field = "gen_tokens", .min = 0 },
        .{ .short = "-r", .long = "--repetitions", .field = "repetitions", .max = 10_000 },
        .{ .long = "--json", .field = "json" },
    };

    fn check(b: Bench, diag: *Diagnostic) error{Usage}!void {
        if (b.prompt_tokens == 0 and b.gen_tokens == 0)
            return diag.fail(error.Usage, "--prompt-tokens and --gen-tokens are both 0", .{});
    }
};

pub const Verify = struct {
    model: []const u8 = "",
    threads: ?u32 = null,
    threads_batch: ?u32 = null,
    scalar: bool = false,
    backend: Backend = .cpu,
    mlx_precision: ?MlxPrecision = null,
    cache_type: ?CacheFormat = null,
    reference: ?[]const u8 = null,
    /// Comma-separated prompt ids.
    only: ?[]const u8 = null,

    const options = common_options ++ [_]Option{
        .{ .long = "--reference", .field = "reference" },
        .{ .long = "--only", .field = "only" },
    };

    fn check(v: Verify, diag: *Diagnostic) error{Usage}!void {
        if (v.reference == null) return diag.fail(error.Usage, "--reference is required", .{});
    }
};

/// Parses the arguments that follow the program name. The result refers to `args`.
pub fn parse(args: []const []const u8, diag: *Diagnostic) error{Usage}!Command {
    if (args.len == 0) return diag.fail(error.Usage, "a command is required", .{});
    const command = args[0];
    const rest = args[1..];
    for ([_][]const u8{ "--help", "-h" }) |help| {
        if (std.mem.eql(u8, command, help)) return .help;
        // Do not mistake an option's value for a request for help.
        if (rest.len > 0 and std.mem.eql(u8, rest[0], help)) return .help;
    }
    if (std.mem.eql(u8, command, "--version")) return .version;
    if (std.mem.eql(u8, command, "generate"))
        return .{ .generate = try parseOptions(Generate, rest, diag) };
    if (std.mem.eql(u8, command, "chat"))
        return .{ .chat = try parseOptions(Chat, rest, diag) };
    if (std.mem.eql(u8, command, "serve"))
        return .{ .serve = try parseOptions(Serve, rest, diag) };
    if (std.mem.eql(u8, command, "score"))
        return .{ .score = try parseOptions(Score, rest, diag) };
    if (std.mem.eql(u8, command, "bench"))
        return .{ .bench = try parseOptions(Bench, rest, diag) };
    if (std.mem.eql(u8, command, "verify"))
        return .{ .verify = try parseOptions(Verify, rest, diag) };
    return diag.fail(error.Usage, "unknown command {f}", .{Diagnostic.quoted(command)});
}

fn parseOptions(comptime T: type, args: []const []const u8, diag: *Diagnostic) error{Usage}!T {
    var result: T = .{};
    var seen: [T.options.len]bool = @splat(false);

    var i: usize = 0;
    next_arg: while (i < args.len) : (i += 1) {
        const arg = args[i];
        inline for (T.options, 0..) |option, index| {
            const matches = std.mem.eql(u8, arg, option.long) or
                (option.short != null and std.mem.eql(u8, arg, option.short.?));
            if (matches) {
                if (seen[index])
                    return diag.fail(error.Usage, "{s} is given more than once", .{option.long});
                seen[index] = true;

                const own = comptime @hasField(T, option.field);
                const target = if (own) &@field(result, option.field) else &@field(result.generate, option.field);
                const Field = @TypeOf(target.*);
                if (Field == bool) {
                    target.* = true;
                } else {
                    i += 1;
                    if (i == args.len)
                        return diag.fail(error.Usage, "{s} needs a value", .{option.long});
                    target.* = switch (Field) {
                        []const u8, ?[]const u8 => args[i],
                        u32, ?u32 => try parseNumber(option, args[i], diag),
                        f32 => try parseFraction(option, args[i], diag),
                        Backend => try parseName(Backend, option, args[i], diag),
                        ?CacheFormat => try parseName(CacheFormat, option, args[i], diag),
                        ?MlxPrecision => try parseName(MlxPrecision, option, args[i], diag),
                        else => comptime unreachable,
                    };
                }
                continue :next_arg;
            }
        }
        return diag.fail(error.Usage, "unknown option {f}", .{Diagnostic.quoted(arg)});
    }

    const shared = if (@hasField(T, "model")) result else result.generate;
    if (shared.model.len == 0) return diag.fail(error.Usage, "--model is required", .{});
    try checkBackend(shared, diag);
    try result.check(diag);
    return result;
}

fn parseName(comptime T: type, comptime option: Option, text: []const u8, diag: *Diagnostic) error{Usage}!T {
    return std.meta.stringToEnum(T, text) orelse {
        const names = comptime std.meta.fieldNames(T);
        comptime std.debug.assert(names.len == 2);
        return diag.fail(error.Usage, "{s} must be {s} or {s}, not {f}", .{ option.long, names[0], names[1], Diagnostic.quoted(text) });
    };
}

fn parseFraction(comptime option: Option, text: []const u8, diag: *Diagnostic) error{Usage}!f32 {
    const value = std.fmt.parseFloat(f32, text) catch std.math.nan(f32);
    if (value >= 0 and value <= option.max) return value;
    return diag.fail(error.Usage, "{s} must be a number from 0 to {d}, not {f}", .{ option.long, option.max, Diagnostic.quoted(text) });
}

fn parseNumber(comptime option: Option, text: []const u8, diag: *Diagnostic) error{Usage}!u32 {
    const value = std.fmt.parseInt(u32, text, 10) catch null;
    if (value) |v| if (v >= option.min and v <= option.max) return v;
    return diag.fail(error.Usage, "{s} must be a whole number from {d} to {d}, not {f}", .{
        option.long, option.min, option.max, Diagnostic.quoted(text),
    });
}

fn expectUsageError(expected: []const u8, args: []const []const u8) !void {
    var diag: Diagnostic = .{};
    try std.testing.expectError(error.Usage, parse(args, &diag));
    try std.testing.expectEqualStrings(expected, diag.message());
}

test "all options of generate" {
    var diag: Diagnostic = .{};
    const g = (try parse(&.{
        "generate", "-m", "x.gguf", "-p", "hi", "--chat", "--system", "be brief",
        "-n",       "5",  "-c",     "99", "-t", "3",      "-tb",      "4",
        "--scalar",
    }, &diag)).generate;
    try std.testing.expectEqualDeep(Generate{
        .model = "x.gguf",
        .threads = 3,
        .threads_batch = 4,
        .scalar = true,
        .prompt = "hi",
        .chat = true,
        .system = "be brief",
        .max_tokens = 5,
        .context = 99,
    }, g);
}

test "options of chat, serve and score" {
    var diag: Diagnostic = .{};
    const c = (try parse(&.{ "chat", "-m", "x", "--temperature", "0.7", "--top-p", "1", "--session", "f" }, &diag)).chat;
    try std.testing.expectEqualDeep(Generate{ .model = "x", .chat = true, .temperature = 0.7, .top_p = 1, .session = "f" }, c.generate);
    const s = (try parse(&.{ "serve", "-m", "x", "--port", "0", "--slots", "3", "-c", "99" }, &diag)).serve;
    try std.testing.expectEqualDeep(Serve{ .generate = .{ .model = "x", .chat = true, .context = 99 }, .port = 0, .slots = 3 }, s);
    try expectUsageError("--model is required", &.{"serve"});
    try expectUsageError("--file is required", &.{ "score", "-m", "x" });
    try expectUsageError("unknown option '-p'", &.{ "chat", "-m", "x", "-p", "a" });
    for ([_][]const u8{ "-1", "11", "nan", "inf", "", "x" }) |bad|
        try std.testing.expectError(error.Usage, parse(&.{ "chat", "-m", "x", "--temperature", bad }, &diag));
}

test "defaults of bench, and zero to skip a test" {
    var diag: Diagnostic = .{};
    const b = (try parse(&.{ "bench", "--model", "x", "--gen-tokens", "0" }, &diag)).bench;
    try std.testing.expectEqualDeep(Bench{ .model = "x", .gen_tokens = 0 }, b);
}

test "help, version and values that look like options" {
    var diag: Diagnostic = .{};
    try std.testing.expectEqual(.help, try parse(&.{"--help"}, &diag));
    try std.testing.expectEqual(.help, try parse(&.{ "bench", "-h" }, &diag));
    try std.testing.expectEqual(.version, try parse(&.{"--version"}, &diag));
    const g = (try parse(&.{ "generate", "-m", "x", "-p", "--help" }, &diag)).generate;
    try std.testing.expectEqualStrings("--help", g.prompt.?);
}

test "wrong use is explained" {
    try expectUsageError("a command is required", &.{});
    try expectUsageError("unknown command 'talk'", &.{"talk"});
    try expectUsageError("unknown option '-x'", &.{ "bench", "-x" });
    // Missing
    try expectUsageError("--model is required", &.{"bench"});
    try expectUsageError("--model needs a value", &.{ "bench", "-m" });
    try expectUsageError("--reference is required", &.{ "verify", "-m", "x" });
    try expectUsageError(
        "a prompt is required: use --prompt or --file",
        &.{ "generate", "-m", "x" },
    );
    // Repeated
    try expectUsageError(
        "--model is given more than once",
        &.{ "bench", "-m", "x", "--model", "y" },
    );
    // Conflicting
    try expectUsageError(
        "--prompt and --file cannot be used together",
        &.{ "generate", "-m", "x", "-p", "a", "-f", "b" },
    );
    try expectUsageError(
        "--system requires --chat",
        &.{ "generate", "-m", "x", "-p", "a", "--system", "b" },
    );
    try expectUsageError(
        "--draft-tokens and --draft-min-probability require --draft-model",
        &.{ "generate", "-m", "x", "-p", "a", "--draft-tokens", "4" },
    );
    try expectUsageError(
        "--prompt-tokens and --gen-tokens are both 0",
        &.{ "bench", "-m", "x", "--prompt-tokens", "0", "--gen-tokens", "0" },
    );
    try expectUsageError(
        "--mlx-precision requires --backend mlx",
        &.{ "bench", "-m", "x", "--mlx-precision", "f32" },
    );
    try expectUsageError(
        "--scalar, --threads, --threads-batch and --cache-type have no effect with --backend mlx",
        &.{ "bench", "-m", "x", "--backend", "mlx", "-t", "4" },
    );
    try expectUsageError("--backend must be cpu or mlx, not 'gpu'", &.{ "bench", "-m", "x", "--backend", "gpu" });
    // Out of range
    for ([_][]const u8{ "0", "1025", "-1", "two", "", "99999999999" }) |bad| {
        var diag: Diagnostic = .{};
        try std.testing.expectError(error.Usage, parse(&.{ "bench", "-m", "x", "-t", bad }, &diag));
        try std.testing.expect(std.mem.startsWith(u8, diag.message(), "--threads must be a whole"));
    }
}
