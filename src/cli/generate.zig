//! The `generate` command, as defined in specs/001-qwen3-cpu-inference/contracts/cli.md.

const std = @import("std");
const answer = @import("answer.zig");
const args = @import("args.zig");
const chat = @import("../chat.zig");
const Diagnostic = @import("../Diagnostic.zig");
const Model = @import("../model.zig").Model;
const Output = @import("../output.zig").Output;
const saved = @import("../saved.zig");
const Session = @import("../session.zig").Session;
const setup = @import("setup.zig");
const tokenizer = @import("../tokenizer.zig");
const Token = tokenizer.Token;

const max_prompt_bytes = 64 << 20;

pub fn run(
    io: std.Io,
    gpa: std.mem.Allocator,
    options: args.Generate,
    model: *Model,
    diag: *Diagnostic,
) !args.ExitCode {
    var vocabulary: tokenizer.Tokenizer = try .init(gpa, &model.file, diag);
    defer vocabulary.deinit();

    const file_text = if (options.file) |path| readText(io, gpa, path) catch |err|
        return diag.fail(args.ExitCode.failure, "cannot read the prompt from {f}: {t}", .{ Diagnostic.quoted(path), err }) else null;
    defer if (file_text) |text| gpa.free(text);
    const text = file_text orelse options.prompt.?;
    if (text.len == 0) return diag.fail(args.ExitCode.usage, "the prompt is empty", .{});

    var prompt: std.ArrayList(Token) = .empty;
    defer prompt.deinit(gpa);
    if (vocabulary.start_token) |token| try prompt.append(gpa, token);
    if (options.chat) {
        const messages = [_]chat.Message{
            .{ .role = .system, .content = options.system orelse "" },
            .{ .role = .user, .content = text },
        };
        try chat.encode(gpa, model.settings.architecture, &vocabulary, messages[@intFromBool(options.system == null)..], &prompt, diag);
    } else {
        try vocabulary.encode(gpa, text, .recognise, &prompt);
    }
    return setup.withGenerators(io, gpa, options, 1, &answer.Interrupt.flag, model, diag, Command{
        .io = io,
        .gpa = gpa,
        .options = options,
        .vocabulary = &vocabulary,
        .prompt = prompt.items,
        .diag = diag,
    }, Command.use);
}

const Command = struct {
    io: std.Io,
    gpa: std.mem.Allocator,
    options: args.Generate,
    vocabulary: *const tokenizer.Tokenizer,
    prompt: []const Token,
    diag: *Diagnostic,

    fn use(c: Command, generators: anytype) !args.ExitCode {
        const generator = &generators[0];
        const s = generator.target;
        if (c.prompt.len > s.context)
            return c.diag.fail(args.ExitCode.out_of_memory, "the prompt has {d} tokens, which do not fit in the context of {d}", .{ c.prompt.len, s.context });
        const keeps = @TypeOf(s.*) == Session;
        if (keeps) if (c.options.session) |path|
            generator.restore(saved.load(c.io, path, s, generator.history, c.diag) catch return .failure);

        var buffer: [4096]u8 = undefined;
        var file_writer = std.Io.File.stdout().writer(c.io, &buffer);
        const stops: []const []const u8 = if (c.options.stop) |*stop| stop[0..1] else &.{};
        var output = Output.init(c.gpa, &file_writer.interface, stops, c.vocabulary.longest()) catch return setup.noMemory(c.diag);
        defer output.deinit(c.gpa);

        answer.Interrupt.catchNext();
        const a = try answer.run(c.io, generator, c.vocabulary, c.prompt, c.options.max_tokens, &output, &file_writer.interface);
        std.debug.print("\n\n", .{});
        a.printSpeed();
        if (c.options.temperature > 0) std.debug.print("seed: {d}\n", .{generator.sampler.?.settings.seed});
        if (generator.draft != null) std.debug.print("draft: {d} of {d} proposed tokens accepted\n", .{ generator.accepted, generator.proposed });
        if (generator.repeats_proposed > 0) std.debug.print("repeats: {d} of {d} proposed tokens accepted\n", .{ generator.repeats_accepted, generator.repeats_proposed });
        if (keeps) if (c.options.session) |path|
            saved.save(c.io, path, s, generator.history[0..s.position], s.position, c.diag) catch return .failure;
        return if (a.reason == .interrupted) .interrupted else .success;
    }
};

/// Reads a whole file, or standard input for "-".
pub fn readText(io: std.Io, gpa: std.mem.Allocator, path: []const u8) ![]u8 {
    if (!std.mem.eql(u8, path, "-"))
        return std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(max_prompt_bytes));
    var buffer: [4096]u8 = undefined;
    var reader = std.Io.File.stdin().reader(io, &buffer);
    return reader.interface.allocRemaining(gpa, .limited(max_prompt_bytes));
}
