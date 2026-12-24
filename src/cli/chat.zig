//! The `chat` command: a conversation in the terminal, one line for each question.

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

const max_line = 1 << 20;

pub fn run(io: std.Io, gpa: std.mem.Allocator, options: args.Chat, model: *Model, diag: *Diagnostic) !args.ExitCode {
    var vocabulary: tokenizer.Tokenizer = try .init(gpa, &model.file, diag);
    defer vocabulary.deinit();
    return setup.withGenerators(io, gpa, options.generate, 1, &answer.Interrupt.flag, model, diag, Command{
        .io = io,
        .gpa = gpa,
        .options = options.generate,
        .vocabulary = &vocabulary,
        .model = model,
        .diag = diag,
    }, Command.use);
}

const Command = struct {
    io: std.Io,
    gpa: std.mem.Allocator,
    options: args.Generate,
    vocabulary: *const tokenizer.Tokenizer,
    model: *const Model,
    diag: *Diagnostic,

    fn use(c: Command, generators: anytype) !args.ExitCode {
        const generator = &generators[0];
        const s = generator.target;
        const keeps = @TypeOf(s.*) == Session;
        var talk: chat.Conversation = .{};
        defer talk.deinit(c.gpa);
        const w = c.writer(&talk.tokens);

        if (keeps) if (c.options.session) |path| {
            const count = saved.load(c.io, path, s, generator.history, c.diag) catch return .failure;
            generator.restore(count);
            try talk.tokens.appendSlice(c.gpa, generator.history[0..count]);
            var question: std.ArrayList(Token) = .empty;
            defer question.deinit(c.gpa);
            try c.writer(&question).beginQuestion();
            try talk.findTurns(c.gpa, question.items);
            if (count > 0) std.debug.print("continuing a conversation of {d} questions\n", .{talk.turns.items.len});
        };
        if (talk.tokens.items.len == 0) try c.begin(&talk);

        var out_buffer: [4096]u8 = undefined;
        var file_writer = std.Io.File.stdout().writer(c.io, &out_buffer);
        const stops: []const []const u8 = if (c.options.stop) |*stop| stop[0..1] else &.{};
        const longest = c.vocabulary.longest();
        const in_buffer = try c.gpa.alloc(u8, max_line);
        defer c.gpa.free(in_buffer);
        var reader = std.Io.File.stdin().readerStreaming(c.io, in_buffer);
        std.debug.print("/clear begins again, /exit or Ctrl-D ends, and Ctrl-C stops an answer.\n", .{});

        while (true) {
            std.debug.print("\n> ", .{});
            const raw = reader.interface.takeDelimiter('\n') catch |err| switch (err) {
                error.StreamTooLong => return c.diag.fail(args.ExitCode.usage, "a line is longer than {d} bytes", .{max_line}),
                error.ReadFailed => return c.diag.fail(args.ExitCode.failure, "cannot read from standard input", .{}),
            } orelse break;
            const line = std.mem.trim(u8, raw, " \t\r");
            if (line.len == 0) continue;
            if (std.mem.eql(u8, line, "/exit")) break;
            if (std.mem.eql(u8, line, "/clear")) {
                talk.tokens.clearRetainingCapacity();
                talk.turns.clearRetainingCapacity();
                try c.begin(&talk);
                continue;
            }
            const before = talk.tokens.items.len;
            try talk.beginTurn(c.gpa);
            try w.message(.{ .role = .user, .content = line });
            try w.openAnswer();
            // Leave room for an answer.
            const forgotten = talk.fit(s.context - s.context / 4, s.context / 2);
            if (forgotten > 0) std.debug.print("(the context is full: the {d} oldest questions are forgotten)\n", .{forgotten});
            if (talk.tokens.items.len > s.context - s.context / 4) {
                std.debug.print("this question is too long for the context of {d} tokens\n", .{s.context});
                // Forgetting has kept only this turn.
                talk.tokens.shrinkRetainingCapacity(if (forgotten > 0) talk.turns.items[0] else before);
                _ = talk.turns.pop();
                continue;
            }

            var output = Output.init(c.gpa, &file_writer.interface, stops, longest) catch return setup.noMemory(c.diag);
            defer output.deinit(c.gpa);
            const prompt = talk.tokens.items.len;
            answer.Interrupt.catchNext();
            const a = try answer.run(c.io, generator, c.vocabulary, talk.tokens.items, c.options.max_tokens, &output, &file_writer.interface);
            answer.Interrupt.release();
            try talk.tokens.appendSlice(c.gpa, generator.history[prompt..][0..a.count]);
            try w.closeAnswer();
            std.debug.print("\n[", .{});
            printShort(a);
            std.debug.print("]\n", .{});
        }
        std.debug.print("\n", .{});
        if (keeps) if (c.options.session) |path| {
            _ = talk.fit(s.context, s.context / 2);
            const tokens = talk.tokens.items[0..@min(talk.tokens.items.len, s.context)];
            saved.save(c.io, path, s, tokens, generator.commonWith(tokens), c.diag) catch return .failure;
        };
        return .success;
    }

    fn begin(c: Command, talk: *chat.Conversation) !void {
        if (c.vocabulary.start_token) |token| try talk.tokens.append(c.gpa, token);
        if (c.options.system) |system| try c.writer(&talk.tokens).message(.{ .role = .system, .content = system });
    }

    fn writer(c: Command, out: *std.ArrayList(Token)) chat.Writer {
        return .{ .gpa = c.gpa, .architecture = c.model.settings.architecture, .tokenizer = c.vocabulary, .out = out, .diag = c.diag };
    }

    fn printShort(a: answer.Answer) void {
        const seconds = @as(f64, @floatFromInt(a.total_time.nanoseconds - a.prompt_time.nanoseconds)) / std.time.ns_per_s;
        std.debug.print("{t}, {d} new and {d} known tokens read in {d:.2} s, {d} written", .{
            a.reason, a.prompt_tokens - a.reused, a.reused, @as(f64, @floatFromInt(a.prompt_time.nanoseconds)) / std.time.ns_per_s, a.count,
        });
        if (a.count > 1 and seconds > 0) std.debug.print(" at {d:.1} tokens/s", .{@as(f64, @floatFromInt(a.count - 1)) / seconds});
    }
};
