//! The chat formats of Qwen3 and Mistral 3.
//!
//! Only the markers added here become control tokens. Text in the messages that looks like one stays
//! ordinary text, so a message cannot change who appears to be speaking.

const std = @import("std");
const Architecture = @import("model.zig").Architecture;
const Tokenizer = @import("tokenizer.zig").Tokenizer;
const Token = @import("tokenizer.zig").Token;
const Diagnostic = @import("Diagnostic.zig");

pub const Role = enum { system, user, assistant };

pub const Message = struct {
    role: Role,
    content: []const u8,
};

pub const Error = error{ UnsupportedModel, OutOfMemory };

/// Appends the tokens of a conversation that waits for the assistant's answer. The start token, if
/// the model has one, is not included.
pub fn encode(
    gpa: std.mem.Allocator,
    architecture: Architecture,
    tokenizer: *const Tokenizer,
    messages: []const Message,
    out: *std.ArrayList(Token),
    diag: *Diagnostic,
) Error!void {
    const w: Writer = .{ .gpa = gpa, .architecture = architecture, .tokenizer = tokenizer, .out = out, .diag = diag };
    for (messages) |m| try w.message(m);
    try w.openAnswer();
}

/// Appends the parts of a conversation to `out`.
pub const Writer = struct {
    gpa: std.mem.Allocator,
    architecture: Architecture,
    tokenizer: *const Tokenizer,
    out: *std.ArrayList(Token),
    diag: *Diagnostic,

    pub fn message(w: Writer, m: Message) Error!void {
        switch (w.architecture) {
            .qwen3 => {
                try w.marker("<|im_start|>");
                try w.text(switch (m.role) {
                    inline else => |role| @tagName(role) ++ "\n",
                }, m.content);
                try w.closeAnswer();
            },
            // The template in Mistral's files adds a long default system message with today's date. It
            // is left out here, so that the result depends only on what the user gives.
            .mistral3 => switch (m.role) {
                .system => {
                    try w.marker("[SYSTEM_PROMPT]");
                    try w.text("", m.content);
                    try w.marker("[/SYSTEM_PROMPT]");
                },
                .user => {
                    try w.marker("[INST]");
                    try w.text("", m.content);
                    try w.marker("[/INST]");
                },
                .assistant => {
                    try w.text("", m.content);
                    try w.closeAnswer();
                },
            },
        }
    }

    /// How every question begins.
    pub fn beginQuestion(w: Writer) Error!void {
        switch (w.architecture) {
            .qwen3 => {
                try w.marker("<|im_start|>");
                try w.text("user", "");
            },
            .mistral3 => try w.marker("[INST]"),
        }
    }

    /// What comes before an answer that the model writes.
    pub fn openAnswer(w: Writer) Error!void {
        if (w.architecture != .qwen3) return;
        try w.marker("<|im_start|>");
        try w.text("assistant\n", "");
    }

    /// What follows an answer when the conversation goes on.
    pub fn closeAnswer(w: Writer) Error!void {
        switch (w.architecture) {
            .qwen3 => {
                try w.marker("<|im_end|>");
                try w.text("\n", "");
            },
            .mistral3 => try w.marker("</s>"),
        }
    }

    fn marker(w: Writer, name: []const u8) Error!void {
        const token = w.tokenizer.control(name) orelse
            return w.diag.fail(error.UnsupportedModel, "the model does not have the chat marker '{s}'", .{name});
        try w.out.append(w.gpa, token);
    }

    /// The role and the content are split together, because newlines at the start of the content
    /// join the one after the role.
    fn text(w: Writer, role: []const u8, content: []const u8) Error!void {
        const joined = try std.mem.concat(w.gpa, u8, &.{ role, content });
        defer w.gpa.free(joined);
        try w.tokenizer.encode(w.gpa, joined, .ignore, w.out);
    }
};

/// A conversation as tokens. Keeping these, and not the text, means that the next turn begins with exactly
/// the tokens that are already in the cache.
pub const Conversation = struct {
    tokens: std.ArrayList(Token) = .empty,
    /// Where each turn begins, a question and its answer. What comes before the first is always kept.
    turns: std.ArrayList(usize) = .empty,

    pub fn deinit(c: *Conversation, gpa: std.mem.Allocator) void {
        c.tokens.deinit(gpa);
        c.turns.deinit(gpa);
        c.* = undefined;
    }

    /// Finds the turns of `tokens`, which holds nothing else yet. `question` is how each question begins.
    /// It has a control token, which the text of a message cannot contain.
    pub fn findTurns(c: *Conversation, gpa: std.mem.Allocator, question: []const Token) error{OutOfMemory}!void {
        std.debug.assert(c.turns.items.len == 0);
        var at: usize = 0;
        while (std.mem.indexOfPos(Token, c.tokens.items, at, question)) |found| : (at = found + 1) {
            try c.turns.append(gpa, found);
        }
    }

    /// Everything that is added from now on belongs to a new turn.
    pub fn beginTurn(c: *Conversation, gpa: std.mem.Allocator) error{OutOfMemory}!void {
        try c.turns.append(gpa, c.tokens.items.len);
    }

    /// If there are more than `limit` tokens, forgets the oldest turns until at most `target` are left.
    /// Forgetting several at once saves time, because the rest must be processed again each time. The
    /// last turn is always kept. Returns the number of forgotten turns.
    pub fn fit(c: *Conversation, limit: usize, target: usize) usize {
        if (c.tokens.items.len <= limit) return 0;
        const turns = c.turns.items;
        if (turns.len < 2) return 0;
        var dropped: usize = 1;
        while (dropped + 1 < turns.len and c.tokens.items.len - (turns[dropped] - turns[0]) > target) dropped += 1;
        const size = turns[dropped] - turns[0];
        c.tokens.replaceRangeAssumeCapacity(turns[0], size, &.{});
        for (0..turns.len - dropped) |i| turns[i] = turns[i + dropped] - size;
        c.turns.shrinkRetainingCapacity(turns.len - dropped);
        return dropped;
    }
};

test "the oldest turns are forgotten" {
    const gpa = std.testing.allocator;
    var c: Conversation = .{};
    defer c.deinit(gpa);
    try c.tokens.appendSlice(gpa, &.{ 1, 2 });
    for (1..5) |turn| {
        try c.beginTurn(gpa);
        try c.tokens.appendNTimes(gpa, @intCast(turn * 10), 5);
    }
    try std.testing.expectEqual(0, c.fit(22, 0));
    var again: Conversation = .{};
    defer again.deinit(gpa);
    try again.tokens.appendSlice(gpa, &.{ 1, 9, 2, 9, 3, 4, 9, 2 });
    try again.findTurns(gpa, &.{ 9, 2 });
    try std.testing.expectEqualSlices(usize, &.{ 1, 6 }, again.turns.items);
    try std.testing.expectEqual(2, c.fit(21, 12));
    try std.testing.expectEqualSlices(Token, &.{ 1, 2, 30, 30, 30, 30, 30, 40, 40, 40, 40, 40 }, c.tokens.items);
    try std.testing.expectEqualSlices(usize, &.{ 2, 7 }, c.turns.items);
    // The last turn stays, even if it is too long.
    try std.testing.expectEqual(1, c.fit(3, 0));
    try std.testing.expectEqual(0, c.fit(3, 0));
    try std.testing.expectEqualSlices(Token, &.{ 1, 2, 40, 40, 40, 40, 40 }, c.tokens.items);
}
