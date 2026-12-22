//! The chat formats of Qwen3 and Mistral 3 for one user message.

const std = @import("std");
const Architecture = @import("model.zig").Architecture;
const Tokenizer = @import("tokenizer.zig").Tokenizer;
const Token = @import("tokenizer.zig").Token;
const Diagnostic = @import("Diagnostic.zig");

pub const Message = struct {
    system: ?[]const u8 = null,
    user: []const u8,
};

pub const Error = error{ UnsupportedModel, OutOfMemory };

/// Appends the tokens of a conversation that waits for the assistant's answer. The start token, if
/// the model has one, is not included.
///
/// Only the markers added here become control tokens. Text in the messages that looks like one
/// stays ordinary text, so a message cannot change who appears to be speaking.
pub fn encode(
    gpa: std.mem.Allocator,
    architecture: Architecture,
    tokenizer: *const Tokenizer,
    message: Message,
    out: *std.ArrayList(Token),
    diag: *Diagnostic,
) Error!void {
    var w: Writer = .{ .gpa = gpa, .tokenizer = tokenizer, .out = out, .diag = diag };
    switch (architecture) {
        .qwen3 => {
            if (message.system) |system| {
                try w.marker("<|im_start|>");
                try w.text("system\n", system);
                try w.marker("<|im_end|>");
                try w.text("\n", "");
            }
            try w.marker("<|im_start|>");
            try w.text("user\n", message.user);
            try w.marker("<|im_end|>");
            try w.text("\n", "");
            try w.marker("<|im_start|>");
            try w.text("assistant\n", "");
        },
        // The template in Mistral's files adds a long default system message with today's date. It
        // is left out here, so that the result depends only on what the user gives.
        .mistral3 => {
            if (message.system) |system| {
                try w.marker("[SYSTEM_PROMPT]");
                try w.text("", system);
                try w.marker("[/SYSTEM_PROMPT]");
            }
            try w.marker("[INST]");
            try w.text("", message.user);
            try w.marker("[/INST]");
        },
    }
}

const Writer = struct {
    gpa: std.mem.Allocator,
    tokenizer: *const Tokenizer,
    out: *std.ArrayList(Token),
    diag: *Diagnostic,

    fn marker(w: *Writer, name: []const u8) Error!void {
        const token = w.tokenizer.control(name) orelse
            return w.diag.fail(error.UnsupportedModel, "the model does not have the chat marker '{s}'", .{name});
        try w.out.append(w.gpa, token);
    }

    /// The role and the content are split together, because newlines at the start of the content
    /// join the one after the role.
    fn text(w: *Writer, role: []const u8, content: []const u8) Error!void {
        const joined = try std.mem.concat(w.gpa, u8, &.{ role, content });
        defer w.gpa.free(joined);
        try w.tokenizer.encode(w.gpa, joined, .ignore, w.out);
    }
};
