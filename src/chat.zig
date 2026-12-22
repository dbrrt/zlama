//! The Qwen3 chat format for one user message.

const std = @import("std");
const Tokenizer = @import("tokenizer.zig").Tokenizer;
const Token = @import("tokenizer.zig").Token;
const Diagnostic = @import("Diagnostic.zig");

pub const Message = struct {
    system: ?[]const u8 = null,
    user: []const u8,
};

/// Appends the tokens of a conversation that waits for the assistant's answer.
///
/// Only the markers added here become control tokens. Text in the messages that looks like one
/// stays ordinary text, so a message cannot change who appears to be speaking.
pub fn encode(
    gpa: std.mem.Allocator,
    tokenizer: *const Tokenizer,
    message: Message,
    out: *std.ArrayList(Token),
    diag: *Diagnostic,
) error{ UnsupportedModel, OutOfMemory }!void {
    const markers: Markers = .{
        .start = tokenizer.control("<|im_start|>") orelse return missing(diag),
        .end = tokenizer.control("<|im_end|>") orelse return missing(diag),
    };
    if (message.system) |system| try turn(gpa, tokenizer, markers, "system\n", system, out);
    try turn(gpa, tokenizer, markers, "user\n", message.user, out);
    try out.append(gpa, markers.start);
    try tokenizer.encode(gpa, "assistant\n", .ignore, out);
}

const Markers = struct { start: Token, end: Token };

fn missing(diag: *Diagnostic) error{UnsupportedModel} {
    return diag.fail(error.UnsupportedModel, "the model does not have the Qwen3 chat markers", .{});
}

fn turn(
    gpa: std.mem.Allocator,
    tokenizer: *const Tokenizer,
    markers: Markers,
    role: []const u8,
    content: []const u8,
    out: *std.ArrayList(Token),
) error{OutOfMemory}!void {
    // The role and the content are split together, because newlines at the start of the content
    // join the one after the role.
    const text = try std.mem.concat(gpa, u8, &.{ role, content });
    defer gpa.free(text);
    try out.append(gpa, markers.start);
    try tokenizer.encode(gpa, text, .ignore, out);
    try out.append(gpa, markers.end);
    try tokenizer.encode(gpa, "\n", .ignore, out);
}
