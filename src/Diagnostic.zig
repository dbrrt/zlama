//! Holds a readable description of the most recent failure, next to the Zig error that carries
//! its kind. The text lives in a fixed buffer, so reporting a failure never allocates.

const std = @import("std");
const Diagnostic = @This();

buffer: [512]u8 = undefined,
len: usize = 0,

pub fn message(d: *const Diagnostic) []const u8 {
    return d.buffer[0..d.len];
}

/// Records the message and returns `err`, for use as `return diag.fail(error.X, "...", .{})`.
pub fn fail(d: *Diagnostic, err: anytype, comptime fmt: []const u8, values: anytype) @TypeOf(err) {
    var writer: std.Io.Writer = .fixed(&d.buffer);
    // A message that does not fit is cut off.
    writer.print(fmt, values) catch {};
    d.len = writer.end;
    return err;
}

/// Formats bytes from an untrusted file so that they cannot send control codes to a terminal.
pub fn quoted(bytes: []const u8) std.fmt.Alt(Quoted, Quoted.format) {
    return .{ .data = .{ .bytes = bytes } };
}

const Quoted = struct {
    bytes: []const u8,

    fn format(q: Quoted, w: *std.Io.Writer) std.Io.Writer.Error!void {
        const max = 80;
        try w.writeByte('\'');
        for (q.bytes[0..@min(q.bytes.len, max)]) |c| {
            if (std.ascii.isPrint(c)) try w.writeByte(c) else try w.print("\\x{x:0>2}", .{c});
        }
        try w.writeAll(if (q.bytes.len > max) "...'" else "'");
    }
};

test "messages are recorded, escaped and cut off" {
    var d: Diagnostic = .{};
    const err = d.fail(error.Example, "bad name {f}", .{quoted("a\x1b[31m")});
    try std.testing.expectEqual(error.Example, err);
    try std.testing.expectEqualStrings("bad name 'a\\x1b[31m'", d.message());

    d.fail(error.Example, "{s}", .{"x" ** 1000}) catch {};
    try std.testing.expectEqual(d.buffer.len, d.message().len);
}
