//! Generated text on its way out: whole characters only, and nothing from a stop text on.

const std = @import("std");
const TextStream = @import("tokenizer.zig").TextStream;

pub const Output = struct {
    out: *std.Io.Writer,
    /// The text ends before the first of these. None of them is empty.
    stops: []const []const u8,
    characters: TextStream = .{},
    /// Holds the characters of one token.
    raw: []u8,
    /// Text that could be the beginning of a stop text, and then the new text.
    pending: std.ArrayList(u8),
    stopped: bool = false,

    /// `longest` is the length of the longest token. This is the only step that allocates.
    pub fn init(gpa: std.mem.Allocator, out: *std.Io.Writer, stops: []const []const u8, longest: usize) error{OutOfMemory}!Output {
        // An invalid byte becomes a replacement of 3 bytes, and up to 4 bytes can be waiting.
        const raw = try gpa.alloc(u8, 3 * (longest + 4));
        errdefer gpa.free(raw);
        var held: usize = 0;
        for (stops) |stop| held = @max(held, stop.len);
        return .{ .out = out, .stops = stops, .raw = raw, .pending = try .initCapacity(gpa, held + raw.len) };
    }

    pub fn deinit(o: *Output, gpa: std.mem.Allocator) void {
        gpa.free(o.raw);
        o.pending.deinit(gpa);
        o.* = undefined;
    }

    /// Returns whether a stop text has appeared. Nothing may be written after that.
    pub fn write(o: *Output, bytes: []const u8) std.Io.Writer.Error!bool {
        std.debug.assert(!o.stopped);
        var w: std.Io.Writer = .fixed(o.raw);
        o.characters.write(bytes, &w) catch unreachable; // `init` has made it large enough.
        try o.push(w.buffered());
        return o.stopped;
    }

    /// Call after the last write, unless that found a stop text.
    pub fn finish(o: *Output) std.Io.Writer.Error!void {
        if (o.stopped) return;
        var w: std.Io.Writer = .fixed(o.raw);
        o.characters.finish(&w) catch unreachable;
        try o.push(w.buffered());
        try o.out.writeAll(o.pending.items);
        o.pending.clearRetainingCapacity();
    }

    fn push(o: *Output, text: []const u8) std.Io.Writer.Error!void {
        o.pending.appendSliceAssumeCapacity(text);
        const all = o.pending.items;
        var end: ?usize = null;
        for (o.stops) |stop| if (std.mem.indexOf(u8, all, stop)) |at| {
            end = @min(end orelse at, at);
        };
        const ready = end orelse all.len - o.heldBack();
        try o.out.writeAll(all[0..ready]);
        o.stopped = end != null;
        std.mem.copyForwards(u8, all, all[ready..]);
        o.pending.shrinkRetainingCapacity(all.len - ready);
    }

    /// The length of the longest end of the text that a stop text begins with.
    fn heldBack(o: *const Output) usize {
        const all = o.pending.items;
        var longest: usize = 0;
        for (o.stops) |stop| {
            var len = @min(stop.len - 1, all.len);
            while (len > longest) : (len -= 1) {
                if (std.mem.endsWith(u8, all, stop[0..len])) longest = len;
            }
        }
        return longest;
    }
};

test "the text ends before the first stop text, however it is divided" {
    const gpa = std.testing.allocator;
    const text = "a STO b € STOP c END";
    for ([_]struct { []const []const u8, []const u8, bool }{
        .{ &.{}, text, false },
        .{ &.{"STOP"}, "a STO b € ", true },
        .{ &.{ "END", "STOP" }, "a STO b € ", true },
        .{ &.{"END!"}, text, false },
        .{ &.{"€ S"}, "a STO b ", true },
        .{ &.{ "O b", "TO" }, "a S", true },
    }) |case| for (1..9) |size| {
        const stops, const expected, const stopped = case;
        var out: std.Io.Writer.Allocating = .init(gpa);
        defer out.deinit();
        var o: Output = try .init(gpa, &out.writer, stops, size);
        defer o.deinit(gpa);
        var parts = std.mem.window(u8, text, size, size);
        while (parts.next()) |part| if (try o.write(part)) break;
        try o.finish();
        try std.testing.expectEqualStrings(expected, out.written());
        try std.testing.expectEqual(stopped, o.stopped);
    };
}

test "bytes that are not text are replaced" {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    var o: Output = try .init(std.testing.allocator, &out.writer, &.{"x"}, 4);
    defer o.deinit(std.testing.allocator);
    _ = try o.write("\xff\xff\xff\xff");
    _ = try o.write("\xe2\x82");
    try o.finish();
    try std.testing.expectEqualStrings("\u{FFFD}" ** 5, out.written());
}
