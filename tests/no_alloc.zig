//! Processing a prompt and generating tokens must not allocate memory (SC-007).

const std = @import("std");
const zlama = @import("zlama");
const builder = @import("gguf_builder.zig");
const tiny = @import("tiny_model.zig");

/// Passes requests on until `locked` is set, and then counts and refuses them.
const LockedAllocator = struct {
    backing: std.mem.Allocator,
    locked: bool = false,
    refused: usize = 0,

    fn allocator(l: *LockedAllocator) std.mem.Allocator {
        return .{ .ptr = l, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }

    fn refuse(ctx: *anyopaque) ?*LockedAllocator {
        const l: *LockedAllocator = @ptrCast(@alignCast(ctx));
        if (!l.locked) return l;
        l.refused += 1;
        return null;
    }

    fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ra: usize) ?[*]u8 {
        const l = refuse(ctx) orelse return null;
        return l.backing.rawAlloc(len, alignment, ra);
    }
    fn resize(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, len: usize, ra: usize) bool {
        const l = refuse(ctx) orelse return false;
        return l.backing.rawResize(memory, alignment, len, ra);
    }
    fn remap(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, len: usize, ra: usize) ?[*]u8 {
        const l = refuse(ctx) orelse return null;
        return l.backing.rawRemap(memory, alignment, len, ra);
    }
    fn free(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ra: usize) void {
        const l = refuse(ctx) orelse return;
        l.backing.rawFree(memory, alignment, ra);
    }
};

/// The size of the process's mappings, in pages. Only Linux tells it. Elsewhere this is always 0, and
/// only the allocator is checked.
fn mappedPages() !usize {
    if (@import("builtin").os.tag != .linux) return 0;
    var buffer: [256]u8 = undefined;
    const text = try std.Io.Dir.cwd().readFile(std.testing.io, "/proc/self/statm", &buffer);
    return std.fmt.parseInt(usize, text[0..std.mem.indexOfScalar(u8, text, ' ').?], 10);
}

test "no allocation after a session is created" {
    var locked: LockedAllocator = .{ .backing = std.testing.allocator };
    const gpa = locked.allocator();
    const bytes = try (builder.File{ .metadata = &tiny.metadata, .tensors = &tiny.tensors, .seed = 1 }).write(gpa);
    defer gpa.free(bytes);
    var diag: zlama.Diagnostic = .{};
    var model: zlama.model.Model = try .load(gpa, bytes, &diag);
    defer model.deinit();
    var s: zlama.session.Session = try .init(gpa, &model, &zlama.kernels.Kernels.scalar, .{ .batch = 5 }, &diag);
    defer s.deinit(gpa);

    // The first call sets up what the measurement itself needs.
    _ = try mappedPages();
    const before = try mappedPages();
    locked.locked = true;
    defer locked.locked = false;

    // A prompt of several batches, then generation until the context is full.
    var scores = try s.process(&.{ 0, 1, 2, 3, 4, 3, 2, 1, 0, 1, 2 });
    while (s.position < s.context) {
        for (scores) |score| try std.testing.expect(std.math.isFinite(score));
        scores = try s.process(&.{zlama.session.greedy(scores)});
    }
    try std.testing.expectEqual(64, s.position);
    try std.testing.expectEqual(0, locked.refused);
    try std.testing.expectEqual(before, try mappedPages());
}
