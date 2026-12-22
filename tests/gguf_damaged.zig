//! Damaged files must be rejected with an explanation, and must never crash the parser (SC-008).

const std = @import("std");
const zlama = @import("zlama");
const builder = @import("gguf_builder.zig");
const Gguf = zlama.gguf.Gguf;
const gpa = std.testing.allocator;

const valid: builder.File = .{
    .metadata = &.{
        .{ .key = "a.number", .value = .{ .u32 = 7 } },
        .{ .key = "a.string", .value = .{ .string = "hello" } },
        .{ .key = "a.list", .value = .{ .strings = &.{ "one", "", "three" } } },
    },
    .tensors = &.{
        .{ .name = "first", .dims = &.{ 4, 3 }, .size = 48 },
        .{ .name = "second", .dims = &.{ 256, 2 }, .format = 12, .size = 288 },
    },
};

test "a valid file" {
    const bytes = try valid.write(gpa);
    defer gpa.free(bytes);
    var diag: zlama.Diagnostic = .{};
    var file: Gguf = try .parse(gpa, bytes, &diag);
    defer file.deinit();

    try std.testing.expectEqual(7, file.metadata.get("a.number").?.int);
    try std.testing.expectEqualStrings("hello", file.metadata.get("a.string").?.string);
    var strings = file.metadata.get("a.list").?.array.strings();
    try std.testing.expectEqualStrings("one", strings.next().?);
    try std.testing.expectEqualStrings("", strings.next().?);
    try std.testing.expectEqualStrings("three", strings.next().?);
    try std.testing.expectEqual(null, strings.next());

    const second = file.tensors.get("second").?;
    try std.testing.expectEqual(.q4_k, second.format.?);
    try std.testing.expectEqual(bytes.ptr + bytes.len, second.data.ptr + second.data.len);
}

fn expectRejected(bytes: []const u8) !void {
    var diag: zlama.Diagnostic = .{};
    if (Gguf.parse(gpa, bytes, &diag)) |parsed| {
        var file = parsed;
        file.deinit();
        return error.DamagedFileAccepted;
    } else |err| switch (err) {
        error.MalformedModel, error.UnsupportedModel => {},
        error.OutOfMemory => return err,
    }
    try std.testing.expect(diag.message().len > 0);
}

test "every shortened file is rejected" {
    const bytes = try valid.write(gpa);
    defer gpa.free(bytes);
    try std.testing.expect(bytes.len > 50);
    for (0..bytes.len) |len| {
        // A copy of the exact size lets the test allocator catch reads past the end.
        const short = try gpa.dupe(u8, bytes[0..len]);
        defer gpa.free(short);
        expectRejected(short) catch |err| {
            std.debug.print("shortened to {d} of {d} bytes\n", .{ len, bytes.len });
            return err;
        };
    }
}

const huge = std.math.maxInt(u64);

fn withMetadata(comptime metadata: []const builder.Metadata) builder.File {
    return .{ .metadata = metadata, .tensors = valid.tensors };
}

fn withRaw(comptime value_type: u32, comptime bytes: []const u8) builder.File {
    return withMetadata(&.{.{ .key = "x", .value = .{ .raw = .{ .type = value_type, .bytes = bytes } } }});
}

fn withTensors(comptime tensors: []const builder.Tensor) builder.File {
    return .{ .metadata = valid.metadata, .tensors = tensors };
}

fn le64(comptime v: u64) []const u8 {
    return &std.mem.toBytes(std.mem.nativeToLittle(u64, v));
}

fn le32(comptime v: u32) []const u8 {
    return &std.mem.toBytes(std.mem.nativeToLittle(u32, v));
}

const damaged = [_]struct { []const u8, builder.File }{
    .{ "wrong magic", .{ .magic = "GGML" } },
    .{ "version 0", .{ .version = 0 } },
    .{ "version 2", .{ .version = 2 } },
    .{ "big-endian version", .{ .version = 3 << 24 } },
    .{ "huge metadata count", .{ .metadata = valid.metadata, .metadata_count = huge } },
    .{ "metadata count too high", .{ .metadata = valid.metadata, .metadata_count = 9 } },
    .{ "huge tensor count", .{ .tensors = valid.tensors, .tensor_count = huge } },
    .{ "tensor count too high", .{ .tensors = valid.tensors, .tensor_count = 5 } },
    .{ "unknown value type", withRaw(13, "") },
    .{ "huge string", withRaw(8, le64(huge)) },
    .{ "string of almost 2^63 bytes", withRaw(8, le64(huge / 2)) },
    .{ "unknown element type", withRaw(9, le32(99) ++ le64(0)) },
    .{ "array of arrays", withRaw(9, le32(9) ++ le64(0)) },
    .{ "array size overflow", withRaw(9, le32(10) ++ le64(huge / 4)) },
    .{ "huge array of bytes", withRaw(9, le32(0) ++ le64(huge)) },
    .{ "huge array of strings", withRaw(9, le32(8) ++ le64(huge)) },
    .{ "huge string in an array", withRaw(9, le32(8) ++ le64(1) ++ le64(huge)) },
    .{ "repeated key", withMetadata(&.{
        .{ .key = "x", .value = .{ .u32 = 1 } },
        .{ .key = "x", .value = .{ .u32 = 1 } },
    }) },
    .{ "alignment 0", withMetadata(&.{.{ .key = "general.alignment", .value = .{ .u32 = 0 } }}) },
    .{ "alignment 1", withMetadata(&.{.{ .key = "general.alignment", .value = .{ .u32 = 1 } }}) },
    .{ "alignment 48", withMetadata(&.{.{ .key = "general.alignment", .value = .{ .u32 = 48 } }}) },
    .{ "alignment past the end", withMetadata(&.{.{ .key = "general.alignment", .value = .{ .u32 = 1 << 31 } }}) },
    .{ "alignment is text", withMetadata(&.{.{ .key = "general.alignment", .value = .{ .string = "32" } }}) },
    .{ "no dimensions", withTensors(&.{.{ .name = "t", .dims = &.{}, .size = 32 }}) },
    .{ "five dimensions", withTensors(&.{.{ .name = "t", .dims = &.{ 1, 1, 1, 1, 1 }, .size = 32 }}) },
    .{ "empty dimension", withTensors(&.{.{ .name = "t", .dims = &.{ 8, 0 }, .size = 32 }}) },
    .{ "size overflow in one dimension", withTensors(&.{.{ .name = "t", .dims = &.{huge}, .size = 32 }}) },
    .{ "size overflow in the product", withTensors(&.{.{ .name = "t", .dims = &.{ 1 << 32, 1 << 32 }, .size = 32 }}) },
    .{ "size overflow to a small number", withTensors(&.{.{ .name = "t", .dims = &.{ 1 << 31, 1 << 31, 1 }, .size = 32 }}) },
    .{ "partial block", withTensors(&.{.{ .name = "t", .dims = &.{ 255, 2 }, .format = 12, .size = 288 }}) },
    .{ "data larger than the file", withTensors(&.{.{ .name = "t", .dims = &.{ 9, 1 }, .size = 32 }}) },
    .{ "unaligned offset", withTensors(&.{.{ .name = "t", .dims = &.{1}, .offset = 4, .size = 64 }}) },
    .{ "offset past the end", withTensors(&.{.{ .name = "t", .dims = &.{1}, .offset = 1 << 20, .size = 64 }}) },
    .{ "offset overflow", withTensors(&.{.{ .name = "t", .dims = &.{1}, .offset = huge - 31, .size = 64 }}) },
    .{ "unknown format past the end", withTensors(&.{.{ .name = "t", .dims = &.{1}, .format = 77, .offset = 1 << 20, .size = 64 }}) },
    .{ "repeated tensor", withTensors(&.{
        .{ .name = "t", .dims = &.{8}, .size = 32 },
        .{ .name = "t", .dims = &.{8}, .size = 32 },
    }) },
};

test "damaged fields are rejected" {
    for (damaged) |case| {
        const label, const file = case;
        const bytes = try file.write(gpa);
        defer gpa.free(bytes);
        expectRejected(bytes) catch |err| {
            std.debug.print("case: {s}\n", .{label});
            return err;
        };
    }
}

test "changing any byte never crashes the parser" {
    const bytes = try valid.write(gpa);
    defer gpa.free(bytes);
    for (0..bytes.len) |i| {
        const original = bytes[i];
        defer bytes[i] = original;
        for ([_]u8{ 0x00, 0x01, 0x7f, 0x80, 0xff }) |value| {
            bytes[i] = value;
            // Many changes leave a valid file, such as those inside a string.
            var diag: zlama.Diagnostic = .{};
            var file = Gguf.parse(gpa, bytes, &diag) catch continue;
            file.deinit();
        }
    }
}
