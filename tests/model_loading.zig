//! Loading of complete models: a tiny generated one with variations, and the target model.

const std = @import("std");
const zlama = @import("zlama");
const builder = @import("gguf_builder.zig");
const tiny = @import("tiny_model.zig");
const test_options = @import("test_options");
const Model = zlama.model.Model;
const gpa = std.testing.allocator;

const metadata = tiny.metadata;
const tensors = tiny.tensors;
const matrix = tiny.matrix;
const vector = tiny.vector;

/// Replaces the metadata entry that has the same key, or adds it.
fn setMetadata(comptime key: []const u8, comptime value: builder.MetadataValue) builder.File {
    comptime var list: []const builder.Metadata = &.{};
    inline for (metadata) |m| {
        if (!comptime std.mem.eql(u8, m.key, key)) list = list ++ .{m};
    }
    return .{ .metadata = list ++ .{builder.Metadata{ .key = key, .value = value }}, .tensors = &tensors };
}

fn setTensor(comptime replacement: builder.Tensor) builder.File {
    comptime var list: []const builder.Tensor = &.{};
    inline for (tensors) |t| {
        if (!comptime std.mem.eql(u8, t.name, replacement.name)) list = list ++ .{t};
    }
    return .{ .metadata = &metadata, .tensors = list ++ .{replacement} };
}

test "a small model that reuses its embedding" {
    const bytes = try (builder.File{ .metadata = &metadata, .tensors = &tensors }).write(gpa);
    defer gpa.free(bytes);
    var diag: zlama.Diagnostic = .{};
    var m: Model = try .load(gpa, bytes, &diag);
    defer m.deinit();

    try std.testing.expectEqual(5, m.settings.vocabulary);
    try std.testing.expectEqual(2, m.layers.len);
    try std.testing.expectEqual(24, m.layers[1].attn_q.rows);
    try std.testing.expectEqual(8 * 4, m.layers[1].attn_q.rowBytes());
    try std.testing.expect(m.ties_output);
    try std.testing.expectEqual(m.token_embd.data.ptr, m.output.data.ptr);
}

test "a separate output matrix" {
    const file = comptime setTensor(matrix("output.weight", 8, 5));
    const bytes = try file.write(gpa);
    defer gpa.free(bytes);
    var diag: zlama.Diagnostic = .{};
    var m: Model = try .load(gpa, bytes, &diag);
    defer m.deinit();
    try std.testing.expect(!m.ties_output);
    try std.testing.expect(m.token_embd.data.ptr != m.output.data.ptr);
}

fn expectError(expected: anyerror, message: []const u8, file: builder.File) !void {
    const bytes = try file.write(gpa);
    defer gpa.free(bytes);
    var diag: zlama.Diagnostic = .{};
    if (Model.load(gpa, bytes, &diag)) |loaded| {
        var m = loaded;
        m.deinit();
        std.debug.print("accepted, but expected: {s}\n", .{message});
        return error.BadModelAccepted;
    } else |err| {
        try std.testing.expectEqualStrings(message, diag.message());
        try std.testing.expectEqual(expected, err);
    }
}

test "unsupported models are named" {
    const unsupported = error.UnsupportedModel;
    try expectError(unsupported, "architecture 'llama' is not supported; only 'qwen3' and 'mistral3' are", comptime setMetadata("general.architecture", .{ .string = "llama" }));
    try expectError(unsupported, "position scaling ('qwen3.rope.scaling.type') is not supported", comptime setMetadata("qwen3.rope.scaling.type", .{ .string = "yarn" }));
    try expectError(unsupported, "embedding and ranking models are not supported", comptime setMetadata("qwen3.pooling_type", .{ .u32 = 3 }));
    try expectError(unsupported, "key and value heads of different sizes are not supported", comptime setMetadata("qwen3.attention.value_length", .{ .u32 = 8 }));
    try expectError(unsupported, "tensor 'blk.1.attn_q.weight' uses format number 2, which is not supported", comptime setTensor(.{ .name = "blk.1.attn_q.weight", .dims = &.{ 8, 24 }, .format = 2, .size = 768 }));
    try expectError(unsupported, "tensor 'blk.1.attn_q.weight' uses format F16, which is not supported yet", comptime setTensor(.{ .name = "blk.1.attn_q.weight", .dims = &.{ 8, 24 }, .format = 1, .size = 768 }));
    try expectError(unsupported, "tensor 'blk.0.attn_q.bias' is not part of a supported model", comptime setTensor(vector("blk.0.attn_q.bias", 24)));
    try expectError(unsupported, "tensor 'output_norm.weight' must use format F32", comptime setTensor(.{ .name = "output_norm.weight", .dims = &.{8}, .format = 1, .size = 32 }));
}

test "inconsistent models are explained" {
    const malformed = error.MalformedModel;
    try expectError(malformed, "metadata 'general.architecture' is missing", .{});
    try expectError(malformed, "metadata 'qwen3.block_count' is 0, outside 1 to 1024", comptime setMetadata("qwen3.block_count", .{ .u32 = 0 }));
    try expectError(malformed, "metadata 'qwen3.block_count' has the wrong type", comptime setMetadata("qwen3.block_count", .{ .string = "2" }));
    try expectError(malformed, "the file has too few tensors for 1000 layers", comptime setMetadata("qwen3.block_count", .{ .u32 = 1000 }));
    try expectError(malformed, "tensor 'blk.2.attn_norm.weight' is missing", comptime setMetadata("qwen3.block_count", .{ .u32 = 3 }));
    try expectError(malformed, "the file has tensors for more layers than it declares", comptime setMetadata("qwen3.block_count", .{ .u32 = 1 }));
    try expectError(malformed, "4 heads cannot share 3 key/value heads", comptime setMetadata("qwen3.attention.head_count_kv", .{ .u32 = 3 }));
    try expectError(malformed, "metadata 'qwen3.rope.freq_base' must be above zero", comptime setMetadata("qwen3.rope.freq_base", .{ .f32 = std.math.nan(f32) }));
    try expectError(malformed, "tensor 'output_norm.weight' has shape { 9, 1, 1, 1 }, expected { 8, 1, 1, 1 }", comptime setTensor(vector("output_norm.weight", 9)));
}

test "the target model" {
    const path = test_options.model_path orelse return error.SkipZigTest;
    var diag: zlama.Diagnostic = .{};
    errdefer std.debug.print("{s}\n", .{diag.message()});
    const file: zlama.gguf.MappedFile = try .open(std.testing.io, path, &diag);
    defer file.close();
    var m: Model = try .load(gpa, file.bytes, &diag);
    defer m.deinit();

    // The values listed in data-model.md.
    try std.testing.expectEqualDeep(zlama.model.Settings{
        .architecture = .qwen3,
        .layers = 36,
        .width = 2560,
        .ff_width = 9728,
        .heads = 32,
        .kv_heads = 8,
        .head_size = 128,
        .context_limit = 262_144,
        .vocabulary = 151_936,
        .rope_base = 5_000_000,
        .norm_epsilon = 1e-6,
    }, m.settings);
    try std.testing.expect(m.ties_output);
    try std.testing.expectEqual(.q6_k, m.token_embd.format);
    try std.testing.expectEqual(.q4_k, m.layers[0].attn_q.format);
}
