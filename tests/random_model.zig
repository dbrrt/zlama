//! A small model with random quantised weights, large enough to use every kernel.

const std = @import("std");
const zlama = @import("zlama");
const builder = @import("gguf_builder.zig");
const formats = zlama.formats;
const gpa = std.testing.allocator;

pub const vocabulary = 261; // Not a multiple of 8, so some rows stay unpacked.
const width = 256;
const ff_width = 512;
const heads = 4;
const kv_heads = 2;
const head_size = 64;

fn metadata(arena: std.mem.Allocator, comptime family: []const u8) ![]const builder.Metadata {
    const names = try arena.alloc([]const u8, vocabulary);
    for (names, 0..) |*name, i| name.* = try std.fmt.allocPrint(arena, "t{d}", .{i});
    const base = [_]builder.Metadata{
        .{ .key = "general.architecture", .value = .{ .string = family } },
        .{ .key = family ++ ".block_count", .value = .{ .u32 = 2 } },
        .{ .key = family ++ ".context_length", .value = .{ .u32 = 128 } },
        .{ .key = family ++ ".embedding_length", .value = .{ .u32 = width } },
        .{ .key = family ++ ".feed_forward_length", .value = .{ .u32 = ff_width } },
        .{ .key = family ++ ".attention.head_count", .value = .{ .u32 = heads } },
        .{ .key = family ++ ".attention.head_count_kv", .value = .{ .u32 = kv_heads } },
        .{ .key = family ++ ".attention.key_length", .value = .{ .u32 = head_size } },
        .{ .key = family ++ ".attention.value_length", .value = .{ .u32 = head_size } },
        .{ .key = family ++ ".rope.freq_base", .value = .{ .f32 = 10000 } },
        .{ .key = family ++ ".attention.layer_norm_rms_epsilon", .value = .{ .f32 = 1e-5 } },
        .{ .key = "tokenizer.ggml.tokens", .value = .{ .strings = names } },
    };
    if (comptime std.mem.eql(u8, family, "qwen3")) return arena.dupe(builder.Metadata, &base);
    return arena.dupe(builder.Metadata, &(base ++ [_]builder.Metadata{
        .{ .key = family ++ ".rope.scaling.type", .value = .{ .string = "yarn" } },
        .{ .key = family ++ ".rope.scaling.factor", .value = .{ .f32 = 4 } },
        .{ .key = family ++ ".rope.scaling.original_context_length", .value = .{ .u32 = 32 } },
        .{ .key = family ++ ".attention.temperature_scale", .value = .{ .f32 = 0.1 } },
    }));
}

fn tensors(arena: std.mem.Allocator, format: formats.Format, format_id: u32, head_norms: bool) ![]const builder.Tensor {
    var list: std.ArrayList(builder.Tensor) = .empty;
    const T = struct {
        fn vector(a: std.mem.Allocator, l: *std.ArrayList(builder.Tensor), name: []const u8, len: u64) !void {
            try l.append(a, .{ .name = name, .dims = try a.dupe(u64, &.{len}), .size = len * 4 });
        }
    };
    try list.append(arena, matrix(arena, "token_embd.weight", width, vocabulary, format, format_id));
    try T.vector(arena, &list, "output_norm.weight", width);
    for (0..2) |l| {
        const Part = struct { []const u8, u64, u64 };
        for ([_]Part{
            .{ "attn_q", width, heads * head_size },    .{ "attn_k", width, kv_heads * head_size },
            .{ "attn_v", width, kv_heads * head_size }, .{ "attn_output", heads * head_size, width },
            .{ "ffn_gate", width, ff_width },           .{ "ffn_up", width, ff_width },
            .{ "ffn_down", ff_width, width },
        }) |part| {
            const name = try std.fmt.allocPrint(arena, "blk.{d}.{s}.weight", .{ l, part[0] });
            try list.append(arena, matrix(arena, name, part[1], part[2], format, format_id));
        }
        for ([_][]const u8{ "attn_norm", "ffn_norm" }) |part|
            try T.vector(arena, &list, try std.fmt.allocPrint(arena, "blk.{d}.{s}.weight", .{ l, part }), width);
        if (head_norms) for ([_][]const u8{ "attn_q_norm", "attn_k_norm" }) |part|
            try T.vector(arena, &list, try std.fmt.allocPrint(arena, "blk.{d}.{s}.weight", .{ l, part }), head_size);
    }
    return list.items;
}

fn matrix(arena: std.mem.Allocator, name: []const u8, cols: u64, rows: u64, format: formats.Format, id: u32) builder.Tensor {
    return .{
        .name = name,
        .dims = arena.dupe(u64, &.{ cols, rows }) catch unreachable,
        .format = id,
        .size = cols / format.blockLen() * rows * format.blockBytes(),
    };
}

/// Fills every tensor with random blocks whose values are small enough for a stable model.
fn randomise(model: *const zlama.model.Model, seed: u64) void {
    var prng: std.Random.DefaultPrng = .init(seed);
    const random = prng.random();
    for (model.file.tensors.values()) |t| {
        const data: []u8 = @constCast(t.data);
        random.bytes(data);
        switch (t.format.?) {
            .f32 => for (std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(data)))) |*v| {
                v.* = 0.5 + random.float(f32);
            },
            .q4_k => for (std.mem.bytesAsSlice(formats.Q4K, @as([]align(2) u8, @alignCast(data)))) |*b| {
                b.d = 1e-4;
                b.dmin = 7.5e-4;
            },
            .q6_k => for (std.mem.bytesAsSlice(formats.Q6K, @as([]align(2) u8, @alignCast(data)))) |*b| {
                b.d = 2e-5;
            },
            .q5_k => for (std.mem.bytesAsSlice(formats.Q5K, @as([]align(2) u8, @alignCast(data)))) |*b| {
                b.d = 5e-5;
                b.dmin = 7.5e-4;
            },
            .q8_0 => for (std.mem.bytesAsSlice(formats.Q8_0, @as([]align(2) u8, @alignCast(data)))) |*b| {
                b.d = 6e-4;
            },
            .f16 => unreachable,
        }
    }
}

/// Builds the file of a random model. `arena` must outlive the model.
pub fn load(arena: std.mem.Allocator, comptime family: []const u8, format: formats.Format, format_id: u32, seed: u64, diag: *zlama.Diagnostic) !zlama.model.Model {
    const bytes = try (builder.File{
        .metadata = try metadata(arena, family),
        .tensors = try tensors(arena, format, format_id, comptime std.mem.eql(u8, family, "qwen3")),
    }).write(arena);
    const model: zlama.model.Model = try .load(gpa, bytes, diag);
    randomise(&model, seed);
    return model;
}
