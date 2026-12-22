//! A Qwen3 model with two layers of width 8, small enough to build in memory for a test.

const builder = @import("gguf_builder.zig");

pub const metadata = [_]builder.Metadata{
    .{ .key = "general.architecture", .value = .{ .string = "qwen3" } },
    .{ .key = "qwen3.block_count", .value = .{ .u32 = 2 } },
    .{ .key = "qwen3.context_length", .value = .{ .u32 = 64 } },
    .{ .key = "qwen3.embedding_length", .value = .{ .u32 = 8 } },
    .{ .key = "qwen3.feed_forward_length", .value = .{ .u32 = 24 } },
    .{ .key = "qwen3.attention.head_count", .value = .{ .u32 = 4 } },
    .{ .key = "qwen3.attention.head_count_kv", .value = .{ .u32 = 2 } },
    .{ .key = "qwen3.attention.key_length", .value = .{ .u32 = 6 } },
    .{ .key = "qwen3.attention.value_length", .value = .{ .u32 = 6 } },
    .{ .key = "qwen3.rope.freq_base", .value = .{ .f32 = 10000 } },
    .{ .key = "qwen3.attention.layer_norm_rms_epsilon", .value = .{ .f32 = 1e-6 } },
    .{ .key = "tokenizer.ggml.tokens", .value = .{ .strings = &.{ "a", "b", "c", "d", "e" } } },
};

pub fn vector(comptime name: []const u8, comptime len: u64) builder.Tensor {
    return .{ .name = name, .dims = &.{len}, .size = len * 4 };
}

pub fn matrix(comptime name: []const u8, comptime cols: u64, comptime rows: u64) builder.Tensor {
    return .{ .name = name, .dims = &.{ cols, rows }, .size = cols * rows * 4 };
}

fn layer(comptime n: []const u8) [11]builder.Tensor {
    return .{
        vector("blk." ++ n ++ ".attn_norm.weight", 8),
        matrix("blk." ++ n ++ ".attn_q.weight", 8, 24),
        matrix("blk." ++ n ++ ".attn_k.weight", 8, 12),
        matrix("blk." ++ n ++ ".attn_v.weight", 8, 12),
        vector("blk." ++ n ++ ".attn_q_norm.weight", 6),
        vector("blk." ++ n ++ ".attn_k_norm.weight", 6),
        matrix("blk." ++ n ++ ".attn_output.weight", 24, 8),
        vector("blk." ++ n ++ ".ffn_norm.weight", 8),
        matrix("blk." ++ n ++ ".ffn_gate.weight", 8, 24),
        matrix("blk." ++ n ++ ".ffn_up.weight", 8, 24),
        matrix("blk." ++ n ++ ".ffn_down.weight", 24, 8),
    };
}

pub const tensors = [_]builder.Tensor{
    matrix("token_embd.weight", 8, 5),
    vector("output_norm.weight", 8),
} ++ layer("0") ++ layer("1");
