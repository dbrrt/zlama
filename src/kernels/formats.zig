//! Tensor formats and their block layouts, as stored in GGUF files.
//!
//! The decoders are written for clarity. They define what a stored block means.

const std = @import("std");

pub const Format = enum {
    f32,
    f16,
    q8_0,
    q4_k,
    q5_k,
    q6_k,

    /// Translates the format number used in GGUF files. Null means zlama does not know it.
    pub fn fromId(id: u32) ?Format {
        return switch (id) {
            0 => .f32,
            1 => .f16,
            8 => .q8_0,
            12 => .q4_k,
            13 => .q5_k,
            14 => .q6_k,
            else => null,
        };
    }

    pub fn name(format: Format) []const u8 {
        return switch (format) {
            .f32 => "F32",
            .f16 => "F16",
            .q8_0 => "Q8_0",
            .q4_k => "Q4_K",
            .q5_k => "Q5_K",
            .q6_k => "Q6_K",
        };
    }

    /// Number of values in one block.
    pub fn blockLen(format: Format) usize {
        return switch (format) {
            .f32, .f16 => 1,
            .q8_0 => 32,
            .q4_k, .q5_k, .q6_k => 256,
        };
    }

    /// Number of bytes in one block.
    pub fn blockBytes(format: Format) usize {
        return switch (format) {
            inline else => |f| @sizeOf(f.Block()),
        };
    }

    pub const InputForm = enum { floats, q8k, q8_0 };

    /// The form of input that products with a matrix of this format use.
    pub fn inputForm(format: Format) InputForm {
        return switch (format) {
            .f32, .f16 => .floats,
            .q8_0 => .q8_0,
            .q4_k, .q5_k, .q6_k => .q8k,
        };
    }

    /// The type of one block.
    pub fn Block(comptime format: Format) type {
        return switch (format) {
            .f32 => f32,
            .f16 => f16,
            .q8_0 => Q8_0,
            .q4_k => Q4K,
            .q5_k => Q5K,
            .q6_k => Q6K,
        };
    }
};

/// 32 values: value = d * q.
pub const Q8_0 = extern struct {
    d: f16,
    q: [32]i8,

    pub fn value(b: *const Q8_0, column: usize) i8 {
        return b.q[column];
    }

    pub fn decode(b: *const Q8_0, out: *[32]f32) void {
        for (out, b.q) |*o, q| o.* = @as(f32, q) * @as(f32, b.d);
    }
};

/// 256 values in 8 groups of 32: value = d * scale * q - dmin * min, with 4-bit q.
pub const Q4K = extern struct {
    d: f16,
    dmin: f16,
    /// Eight 6-bit scales and eight 6-bit minimums; see `scaleMin`.
    scales: [12]u8,
    /// Each run of 32 bytes holds one group in its low halves and the next in its high halves.
    q: [128]u8,

    pub fn scaleMin(b: *const Q4K, group: u3) ScaleMin {
        return readScaleMin(&b.scales, group);
    }

    /// The stored 4-bit value of one column.
    pub fn value(b: *const Q4K, column: usize) u8 {
        const byte = b.q[column / 64 * 32 + column % 32];
        return if (column % 64 < 32) byte & 15 else byte >> 4;
    }

    pub fn decode(b: *const Q4K, out: *[256]f32) void {
        for (0..8) |g| {
            const sm = b.scaleMin(@intCast(g));
            const scale = @as(f32, b.d) * @as(f32, sm.scale);
            const min = @as(f32, b.dmin) * @as(f32, sm.min);
            for (0..32) |i| {
                const byte = b.q[g / 2 * 32 + i];
                const q: u4 = @truncate(if (g % 2 == 0) byte else byte >> 4);
                out[g * 32 + i] = scale * @as(f32, q) - min;
            }
        }
    }
};

/// 256 values in 8 groups of 32: value = d * scale * q - dmin * min, with 5-bit q.
pub const Q5K = extern struct {
    d: f16,
    dmin: f16,
    /// Like in `Q4K`.
    scales: [12]u8,
    /// The top bit of each value. Bit g of byte i belongs to value i of group g.
    high: [32]u8,
    /// The lower 4 bits, in the order of `Q4K.q`.
    low: [128]u8,

    pub fn scaleMin(b: *const Q5K, group: u3) ScaleMin {
        return readScaleMin(&b.scales, group);
    }

    /// The stored 5-bit value of one column.
    pub fn value(b: *const Q5K, column: usize) u8 {
        const byte = b.low[column / 64 * 32 + column % 32];
        const low = if (column % 64 < 32) byte & 15 else byte >> 4;
        return low | (b.high[column % 32] >> @intCast(column / 32) & 1) << 4;
    }

    pub fn decode(b: *const Q5K, out: *[256]f32) void {
        for (out, 0..) |*o, column| {
            const sm = b.scaleMin(@intCast(column / 32));
            const scale = @as(f32, b.d) * @as(f32, sm.scale);
            o.* = scale * @as(f32, b.value(column)) - @as(f32, b.dmin) * @as(f32, sm.min);
        }
    }
};

pub const ScaleMin = struct { scale: u6, min: u6 };

fn readScaleMin(s: *const [12]u8, group: u3) ScaleMin {
    const g: usize = group;
    if (g < 4) return .{ .scale = @truncate(s[g]), .min = @truncate(s[g + 4]) };
    // The top two bits of bytes 0-7 complete the 4-bit parts in bytes 8-11.
    return .{
        .scale = @intCast((s[g + 4] & 15) | (s[g - 4] >> 6 << 4)),
        .min = @intCast((s[g + 4] >> 4) | (s[g] >> 6 << 4)),
    };
}

/// 256 values in 16 groups of 16: value = d * scale * (q - 32), with 6-bit q.
pub const Q6K = extern struct {
    /// Lower 4 bits of each value.
    low: [128]u8,
    /// Upper 2 bits of each value.
    high: [64]u8,
    scales: [16]i8,
    d: f16,

    /// The value q - 32 of one column.
    pub fn value(b: *const Q6K, column: usize) i32 {
        var all: [256]i32 = undefined;
        b.unpack(&all);
        return all[column];
    }

    /// The values q - 32.
    pub fn unpack(b: *const Q6K, out: *[256]i32) void {
        for (out, 0..) |*o, i| {
            // Each half of the block holds four runs of 32 values.
            const half = i / 128;
            const run = i % 128 / 32;
            const pos = i % 32;
            const low_byte = b.low[half * 64 + run % 2 * 32 + pos];
            const low = if (run < 2) low_byte & 15 else low_byte >> 4;
            const high = b.high[half * 32 + pos] >> @intCast(run * 2) & 3;
            o.* = @as(i32, low | high << 4) - 32;
        }
    }

    pub fn decode(b: *const Q6K, out: *[256]f32) void {
        var q: [256]i32 = undefined;
        b.unpack(&q);
        for (out, q, 0..) |*o, v, i| {
            const scale = @as(f32, b.d) * @as(f32, b.scales[i / 16]);
            o.* = scale * @as(f32, @floatFromInt(v));
        }
    }
};

// Sizes from data-model.md, "Weights".
comptime {
    std.debug.assert(@sizeOf(Q8_0) == 34);
    std.debug.assert(@sizeOf(Q4K) == 144);
    std.debug.assert(@sizeOf(Q5K) == 176);
    std.debug.assert(@sizeOf(Q6K) == 210);
}

test "Q8_0 decoding" {
    var b: Q8_0 = .{ .d = 0.5, .q = @splat(0) };
    b.q[0] = -128;
    b.q[31] = 127;
    var out: [32]f32 = undefined;
    b.decode(&out);
    try std.testing.expectEqual(-64, out[0]);
    try std.testing.expectEqual(0, out[1]);
    try std.testing.expectEqual(63.5, out[31]);
}

test "Q4_K scales, minimums and value order" {
    var b: Q4K = .{ .d = 1, .dmin = 0.5, .scales = @splat(0), .q = @splat(0) };
    // Group 1: scale 63, min 2.
    b.scales[1] = 63;
    b.scales[5] = 2;
    // Group 6: scale 0b10_0101 = 37 and min 0b01_1100 = 28, split over bytes 2, 6 and 10.
    b.scales[2] |= 0b10 << 6;
    b.scales[6] |= 0b01 << 6;
    b.scales[10] = 0b1100_0101;
    b.q[3] = 0xA0; // group 1, value 3: q = 10
    b.q[96 + 31] = 0x07; // group 6, value 31: q = 7

    try std.testing.expectEqual(ScaleMin{ .scale = 63, .min = 2 }, b.scaleMin(1));
    try std.testing.expectEqual(ScaleMin{ .scale = 37, .min = 28 }, b.scaleMin(6));

    var out: [256]f32 = undefined;
    b.decode(&out);
    try std.testing.expectEqual(0, out[3]);
    try std.testing.expectEqual(63 * 10 - 1, out[32 + 3]);
    try std.testing.expectEqual(-1, out[32 + 4]);
    try std.testing.expectEqual(37 * 7 - 14, out[6 * 32 + 31]);
}

test "Q5_K value order" {
    var b: Q5K = .{ .d = 2, .dmin = 0.5, .scales = @splat(0), .high = @splat(0), .low = @splat(0) };
    // Group 3: scale 5, min 6.
    b.scales[3] = 5;
    b.scales[7] = 6;
    b.low[32 + 9] = 0xA0; // group 3, value 9: lower bits 10
    b.high[9] = 1 << 3;
    var out: [256]f32 = undefined;
    b.decode(&out);
    try std.testing.expectEqual(2 * 5 * 26 - 3, out[3 * 32 + 9]);
    try std.testing.expectEqual(-3, out[3 * 32 + 10]);
    try std.testing.expectEqual(0, out[2 * 32 + 9]);
}

test "Q6_K value order" {
    var b: Q6K = .{ .low = @splat(0), .high = @splat(0), .scales = @splat(1), .d = 2 };
    // Value 128 + 64 + 5: second half, run 2, position 5. q = 0b11_1001 = 57.
    b.low[64 + 5] = 0x90;
    b.high[32 + 5] = 0b11 << 4;
    b.scales[(128 + 64) / 16] = -3;
    var out: [256]f32 = undefined;
    b.decode(&out);
    try std.testing.expectEqual(-64, out[0]);
    try std.testing.expectEqual((57 - 32) * -6, out[128 + 64 + 5]);
}
