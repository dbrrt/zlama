//! Converts weights from GGUF blocks to the affine form of MLX. Does not depend on MLX.
//!
//! In that form, value = scale * q + bias, with one scale and one bias for each group of 32 columns.
//! The values q of a row are one stream of bits, lowest bits first.
//!
//! MLX has no kernels for the groups of 16 that Q6_K uses. Those values are rounded to 8 bits in groups
//! of 32, which adds an error of at most 1/510 of the range of the group. All other formats keep
//! their exact values.

const std = @import("std");
const Format = @import("../kernels/formats.zig").Format;
const formats = @import("../kernels/formats.zig");
const Matrix = @import("../model.zig").Matrix;

pub const group = 32;

/// Bits for each value, or null for a matrix that stays in F32.
pub fn bitsFor(format: Format) ?u8 {
    return switch (format) {
        .f32 => null,
        .q4_k => 4,
        .q5_k => 5,
        .q6_k, .q8_0 => 8,
        // Rejected when the model is loaded.
        .f16 => unreachable,
    };
}

/// Memory for one converted matrix.
pub const Buffers = struct {
    values: []u8,
    scales: []f32,
    biases: []f32,

    pub fn valueBytes(m: Matrix) usize {
        return @as(usize, m.rows) * m.cols * bitsFor(m.format).? / 8;
    }

    pub fn groups(m: Matrix) usize {
        return @as(usize, m.rows) * m.cols / group;
    }
};

/// Converts rows `begin` to `end` of a quantised matrix. `out` has room for the whole matrix.
pub fn convertRows(m: Matrix, out: Buffers, begin: usize, end: usize) void {
    const row_bytes = @as(usize, m.cols) * bitsFor(m.format).? / 8;
    const row_groups = m.cols / group;
    for (begin..end) |row| {
        const values = out.values[row * row_bytes ..][0..row_bytes];
        const scales = out.scales[row * row_groups ..][0..row_groups];
        const biases = out.biases[row * row_groups ..][0..row_groups];
        switch (m.format) {
            .q8_0 => for (m.blocks(formats.Q8_0, row), 0..) |*b, g| {
                scales[g] = b.d;
                biases[g] = @as(f32, b.d) * -128;
                for (values[g * group ..][0..group], b.q) |*v, q| v.* = @bitCast(q ^ -128);
            },
            inline .q4_k, .q5_k => |format| for (m.blocks(format.Block(), row), 0..) |*b, i| {
                for (0..8) |g| {
                    const sm = b.scaleMin(@intCast(g));
                    scales[i * 8 + g] = @as(f32, b.d) * @as(f32, sm.scale);
                    biases[i * 8 + g] = -(@as(f32, b.dmin) * @as(f32, sm.min));
                }
                const bits = comptime bitsFor(format).?;
                const block_bytes = 256 / 8 * @as(usize, bits);
                packBlock(bits, b, values[i * block_bytes ..][0..block_bytes]);
            },
            .q6_k => for (m.blocks(formats.Q6K, row), 0..) |*b, i| {
                var decoded: [256]f32 = undefined;
                b.decode(&decoded);
                for (0..8) |g| {
                    const at = i * 8 + g;
                    scales[at], biases[at] = roundGroup(decoded[g * group ..][0..group], values[at * group ..][0..group]);
                }
            },
            .f32, .f16 => unreachable,
        }
    }
}

fn packBlock(comptime bits: u8, block: anytype, out: *[256 * @as(usize, bits) / 8]u8) void {
    // Eight values always fill whole bytes.
    for (0..32) |run| {
        var stream: u64 = 0;
        for (0..8) |i| stream |= @as(u64, block.value(run * 8 + i)) << @intCast(i * bits);
        for (0..bits) |i| out[run * bits + i] = @truncate(stream >> @intCast(i * 8));
    }
}

fn roundGroup(x: *const [group]f32, out: *[group]u8) struct { f32, f32 } {
    const lowest = std.mem.min(f32, x);
    const scale = (std.mem.max(f32, x) - lowest) / 255;
    // A damaged file can hold infinite scales. The result is then as meaningless as the input.
    if (!(scale > 0) or !std.math.isFinite(scale)) {
        @memset(out, 0);
        return .{ 0, lowest };
    }
    for (out, x) |*q, v| q.* = @intFromFloat(std.math.clamp(@round((v - lowest) / scale), 0, 255));
    return .{ scale, lowest };
}

/// Reads one value back, for tests.
fn valueAt(m: Matrix, b: Buffers, row: usize, col: usize) f32 {
    const bits: usize = bitsFor(m.format).?;
    var q: u32 = 0;
    for (0..bits) |i| {
        const at = (row * m.cols + col) * bits + i;
        q |= @as(u32, b.values[at / 8] >> @intCast(at % 8) & 1) << @intCast(i);
    }
    const g = (row * m.cols + col) / group;
    return b.scales[g] * @as(f32, @floatFromInt(q)) + b.biases[g];
}

test "converted weights keep their values" {
    const gpa = std.testing.allocator;
    const decodeRow = @import("../kernels/kernels.zig").decodeRow;
    var prng: std.Random.DefaultPrng = .init(1);
    const rows = 3;
    const cols = 512;
    inline for ([_]Format{ .q4_k, .q5_k, .q6_k, .q8_0 }) |format| {
        const Block = format.Block();
        var blocks: [rows * cols / format.blockLen()]Block = undefined;
        prng.random().bytes(std.mem.sliceAsBytes(&blocks));
        for (&blocks) |*b| {
            b.d = 0.01;
            if (@hasField(Block, "dmin")) b.dmin = 0.02;
        }
        const m: Matrix = .{ .format = format, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(&blocks) };
        const out: Buffers = .{
            .values = try gpa.alloc(u8, Buffers.valueBytes(m)),
            .scales = try gpa.alloc(f32, Buffers.groups(m)),
            .biases = try gpa.alloc(f32, Buffers.groups(m)),
        };
        defer inline for (.{ out.values, out.scales, out.biases }) |buffer| gpa.free(buffer);
        // In two parts, as threads do it.
        convertRows(m, out, 1, rows);
        convertRows(m, out, 0, 1);

        for (0..rows) |row| {
            var expected: [cols]f32 = undefined;
            decodeRow(m, row, &expected);
            for (expected, 0..) |e, col| {
                const g = col / group * group;
                const values = expected[g..][0..group];
                const range = std.mem.max(f32, values) - std.mem.min(f32, values);
                // Beyond the rounding of Q6_K, only the last bits of F32 may differ.
                const tolerance = (if (format == .q6_k) range / 510 else 0) + 1e-5;
                try std.testing.expectApproxEqAbs(e, valueAt(m, out, row, col), tolerance);
            }
        }
    }
}

test "a group of equal values" {
    var out: [group]u8 = undefined;
    const x: [group]f32 = @splat(-0.5);
    try std.testing.expectEqual(.{ 0, -0.5 }, roundGroup(&x, &out));
    const damaged: [group]f32 = @splat(std.math.inf(f32));
    _ = roundGroup(&damaged, &out);
}
