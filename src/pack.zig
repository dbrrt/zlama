//! Weights rearranged for fast products: 8 rows interleaved in steps of 4 values.
//!
//! One vector register then holds 4 values from each of 8 rows, which is what `vpdpbusd` takes, and
//! each 32-bit lane belongs to one row. The values take as much space as in the file.

const std = @import("std");
const formats = @import("kernels/formats.zig");
const Matrix = @import("model.zig").Matrix;

pub const rows_per_group = 8;

/// 256 columns of 8 rows in Q4_K.
pub const Q4Kx8 = extern struct {
    /// Indexed by group of 32 columns, then pair of steps, then row and column within a step. The
    /// first step of a pair is in the low halves of the bytes, and the second in the high halves.
    q: [8][4][32]u8,
    scales: [8][8]u8,
    /// Indexed by pair of column groups, then row, then group within the pair.
    mins: [4][8][2]u8,
    d: [8]f16,
    dmin: [8]f16,

    pub const Source = formats.Q4K;

    fn pack(out: *Q4Kx8, rows: [8]*const formats.Q4K) void {
        for (rows, 0..) |row, r| {
            packScales(out, row, r);
            for (0..256) |column| {
                setNibble(&out.q[column / 32][column % 32 / 8], r, column, row.value(column));
            }
        }
    }

    /// The stored value at one place, for the scalar reference.
    pub fn value(b: *const Q4Kx8, row: usize, column: usize) i32 {
        return nibble(&b.q[column / 32][column % 32 / 8], row, column);
    }
};

/// 256 columns of 8 rows in Q5_K.
pub const Q5Kx8 = extern struct {
    /// The lower 4 bits, like `Q4Kx8.q`.
    low: [8][4][32]u8,
    /// The top bits, indexed by group of 32 columns, then row and column within a step. Bit s of a byte
    /// belongs to step s.
    high: [8][32]u8,
    scales: [8][8]u8,
    /// Like `Q4Kx8.mins`.
    mins: [4][8][2]u8,
    d: [8]f16,
    dmin: [8]f16,

    pub const Source = formats.Q5K;

    fn pack(out: *Q5Kx8, rows: [8]*const formats.Q5K) void {
        out.high = @splat(@splat(0));
        for (rows, 0..) |row, r| {
            packScales(out, row, r);
            for (0..256) |column| {
                const q = row.value(column);
                setNibble(&out.low[column / 32][column % 32 / 8], r, column, q & 15);
                out.high[column / 32][r * 4 + column % 4] |= q >> 4 << @intCast(column % 32 / 4);
            }
        }
    }

    pub fn value(b: *const Q5Kx8, row: usize, column: usize) i32 {
        const high = b.high[column / 32][row * 4 + column % 4] >> @intCast(column % 32 / 4) & 1;
        return nibble(&b.low[column / 32][column % 32 / 8], row, column) | @as(i32, high) << 4;
    }
};

/// 32 columns of 8 rows in Q8_0.
pub const Q8_0x8 = extern struct {
    /// The values with 128 added, because `vpdpbusd` needs one unsigned side. Indexed by step, then row
    /// and column within the step.
    q: [8][32]u8,
    d: [8]f16,

    pub const Source = formats.Q8_0;

    fn pack(out: *Q8_0x8, rows: [8]*const formats.Q8_0) void {
        for (rows, 0..) |row, r| {
            out.d[r] = row.d;
            for (row.q, 0..) |q, column| out.q[column / 4][r * 4 + column % 4] = @intCast(@as(i32, q) + 128);
        }
    }

    pub fn value(b: *const Q8_0x8, row: usize, column: usize) i32 {
        return @as(i32, b.q[column / 4][row * 4 + column % 4]) - 128;
    }
};

/// 256 columns of 8 rows in Q6_K.
pub const Q6Kx8 = extern struct {
    /// The lower 4 bits, indexed by group of 16 columns and then like `Q4Kx8.q`.
    low: [16][2][32]u8,
    /// The upper 2 bits. Each byte holds them for the 4 steps of a group, starting at the bottom.
    high: [16][32]u8,
    scales: [16][8]i8,
    d: [8]f16,

    pub const Source = formats.Q6K;

    fn pack(out: *Q6Kx8, rows: [8]*const formats.Q6K) void {
        out.high = @splat(@splat(0));
        for (rows, 0..) |row, r| {
            out.d[r] = row.d;
            for (row.scales, 0..) |scale, g| out.scales[g][r] = scale;
            var values: [256]i32 = undefined;
            row.unpack(&values);
            for (values, 0..) |v, column| {
                const q: u8 = @intCast(v + 32);
                setNibble(&out.low[column / 16][column % 16 / 8], r, column, q & 15);
                out.high[column / 16][r * 4 + column % 4] |= q >> 4 << @intCast(column % 16 / 4 * 2);
            }
        }
    }

    pub fn value(b: *const Q6Kx8, row: usize, column: usize) i32 {
        const high = b.high[column / 16][row * 4 + column % 4] >> @intCast(column % 16 / 4 * 2) & 3;
        return (nibble(&b.low[column / 16][column % 16 / 8], row, column) | @as(i32, high) << 4) - 32;
    }
};

fn packScales(out: anytype, row: anytype, r: usize) void {
    out.d[r] = row.d;
    out.dmin[r] = row.dmin;
    for (0..8) |g| {
        const sm = row.scaleMin(@intCast(g));
        out.scales[g][r] = sm.scale;
        out.mins[g / 2][r][g % 2] = sm.min;
    }
}

fn setNibble(bytes: *[32]u8, row: usize, column: usize, q: u8) void {
    const byte = &bytes[row * 4 + column % 4];
    byte.* = if (column % 8 < 4) byte.* & 0xF0 | q else byte.* & 0x0F | q << 4;
}

fn nibble(bytes: *const [32]u8, row: usize, column: usize) i32 {
    const byte = bytes[row * 4 + column % 4];
    return if (column % 8 < 4) byte & 15 else byte >> 4;
}

/// The packed form of a format, or null if there is none.
pub fn Packed(comptime format: formats.Format) ?type {
    return switch (format) {
        .q8_0 => Q8_0x8,
        .q4_k => Q4Kx8,
        .q5_k => Q5Kx8,
        .q6_k => Q6Kx8,
        else => null,
    };
}

/// Bytes needed for the packed rows of a matrix. Zero if its format is not packed.
pub fn packedBytes(m: Matrix) usize {
    switch (m.format) {
        inline else => |format| {
            const P = Packed(format) orelse return 0;
            return m.rows / rows_per_group * blocksPerRow(m) * @sizeOf(P);
        },
    }
}

fn blocksPerRow(m: Matrix) usize {
    return m.cols / m.format.blockLen();
}

/// Packs the row groups from `begin` to `end` into `out`, which holds all groups.
pub fn packGroups(m: Matrix, out: []align(32) u8, begin: usize, end: usize) void {
    switch (m.format) {
        inline else => |format| {
            const P = Packed(format) orelse unreachable;
            const blocks = blocksPerRow(m);
            const target = std.mem.bytesAsSlice(P, out);
            for (begin..end) |group| for (0..blocks) |b| {
                var rows: [8]*const P.Source = undefined;
                for (&rows, 0..) |*row, r| {
                    row.* = &m.blocks(P.Source, group * rows_per_group + r)[b];
                }
                P.pack(&target[group * blocks + b], rows);
            };
        },
    }
}

/// The blocks of one row group of a packed matrix.
pub fn groupBlocks(comptime P: type, m: Matrix, group: usize) []const P {
    const blocks = blocksPerRow(m);
    return std.mem.bytesAsSlice(P, m.groups.?)[group * blocks ..][0..blocks];
}

test "packing keeps every value" {
    const gpa = std.testing.allocator;
    var prng: std.Random.DefaultPrng = .init(7);
    inline for ([_]formats.Format{ .q8_0, .q4_k, .q5_k, .q6_k }) |format| for ([_]u32{ 7, 8, 21 }) |rows| {
        const P = Packed(format).?;
        const cols = 512;
        const source = try gpa.alloc(P.Source, rows * (cols / format.blockLen()));
        defer gpa.free(source);
        prng.random().bytes(std.mem.sliceAsBytes(source));
        var m: Matrix = .{ .format = format, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(source) };
        const out = try gpa.alignedAlloc(u8, .@"32", packedBytes(m));
        defer gpa.free(out);
        packGroups(m, out, 0, rows / 8);
        m.groups = out;

        for (0..rows / 8 * 8) |r| for (0..cols) |c| {
            const len = comptime format.blockLen();
            const block = &groupBlocks(P, m, r / 8)[c / len];
            try std.testing.expectEqual(@as(i32, source[r * (cols / len) + c / len].value(c % len)), block.value(r % 8, c % len));
        };
        for (0..rows / 8 * 8) |r| {
            const from = source[r * (cols / comptime format.blockLen())];
            const to = &groupBlocks(P, m, r / 8)[0];
            try std.testing.expectEqual(@as(u16, @bitCast(from.d)), @as(u16, @bitCast(to.d[r % 8])));
            if (comptime @hasDecl(P.Source, "scaleMin")) for (0..8) |g| {
                const sm = from.scaleMin(@intCast(g));
                try std.testing.expectEqual(sm.scale, to.scales[g][r % 8]);
                try std.testing.expectEqual(sm.min, to.mins[g / 2][r % 8][g % 2]);
            };
        }
    };
}
