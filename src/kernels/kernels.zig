//! The only way for the model code to reach the kernels.
//!
//! A `Kernels` value holds one implementation of each operation, so that a whole model can run on
//! the scalar versions.

const std = @import("std");
const formats = @import("formats.zig");
const pack = @import("../pack.zig");
const Matrix = @import("../model.zig").Matrix;
const PositionScaling = @import("../model.zig").PositionScaling;
const scalar_versions = @import("scalar.zig");
const x86 = @import("x86.zig");
pub const Q8K = scalar_versions.Q8K;
pub const Q80 = scalar_versions.Q80;
pub const Rows = scalar_versions.Rows;

/// Rows of input for products. The quantised forms hold the same rows, for matrices that need them.
pub const Input = struct {
    floats: []const f32 = &.{},
    q8k: []const Q8K = &.{},
    q8_0: []const Q80 = &.{},
    /// The row to begin with.
    first: usize = 0,
};

pub const Kernels = struct {
    /// Whether matrices should be packed for these kernels.
    use_packed: bool,

    quantizeQ8K: *const fn (x: []const f32, out: []Q8K) void,
    quantizeQ80: *const fn (x: []const f32, out: []Q80) void,
    dotQ80: *const fn (weights: []const formats.Q8_0, x: []const Q80) f32,
    dotQ4K: *const fn (weights: []const formats.Q4K, x: []const Q8K) f32,
    dotQ5K: *const fn (weights: []const formats.Q5K, x: []const Q8K) f32,
    dotQ6K: *const fn (weights: []const formats.Q6K, x: []const Q8K) f32,
    packedQ4K: *const fn (blocks: []const pack.Q4Kx8, x: [*]const Q8K, rows: usize, out: [*]f32, stride: usize) void,
    packedQ5K: *const fn (blocks: []const pack.Q5Kx8, x: [*]const Q8K, rows: usize, out: [*]f32, stride: usize) void,
    packedQ80: *const fn (blocks: []const pack.Q8_0x8, x: [*]const Q80, rows: usize, out: [*]f32, stride: usize) void,
    packedQ6K: *const fn (blocks: []const pack.Q6Kx8, x: [*]const Q8K, rows: usize, out: [*]f32, stride: usize) void,
    dotF32: *const fn (a: []const f32, b: []const f32) f32,
    dotKeys: *const fn (keys: []const f16, size: usize, queries: Rows, scale: f32, out: Rows) void,
    mixValues: *const fn (values: []const f16, size: usize, weights: Rows, out: Rows) void,
    dotKeysQ80: *const fn (groups: []const pack.Q8_0x8, queries: []const Q80, scale: f32, out: Rows) void,
    mixValuesQ80: *const fn (values: []const formats.Q8_0, size: usize, weights: Rows, out: Rows) void,
    toF16: *const fn (x: []const f32, out: []f16) void,
    rmsNorm: *const fn (x: []const f32, weights: []const f32, epsilon: f32, out: []f32) void,
    rotaryAngles: *const fn (position: u32, base: f32, scaling: ?PositionScaling, cos: []f32, sin: []f32) void,
    rotateHalves: *const fn (x: []f32, cos: []const f32, sin: []const f32) void,
    rotateNeighbours: *const fn (x: []f32, cos: []const f32, sin: []const f32) void,
    softmax: *const fn (x: []f32) void,
    siluGate: *const fn (gate: []const f32, up: []const f32, out: []f32) void,
    add: *const fn (out: []f32, x: []const f32) void,

    /// Works on the weights as stored in the file, without packing.
    pub const scalar: Kernels = choose(scalar_versions, false);

    /// The fastest versions that this program was built with. Operations without a faster version
    /// use the scalar one.
    pub const best: Kernels = if (x86.available) choose(x86, true) else scalar;

    fn choose(comptime versions: type, comptime use_packed: bool) Kernels {
        var k: Kernels = undefined;
        k.use_packed = use_packed;
        for (@typeInfo(Kernels).@"struct".fields[1..]) |field| {
            @field(k, field.name) = if (@hasDecl(versions, field.name))
                @field(versions, field.name)
            else
                @field(scalar_versions, field.name);
        }
        return k;
    }

    /// Number of separate pieces that the rows of a matrix can be shared out in.
    pub fn pieces(matrix: Matrix) usize {
        return std.math.divCeil(usize, matrix.rows, pack.rows_per_group) catch unreachable;
    }

    /// Multiplies one piece (up to 8 rows) of `matrix` with each of `count` input rows. The results
    /// for input row i are at `out[i * matrix.rows]`.
    pub fn multiplyPiece(
        k: *const Kernels,
        matrix: Matrix,
        piece: usize,
        x: Input,
        count: usize,
        out: [*]f32,
    ) void {
        const first = piece * pack.rows_per_group;
        const last = @min(first + pack.rows_per_group, matrix.rows);
        switch (matrix.format) {
            .f32 => for (0..count) |i| for (first..last) |row| {
                out[i * matrix.rows + row] = k.dotF32(matrix.blocks(f32, row), x.floats[(x.first + i) * matrix.cols ..][0..matrix.cols]);
            },
            inline .q8_0, .q4_k, .q5_k, .q6_k => |format| {
                const all = if (format == .q8_0) x.q8_0 else x.q8k;
                const len = matrix.cols / if (format == .q8_0) 32 else 256;
                const quantized = all[x.first * len ..][0 .. count * len];
                if (comptime pack.Packed(format)) |P| if (matrix.groups != null and last - first == pack.rows_per_group) {
                    const multiply = switch (format) {
                        .q8_0 => k.packedQ80,
                        .q4_k => k.packedQ4K,
                        .q5_k => k.packedQ5K,
                        .q6_k => k.packedQ6K,
                        else => comptime unreachable,
                    };
                    return multiply(pack.groupBlocks(P, matrix, piece), quantized.ptr, count, out + first, matrix.rows);
                };
                const dot = switch (format) {
                    .q8_0 => k.dotQ80,
                    .q4_k => k.dotQ4K,
                    .q5_k => k.dotQ5K,
                    .q6_k => k.dotQ6K,
                    else => comptime unreachable,
                };
                for (0..count) |i| for (first..last) |row| {
                    out[i * matrix.rows + row] = dot(matrix.blocks(format.Block(), row), quantized[i * len ..][0..len]);
                };
            },
            // Rejected when the model is loaded.
            .f16 => unreachable,
        }
    }
};

/// Reads one row of a matrix as numbers.
pub fn decodeRow(matrix: Matrix, row: usize, out: []f32) void {
    std.debug.assert(out.len == matrix.cols);
    switch (matrix.format) {
        .f32 => @memcpy(out, matrix.blocks(f32, row)),
        inline .q8_0, .q4_k, .q5_k, .q6_k => |format| {
            const len = comptime format.blockLen();
            for (matrix.blocks(format.Block(), row), 0..) |*block, b| block.decode(out[b * len ..][0..len]);
        },
        .f16 => unreachable,
    }
}
