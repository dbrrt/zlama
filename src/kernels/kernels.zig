//! The only way for the model code to reach the kernels.
//!
//! A `Kernels` value holds one implementation of each operation, so that a whole model can run on
//! the scalar versions.

const std = @import("std");
const formats = @import("formats.zig");
const Matrix = @import("../model.zig").Matrix;
const PositionScaling = @import("../model.zig").PositionScaling;
const scalar_versions = @import("scalar.zig");
pub const Q8K = scalar_versions.Q8K;

pub const Kernels = struct {
    quantizeQ8K: *const fn (x: []const f32, out: []Q8K) void,
    dotQ4K: *const fn (weights: []const formats.Q4K, x: []const Q8K) f32,
    dotQ6K: *const fn (weights: []const formats.Q6K, x: []const Q8K) f32,
    dotF32: *const fn (a: []const f32, b: []const f32) f32,
    dotF16: *const fn (a: []const f16, b: []const f16) f32,
    addScaledF16: *const fn (out: []f32, x: []const f16, scale: f32) void,
    toF16: *const fn (x: []const f32, out: []f16) void,
    rmsNorm: *const fn (x: []const f32, weights: []const f32, epsilon: f32, out: []f32) void,
    rotaryAngles: *const fn (position: u32, base: f32, scaling: ?PositionScaling, cos: []f32, sin: []f32) void,
    rotateHalves: *const fn (x: []f32, cos: []const f32, sin: []const f32) void,
    rotateNeighbours: *const fn (x: []f32, cos: []const f32, sin: []const f32) void,
    softmax: *const fn (x: []f32) void,
    siluGate: *const fn (gate: []const f32, up: []const f32, out: []f32) void,
    add: *const fn (out: []f32, x: []const f32) void,

    pub const scalar: Kernels = blk: {
        var k: Kernels = undefined;
        for (@typeInfo(Kernels).@"struct".fields) |field| {
            @field(k, field.name) = @field(scalar_versions, field.name);
        }
        break :blk k;
    };

    /// out = matrix * x. `scratch` needs one block for every 256 values of `x`.
    pub fn multiply(k: *const Kernels, matrix: Matrix, x: []const f32, scratch: []Q8K, out: []f32) void {
        std.debug.assert(x.len == matrix.cols and out.len == matrix.rows);
        switch (matrix.format) {
            .f32 => for (out, 0..) |*o, row| {
                o.* = k.dotF32(rowOf(f32, matrix, row), x);
            },
            inline .q4_k, .q6_k => |format| {
                const quantized = scratch[0 .. x.len / 256];
                k.quantizeQ8K(x, quantized);
                const Block = if (format == .q4_k) formats.Q4K else formats.Q6K;
                const dot = if (format == .q4_k) k.dotQ4K else k.dotQ6K;
                for (out, 0..) |*o, row| o.* = dot(rowOf(Block, matrix, row), quantized);
            },
            // Rejected when the model is loaded.
            .f16, .q8_0 => unreachable,
        }
    }

    /// Reads one row of a matrix as numbers.
    pub fn decodeRow(_: *const Kernels, matrix: Matrix, row: usize, out: []f32) void {
        std.debug.assert(out.len == matrix.cols);
        switch (matrix.format) {
            .f32 => @memcpy(out, rowOf(f32, matrix, row)),
            inline .q4_k, .q6_k => |format| {
                const Block = if (format == .q4_k) formats.Q4K else formats.Q6K;
                for (rowOf(Block, matrix, row), 0..) |*block, b| block.decode(out[b * 256 ..][0..256]);
            },
            .f16, .q8_0 => unreachable,
        }
    }
};

fn rowOf(comptime T: type, matrix: Matrix, row: usize) []const T {
    const size = matrix.rowBytes();
    // Model loading has checked the alignment.
    return @alignCast(std.mem.bytesAsSlice(T, matrix.data[row * size ..][0..size]));
}
