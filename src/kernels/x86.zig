//! AVX2 versions of the calculations in `scalar.zig`, with AVX-VNNI if the target has it.
//!
//! Products with quantised weights give exactly the same result as the scalar versions, because the
//! integer sums are exact and the floating-point steps are taken in the same order. The other
//! operations differ slightly; tests/kernels_diff.zig holds the tolerances.

const std = @import("std");
const builtin = @import("builtin");
const pack = @import("../pack.zig");
const scalar = @import("scalar.zig");
const Q8K = scalar.Q8K;
const Q80 = scalar.Q80;

const features = builtin.cpu.features;
const has_vnni = std.Target.x86.featureSetHas(features, .avxvnni);

/// Whether this program was built for a CPU that these versions need.
pub const available = builtin.cpu.arch == .x86_64 and
    std.Target.x86.featureSetHasAll(features, .{ .avx2, .fma, .f16c });

const F = @Vector(8, f32);
const I = @Vector(8, i32);
const B = @Vector(32, u8);

/// Adds the products of 4 unsigned and 4 signed bytes to each lane. The unsigned bytes must be
/// below 128, which keeps the version without VNNI from saturating.
inline fn dot4(sum: I, unsigned: B, signed: B) I {
    if (has_vnni) return asm ("{vex} vpdpbusd %[signed], %[unsigned], %[sum]"
        : [sum] "=x" (-> I),
        : [_] "0" (sum),
          [unsigned] "x" (unsigned),
          [signed] "x" (signed),
    );
    const pairs = asm ("vpmaddubsw %[signed], %[unsigned], %[out]"
        : [out] "=x" (-> @Vector(16, i16)),
        : [unsigned] "x" (unsigned),
          [signed] "x" (signed),
    );
    return sum +% madd(pairs, @splat(1));
}

/// Like `dot4`, for any unsigned bytes.
inline fn dot4Full(sum: I, unsigned: B, signed: B) I {
    if (has_vnni) return dot4(sum, unsigned, signed);
    // A pair of products is at most 2 * 128 * 128 with either part, which 16 bits hold for the signed
    // values from -127 to 127 that occur here.
    const top: B = @splat(128);
    return dot4(dot4(sum, unsigned & ~top, signed), unsigned & top, signed);
}

inline fn madd(a: @Vector(16, i16), b: @Vector(16, i16)) I {
    return asm ("vpmaddwd %[b], %[a], %[out]"
        : [out] "=x" (-> I),
        : [a] "x" (a),
          [b] "x" (b),
    );
}

/// Repeats 4 activation values in every lane.
inline fn repeat4(values: *const [4]i8) B {
    return @bitCast(@as(@Vector(8, u32), @splat(@as(u32, @bitCast(values.*)))));
}

inline fn toFloats(v: *const [8]f16) F {
    return @floatCast(@as(@Vector(8, f16), v.*));
}

/// Number of activation rows that are multiplied at once. The sums of all rows, the weights and a
/// temporary must fit in 16 registers.
const tile = 4;

/// Splits the rows of `x` into tiles and calls `kernel` on each.
inline fn tiled(
    comptime kernel: anytype,
    blocks: anytype,
    x: anytype,
    rows: usize,
    out: [*]f32,
    stride: usize,
) void {
    var row: usize = 0;
    while (row + tile <= rows) : (row += tile) kernel(tile, blocks, x + row * blocks.len, out + row * stride, stride);
    while (row < rows) : (row += 1) kernel(1, blocks, x + row * blocks.len, out + row * stride, stride);
}

pub fn packedQ4K(blocks: []const pack.Q4Kx8, x: [*]const Q8K, rows: usize, out: [*]f32, stride: usize) void {
    tiled(kernelQ4K, blocks, x, rows, out, stride);
}

pub fn packedQ5K(blocks: []const pack.Q5Kx8, x: [*]const Q8K, rows: usize, out: [*]f32, stride: usize) void {
    tiled(kernelQ5K, blocks, x, rows, out, stride);
}

fn kernelQ4K(comptime n: usize, blocks: []const pack.Q4Kx8, x: [*]const Q8K, out: [*]f32, stride: usize) void {
    kernelWithMinimums(n, pack.Q4Kx8, blocks, x, out, stride);
}

fn kernelQ5K(comptime n: usize, blocks: []const pack.Q5Kx8, x: [*]const Q8K, out: [*]f32, stride: usize) void {
    kernelWithMinimums(n, pack.Q5Kx8, blocks, x, out, stride);
}

/// The top bit of a Q5_K value as 16 or 0, for one step.
inline fn topBits(high: B, comptime step: usize) B {
    const moved = if (step < 4) high << @splat(4 - step) else high >> @splat(step - 4);
    return moved & @as(B, @splat(16));
}

inline fn kernelWithMinimums(comptime n: usize, comptime P: type, blocks: []const P, x: [*]const Q8K, out: [*]f32, stride: usize) void {
    @setEvalBranchQuota(10_000);
    const low: B = @splat(15);
    var totals: [n]F = @splat(@splat(0));
    for (blocks, 0..) |*w, b| {
        var a: [n]*const Q8K = undefined;
        inline for (0..n) |i| a[i] = &x[i * blocks.len + b];
        @prefetch(@as([*]const u8, @ptrCast(w)) + 2 * @sizeOf(P), .{});

        var sums: [n]I = @splat(@splat(0));
        inline for (0..8) |g| {
            var group: [n]I = @splat(@splat(0));
            inline for (0..4) |pair| {
                const bytes: B = if (P == pack.Q5Kx8) w.low[g][pair] else w.q[g][pair];
                var first = bytes & low;
                var second = bytes >> @splat(4);
                if (P == pack.Q5Kx8) {
                    const high: B = w.high[g];
                    first |= topBits(high, 2 * pair);
                    second |= topBits(high, 2 * pair + 1);
                }
                const at = g * 32 + pair * 8;
                inline for (0..n) |i| {
                    group[i] = dot4(group[i], first, repeat4(a[i].q[at..][0..4]));
                    group[i] = dot4(group[i], second, repeat4(a[i].q[at + 4 ..][0..4]));
                }
            }
            const scales: I = @as(@Vector(8, u8), w.scales[g]);
            inline for (0..n) |i| sums[i] +%= group[i] *% scales;
        }
        addBlock(n, w, a, &sums, &totals);
    }
    inline for (0..n) |i| out[i * stride ..][0..8].* = totals[i];
}

/// totals += d * sums - dmin * minimums, for formats with minimums.
inline fn addBlock(comptime n: usize, w: anytype, a: [n]*const Q8K, sums: *const [n]I, totals: *[n]F) void {
    var min_sums: [n]I = @splat(@splat(0));
    inline for (0..4) |pair| {
        const mins: @Vector(16, i16) = @as(@Vector(16, u8), @bitCast(w.mins[pair]));
        inline for (0..n) |i| {
            const s = a[i].sums[pair * 4 ..][0..4];
            const both: [2]i16 = .{ s[0] + s[1], s[2] + s[3] };
            min_sums[i] +%= madd(mins, @bitCast(@as(@Vector(8, u32), @splat(@as(u32, @bitCast(both))))));
        }
    }
    const d = toFloats(&w.d);
    const dmin = toFloats(&w.dmin);
    inline for (0..n) |i| {
        const scale: F = @splat(a[i].d);
        totals[i] += scale * d * @as(F, @floatFromInt(sums[i]));
        totals[i] -= scale * dmin * @as(F, @floatFromInt(min_sums[i]));
    }
}

pub fn packedQ6K(blocks: []const pack.Q6Kx8, x: [*]const Q8K, rows: usize, out: [*]f32, stride: usize) void {
    tiled(kernelQ6K, blocks, x, rows, out, stride);
}

fn kernelQ6K(comptime n: usize, blocks: []const pack.Q6Kx8, x: [*]const Q8K, out: [*]f32, stride: usize) void {
    @setEvalBranchQuota(10_000);
    const low: B = @splat(15);
    const upper: B = @splat(0x30);
    var totals: [n]F = @splat(@splat(0));
    for (blocks, 0..) |*w, b| {
        var a: [n]*const Q8K = undefined;
        inline for (0..n) |i| a[i] = &x[i * blocks.len + b];
        @prefetch(@as([*]const u8, @ptrCast(w)) + 2 * @sizeOf(pack.Q6Kx8), .{});

        var sums: [n]I = @splat(@splat(0));
        inline for (0..16) |g| {
            const high: B = w.high[g];
            const steps = [4]B{
                (@as(B, w.low[g][0]) & low) | ((high << @splat(4)) & upper),
                (@as(B, w.low[g][0]) >> @splat(4)) | ((high << @splat(2)) & upper),
                (@as(B, w.low[g][1]) & low) | (high & upper),
                (@as(B, w.low[g][1]) >> @splat(4)) | ((high >> @splat(2)) & upper),
            };
            const scales: I = @as(@Vector(8, i8), w.scales[g]);
            inline for (0..n) |i| {
                // The stored values are 32 too high.
                var group: I = @splat(-32 * @as(i32, a[i].sums[g]));
                inline for (steps, 0..) |step, s| {
                    group = dot4(group, step, repeat4(a[i].q[g * 16 + s * 4 ..][0..4]));
                }
                sums[i] +%= group *% scales;
            }
        }
        const d = toFloats(&w.d);
        inline for (0..n) |i| {
            totals[i] += @as(F, @splat(a[i].d)) * d * @as(F, @floatFromInt(sums[i]));
        }
    }
    inline for (0..n) |i| out[i * stride ..][0..8].* = totals[i];
}

pub fn packedQ80(blocks: []const pack.Q8_0x8, x: [*]const Q80, rows: usize, out: [*]f32, stride: usize) void {
    tiled(kernelQ80, blocks, x, rows, out, stride);
}

fn kernelQ80(comptime n: usize, blocks: []const pack.Q8_0x8, x: [*]const Q80, out: [*]f32, stride: usize) void {
    @setEvalBranchQuota(10_000);
    var totals: [n]F = @splat(@splat(0));
    for (blocks, 0..) |*w, b| {
        var a: [n]*const Q80 = undefined;
        var sums: [n]I = undefined;
        inline for (0..n) |i| {
            a[i] = &x[i * blocks.len + b];
            // The stored values are 128 too high.
            sums[i] = @splat(-128 * a[i].sum);
        }
        inline for (0..8) |step| {
            const bytes: B = w.q[step];
            inline for (0..n) |i| sums[i] = dot4Full(sums[i], bytes, repeat4(a[i].q[step * 4 ..][0..4]));
        }
        const d = toFloats(&w.d);
        inline for (0..n) |i| totals[i] += @as(F, @floatFromInt(sums[i])) * (d * @as(F, @splat(a[i].d)));
    }
    inline for (0..n) |i| out[i * stride ..][0..8].* = totals[i];
}

pub fn quantizeQ80(x: []const f32, out: []Q80) void {
    std.debug.assert(x.len == out.len * 32);
    const magic: F = @splat(12582912.0);
    for (out, 0..) |*block, b| {
        const values = x[b * 32 ..][0..32];
        var high: F = @splat(0);
        inline for (0..4) |i| high = @max(high, @abs(@as(F, values[i * 8 ..][0..8].*)));
        const largest = @reduce(.Max, high);
        const factor: F = @splat(if (largest == 0) 0 else 127 / largest);
        var sum: I = @splat(0);
        inline for (0..4) |i| {
            const v: F = values[i * 8 ..][0..8].*;
            const bits: I = @bitCast(v * factor + magic);
            const rounded = (bits & @as(I, @splat(0x007fffff))) - @as(I, @splat(0x00400000));
            const q = @min(rounded, @as(I, @splat(127)));
            const stored: @Vector(8, i8) = @truncate(q);
            block.q[i * 8 ..][0..8].* = stored;
            // Not of `q`, which does not fit if the factor is infinite.
            sum += @as(I, stored);
        }
        block.d = @as(f16, @floatCast(largest / 127));
        block.sum = @reduce(.Add, sum);
    }
}

pub fn quantizeQ8K(x: []const f32, out: []Q8K) void {
    std.debug.assert(x.len == out.len * 256);
    const magic: F = @splat(12582912.0);
    for (out, 0..) |*block, b| {
        const values = x[b * 256 ..][0..256];
        var high: F = @splat(0);
        for (0..32) |i| high = @max(high, @abs(@as(F, values[i * 8 ..][0..8].*)));
        const magnitude = @reduce(.Max, high);
        if (magnitude == 0) {
            block.* = .{ .d = 0, .q = @splat(0), .sums = @splat(0) };
            continue;
        }
        // The sign of the first of the largest values decides.
        const largest = for (values) |v| {
            if (@abs(v) == magnitude) break v;
        } else magnitude;
        const inverse = -127.0 / largest;
        const factor: F = @splat(inverse);
        for (0..16) |g| {
            var q: @Vector(16, i32) = undefined;
            inline for (0..2) |half| {
                const v: F = values[g * 16 + half * 8 ..][0..8].*;
                const bits: I = @bitCast(v * factor + magic);
                const rounded = (bits & @as(I, @splat(0x007fffff))) - @as(I, @splat(0x00400000));
                const part = @min(rounded, @as(I, @splat(127)));
                q = if (half == 0) std.simd.join(part, @as(I, @splat(0))) else std.simd.join(std.simd.extract(q, 0, 8), part);
            }
            block.q[g * 16 ..][0..16].* = @as(@Vector(16, i8), @truncate(q));
            block.sums[g] = @truncate(@reduce(.Add, q));
        }
        block.d = 1 / inverse;
    }
}

pub fn dotF32(a: []const f32, b: []const f32) f32 {
    return dot(f32, a, b);
}

/// Four sums at once hide the delay of each addition.
inline fn dot(comptime T: type, a: []const T, b: []const f32) f32 {
    var sums: [4]F = @splat(@splat(0));
    var i: usize = 0;
    while (i + 32 <= b.len) : (i += 32) inline for (0..4) |k| {
        sums[k] = @mulAdd(F, wide(T, a[i + k * 8 ..][0..8]), b[i + k * 8 ..][0..8].*, sums[k]);
    };
    while (i + 8 <= b.len) : (i += 8) sums[0] = @mulAdd(F, wide(T, a[i..][0..8]), b[i..][0..8].*, sums[0]);
    var total = @reduce(.Add, (sums[0] + sums[1]) + (sums[2] + sums[3]));
    while (i < b.len) : (i += 1) total += @as(f32, a[i]) * b[i];
    return total;
}

inline fn wide(comptime T: type, v: *const [8]T) F {
    return @floatCast(@as(@Vector(8, T), v.*));
}

pub fn dotKeys(keys: []const f16, query: []const f32, scale: f32, out: []f32) void {
    for (out, 0..) |*o, i| o.* = scale * dot(f16, keys[i * query.len ..][0..query.len], query);
}

pub fn mixValues(values: []const f16, weights: []const f32, out: []f32) void {
    @memset(out, 0);
    const size = out.len;
    // Few enough positions at a time that they stay in the nearest cache for all columns.
    const span = 64;
    var first: usize = 0;
    while (first < weights.len) : (first += span) {
        const part = weights[first..@min(weights.len, first + span)];
        var column: usize = 0;
        while (column + 64 <= size) : (column += 64) mixColumns(8, values, size, first, column, part, out);
        while (column + 8 <= size) : (column += 8) mixColumns(1, values, size, first, column, part, out);
        while (column < size) : (column += 1) {
            for (part, first..) |w, p| out[column] += w * @as(f32, values[p * size + column]);
        }
    }
}

inline fn mixColumns(comptime n: usize, values: []const f16, size: usize, first: usize, column: usize, weights: []const f32, out: []f32) void {
    var sums: [n]F = undefined;
    inline for (0..n) |k| sums[k] = out[column + k * 8 ..][0..8].*;
    for (weights, first..) |w, p| {
        const row = values[p * size + column ..][0 .. n * 8];
        inline for (0..n) |k| sums[k] = @mulAdd(F, wide(f16, row[k * 8 ..][0..8]), @splat(w), sums[k]);
    }
    inline for (0..n) |k| out[column + k * 8 ..][0..8].* = sums[k];
}

pub fn toF16(x: []const f32, out: []f16) void {
    var i: usize = 0;
    while (i + 8 <= x.len) : (i += 8) out[i..][0..8].* = @as(@Vector(8, f16), @floatCast(@as(F, x[i..][0..8].*)));
    while (i < x.len) : (i += 1) out[i] = @floatCast(x[i]);
}

pub fn rmsNorm(x: []const f32, weights: []const f32, epsilon: f32, out: []f32) void {
    var sums: @Vector(8, f64) = @splat(0);
    var i: usize = 0;
    while (i + 8 <= x.len) : (i += 8) {
        const v: F = x[i..][0..8].*;
        sums += @as(@Vector(8, f64), @floatCast(v * v));
    }
    var sum = @reduce(.Add, sums);
    for (x[i..]) |v| sum += v * v;
    const mean: f32 = @floatCast(sum / @as(f64, @floatFromInt(x.len)));
    const scale = 1 / @sqrt(mean + epsilon);
    for (out, x, weights) |*o, v, w| o.* = v * scale * w;
}

/// The method is the one in Arm's optimised routines, which the reference uses too. The error is
/// below 2 units in the last place. Results below the smallest normal number become 0.
inline fn exp(x: F) F {
    const shift: F = @splat(0x1.8p23);
    const z = @mulAdd(F, x, @splat(0x1.715476p+0), shift);
    const n = z - shift;
    const b = @mulAdd(F, n, @splat(-0x1.7f7d1cp-20), @mulAdd(F, n, @splat(-0x1.62e4p-1), x));
    const power: F = @bitCast((@as(I, @bitCast(z)) << @splat(23)) +% @as(I, @bitCast(@as(F, @splat(1)))));
    const u = b * b;
    const high = @mulAdd(F, @as(F, @splat(0x1.0e4020p-7)), b, @splat(0x1.573e2ep-5));
    const middle = @mulAdd(F, @as(F, @splat(0x1.555e66p-3)), b, @splat(0x1.fffdb6p-2));
    const j = @mulAdd(F, @mulAdd(F, high, u, middle), u, @as(F, @splat(0x1.ffffecp-1)) * b);
    const result = @mulAdd(F, j, power, power);
    const zero: F = @splat(0);
    const infinity: F = @splat(std.math.inf(f32));
    return @select(f32, x < @as(F, @splat(-87.3)), zero, @select(f32, x > @as(F, @splat(88.3)), infinity, result));
}

pub fn softmax(x: []f32) void {
    var i: usize = 0;
    var highs: F = @splat(-std.math.inf(f32));
    while (i + 8 <= x.len) : (i += 8) highs = @max(highs, @as(F, x[i..][0..8].*));
    var max = @reduce(.Max, highs);
    for (x[i..]) |v| max = @max(max, v);

    var sum: f64 = 0;
    i = 0;
    while (i + 8 <= x.len) : (i += 8) {
        const e = exp(@as(F, x[i..][0..8].*) - @as(F, @splat(max)));
        x[i..][0..8].* = e;
        sum += @reduce(.Add, e);
    }
    for (x[i..]) |*v| {
        v.* = @exp(v.* - max);
        sum += v.*;
    }
    const scale: f32 = @floatCast(1 / sum);
    for (x) |*v| v.* *= scale;
}

pub fn siluGate(gate: []const f32, up: []const f32, out: []f32) void {
    const one: F = @splat(1);
    var i: usize = 0;
    while (i + 8 <= out.len) : (i += 8) {
        const g: F = gate[i..][0..8].*;
        out[i..][0..8].* = g / (one + exp(-g)) * @as(F, up[i..][0..8].*);
    }
    scalar.siluGate(gate[i..], up[i..], out[i..]);
}
