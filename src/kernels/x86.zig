//! AVX2 versions of the calculations in `scalar.zig`, with AVX-VNNI if the target has it.
//!
//! Products with quantised weights give exactly the same result as the scalar versions, because the
//! integer sums are exact and the floating-point steps are taken in the same order. The other
//! operations differ slightly; tests/kernels_diff.zig holds the tolerances.

const std = @import("std");
const builtin = @import("builtin");
const pack = @import("../pack.zig");
const formats = @import("formats.zig");
const scalar = @import("scalar.zig");
const Q8K = scalar.Q8K;
const Q80 = scalar.Q80;
const Rows = scalar.Rows;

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

/// Adds the products of 2 pairs of 16-bit numbers to each lane.
inline fn dot2(sum: I, a: I, b: I) I {
    if (has_vnni) return asm ("{vex} vpdpwssd %[b], %[a], %[sum]"
        : [sum] "=x" (-> I),
        : [_] "0" (sum),
          [a] "x" (a),
          [b] "x" (b),
    );
    return sum +% madd(@bitCast(a), @bitCast(b));
}

/// Repeats two 16-bit numbers in every lane.
inline fn repeat2(values: *const [2]i16) I {
    return @splat(@as(i32, @bitCast(values.*)));
}

/// Repeats 4 activation values in every lane.
inline fn repeat4(values: *const [4]i8) B {
    return @bitCast(@as(@Vector(8, u32), @splat(@as(u32, @bitCast(values.*)))));
}

inline fn toFloats(v: *const [8]f16) F {
    return @floatCast(@as(@Vector(8, f16), v.*));
}

/// Number of activation rows that are multiplied at once. More rows share the work of unpacking the
/// weights, but the sums of all rows, the weights and a temporary must fit in 16 registers.
const tile = 6;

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
    switch (rows - row) {
        0 => {},
        inline 1...tile - 1 => |n| kernel(n, blocks, x + row * blocks.len, out + row * stride, stride),
        else => unreachable,
    }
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
    @setEvalBranchQuota(20_000);
    const low: B = @splat(15);
    var totals: [n]F = @splat(@splat(0));
    for (blocks, 0..) |*w, b| {
        var a: [n]*const Q8K = undefined;
        inline for (0..n) |i| a[i] = &x[i * blocks.len + b];
        @prefetch(@as([*]const u8, @ptrCast(w)) + 2 * @sizeOf(P), .{});

        var sums: [n]I = @splat(@splat(0));
        inline for (0..8) |g| {
            const scales: I = @as(@Vector(8, u8), w.scales[g]);
            // The sum of 16 columns of Q4_K is at most 16 * 15 * 127, which fits in 16 bits. One instruction
            // can then multiply it by the scale and add it. The larger values of Q5_K need 32 bits.
            const parts = if (P == pack.Q4Kx8) 2 else 1;
            inline for (0..parts) |part| {
                var group: [n]I = @splat(@splat(0));
                inline for (part * 4 / parts..(part + 1) * 4 / parts) |pair| {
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
                // The upper half of each scale is 0, so only the lower 16 bits of a sum count.
                inline for (0..n) |i| sums[i] = if (P == pack.Q4Kx8) dot2(sums[i], group[i], scales) else sums[i] +% group[i] *% scales;
            }
        }
        addBlock(n, w, a, &sums, &totals);
    }
    inline for (0..n) |i| out[i * stride ..][0..8].* = totals[i];
}

/// totals += d * sums - dmin * minimums, for formats with minimums.
inline fn addBlock(comptime n: usize, w: anytype, a: [n]*const Q8K, sums: *const [n]I, totals: *[n]F) void {
    // The sums of 32 columns, as 16 bits. Pairs of them are at 0, 1, 4 and 5, counting in 32 bits.
    var pairs: [n][8]i32 align(32) = undefined;
    inline for (0..n) |i| {
        pairs[i] = asm ("vpackssdw %[s], %[s], %[out]"
            : [out] "=x" (-> I),
            : [s] "x" (madd(a[i].sums, @splat(1))),
        );
    }
    var min_sums: [n]I = @splat(@splat(0));
    inline for (0..4, .{ 0, 1, 4, 5 }) |pair, at| {
        const mins: I = @bitCast(@as(@Vector(16, i16), @as(@Vector(16, u8), @bitCast(w.mins[pair]))));
        inline for (0..n) |i| min_sums[i] = dot2(min_sums[i], mins, @splat(pairs[i][at]));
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

/// The stored values are 32 too high, which `centres` corrects. The sum of 8 columns then fits in 16
/// bits, and one instruction can multiply it by the scale and add it.
fn kernelQ6K(comptime n: usize, blocks: []const pack.Q6Kx8, x: [*]const Q8K, out: [*]f32, stride: usize) void {
    @setEvalBranchQuota(20_000);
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
            const scales: I = @as(@Vector(8, i8), w.scales[g]);
            // The upper half of each sum is not used, so it is multiplied by 0.
            const factors = scales & @as(I, @splat(0xffff));
            inline for (0..2) |half| {
                const bytes: B = w.low[g][half];
                const first = (bytes & low) | ((if (half == 0) high << @splat(4) else high) & upper);
                const second = ((bytes >> @splat(4)) & low) | ((if (half == 0) high << @splat(2) else high >> @splat(2)) & upper);
                const at = g * 16 + half * 8;
                inline for (0..n) |i| {
                    var sum = repeat2(a[i].centres[g * 2 + half ..][0..2]);
                    sum = dot4(sum, first, repeat4(a[i].q[at..][0..4]));
                    sum = dot4(sum, second, repeat4(a[i].q[at + 4 ..][0..4]));
                    sums[i] = dot2(sums[i], sum, factors);
                }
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
    @setEvalBranchQuota(20_000);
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
            block.* = .zero;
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
            const halves: [2]@Vector(8, i16) = @bitCast(@as(@Vector(16, i16), @as(@Vector(16, i8), block.q[g * 16 ..][0..16].*)));
            const first = @reduce(.Add, halves[0]);
            const second = @reduce(.Add, halves[1]);
            block.sums[g] = first + second;
            block.centres[g * 2] = first *% -32;
            block.centres[g * 2 + 1] = second *% -32;
        }
        block.centres[32] = 0;
        block.d = 1 / inverse;
    }
}

pub fn dotF32(a: []const f32, b: []const f32) f32 {
    return dot(f32, a, b);
}

/// Four sums at once hide the delay of each addition.
inline fn dot(comptime T: type, a: []const T, b: []const f32) f32 {
    var total = @reduce(.Add, partialSums(T, a.ptr, b));
    for (b.len / 8 * 8..b.len) |i| total += @as(f32, a[i]) * b[i];
    return total;
}

/// The products of all whole vectors, added up in 8 parts.
inline fn partialSums(comptime T: type, a: [*]const T, b: []const f32) F {
    var sums: [4]F = @splat(@splat(0));
    var i: usize = 0;
    while (i + 32 <= b.len) : (i += 32) inline for (0..4) |k| {
        sums[k] = @mulAdd(F, wide(T, a[i + k * 8 ..][0..8]), b[i + k * 8 ..][0..8].*, sums[k]);
    };
    while (i + 8 <= b.len) : (i += 8) sums[0] = @mulAdd(F, wide(T, a[i..][0..8]), b[i..][0..8].*, sums[0]);
    return (sums[0] + sums[1]) + (sums[2] + sums[3]);
}

/// The sums of the 8 numbers in each vector, in exactly the order of `@reduce`. So a result does not
/// depend on whether it is calculated alone.
inline fn addUp8(v: [8]F) F {
    // Swaps rows and columns, so that each vector holds one number of every sum.
    var x = v;
    inline for (.{ 4, 2, 1 }) |distance| {
        const from = x;
        inline for (0..8) |i| {
            if (i & distance != 0) continue;
            // Negative places are in the second vector.
            const masks = comptime blk: {
                var m: [2][8]i32 = undefined;
                for (0..8) |k| {
                    const own = k & distance == 0;
                    m[0][k] = if (own) k else ~@as(i32, k - distance);
                    m[1][k] = if (own) k + distance else ~@as(i32, k);
                }
                break :blk m;
            };
            x[i] = @shuffle(f32, from[i], from[i + distance], masks[0]);
            x[i + distance] = @shuffle(f32, from[i], from[i + distance], masks[1]);
        }
    }
    var total = x[0];
    inline for (1..8) |i| total += x[i];
    return total;
}

inline fn wide(comptime T: type, v: *const [8]T) F {
    return @floatCast(@as(@Vector(8, T), v.*));
}

/// Several rows can share cached keys or values that were converted from F16 once. This is the
/// number of cached rows converted at a time, and the largest size of one.
const shared_rows = 16;
const shared_size = 256;

/// Calls `function` for parts of the cached rows and each of `count` rows that need them.
inline fn shareCached(cached: []const f16, size: usize, count: usize, context: anytype, comptime function: anytype) void {
    const positions = cached.len / size;
    if (count == 1 or size > shared_size) {
        for (0..count) |r| function(context, f16, cached.ptr, 0, positions, r);
        return;
    }
    var floats: [shared_rows * shared_size]f32 align(32) = undefined;
    var first: usize = 0;
    while (first < positions) : (first += shared_rows) {
        const rows = @min(shared_rows, positions - first);
        const part = cached[first * size ..][0 .. rows * size];
        var i: usize = 0;
        while (i + 8 <= part.len) : (i += 8) floats[i..][0..8].* = wide(f16, part[i..][0..8]);
        while (i < part.len) : (i += 1) floats[i] = part[i];
        for (0..count) |r| function(context, f32, &floats, first, rows, r);
    }
}

pub fn dotKeys(keys: []const f16, size: usize, queries: Rows, scale: f32, out: Rows) void {
    const Work = struct {
        size: usize,
        queries: Rows,
        scale: f32,
        out: Rows,

        inline fn part(c: @This(), comptime T: type, rows: [*]const T, first: usize, count: usize, r: usize) void {
            const query = c.queries.row(r, c.size);
            const results = c.out.row(r, first + count)[first..];
            const done = switch (c.size) {
                // The usual sizes, for which the compiler can unroll everything.
                inline 64, 128 => |fixed| dotEights(T, fixed, rows, query[0..fixed], c.scale, results),
                else => 0,
            };
            for (results[done..], done..) |*o, i| o.* = c.scale * dot(T, rows[i * c.size ..][0..c.size], query);
        }
    };
    shareCached(keys, size, queries.count, Work{ .size = size, .queries = queries, .scale = scale, .out = out }, Work.part);
}

/// Calculates 8 results at a time, and returns how many it did.
fn dotEights(comptime T: type, comptime size: usize, rows: [*]const T, query: *const [size]f32, scale: f32, results: []f32) usize {
    @setEvalBranchQuota(20_000);
    const q: [size / 8]F = @bitCast(query.*);
    var done: usize = 0;
    while (done + 8 <= results.len) : (done += 8) {
        var totals: [8]F = undefined;
        inline for (0..8) |k| {
            const key = rows + (done + k) * size;
            var sums: [4]F = @splat(@splat(0));
            inline for (0..size / 8) |i| sums[i % 4] = @mulAdd(F, wide(T, key[i * 8 ..][0..8]), q[i], sums[i % 4]);
            totals[k] = (sums[0] + sums[1]) + (sums[2] + sums[3]);
        }
        results[done..][0..8].* = @as(F, @splat(scale)) * addUp8(totals);
    }
    return done;
}

pub fn mixValues(values: []const f16, size: usize, weights: Rows, out: Rows) void {
    const Work = struct {
        size: usize,
        weights: Rows,
        out: Rows,

        inline fn part(c: @This(), comptime T: type, rows: [*]const T, first: usize, count: usize, r: usize) void {
            mixRows(T, rows, c.size, c.weights.row(r, first + count)[first..], c.out.row(r, c.size));
        }
    };
    shareCached(values, size, weights.count, Work{ .size = size, .weights = weights, .out = out }, Work.part);
}

pub fn dotKeysQ80(groups: []const pack.Q8_0x8, queries: []const Q80, scale: f32, out: Rows) void {
    const blocks = queries.len / out.count;
    for (0..groups.len / blocks) |g| {
        @prefetch(@as([*]const u8, @ptrCast(groups.ptr + (g + 4) * blocks)), .{});
        tiled(kernelQ80, groups[g * blocks ..][0..blocks], queries.ptr, out.count, out.data + g * 8, out.stride);
        for (0..out.count) |r| {
            const results = out.data[r * out.stride + g * 8 ..][0..8];
            results.* = @as(F, results.*) * @as(F, @splat(scale));
        }
    }
}

pub fn mixValuesQ80(values: []const formats.Q8_0, size: usize, weights: Rows, out: Rows) void {
    const blocks = size / 32;
    const positions = values.len / blocks;
    // The values become numbers once for all rows.
    var floats: [shared_rows * shared_size]f32 align(32) = undefined;
    if (size > floats.len) return scalar.mixValuesQ80(values, size, weights, out);
    const at_once = floats.len / size;
    var first: usize = 0;
    while (first < positions) : (first += at_once) {
        const count = @min(at_once, positions - first);
        for (values[first * blocks ..][0 .. count * blocks], 0..) |*block, b| {
            const d: F = @splat(@as(f32, block.d));
            inline for (0..4) |i| {
                const q: I = @as(@Vector(8, i8), block.q[i * 8 ..][0..8].*);
                floats[b * 32 + i * 8 ..][0..8].* = d * @as(F, @floatFromInt(q));
            }
        }
        for (0..weights.count) |r| mixRows(f32, &floats, size, weights.row(r, first + count)[first..], out.row(r, size));
    }
}

fn mixRows(comptime T: type, values: [*]const T, size: usize, weights: []const f32, out: []f32) void {
    // Few enough positions at a time that they stay in the nearest cache for all columns.
    const span = 64;
    var first: usize = 0;
    while (first < weights.len) : (first += span) {
        const part = weights[first..@min(weights.len, first + span)];
        var column: usize = 0;
        while (column + 64 <= size) : (column += 64) mixColumns(T, 8, values, size, first, column, part, out);
        while (column + 8 <= size) : (column += 8) mixColumns(T, 1, values, size, first, column, part, out);
        while (column < size) : (column += 1) {
            for (part, first..) |w, p| out[column] += w * @as(f32, values[p * size + column]);
        }
    }
}

inline fn mixColumns(comptime T: type, comptime n: usize, values: [*]const T, size: usize, first: usize, column: usize, weights: []const f32, out: []f32) void {
    var sums: [n]F = undefined;
    inline for (0..n) |k| sums[k] = out[column + k * 8 ..][0..8].*;
    for (weights, first..) |w, p| {
        const row = values[p * size + column ..][0 .. n * 8];
        inline for (0..n) |k| sums[k] = @mulAdd(F, wide(T, row[k * 8 ..][0..8]), @splat(w), sums[k]);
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
