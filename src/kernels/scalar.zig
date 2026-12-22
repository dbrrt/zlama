//! The reference implementation of every calculation, written for clarity.
//!
//! It defines what is correct: faster versions are tested against it. The integer arithmetic is the
//! same as in llama.cpp, so results differ from it only in how floating-point sums are rounded.

const std = @import("std");
const formats = @import("formats.zig");

/// 256 activation values as 8-bit integers: value = d * q.
pub const Q8K = struct {
    d: f32,
    q: [256]i8,
    /// Sums of 16 values each. They let the products correct for a constant offset in the weights.
    sums: [16]i16,
};

/// Rounds to the nearest integer, and halves to the even one, as the reference does.
fn nearest(x: f32) i32 {
    // Adding 1.5 * 2^23 leaves the rounded integer in the lowest 23 bits.
    const bits: u32 = @bitCast(x + 12582912.0);
    return @as(i32, @intCast(bits & 0x007fffff)) - 0x00400000;
}

pub fn quantizeQ8K(x: []const f32, out: []Q8K) void {
    std.debug.assert(x.len == out.len * 256);
    for (out, 0..) |*block, b| {
        const values = x[b * 256 ..][0..256];
        var largest: f32 = 0;
        for (values) |v| if (@abs(v) > @abs(largest)) {
            largest = v;
        };
        if (largest == 0) {
            block.* = .{ .d = 0, .q = @splat(0), .sums = @splat(0) };
            continue;
        }
        const inverse = -127.0 / largest;
        for (&block.q, values) |*q, v| q.* = @truncate(@min(127, nearest(inverse * v)));
        for (&block.sums, 0..) |*sum, i| {
            sum.* = 0;
            for (block.q[i * 16 ..][0..16]) |q| sum.* += q;
        }
        block.d = 1 / inverse;
    }
}

pub fn dotQ4K(weights: []const formats.Q4K, x: []const Q8K) f32 {
    var total: f32 = 0;
    for (weights, x) |*w, *a| {
        var sum: i32 = 0;
        var min_sum: i32 = 0;
        for (0..8) |g| {
            var group: i32 = 0;
            for (0..32) |i| {
                const byte = w.q[g / 2 * 32 + i];
                const q = if (g % 2 == 0) byte & 15 else byte >> 4;
                group += @as(i32, q) * a.q[g * 32 + i];
            }
            const sm = w.scaleMin(@intCast(g));
            sum += @as(i32, sm.scale) * group;
            min_sum += @as(i32, sm.min) * (@as(i32, a.sums[2 * g]) + a.sums[2 * g + 1]);
        }
        total += a.d * @as(f32, w.d) * @as(f32, @floatFromInt(sum));
        total -= a.d * @as(f32, w.dmin) * @as(f32, @floatFromInt(min_sum));
    }
    return total;
}

pub fn dotQ6K(weights: []const formats.Q6K, x: []const Q8K) f32 {
    var total: f32 = 0;
    for (weights, x) |*w, *a| {
        var q: [256]i32 = undefined;
        w.unpack(&q);
        var sum: i32 = 0;
        for (w.scales, 0..) |scale, g| {
            var group: i32 = 0;
            for (q[g * 16 ..][0..16], a.q[g * 16 ..][0..16]) |qw, qa| group += qw * qa;
            sum += @as(i32, scale) * group;
        }
        total += a.d * @as(f32, w.d) * @as(f32, @floatFromInt(sum));
    }
    return total;
}

pub fn dotF32(a: []const f32, b: []const f32) f32 {
    var sum: f64 = 0;
    for (a, b) |x, y| sum += @as(f64, x) * y;
    return @floatCast(sum);
}

pub fn dotF16(a: []const f16, b: []const f16) f32 {
    var sum: f64 = 0;
    for (a, b) |x, y| sum += @as(f64, @as(f32, x) * @as(f32, y));
    return @floatCast(sum);
}

/// out += scale * x
pub fn addScaledF16(out: []f32, x: []const f16, scale: f32) void {
    for (out, x) |*o, v| o.* += scale * @as(f32, v);
}

pub fn toF16(x: []const f32, out: []f16) void {
    for (out, x) |*o, v| o.* = @floatCast(v);
}

/// Scales `x` to a mean square of 1, then multiplies it by `weights`.
pub fn rmsNorm(x: []const f32, weights: []const f32, epsilon: f32, out: []f32) void {
    var sum: f64 = 0;
    for (x) |v| sum += v * v;
    const mean: f32 = @floatCast(sum / @as(f64, @floatFromInt(x.len)));
    const scale = 1 / @sqrt(mean + epsilon);
    for (out, x, weights) |*o, v, w| o.* = v * scale * w;
}

/// The cosine and sine for each pair of values in a head, at one position.
pub fn rotaryAngles(position: u32, base: f32, cos: []f32, sin: []f32) void {
    const step = std.math.pow(f32, base, -1.0 / @as(f32, @floatFromInt(cos.len)));
    // Repeated multiplication rounds the same way as the reference.
    var angle: f32 = @floatFromInt(position);
    for (cos, sin) |*c, *s| {
        c.* = @cos(angle);
        s.* = @sin(angle);
        angle *= step;
    }
}

/// Rotates value i of the first half together with value i of the second half.
pub fn rotate(x: []f32, cos: []const f32, sin: []const f32) void {
    const half = x.len / 2;
    for (x[0..half], x[half..], cos, sin) |*a, *b, c, s| {
        const old_a = a.*;
        a.* = old_a * c - b.* * s;
        b.* = old_a * s + b.* * c;
    }
}

pub fn softmax(x: []f32) void {
    var max = -std.math.inf(f32);
    for (x) |v| max = @max(max, v);
    var sum: f64 = 0;
    for (x) |*v| {
        v.* = @exp(v.* - max);
        sum += v.*;
    }
    const scale: f32 = @floatCast(1 / sum);
    for (x) |*v| v.* *= scale;
}

/// out = silu(gate) * up
pub fn siluGate(gate: []const f32, up: []const f32, out: []f32) void {
    for (out, gate, up) |*o, g, u| o.* = g / (1 + @exp(-g)) * u;
}

pub fn add(out: []f32, x: []const f32) void {
    for (out, x) |*o, v| o.* += v;
}

const expectEqual = std.testing.expectEqual;
const expectApprox = std.testing.expectApproxEqAbs;

test "activation quantisation" {
    var x: [512]f32 = @splat(0);
    x[0] = -2; // the largest magnitude always becomes -127
    x[1] = 1;
    x[17] = 0.5;
    var out: [2]Q8K = undefined;
    quantizeQ8K(&x, &out);
    try expectApprox(2.0 / 127.0, out[0].d, 1e-9);
    try expectEqual(-127, out[0].q[0]);
    try expectEqual(64, out[0].q[1]); // 63.5 rounds to the even neighbour
    try expectEqual(32, out[0].q[17]); // 31.75
    try expectEqual(-127 + 64, out[0].sums[0]);
    try expectEqual(32, out[0].sums[1]);
    try expectEqual(Q8K{ .d = 0, .q = @splat(0), .sums = @splat(0) }, out[1]);
}

test "rounding" {
    try expectEqual(2, nearest(2.5));
    try expectEqual(4, nearest(3.5));
    try expectEqual(-2, nearest(-2.5));
    try expectEqual(-3, nearest(-2.6));
}

/// Fills a block with random bits and a usable scale.
fn randomBlock(comptime T: type, random: std.Random) T {
    var block: T = undefined;
    random.bytes(std.mem.asBytes(&block));
    block.d = 0.01;
    if (@hasField(T, "dmin")) block.dmin = 0.02;
    return block;
}

test "quantised products equal products of the decoded values" {
    var prng: std.Random.DefaultPrng = .init(1);
    const random = prng.random();
    var x: [512]f32 = undefined;
    for (&x) |*v| v.* = random.floatNorm(f32);
    var a: [2]Q8K = undefined;
    quantizeQ8K(&x, &a);

    inline for (.{ formats.Q4K, formats.Q6K }, .{ dotQ4K, dotQ6K }) |Block, dot| {
        var weights: [2]Block = undefined;
        for (&weights) |*w| w.* = randomBlock(Block, random);
        var expected: f64 = 0;
        for (&weights, &a) |*w, *block| {
            var decoded: [256]f32 = undefined;
            w.decode(&decoded);
            for (decoded, block.q) |v, q| expected += @as(f64, v) * block.d * @as(f32, q);
        }
        try expectApprox(@as(f32, @floatCast(expected)), dot(&weights, &a), 1e-3);
    }
}

test "small products" {
    try expectEqual(1 * 4 + 2 * 5 - 3 * 6, dotF32(&.{ 1, 2, 3 }, &.{ 4, 5, -6 }));
    try expectEqual(0.5 * 4 + 2 * 0.25, dotF16(&.{ 0.5, 2 }, &.{ 4, 0.25 }));
    var out = [_]f32{ 1, 1 };
    addScaledF16(&out, &.{ 2, -4 }, 0.5);
    try expectEqual([_]f32{ 2, -1 }, out);
}

test "norm" {
    var out: [2]f32 = undefined;
    // The mean square of 1 and 7 is 25.
    rmsNorm(&.{ 1, 7 }, &.{ 10, 100 }, 0, &out);
    try expectApprox(2, out[0], 1e-6);
    try expectApprox(140, out[1], 1e-4);
}

test "rotary encoding" {
    var cos: [2]f32 = undefined;
    var sin: [2]f32 = undefined;
    rotaryAngles(3, 100, &cos, &sin);
    // The second pair turns 100^(-1/2) = 1/10 as fast as the first.
    try expectApprox(@cos(3.0), cos[0], 1e-6);
    try expectApprox(@sin(0.3), sin[1], 1e-6);

    // A quarter turn takes (a, b) to (-b, a). The pairs are (1, 3) and (2, 4).
    var x = [_]f32{ 1, 2, 3, 4 };
    rotate(&x, &.{ 0, 1 }, &.{ 1, 0 });
    try expectEqual([_]f32{ -3, 2, 1, 4 }, x);
}

test "softmax and gate" {
    var x = [_]f32{ 1000, 1000 + @log(3.0) };
    softmax(&x);
    try expectApprox(0.25, x[0], 1e-4);
    try expectApprox(0.75, x[1], 1e-4);

    var out: [3]f32 = undefined;
    siluGate(&.{ 0, 1, -200 }, &.{ 5, 2, 1 }, &out);
    try expectEqual(0, out[0]);
    try expectApprox(2.0 / (1.0 + @exp(-1.0)), out[1], 1e-6);
    try expectApprox(0, out[2], 1e-30);
}
