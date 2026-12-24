//! The reference implementation of every calculation, written for clarity.
//!
//! It defines what is correct: faster versions are tested against it. The integer arithmetic is the
//! same as in llama.cpp, so results differ from it only in how floating-point sums are rounded.

const std = @import("std");
const formats = @import("formats.zig");
const pack = @import("../pack.zig");
const PositionScaling = @import("../model.zig").PositionScaling;

/// 256 activation values as 8-bit integers: value = d * q.
pub const Q8K = struct {
    d: f32,
    q: [256]i8,
    /// Sums of 16 values each. They let the products correct for a constant offset in the weights.
    sums: [16]i16,
    /// The sum of each 8 values times -32, which centres the products with Q6_K weights. The last
    /// place is not used: it lets the fast kernels read two values at once.
    centres: [33]i16,

    pub const zero: Q8K = .{ .d = 0, .q = @splat(0), .sums = @splat(0), .centres = @splat(0) };
};

/// Several rows of numbers that begin `stride` places apart.
pub const Rows = struct {
    data: [*]f32,
    stride: usize,
    count: usize,

    pub fn row(r: Rows, i: usize, size: usize) []f32 {
        std.debug.assert(i < r.count);
        return r.data[i * r.stride ..][0..size];
    }

    /// Only `count` of the rows, beginning with row `first`.
    pub fn part(r: Rows, first: usize, count: usize) Rows {
        std.debug.assert(first + count <= r.count);
        return .{ .data = r.data + first * r.stride, .stride = r.stride, .count = count };
    }

    /// The same rows without their first `column` numbers.
    pub fn from(r: Rows, column: usize) Rows {
        return .{ .data = r.data + column, .stride = r.stride, .count = r.count };
    }
};

/// 32 activation values, for products with Q8_0 weights: value = d * q.
pub const Q80 = struct {
    /// Rounded to F16, as the reference stores it.
    d: f32,
    q: [32]i8,
    /// The sum of the values. It lets the products correct for a constant offset in the weights.
    sum: i32,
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
            block.* = .zero;
            continue;
        }
        const inverse = -127.0 / largest;
        for (&block.q, values) |*q, v| q.* = @truncate(@min(127, nearest(inverse * v)));
        for (&block.sums, 0..) |*sum, i| {
            sum.* = 0;
            for (block.q[i * 16 ..][0..16]) |q| sum.* += q;
        }
        for (block.centres[0..32], 0..) |*centre, i| {
            var sum: i16 = 0;
            for (block.q[i * 8 ..][0..8]) |q| sum += q;
            // Only damaged values, which can give -128, do not fit.
            centre.* = sum *% -32;
        }
        block.centres[32] = 0;
        block.d = 1 / inverse;
    }
}

/// Quantises for products with Q8_0 weights, which use Q8_0 on both sides.
pub fn quantizeQ80(x: []const f32, out: []Q80) void {
    std.debug.assert(x.len == out.len * 32);
    for (out, 0..) |*block, b| {
        const values = x[b * 32 ..][0..32];
        var largest: f32 = 0;
        for (values) |v| largest = @max(largest, @abs(v));
        block.d = @as(f16, @floatCast(largest / 127));
        const inverse = if (largest == 0) 0 else 127 / largest;
        block.sum = 0;
        for (&block.q, values) |*q, v| {
            // Damaged weights can make a value NaN, whose bits can give more than 127.
            q.* = @truncate(@min(127, nearest(v * inverse)));
            block.sum += q.*;
        }
    }
}

pub fn dotQ80(weights: []const formats.Q8_0, x: []const Q80) f32 {
    var total: f32 = 0;
    for (weights, x) |*w, *a| {
        var sum: i32 = 0;
        for (w.q, a.q) |qw, qa| sum += @as(i32, qw) * qa;
        total += @as(f32, @floatFromInt(sum)) * (@as(f32, w.d) * a.d);
    }
    return total;
}

pub fn dotQ5K(weights: []const formats.Q5K, x: []const Q8K) f32 {
    var total: f32 = 0;
    for (weights, x) |*w, *a| {
        var sum: i32 = 0;
        var min_sum: i32 = 0;
        for (0..8) |g| {
            var group: i32 = 0;
            for (g * 32..(g + 1) * 32) |column| group += @as(i32, w.value(column)) * a.q[column];
            const sm = w.scaleMin(@intCast(g));
            sum += @as(i32, sm.scale) * group;
            min_sum += @as(i32, sm.min) * (@as(i32, a.sums[2 * g]) + a.sums[2 * g + 1]);
        }
        total += a.d * @as(f32, w.d) * @as(f32, @floatFromInt(sum));
        total -= a.d * @as(f32, w.dmin) * @as(f32, @floatFromInt(min_sum));
    }
    return total;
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

/// The product of 8 packed rows with each of `rows` activation rows, which lie one after another in
/// `x`. The 8 results for activation row i go to `out[i * stride]` and the places after it.
pub fn packedQ4K(blocks: []const pack.Q4Kx8, x: [*]const Q8K, rows: usize, out: [*]f32, stride: usize) void {
    packedWithMinimums(pack.Q4Kx8, blocks, x, rows, out, stride);
}

/// Like `packedQ4K`.
pub fn packedQ5K(blocks: []const pack.Q5Kx8, x: [*]const Q8K, rows: usize, out: [*]f32, stride: usize) void {
    packedWithMinimums(pack.Q5Kx8, blocks, x, rows, out, stride);
}

/// Like `packedQ4K`.
pub fn packedQ80(blocks: []const pack.Q8_0x8, x: [*]const Q80, rows: usize, out: [*]f32, stride: usize) void {
    for (0..rows) |i| for (0..pack.rows_per_group) |r| {
        var total: f32 = 0;
        for (blocks, x[i * blocks.len ..][0..blocks.len]) |*w, *a| {
            var sum: i32 = 0;
            for (a.q, 0..) |q, column| sum += w.value(r, column) * q;
            total += @as(f32, @floatFromInt(sum)) * (@as(f32, w.d[r]) * a.d);
        }
        out[i * stride + r] = total;
    };
}

fn packedWithMinimums(comptime P: type, blocks: []const P, x: [*]const Q8K, rows: usize, out: [*]f32, stride: usize) void {
    for (0..rows) |i| for (0..pack.rows_per_group) |r| {
        var total: f32 = 0;
        for (blocks, x[i * blocks.len ..][0..blocks.len]) |*w, *a| {
            var sum: i32 = 0;
            var min_sum: i32 = 0;
            for (0..8) |g| {
                var group: i32 = 0;
                for (g * 32..(g + 1) * 32) |column| group += w.value(r, column) * a.q[column];
                sum += @as(i32, w.scales[g][r]) * group;
                min_sum += @as(i32, w.mins[g / 2][r][g % 2]) * (@as(i32, a.sums[2 * g]) + a.sums[2 * g + 1]);
            }
            total += a.d * @as(f32, w.d[r]) * @as(f32, @floatFromInt(sum));
            total -= a.d * @as(f32, w.dmin[r]) * @as(f32, @floatFromInt(min_sum));
        }
        out[i * stride + r] = total;
    };
}

/// Like `packedQ4K`.
pub fn packedQ6K(blocks: []const pack.Q6Kx8, x: [*]const Q8K, rows: usize, out: [*]f32, stride: usize) void {
    for (0..rows) |i| for (0..pack.rows_per_group) |r| {
        var total: f32 = 0;
        for (blocks, x[i * blocks.len ..][0..blocks.len]) |*w, *a| {
            var sum: i32 = 0;
            for (0..16) |g| {
                var group: i32 = 0;
                for (g * 16..(g + 1) * 16) |column| group += w.value(r, column) * a.q[column];
                sum += @as(i32, w.scales[g][r]) * group;
            }
            total += a.d * @as(f32, w.d[r]) * @as(f32, @floatFromInt(sum));
        }
        out[i * stride + r] = total;
    };
}

/// out[i] = scale * (key i . query), for each query. The keys lie one after another and have `size`
/// values. The result for a query does not depend on the others.
pub fn dotKeys(keys: []const f16, size: usize, queries: Rows, scale: f32, out: Rows) void {
    const positions = keys.len / size;
    for (0..queries.count) |r| {
        for (out.row(r, positions), 0..) |*o, i| {
            var sum: f64 = 0;
            for (keys[i * size ..][0..size], queries.row(r, size)) |k, q| sum += @as(f64, @as(f32, k) * q);
            o.* = scale * @as(f32, @floatCast(sum));
        }
    }
}

/// out += the sum of weight i * value i, for each row of weights. The values lie one after another and
/// have `size` numbers. The result for a row does not depend on the others.
pub fn mixValues(values: []const f16, size: usize, weights: Rows, out: Rows) void {
    const positions = values.len / size;
    for (0..weights.count) |r| for (weights.row(r, positions), 0..) |w, i| {
        for (out.row(r, size), values[i * size ..][0..size]) |*o, v| o.* += w * @as(f32, v);
    };
}

/// Like `dotKeys`, for keys in Q8_0 that are packed in groups of 8 and queries that lie one after another.
/// Writes a result for each place in the groups.
pub fn dotKeysQ80(groups: []const pack.Q8_0x8, queries: []const Q80, scale: f32, out: Rows) void {
    const blocks = queries.len / out.count;
    for (0..groups.len / blocks) |g| {
        packedQ80(groups[g * blocks ..][0..blocks], queries.ptr, out.count, out.data + g * 8, out.stride);
        for (0..out.count) |r| for (out.row(r, g * 8 + 8)[g * 8 ..]) |*o| {
            o.* *= scale;
        };
    }
}

/// Like `mixValues`, for values in Q8_0.
pub fn mixValuesQ80(values: []const formats.Q8_0, size: usize, weights: Rows, out: Rows) void {
    const blocks = size / 32;
    for (0..weights.count) |r| for (weights.row(r, values.len / blocks), 0..) |w, i| {
        for (values[i * blocks ..][0..blocks], 0..) |*block, b| {
            var decoded: [32]f32 = undefined;
            block.decode(&decoded);
            for (out.row(r, size)[b * 32 ..][0..32], decoded) |*o, v| o.* += w * v;
        }
    };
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
pub fn rotaryAngles(position: u32, base: f32, scaling: ?PositionScaling, cos: []f32, sin: []f32) void {
    const size: f32 = @floatFromInt(2 * cos.len);
    const step = std.math.pow(f32, base, -2 / size);
    // Repeated multiplication rounds the same way as the reference.
    var angle: f32 = @floatFromInt(position);
    if (scaling) |y| {
        const ramp: Ramp = .init(y, size, base);
        const magnitude = yarnMagnitude(y);
        for (cos, sin, 0..) |*c, *s, i| {
            const mixed = ramp.mix(y, i, angle);
            c.* = @cos(mixed) * magnitude;
            s.* = @sin(mixed) * magnitude;
            angle *= step;
        }
    } else for (cos, sin) |*c, *s| {
        c.* = @cos(angle);
        s.* = @sin(angle);
        angle *= step;
    }
}

/// The angle between neighbouring positions for each pair of values, with position scaling.
pub fn rotarySteps(base: f32, y: PositionScaling, out: []f32) void {
    const size: f32 = @floatFromInt(2 * out.len);
    const ramp: Ramp = .init(y, size, base);
    for (out, 0..) |*o, i| {
        const angle = std.math.pow(f32, base, -2 * @as(f32, @floatFromInt(i)) / size);
        o.* = ramp.mix(y, i, angle);
    }
}

/// Blends slowed and unchanged angles; see `PositionScaling`.
const Ramp = struct {
    low: f32,
    high: f32,

    fn init(y: PositionScaling, size: f32, base: f32) Ramp {
        return .{
            .low = @max(0, @floor(rampEdge(y, y.beta_fast, size, base))),
            .high = @min(size - 1, @ceil(rampEdge(y, y.beta_slow, size, base))),
        };
    }

    fn mix(r: Ramp, y: PositionScaling, i: usize, angle: f32) f32 {
        const distance = (@as(f32, @floatFromInt(i)) - r.low) / @max(0.001, r.high - r.low);
        const unscaled = 1 - std.math.clamp(distance, 0, 1);
        const slowed = 1 / y.factor * angle;
        return slowed * (1 - unscaled) + angle * unscaled;
    }
};

/// The pair that turns `rotations` times over the original context.
fn rampEdge(y: PositionScaling, rotations: f32, size: f32, base: f32) f32 {
    const context: f32 = @floatFromInt(y.original_context);
    return size * @log(context / (rotations * 2 * std.math.pi)) / (2 * @log(base));
}

/// YaRN lengthens the rotated values by 1 + 0.1 ln(factor), and models can cancel that with their
/// log multiplier.
pub fn yarnMagnitude(y: PositionScaling) f32 {
    const usual = 1 + 0.1 * @log(y.factor);
    return usual / (1 + 0.1 * y.log_multiplier * @log(y.factor));
}

/// Rotates value i of the first half together with value i of the second half, as Qwen3 does.
pub fn rotateHalves(x: []f32, cos: []const f32, sin: []const f32) void {
    const half = x.len / 2;
    for (x[0..half], x[half..], cos, sin) |*a, *b, c, s| {
        const old_a = a.*;
        a.* = old_a * c - b.* * s;
        b.* = old_a * s + b.* * c;
    }
}

/// Rotates value 2i together with value 2i + 1, as Mistral 3 does.
pub fn rotateNeighbours(x: []f32, cos: []const f32, sin: []const f32) void {
    for (cos, sin, 0..) |c, s, i| {
        const a = x[2 * i];
        const b = x[2 * i + 1];
        x[2 * i] = a * c - b * s;
        x[2 * i + 1] = a * s + b * c;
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
    try expectEqual([3]i16{ -32 * (-127 + 64), 0, -32 * 32 }, out[0].centres[0..3].*);
    try expectEqual(Q8K.zero, out[1]);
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

    inline for (.{ formats.Q4K, formats.Q5K, formats.Q6K }, .{ dotQ4K, dotQ5K, dotQ6K }) |Block, dot| {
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

test "Q8_0 activations and products" {
    var x: [64]f32 = @splat(0);
    x[0] = 2;
    x[1] = -2;
    x[2] = 1;
    var a: [2]Q80 = undefined;
    quantizeQ80(&x, &a);
    try expectEqual(@as(f16, 2.0 / 127.0), a[0].d);
    try expectEqual([4]i8{ 127, -127, 64, 0 }, a[0].q[0..4].*); // 63.5 rounds to the even neighbour
    try expectEqual(64, a[0].sum);
    try expectEqual(Q80{ .d = 0, .q = @splat(0), .sum = 0 }, a[1]);

    const w: [2]formats.Q8_0 = .{ .{ .d = 0.5, .q = @splat(-128) }, .{ .d = 1, .q = @splat(1) } };
    try expectApprox(-128 * 64 * 0.5 * 2.0 / 127.0, dotQ80(&w, &a), 0.05);
}

test "small products" {
    try expectEqual(1 * 4 + 2 * 5 - 3 * 6, dotF32(&.{ 1, 2, 3 }, &.{ 4, 5, -6 }));
    var out: [2]f32 = undefined;
    var in = [_]f32{ 4, 0.25, 0.5, 3 };
    const queries: Rows = .{ .data = &in, .stride = 0, .count = 1 };
    const weights: Rows = .{ .data = in[2..], .stride = 0, .count = 1 };
    const results: Rows = .{ .data = &out, .stride = 0, .count = 1 };
    dotKeys(&.{ 0.5, 2, 1, -1 }, 2, queries, 2, results);
    try expectEqual([_]f32{ 5, 7.5 }, out);
    out = .{ 0, 10 };
    mixValues(&.{ 2, -4, 1, 1 }, 2, weights, results);
    try expectEqual([_]f32{ 4, 11 }, out);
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
    rotaryAngles(3, 100, null, &cos, &sin);
    // The second pair turns 100^(-1/2) = 1/10 as fast as the first.
    try expectApprox(@cos(3.0), cos[0], 1e-6);
    try expectApprox(@sin(0.3), sin[1], 1e-6);

    // A quarter turn takes (a, b) to (-b, a). The pairs are (1, 3) and (2, 4).
    var x = [_]f32{ 1, 2, 3, 4 };
    rotateHalves(&x, &.{ 0, 1 }, &.{ 1, 0 });
    try expectEqual([_]f32{ -3, 2, 1, 4 }, x);
    // Here the pairs are (1, 2) and (3, 4).
    x = .{ 1, 2, 3, 4 };
    rotateNeighbours(&x, &.{ 0, 1 }, &.{ 1, 0 });
    try expectEqual([_]f32{ -2, 1, 3, 4 }, x);
}

test "scaled rotary encoding" {
    // The settings of Ministral 3 with a head of 128 values.
    const y: PositionScaling = .{ .factor = 16, .original_context = 16384, .beta_fast = 32, .beta_slow = 1, .log_multiplier = 1 };
    var cos: [64]f32 = undefined;
    var sin: [64]f32 = undefined;
    rotaryAngles(5, 1e6, y, &cos, &sin);
    // The multiplier cancels the change in length.
    for (cos, sin) |c, s| try expectApprox(1, c * c + s * s, 1e-5);
    // The ramp covers pairs 20 to 37. The first pair is unchanged and the last is 16 times slower.
    try expectApprox(@sin(5.0), sin[0], 1e-6);
    try expectApprox(5.0 / 16.0 * std.math.pow(f32, 1e6, -63.0 / 64.0), sin[63], 1e-10);

    rotaryAngles(5, 1e6, .{ .factor = 16, .original_context = 16384, .beta_fast = 32, .beta_slow = 1, .log_multiplier = 0 }, &cos, &sin);
    const length = 1 + 0.1 * @log(16.0);
    try expectApprox(length * @cos(5.0), cos[0], 1e-6);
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
