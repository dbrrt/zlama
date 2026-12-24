//! Compares every fast kernel with its scalar version, on random and extreme inputs and on lengths
//! that are not a multiple of the vector width.

const std = @import("std");
const zlama = @import("zlama");
const pack = zlama.pack;
const scalar = zlama.kernels.Kernels.scalar;
const best = zlama.kernels.Kernels.best;
const Q8K = zlama.kernels.Q8K;
const Q80 = zlama.kernels.Q80;
const gpa = std.testing.allocator;

var prng: std.Random.DefaultPrng = .init(0x7a6c616d61);
const random = prng.random();

const lengths = [_]usize{ 1, 7, 8, 9, 31, 32, 33, 64, 100, 128, 200, 257 };

/// Relative to the largest value that takes part in a sum.
fn expectClose(expected: []const f32, actual: []const f32, scale: f32, tolerance: f32) !void {
    for (expected, actual, 0..) |e, a, i| {
        if (@abs(e - a) <= tolerance * scale) continue;
        std.debug.print("value {d}: expected {e}, found {e}, tolerance {e}\n", .{ i, e, a, tolerance * scale });
        return error.TooDifferent;
    }
}

fn fill(x: []f32, scale: f32) void {
    for (x) |*v| v.* = random.floatNorm(f32) * scale;
}

fn randomActivations(comptime X: type, rows: []X, extreme: bool) !void {
    const x = try gpa.alloc(f32, rows.len * (if (X == Q80) 32 else 256));
    defer gpa.free(x);
    // Equal magnitudes give the largest possible integers, and equal signs the largest sums. The first value of a
    // block becomes -127, so the others become 127 if their sign differs from it.
    const len = x.len / rows.len;
    for (0..rows.len) |b| {
        const signs = random.enumValue(enum { random, equal, first_differs });
        for (x[b * len ..][0..len], 0..) |*v, i| v.* = if (!extreme) random.floatNorm(f32) else switch (signs) {
            .random => if (random.boolean()) 1 else -1,
            .equal => 1,
            .first_differs => if (i == 0) 1 else -1,
        };
    }
    if (X == Q80) scalar.quantizeQ80(x, rows) else scalar.quantizeQ8K(x, rows);
}

test "quantised products are exactly equal" {
    inline for (.{ pack.Q8_0x8, pack.Q4Kx8, pack.Q5Kx8, pack.Q6Kx8 }, .{ "packedQ80", "packedQ4K", "packedQ5K", "packedQ6K" }) |P, name| {
        const X = if (P == pack.Q8_0x8) Q80 else Q8K;
        for ([_]usize{ 1, 3 }) |blocks| for ([_]usize{ 1, 2, 3, 4, 5, 6, 11 }) |rows| for (0..9) |round| {
            const extreme = round < 3;
            const w = try gpa.alloc(P, blocks);
            defer gpa.free(w);
            random.bytes(std.mem.sliceAsBytes(w));
            for (w) |*block| {
                if (extreme) @memset(std.mem.asBytes(block), ([_]u8{ 0xFF, 0x80, 0 })[round]);
                // Weights use 6 bits for these scales.
                if (@hasField(P, "mins")) {
                    for (&block.scales) |*s| for (s) |*v| {
                        v.* &= 63;
                    };
                    for (std.mem.asBytes(&block.mins)) |*v| v.* &= 63;
                    for (&block.dmin) |*d| d.* = @floatCast(random.float(f32));
                }
                for (&block.d) |*d| d.* = @floatCast(random.float(f32));
            }
            const x = try gpa.alloc(X, rows * blocks);
            defer gpa.free(x);
            try randomActivations(X, x, extreme);
            // Space between the results shows whether a kernel writes outside its own.
            const stride = 11;
            const expected = try gpa.alloc(f32, rows * stride);
            defer gpa.free(expected);
            const actual = try gpa.alloc(f32, rows * stride);
            defer gpa.free(actual);
            @memset(expected, 42);
            @memset(actual, 42);
            @field(scalar, name)(w, x.ptr, rows, expected.ptr, stride);
            @field(best, name)(w, x.ptr, rows, actual.ptr, stride);
            try std.testing.expectEqualSlices(f32, expected, actual);
        };
    }
}

test "packed and stored weights give equal products" {
    inline for (.{ pack.Q8_0x8, pack.Q4Kx8, pack.Q5Kx8, pack.Q6Kx8 }, .{ .q8_0, .q4_k, .q5_k, .q6_k }) |P, format| {
        const X = if (P == pack.Q8_0x8) Q80 else Q8K;
        const blocks = if (P == pack.Q8_0x8) 16 else 2;
        const rows = 13;
        const source = try gpa.alloc(P.Source, rows * blocks);
        defer gpa.free(source);
        random.bytes(std.mem.sliceAsBytes(source));
        for (source) |*block| {
            block.d = 0.01;
            if (@hasField(P.Source, "dmin")) block.dmin = 0.02;
        }
        var m: zlama.model.Matrix = .{ .format = format, .rows = rows, .cols = 512, .data = std.mem.sliceAsBytes(source) };
        var x: [3 * blocks]X = undefined;
        try randomActivations(X, &x, false);
        const input: zlama.kernels.Input = if (X == Q80) .{ .q8_0 = &x } else .{ .q8k = &x };
        var expected: [3 * rows]f32 = undefined;
        var actual: [3 * rows]f32 = undefined;
        for (0..2) |piece| scalar.multiplyPiece(m, piece, input, 3, &expected);

        const groups = try gpa.alignedAlloc(u8, .@"32", pack.packedBytes(m));
        defer gpa.free(groups);
        pack.packGroups(m, groups, 0, 1);
        m.groups = groups;
        for (0..2) |piece| best.multiplyPiece(m, piece, input, 3, &actual);
        try std.testing.expectEqualSlices(f32, &expected, &actual);
    }
}

test "activation quantisation is exactly equal" {
    var x: [512]f32 = undefined;
    for (0..200) |round| {
        fill(&x, if (round % 2 == 0) 1 else 1e-20);
        // The largest magnitude twice, with both signs, and a block of zeros.
        if (round % 5 == 0) {
            x[random.uintLessThan(usize, 256)] = 9;
            x[random.uintLessThan(usize, 256)] = -9;
        }
        if (round % 7 == 0) @memset(x[256..], 0);
        var expected: [2]Q8K = undefined;
        var actual: [2]Q8K = undefined;
        scalar.quantizeQ8K(&x, &expected);
        best.quantizeQ8K(&x, &actual);
        try std.testing.expectEqualDeep(expected, actual);

        var expected_q80: [16]Q80 = undefined;
        var actual_q80: [16]Q80 = undefined;
        scalar.quantizeQ80(&x, &expected_q80);
        best.quantizeQ80(&x, &actual_q80);
        try std.testing.expectEqualDeep(expected_q80, actual_q80);
    }
}

test "activation quantisation survives damaged values" {
    // Damaged weights can produce any of these.
    const odd = [_]f32{
        std.math.nan(f32),          -std.math.nan(f32),     @bitCast(@as(u32, 0x7fffffff)), @bitCast(@as(u32, 0xff800001)),
        std.math.inf(f32),          -std.math.inf(f32),     std.math.floatMax(f32),         -std.math.floatMax(f32),
        std.math.floatTrueMin(f32), std.math.floatMin(f32),
    };
    for (odd) |value| for ([_]usize{ 1, 7, 256 }) |count| {
        var x: [256]f32 = undefined;
        fill(&x, 1);
        for (x[0..count]) |*v| v.* = value;
        inline for (.{ Q8K, Q80 }, .{ "quantizeQ8K", "quantizeQ80" }) |X, name| {
            var expected: [if (X == Q80) 8 else 1]X = undefined;
            var actual = expected;
            @field(scalar, name)(&x, &expected);
            @field(best, name)(&x, &actual);
            // The scales can be NaN, which is not equal to itself.
            for (expected, actual) |e, a| {
                try std.testing.expectEqualSlices(i8, &e.q, &a.q);
                if (X == Q80) try std.testing.expectEqual(e.sum, a.sum) else {
                    try std.testing.expectEqualSlices(i16, &e.sums, &a.sums);
                    try std.testing.expectEqualSlices(i16, &e.centres, &a.centres);
                }
            }
        }
    };
}

test "floating-point operations" {
    for (lengths) |n| for ([_]f32{ 1, 30 }) |scale| {
        const buffers = try gpa.alloc(f32, 6 * n);
        defer gpa.free(buffers);
        const a = buffers[0..n];
        const b = buffers[n..][0..n];
        const expected = buffers[2 * n ..][0..n];
        const actual = buffers[3 * n ..][0..n];
        fill(a, scale);
        fill(b, 1);
        const size: f32 = @floatFromInt(n);

        // Rounding errors add up over the length, at about 6e-8 of the products each.
        try expectClose(&.{scalar.dotF32(a, b)}, &.{best.dotF32(a, b)}, scale * size, 1e-6);

        scalar.rmsNorm(a, b, 1e-6, expected);
        best.rmsNorm(a, b, 1e-6, actual);
        try expectClose(expected, actual, 5, 1e-6);

        // The exponential is within 2 units in the last place.
        scalar.siluGate(a, b, expected);
        best.siluGate(a, b, actual);
        try expectClose(expected, actual, 5 * scale, 1e-6);

        @memcpy(expected, a);
        @memcpy(actual, a);
        scalar.softmax(expected);
        best.softmax(actual);
        try expectClose(expected, actual, 1, 1e-6);

        const half = try gpa.alloc(f16, 2 * n);
        defer gpa.free(half);
        scalar.toF16(a, half[0..n]);
        best.toF16(a, half[n..]);
        try std.testing.expectEqualSlices(f16, half[0..n], half[n..]);
    };
}

test "attention over the cache" {
    for (lengths) |size| for ([_]usize{ 1, 5, 64, 130 }) |positions| {
        const cache = try gpa.alloc(f16, size * positions);
        defer gpa.free(cache);
        for (cache) |*v| v.* = @floatCast(random.floatNorm(f32));
        const count = 5;
        // Space between the rows shows whether a kernel writes outside its own.
        const n = @max(size, positions) + 3;
        const x = try gpa.alloc(f32, 4 * count * n);
        defer gpa.free(x);
        fill(x[0 .. count * n], 1);
        const Rows = zlama.kernels.Rows;
        const in: Rows = .{ .data = x.ptr, .stride = n, .count = count };
        const expected: Rows = .{ .data = x[count * n ..].ptr, .stride = n, .count = count };
        const actual: Rows = .{ .data = x[2 * count * n ..].ptr, .stride = n, .count = count };
        const alone: Rows = .{ .data = x[3 * count * n ..].ptr, .stride = n, .count = count };

        for ([_]bool{ true, false }) |dot| {
            @memset(x[count * n ..], 7);
            const used = if (dot) positions else size;
            const terms: f32 = @floatFromInt(if (dot) size else positions);
            if (dot) scalar.dotKeys(cache, size, in, 0.5, expected) else scalar.mixValues(cache, size, in, expected);
            if (dot) best.dotKeys(cache, size, in, 0.5, actual) else best.mixValues(cache, size, in, actual);
            for (0..count) |r| {
                const one: Rows = .{ .data = in.row(r, n).ptr, .stride = 0, .count = 1 };
                const to: Rows = .{ .data = alone.row(r, n).ptr, .stride = 0, .count = 1 };
                if (dot) best.dotKeys(cache, size, one, 0.5, to) else best.mixValues(cache, size, one, to);
                try expectClose(expected.row(r, used), actual.row(r, used), terms + 7, 1e-6);
                // Tokens must get the same results alone as in a batch.
                try std.testing.expectEqualSlices(f32, alone.row(r, n), actual.row(r, n));
                for (actual.row(r, n)[used..]) |v| try std.testing.expectEqual(7, v);
            }
        }
    };
}

test "attention over a Q8_0 cache" {
    const formats = zlama.formats;
    for ([_]usize{ 32, 64, 128, 288 }) |size| for ([_]usize{ 1, 3, 17 }) |groups| for ([_]usize{ 1, 5, 12 }) |count| {
        const blocks = size / 32;
        const positions = groups * 8;
        const keys = try gpa.alloc(pack.Q8_0x8, groups * blocks);
        defer gpa.free(keys);
        const values = try gpa.alloc(formats.Q8_0, positions * blocks);
        defer gpa.free(values);
        random.bytes(std.mem.sliceAsBytes(keys));
        random.bytes(std.mem.sliceAsBytes(values));
        // Quantising never gives -128, which is stored as 0.
        for (keys) |*b| {
            for (&b.q) |*step| for (step) |*q| {
                q.* = @max(q.*, 1);
            };
            for (&b.d) |*d| d.* = @floatCast(random.float(f32) / 64);
        }
        for (values) |*b| b.d = @floatCast(random.float(f32) / 64);
        const queries = try gpa.alloc(Q80, count * blocks);
        defer gpa.free(queries);
        try randomActivations(Q80, queries, false);

        const Rows = zlama.kernels.Rows;
        const n = @max(size, positions) + 3;
        const x = try gpa.alloc(f32, 5 * count * n);
        defer gpa.free(x);
        @memset(x, 7);
        var rows: [5]Rows = undefined;
        for (&rows, 0..) |*r, i| r.* = .{ .data = x[i * count * n ..].ptr, .stride = n, .count = count };
        // Integer sums are exact, so these are equal.
        scalar.dotKeysQ80(keys, queries, 0.5, rows[0]);
        best.dotKeysQ80(keys, queries, 0.5, rows[1]);
        try std.testing.expectEqualSlices(f32, x[0 .. count * n], x[count * n ..][0 .. count * n]);

        scalar.mixValuesQ80(values, size, rows[0], rows[2]);
        best.mixValuesQ80(values, size, rows[0], rows[3]);
        const largest = std.mem.max(f32, x[0 .. count * n]);
        for (0..count) |r| {
            best.mixValuesQ80(values, size, rows[0].part(r, 1), rows[4].part(r, 1));
            try expectClose(rows[2].row(r, n), rows[3].row(r, n), 2 * largest * @as(f32, @floatFromInt(positions)) + 7, 1e-6);
            // Tokens must get the same results alone as in a batch.
            try std.testing.expectEqualSlices(f32, rows[4].row(r, n), rows[3].row(r, n));
        }
    };
}

test "extreme inputs of softmax and the gate" {
    var expected = [_]f32{ 0, -1000, -87, -103, -90, 0, -1, -50, 0 };
    var actual = expected;
    scalar.softmax(&expected);
    best.softmax(&actual);
    try expectClose(&expected, &actual, 1, 1e-6);

    const gate = [_]f32{ 1000, -1000, 88, -88, 100, -100, 0, -0.0 };
    const up: [8]f32 = @splat(1);
    var e: [8]f32 = undefined;
    var a: [8]f32 = undefined;
    scalar.siluGate(&gate, &up, &e);
    best.siluGate(&gate, &up, &a);
    try expectClose(&e, &a, 1000, 1e-6);
}
