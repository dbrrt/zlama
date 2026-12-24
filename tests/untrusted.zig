//! Random damage to a whole model file must never crash zlama, also when it loads and runs. The seeds are
//! fixed, so a failure can be repeated.

const std = @import("std");
const zlama = @import("zlama");
const builder = @import("gguf_builder.zig");
const tiny = @import("tiny_model.zig");
const gpa = std.testing.allocator;

test "random damage to a model never crashes" {
    const bytes = try (builder.File{ .metadata = &tiny.metadata, .tensors = &tiny.tensors, .seed = 1 }).write(gpa);
    defer gpa.free(bytes);
    const damaged = try gpa.alignedAlloc(u8, .@"64", bytes.len);
    defer gpa.free(damaged);
    var loaded: usize = 0;
    var refused: usize = 0;
    for (0..4000) |seed| {
        var prng: std.Random.DefaultPrng = .init(seed);
        const random = prng.random();
        @memcpy(damaged, bytes);
        // Most of the damage goes to the part that is parsed.
        const reach = if (random.boolean()) bytes.len else @min(bytes.len, 1500);
        for (0..random.intRangeAtMost(usize, 1, 6)) |_| {
            const at = random.uintLessThan(usize, reach);
            switch (random.uintLessThan(u8, 3)) {
                0 => damaged[at] = random.int(u8),
                1 => damaged[at] ^= @as(u8, 1) << random.int(u3),
                // A length or an offset with an extreme value.
                else => if (at + 8 <= bytes.len) std.mem.writeInt(u64, damaged[at..][0..8], switch (random.uintLessThan(u8, 4)) {
                    0 => 0,
                    1 => std.math.maxInt(u64),
                    2 => std.math.maxInt(i64),
                    else => random.uintLessThan(u64, 2 * bytes.len),
                }, .little),
            }
        }
        var diag: zlama.Diagnostic = .{};
        var model = zlama.model.Model.load(gpa, damaged, &diag) catch |err| {
            if (err == error.OutOfMemory) return err;
            try std.testing.expect(diag.message().len > 0);
            refused += 1;
            continue;
        };
        defer model.deinit();
        loaded += 1;
        var s = zlama.session.Session.init(gpa, &model, &zlama.kernels.Kernels.best, .{ .context = 4 }, &diag) catch continue;
        defer s.deinit(gpa);
        const scores = try s.process(&.{ 0, 1 });
        try std.testing.expect(zlama.session.greedy(scores) < scores.len);
    }
    // Otherwise this has tested only one of the two.
    try std.testing.expect(loaded > 100 and refused > 100);
}
