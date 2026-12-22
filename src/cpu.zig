//! Checks at startup that the processor has the instructions that this program was built with.
//! Without the check, the program would stop with an unexplained "illegal instruction".

const std = @import("std");
const builtin = @import("builtin");
const Feature = std.Target.x86.Feature;

/// Where CPUID reports a feature.
const Bit = struct {
    feature: Feature,
    leaf: u32,
    subleaf: u32 = 0,
    register: enum { eax, ebx, ecx },
    bit: u5,
    /// The register state that the operating system must save for these instructions (XCR0).
    state: u32 = 0b110,
};

const bits = [_]Bit{
    .{ .feature = .avx, .leaf = 1, .register = .ecx, .bit = 28 },
    .{ .feature = .fma, .leaf = 1, .register = .ecx, .bit = 12 },
    .{ .feature = .f16c, .leaf = 1, .register = .ecx, .bit = 29 },
    .{ .feature = .avx2, .leaf = 7, .register = .ebx, .bit = 5 },
    .{ .feature = .bmi, .leaf = 7, .register = .ebx, .bit = 3, .state = 0 },
    .{ .feature = .bmi2, .leaf = 7, .register = .ebx, .bit = 8, .state = 0 },
    .{ .feature = .avxvnni, .leaf = 7, .subleaf = 1, .register = .eax, .bit = 4 },
    .{ .feature = .avx512f, .leaf = 7, .register = .ebx, .bit = 16, .state = 0b1110_0110 },
};

/// Returns the name of an instruction set that the program needs and the processor or the operating
/// system lacks.
pub fn missingFeature() ?[]const u8 {
    if (builtin.cpu.arch != .x86_64) return null;
    return firstMissing(builtin.cpu.features, isPresent);
}

fn firstMissing(needed: std.Target.Cpu.Feature.Set, present: *const fn (Bit) bool) ?[]const u8 {
    for (bits) |bit| {
        if (std.Target.x86.featureSetHas(needed, bit.feature) and !present(bit)) return @tagName(bit.feature);
    }
    return null;
}

const Registers = struct { eax: u32, ebx: u32, ecx: u32 };

fn isPresent(bit: Bit) bool {
    if (cpuid(0, 0).eax < bit.leaf) return false;
    const r = cpuid(bit.leaf, bit.subleaf);
    const value = switch (bit.register) {
        .eax => r.eax,
        .ebx => r.ebx,
        .ecx => r.ecx,
    };
    if ((value >> bit.bit) & 1 == 0) return false;
    if (bit.state == 0) return true;
    // XGETBV exists only if the operating system has turned on the saving of extended state.
    if ((cpuid(1, 0).ecx >> 27) & 1 == 0) return false;
    return enabledState() & bit.state == bit.state;
}

fn cpuid(leaf: u32, subleaf: u32) Registers {
    var eax: u32 = undefined;
    var ebx: u32 = undefined;
    var ecx: u32 = undefined;
    var edx: u32 = undefined;
    asm volatile ("cpuid"
        : [eax] "={eax}" (eax),
          [ebx] "={ebx}" (ebx),
          [ecx] "={ecx}" (ecx),
          [edx] "={edx}" (edx),
        : [leaf] "{eax}" (leaf),
          [subleaf] "{ecx}" (subleaf),
    );
    return .{ .eax = eax, .ebx = ebx, .ecx = ecx };
}

fn enabledState() u32 {
    var low: u32 = undefined;
    var high: u32 = undefined;
    asm volatile ("xgetbv"
        : [low] "={eax}" (low),
          [high] "={edx}" (high),
        : [index] "{ecx}" (@as(u32, 0)),
    );
    return low;
}

test "missing instructions are named" {
    if (builtin.cpu.arch != .x86_64) return error.SkipZigTest;
    const needed = std.Target.x86.featureSet(&.{ .avx2, .avxvnni });
    const Fake = struct {
        fn all(_: Bit) bool {
            return true;
        }
        fn noVnni(bit: Bit) bool {
            return bit.feature != .avxvnni;
        }
        fn noAvx512(bit: Bit) bool {
            return bit.feature != .avx512f;
        }
    };
    try std.testing.expectEqual(null, firstMissing(needed, Fake.all));
    try std.testing.expectEqualStrings("avxvnni", firstMissing(needed, Fake.noVnni).?);
    // An instruction set that the program does not use does not matter.
    try std.testing.expectEqual(null, firstMissing(needed, Fake.noAvx512));
    // This test program runs, so its own instructions are present.
    try std.testing.expectEqual(null, missingFeature());
}
