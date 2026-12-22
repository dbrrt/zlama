//! Writes small GGUF files in memory for tests.

const std = @import("std");
const zlama = @import("zlama");
const Allocator = std.mem.Allocator;
const ValueType = zlama.gguf.ValueType;

pub const Metadata = struct { key: []const u8, value: MetadataValue };

pub const MetadataValue = union(enum) {
    u32: u32,
    f32: f32,
    string: []const u8,
    strings: []const []const u8,
    /// Encoded by the test itself.
    raw: struct { type: u32, bytes: []const u8 },
};

pub const Tensor = struct {
    name: []const u8,
    dims: []const u64,
    format: u32 = 0,
    /// Computed from the previous tensors if null.
    offset: ?u64 = null,
    size: usize,
};

pub const File = struct {
    magic: []const u8 = "GGUF",
    version: u32 = 3,
    metadata: []const Metadata = &.{},
    tensors: []const Tensor = &.{},
    /// The real counts are used if null.
    metadata_count: ?u64 = null,
    tensor_count: ?u64 = null,
    /// Fills the tensors with random F32 values from this seed. They are zero if null.
    seed: ?u64 = null,

    pub fn write(f: File, gpa: Allocator) ![]align(32) u8 {
        var out: std.array_list.Aligned(u8, .@"32") = .empty;
        errdefer out.deinit(gpa);
        try out.appendSlice(gpa, f.magic);
        try int(gpa, &out, u32, f.version);
        try int(gpa, &out, u64, f.tensor_count orelse f.tensors.len);
        try int(gpa, &out, u64, f.metadata_count orelse f.metadata.len);
        for (f.metadata) |m| {
            try string(gpa, &out, m.key);
            switch (m.value) {
                .u32 => |v| {
                    try int(gpa, &out, u32, @intFromEnum(ValueType.u32));
                    try int(gpa, &out, u32, v);
                },
                .f32 => |v| {
                    try int(gpa, &out, u32, @intFromEnum(ValueType.f32));
                    try int(gpa, &out, u32, @bitCast(v));
                },
                .string => |v| {
                    try int(gpa, &out, u32, @intFromEnum(ValueType.string));
                    try string(gpa, &out, v);
                },
                .strings => |v| {
                    try int(gpa, &out, u32, @intFromEnum(ValueType.array));
                    try int(gpa, &out, u32, @intFromEnum(ValueType.string));
                    try int(gpa, &out, u64, v.len);
                    for (v) |s| try string(gpa, &out, s);
                },
                .raw => |v| {
                    try int(gpa, &out, u32, v.type);
                    try out.appendSlice(gpa, v.bytes);
                },
            }
        }
        var next: u64 = 0;
        for (f.tensors) |t| {
            try string(gpa, &out, t.name);
            try int(gpa, &out, u32, @intCast(t.dims.len));
            for (t.dims) |d| try int(gpa, &out, u64, d);
            try int(gpa, &out, u32, t.format);
            try int(gpa, &out, u64, t.offset orelse next);
            next = std.mem.alignForward(u64, next + t.size, 32);
        }
        var prng: std.Random.DefaultPrng = .init(f.seed orelse 0);
        for (f.tensors) |t| {
            try out.appendNTimes(gpa, 0, std.mem.alignForward(usize, out.items.len, 32) - out.items.len);
            if (f.seed == null) {
                try out.appendNTimes(gpa, 0, t.size);
            } else for (0..t.size / 4) |_| {
                try int(gpa, &out, u32, @bitCast(prng.random().floatNorm(f32)));
            }
        }
        return out.toOwnedSlice(gpa);
    }
};

fn int(gpa: Allocator, out: anytype, comptime T: type, value: T) !void {
    var bytes: [@sizeOf(T)]u8 = undefined;
    std.mem.writeInt(T, &bytes, value, .little);
    try out.appendSlice(gpa, &bytes);
}

fn string(gpa: Allocator, out: anytype, value: []const u8) !void {
    try int(gpa, out, u64, value.len);
    try out.appendSlice(gpa, value);
}
