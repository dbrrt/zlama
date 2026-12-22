//! Reads GGUF version 3 files.
//!
//! The file is untrusted. Every length and offset is checked against the file before use, and
//! Zig's runtime safety checks stay on here in every build mode. Strings, arrays and tensor data
//! are slices of the file, so they are valid only while it stays open.

const std = @import("std");
const Diagnostic = @import("Diagnostic.zig");
const Format = @import("kernels/formats.zig").Format;
const quoted = Diagnostic.quoted;

pub const ParseError = error{ MalformedModel, UnsupportedModel, OutOfMemory };

pub const max_dims = 4;
const default_alignment = 32;

/// A model file mapped into memory, read-only.
pub const MappedFile = struct {
    bytes: []align(std.heap.page_size_min) const u8,

    pub const OpenError = error{ CannotReadModel, MalformedModel };

    pub fn open(io: std.Io, path: []const u8, diag: *Diagnostic) OpenError!MappedFile {
        const file = std.Io.Dir.cwd().openFile(io, path, .{}) catch |err|
            return diag.fail(error.CannotReadModel, "cannot open {f}: {t}", .{ quoted(path), err });
        defer file.close(io);
        const stat = file.stat(io) catch |err|
            return diag.fail(error.CannotReadModel, "cannot read {f}: {t}", .{ quoted(path), err });
        if (stat.kind != .file)
            return diag.fail(error.CannotReadModel, "{f} is not a regular file", .{quoted(path)});
        if (stat.size == 0)
            return diag.fail(error.MalformedModel, "{f} is empty", .{quoted(path)});
        const bytes = std.posix.mmap(
            null,
            stat.size,
            .{ .READ = true },
            .{ .TYPE = .PRIVATE },
            file.handle,
            0,
        ) catch |err|
            return diag.fail(error.CannotReadModel, "cannot map {f}: {t}", .{ quoted(path), err });
        return .{ .bytes = bytes };
    }

    pub fn close(file: MappedFile) void {
        std.posix.munmap(file.bytes);
    }
};

/// Metadata value types, numbered as in the file.
pub const ValueType = enum(u32) {
    u8 = 0,
    i8 = 1,
    u16 = 2,
    i16 = 3,
    u32 = 4,
    i32 = 5,
    f32 = 6,
    bool = 7,
    string = 8,
    array = 9,
    u64 = 10,
    i64 = 11,
    f64 = 12,

    /// Bytes per value, or null if the size varies.
    fn size(t: ValueType) ?u64 {
        return switch (t) {
            .u8, .i8, .bool => 1,
            .u16, .i16 => 2,
            .u32, .i32, .f32 => 4,
            .u64, .i64, .f64 => 8,
            .string, .array => null,
        };
    }
};

pub const Value = union(enum) {
    /// Every integer type fits in an i128.
    int: i128,
    float: f64,
    bool: bool,
    string: []const u8,
    array: Array,
};

pub const Array = struct {
    type: ValueType,
    len: u64,
    /// The encoded elements. Already checked to hold exactly `len` elements of `type`.
    bytes: []const u8,

    pub fn strings(a: Array) StringIterator {
        std.debug.assert(a.type == .string);
        return .{ .rest = a.bytes };
    }

    /// Reads element `index` of an array of integers.
    pub fn int(a: Array, index: usize) i128 {
        @setRuntimeSafety(true);
        return switch (a.type) {
            inline .u8, .i8, .u16, .i16, .u32, .i32, .u64, .i64 => |t| readInt(IntOf(t), a.bytes, index),
            else => unreachable,
        };
    }
};

fn IntOf(comptime t: ValueType) type {
    return switch (t) {
        .u8 => u8,
        .i8 => i8,
        .u16 => u16,
        .i16 => i16,
        .u32 => u32,
        .i32 => i32,
        .u64 => u64,
        .i64 => i64,
        else => comptime unreachable,
    };
}

fn readInt(comptime T: type, bytes: []const u8, index: usize) T {
    @setRuntimeSafety(true);
    return std.mem.readInt(T, bytes[index * @sizeOf(T) ..][0..@sizeOf(T)], .little);
}

pub const StringIterator = struct {
    rest: []const u8,

    pub fn next(it: *StringIterator) ?[]const u8 {
        @setRuntimeSafety(true);
        if (it.rest.len == 0) return null;
        const len: usize = @intCast(std.mem.readInt(u64, it.rest[0..8], .little));
        defer it.rest = it.rest[8 + len ..];
        return it.rest[8..][0..len];
    }
};

pub const Tensor = struct {
    name: []const u8,
    /// The first dimension is the row length. Unused dimensions are 1.
    dims: [max_dims]u64,
    /// The format number from the file, for error messages.
    format_id: u32,
    /// Null if zlama does not know the format. `data` is then empty.
    format: ?Format,
    data: []const u8,
};

pub const Gguf = struct {
    /// The whole file.
    bytes: []const u8,
    arena: std.heap.ArenaAllocator,
    metadata: std.StringHashMapUnmanaged(Value),
    tensors: std.StringArrayHashMapUnmanaged(Tensor),

    /// Parses `bytes`. The result refers to `bytes` and must be freed with `deinit`.
    pub fn parse(gpa: std.mem.Allocator, bytes: []const u8, diag: *Diagnostic) ParseError!Gguf {
        @setRuntimeSafety(true);
        var arena: std.heap.ArenaAllocator = .init(gpa);
        errdefer arena.deinit();
        const allocator = arena.allocator();

        var r: Reader = .{ .bytes = bytes, .diag = diag };
        if (bytes.len < 4 or !std.mem.eql(u8, bytes[0..4], "GGUF"))
            return diag.fail(error.MalformedModel, "this is not a GGUF file", .{});
        r.pos = 4;
        const version = try r.int(u32, "the version");
        if (version != 3)
            return diag.fail(error.UnsupportedModel, "GGUF version {d} is not supported; only version 3 is", .{version});
        const tensor_count = try r.int(u64, "the tensor count");
        const metadata_count = try r.int(u64, "the metadata count");

        // Refuse counts that cannot fit, so that a small file cannot ask for a lot of memory.
        // An entry takes at least: name length + type + value, or name length + dimension count
        // + one dimension + format + offset.
        if (metadata_count > r.remaining() / (8 + 4 + 1))
            return diag.fail(error.MalformedModel, "the file is too short for its {d} metadata entries", .{metadata_count});
        if (tensor_count > r.remaining() / (8 + 4 + 8 + 4 + 8))
            return diag.fail(error.MalformedModel, "the file is too short for its {d} tensors", .{tensor_count});

        var metadata: std.StringHashMapUnmanaged(Value) = .empty;
        for (0..@intCast(metadata_count)) |_| {
            const key = try r.string("a metadata key");
            const type_id = try r.int(u32, "a metadata type");
            const value_type = std.enums.fromInt(ValueType, type_id) orelse
                return diag.fail(error.MalformedModel, "metadata {f} has unknown type {d}", .{ quoted(key), type_id });
            const value = try r.value(value_type, key);
            const entry = try metadata.getOrPut(allocator, key);
            if (entry.found_existing)
                return diag.fail(error.MalformedModel, "metadata {f} appears twice", .{quoted(key)});
            entry.value_ptr.* = value;
        }

        var alignment: u64 = default_alignment;
        if (metadata.get("general.alignment")) |v| {
            // The format requires a multiple of 8; the reference also requires a power of two.
            const ok = v == .int and v.int >= 8 and v.int <= std.math.maxInt(u32) and
                std.math.isPowerOfTwo(v.int);
            if (!ok) return diag.fail(error.MalformedModel, "general.alignment is not valid", .{});
            alignment = @intCast(v.int);
        }

        var tensors: std.StringArrayHashMapUnmanaged(Tensor) = .empty;
        var offsets: std.ArrayList(u64) = .empty;
        for (0..@intCast(tensor_count)) |_| {
            const tensor, const offset = try r.tensorInfo();
            if (offset % alignment != 0)
                return diag.fail(error.MalformedModel, "tensor {f} is not aligned", .{quoted(tensor.name)});
            const entry = try tensors.getOrPut(allocator, tensor.name);
            if (entry.found_existing)
                return diag.fail(error.MalformedModel, "tensor {f} appears twice", .{quoted(tensor.name)});
            entry.value_ptr.* = tensor;
            try offsets.append(allocator, offset);
        }

        // `pos` and `alignment` are far below 2^63, so this cannot overflow.
        const data_start = std.mem.alignForward(u64, r.pos, alignment);
        for (tensors.values(), offsets.items) |*tensor, offset| {
            if (data_start > bytes.len or offset > bytes.len - data_start)
                return diag.fail(error.MalformedModel, "the data of tensor {f} lies outside the file", .{quoted(tensor.name)});
            const rest = bytes[@intCast(data_start + offset)..];
            const format = tensor.format orelse continue;
            const size = tensorBytes(format, tensor.dims) catch |err| switch (err) {
                error.Overflow => return diag.fail(error.MalformedModel, "tensor {f} is impossibly large", .{quoted(tensor.name)}),
                error.PartialBlock => return diag.fail(error.MalformedModel, "the rows of tensor {f} do not fit format {s}", .{ quoted(tensor.name), format.name() }),
            };
            if (size > rest.len)
                return diag.fail(error.MalformedModel, "the data of tensor {f} lies outside the file", .{quoted(tensor.name)});
            tensor.data = rest[0..@intCast(size)];
        }

        return .{ .bytes = bytes, .arena = arena, .metadata = metadata, .tensors = tensors };
    }

    pub fn deinit(g: *Gguf) void {
        g.arena.deinit();
        g.* = undefined;
    }
};

fn tensorBytes(format: Format, dims: [max_dims]u64) error{ Overflow, PartialBlock }!u64 {
    if (dims[0] % format.blockLen() != 0) return error.PartialBlock;
    var size = try std.math.mul(u64, dims[0] / format.blockLen(), format.blockBytes());
    for (dims[1..]) |d| size = try std.math.mul(u64, size, d);
    return size;
}

const Reader = struct {
    bytes: []const u8,
    pos: usize = 0,
    diag: *Diagnostic,

    fn remaining(r: Reader) u64 {
        @setRuntimeSafety(true);
        return r.bytes.len - r.pos;
    }

    fn take(r: *Reader, len: u64, what: []const u8) ParseError![]const u8 {
        @setRuntimeSafety(true);
        if (len > r.remaining())
            return r.diag.fail(error.MalformedModel, "the file ends inside {s}", .{what});
        defer r.pos += @intCast(len);
        return r.bytes[r.pos..][0..@intCast(len)];
    }

    fn int(r: *Reader, comptime T: type, what: []const u8) ParseError!T {
        const bytes = try r.take(@sizeOf(T), what);
        return std.mem.readInt(T, bytes[0..@sizeOf(T)], .little);
    }

    fn string(r: *Reader, what: []const u8) ParseError![]const u8 {
        return r.take(try r.int(u64, what), what);
    }

    fn value(r: *Reader, t: ValueType, key: []const u8) ParseError!Value {
        const what = "a metadata value";
        return switch (t) {
            inline .u8, .i8, .u16, .i16, .u32, .i32, .u64, .i64 => |tag| .{
                .int = try r.int(IntOf(tag), what),
            },
            .f32 => .{ .float = @as(f32, @bitCast(try r.int(u32, what))) },
            .f64 => .{ .float = @bitCast(try r.int(u64, what)) },
            .bool => .{ .bool = try r.int(u8, what) != 0 },
            .string => .{ .string = try r.string(what) },
            .array => .{ .array = try r.array(key) },
        };
    }

    fn array(r: *Reader, key: []const u8) ParseError!Array {
        @setRuntimeSafety(true);
        const what = "a metadata array";
        const type_id = try r.int(u32, what);
        const len = try r.int(u64, what);
        const t = std.enums.fromInt(ValueType, type_id) orelse
            return r.diag.fail(error.MalformedModel, "metadata {f} has unknown element type {d}", .{ quoted(key), type_id });
        const start = r.pos;
        if (t.size()) |size| {
            const total = std.math.mul(u64, len, size) catch
                return r.diag.fail(error.MalformedModel, "metadata {f} is impossibly large", .{quoted(key)});
            _ = try r.take(total, what);
        } else if (t == .string) {
            // Each string takes at least 8 bytes, so a false length fails quickly.
            if (len > r.remaining() / 8)
                return r.diag.fail(error.MalformedModel, "the file ends inside {s}", .{what});
            for (0..@intCast(len)) |_| _ = try r.string(what);
        } else {
            return r.diag.fail(error.UnsupportedModel, "metadata {f} is an array of arrays, which is not supported", .{quoted(key)});
        }
        return .{ .type = t, .len = len, .bytes = r.bytes[start..r.pos] };
    }

    /// Reads one tensor description. The caller fills in `data`.
    fn tensorInfo(r: *Reader) ParseError!struct { Tensor, u64 } {
        @setRuntimeSafety(true);
        const what = "a tensor description";
        const name = try r.string(what);
        const dim_count = try r.int(u32, what);
        if (dim_count < 1 or dim_count > max_dims)
            return r.diag.fail(error.MalformedModel, "tensor {f} has {d} dimensions", .{ quoted(name), dim_count });
        var dims: [max_dims]u64 = @splat(1);
        for (dims[0..dim_count]) |*d| {
            d.* = try r.int(u64, what);
            if (d.* == 0)
                return r.diag.fail(error.MalformedModel, "tensor {f} has an empty dimension", .{quoted(name)});
        }
        const format_id = try r.int(u32, what);
        const offset = try r.int(u64, what);
        return .{ .{
            .name = name,
            .dims = dims,
            .format_id = format_id,
            .format = .fromId(format_id),
            .data = &.{},
        }, offset };
    }
};
