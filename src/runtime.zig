//! What a model needs besides its file to run: kernels, threads and packed weights.

const std = @import("std");
const Diagnostic = @import("Diagnostic.zig");
const Kernels = @import("kernels/kernels.zig").Kernels;
const Matrix = @import("model.zig").Matrix;
const Model = @import("model.zig").Model;
const pack = @import("pack.zig");
const threads = @import("threads.zig");
const gib = @import("session.zig").gib;

const page = std.heap.page_size_min;

pub const Options = struct {
    /// Null means one thread for each core worth using.
    threads: ?u32 = null,
    threads_batch: ?u32 = null,
    scalar: bool = false,
};

pub const Runtime = struct {
    kernels: *const Kernels,
    pool: *threads.Pool,
    threads: usize,
    threads_batch: usize,
    /// Hold the packed weights that the models refer to. Empty if there are none.
    memory: [max_models][]align(page) u8 = @splat(&.{}),

    /// A model and its draft model.
    const max_models = 2;

    pub const Error = error{ TooManyThreads, OutOfMemory };

    /// Packs the weights of `model` in place, so the model must not outlive the result.
    pub fn init(io: std.Io, gpa: std.mem.Allocator, model: *Model, options: Options, diag: *Diagnostic) Error!Runtime {
        const topology: threads.Topology = .detect(io);
        const generation, const batch = try threads.counts(&topology, options.threads, options.threads_batch, diag);
        const kernels: *const Kernels = if (options.scalar) &Kernels.scalar else &Kernels.best;
        const pool = threads.Pool.init(gpa, &topology, @max(generation, batch)) catch
            return diag.fail(error.OutOfMemory, "cannot start {d} threads", .{@max(generation, batch)});
        errdefer pool.deinit();
        var r: Runtime = .{ .kernels = kernels, .pool = pool, .threads = generation, .threads_batch = batch };
        try r.add(io, model, diag);
        return r;
    }

    /// Packs the weights of another model, which must not outlive `r` either.
    pub fn add(r: *Runtime, io: std.Io, model: *Model, diag: *Diagnostic) error{OutOfMemory}!void {
        if (!r.kernels.use_packed) return;
        const memory = try packModel(io, model, r.pool, diag);
        for (&r.memory) |*m| if (m.len == 0) {
            m.* = memory;
            return;
        };
        unreachable;
    }

    pub fn deinit(r: *Runtime) void {
        r.pool.deinit();
        for (r.memory) |memory| if (memory.len > 0) std.posix.munmap(memory);
        r.* = undefined;
    }
};

fn packModel(io: std.Io, model: *Model, pool: *threads.Pool, diag: *Diagnostic) error{OutOfMemory}![]align(page) u8 {
    var total: usize = 0;
    var matrices: Matrices = .{ .model = model };
    while (matrices.next()) |m| total += alignUp(pack.packedBytes(m.*));
    if (total == 0) return &.{};

    if (availableMemory(io)) |available| if (total > available)
        return diag.fail(error.OutOfMemory, "the weights need {d:.2} GiB of memory but only {d:.2} GiB is available", .{ gib(total), gib(available) });
    const memory = std.posix.mmap(null, total, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0) catch
        return diag.fail(error.OutOfMemory, "cannot reserve {d:.2} GiB for the weights", .{gib(total)});
    // Large pages save address lookups. Without them everything still works.
    if (@hasDecl(std.posix.MADV, "HUGEPAGE")) std.posix.madvise(memory.ptr, memory.len, std.posix.MADV.HUGEPAGE) catch {};

    const Work = struct {
        matrix: Matrix,
        out: []align(32) u8,
        fn range(c: @This(), begin: usize, end: usize, _: usize) void {
            pack.packGroups(c.matrix, c.out, begin, end);
        }
    };
    var used: usize = 0;
    matrices = .{ .model = model };
    while (matrices.next()) |m| {
        const size = pack.packedBytes(m.*);
        if (size == 0) continue;
        const out: []align(32) u8 = @alignCast(memory[used..][0..size]);
        used += alignUp(size);
        pool.forRanges(pool.workers.len, m.rows / pack.rows_per_group, 16, Work{ .matrix = m.*, .out = out }, Work.range);
        m.groups = out;
        if (model.is_mapped) release(m.data);
    }
    return memory;
}

fn alignUp(size: usize) usize {
    return std.mem.alignForward(usize, size, 64);
}

/// All matrices used in products. The embedding is not one, but the output can have the same data.
const Matrices = struct {
    model: *Model,
    layer: usize = 0,
    part: usize = 0,

    fn next(it: *Matrices) ?*Matrix {
        while (it.layer < it.model.layers.len) {
            const layer = &it.model.layers[it.layer];
            inline for (@typeInfo(@TypeOf(layer.*)).@"struct".fields, 0..) |field, i| {
                if (field.type == Matrix and it.part <= i) {
                    it.part = i + 1;
                    return &@field(layer, field.name);
                }
            }
            it.part = 0;
            it.layer += 1;
        }
        if (it.layer > it.model.layers.len) return null;
        it.layer += 1;
        return &it.model.output;
    }
};

/// Tells the system that these pages of a mapped file are not needed now. If they are used again, they
/// are read from the file.
fn release(data: []const u8) void {
    const begin = std.mem.alignForward(usize, @intFromPtr(data.ptr), page);
    const end = std.mem.alignBackward(usize, @intFromPtr(data.ptr) + data.len, page);
    if (end <= begin) return;
    std.posix.madvise(@ptrFromInt(begin), end - begin, std.posix.MADV.DONTNEED) catch {};
}

/// The memory that Linux can provide without swapping, or null if it does not say.
pub fn availableMemory(io: std.Io) ?u64 {
    var buffer: [4096]u8 = undefined;
    const info = std.Io.Dir.cwd().readFile(io, "/proc/meminfo", &buffer) catch return null;
    const label = "MemAvailable:";
    const at = std.mem.indexOf(u8, info, label) orelse return null;
    var words = std.mem.tokenizeAny(u8, info[at + label.len ..], " \n");
    const kib = std.fmt.parseInt(u64, words.next() orelse return null, 10) catch return null;
    return kib * 1024;
}
