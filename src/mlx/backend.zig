//! Runs a model with Apple's MLX: on the GPU of a Mac, or on the CPU where MLX has no GPU support.
//!
//! MLX records operations and calculates them when a result is asked for, so one pass over the layers
//! only builds a graph. It manages its own memory. The weights and the key/value cache are reserved
//! before the first token, but MLX also allocates for each graph (see specs/006-mlx-backend/plan.md).

const std = @import("std");
/// MLX's C interface. Public only for tests.
pub const c = @import("mlx_c");
const convert = @import("convert.zig");
const Diagnostic = @import("../Diagnostic.zig");
const q6k = @import("q6k.zig");
const decodeRow = @import("../kernels/kernels.zig").decodeRow;
const attentionTemperature = @import("../forward.zig").attentionTemperature;
const model_file = @import("../model.zig");
const Model = model_file.Model;
const scalar = @import("../kernels/scalar.zig");
const session = @import("../session.zig");
const Token = @import("../tokenizer.zig").Token;

const Array = c.mlx_array;
const no_array: Array = .{ .ctx = null };

pub const Error = error{ BackendFailed, OutOfMemory };

/// The type that the layers calculate in. The key/value cache always uses F16.
pub const Precision = enum {
    f16,
    f32,

    fn dtype(p: Precision) c.mlx_dtype {
        return switch (p) {
            .f16 => c.MLX_FLOAT16,
            .f32 => c.MLX_FLOAT32,
        };
    }

    fn bytes(p: Precision) u64 {
        return switch (p) {
            .f16 => 2,
            .f32 => 4,
        };
    }
};

/// The last message from MLX, which reports errors only through a global function.
var message_buffer: [512]u8 = undefined;
var message: []const u8 = "unknown error";

fn onError(text: [*c]const u8, _: ?*anyopaque) callconv(.c) void {
    const all = std.mem.span(@as([*:0]const u8, @ptrCast(text)));
    const len = @min(all.len, message_buffer.len);
    @memcpy(message_buffer[0..len], all[0..len]);
    message = message_buffer[0..len];
}

/// Records operations. After a failure, all further operations do nothing, so that callers only need
/// to check once at the end.
const Graph = struct {
    stream: c.mlx_stream,
    failed: bool = false,
    /// Results of the current layer. MLX keeps what the graph still needs after `release`.
    temporary: [128]Array = undefined,
    count: usize = 0,

    /// Calls an MLX function whose first parameter is the result and whose last one is the stream.
    fn op(g: *Graph, comptime function: anytype, arguments: anytype) Array {
        if (g.failed) return no_array;
        var out = c.mlx_array_new();
        if (@call(.auto, function, .{&out} ++ arguments ++ .{g.stream}) != 0) g.failed = true;
        return g.own(out);
    }

    fn own(g: *Graph, array: Array) Array {
        if (array.ctx == null) g.failed = true;
        g.temporary[g.count] = array;
        g.count += 1;
        return array;
    }

    /// Takes a result out of the graph's care. The caller frees it.
    fn keep(g: *Graph, array: Array) Array {
        if (g.failed) return no_array;
        var copy = c.mlx_array_new();
        if (c.mlx_array_set(&copy, array) != 0) g.failed = true;
        return copy;
    }

    fn release(g: *Graph) void {
        for (g.temporary[0..g.count]) |array| _ = c.mlx_array_free(array);
        g.count = 0;
    }

    /// Calculates `arrays` and everything they depend on.
    fn evaluate(g: *Graph, arrays: []const Array) void {
        if (g.failed) return;
        const list = c.mlx_vector_array_new_data(arrays.ptr, arrays.len);
        defer _ = c.mlx_vector_array_free(list);
        if (c.mlx_eval(list) != 0) g.failed = true;
    }

    fn reshape(g: *Graph, x: Array, shape: []const c_int) Array {
        return g.op(c.mlx_reshape, .{ x, shape.ptr, shape.len });
    }

    /// Exchanges the second and third dimension.
    fn swapMiddle(g: *Graph, x: Array) Array {
        return g.op(c.mlx_transpose_axes, .{ x, &[_]c_int{ 0, 2, 1, 3 }, 4 });
    }

    fn norm(g: *Graph, x: Array, weights: Array, epsilon: f32) Array {
        return g.op(c.mlx_fast_rms_norm, .{ x, weights, epsilon });
    }

    fn multiply(g: *Graph, x: Array, w: Weights) Array {
        return switch (w) {
            .plain => |values| g.op(c.mlx_matmul, .{ x, values }),
            .affine => |a| g.op(c.mlx_quantized_matmul, .{
                x,                   a.values,     a.scales, a.biases, true,
                some(convert.group), some(a.bits), "affine",
            }),
            .q6_k => |packed_form| g.multiplyQ6K(x, packed_form.kernels, packed_form.arrays),
        };
    }

    fn multiplyQ6K(g: *Graph, x: Array, kernels: *const q6k.Kernels, w: q6k.Arrays) Array {
        if (g.failed) return no_array;
        const n = c.mlx_array_dim(x, 1);
        const dtype = c.mlx_array_dtype(x);
        if (n <= q6k.max_direct) return g.own(kernels.multiply(x, n, w, dtype, g.stream));
        const plain = g.own(kernels.plain(w, dtype, g.stream));
        return g.op(c.mlx_matmul, .{ x, g.op(c.mlx_transpose, .{plain}) });
    }

    fn some(value: c_int) c.mlx_optional_int {
        return .{ .value = value, .has_value = true };
    }
};

/// A matrix in MLX's memory.
const Weights = union(enum) {
    /// Plain numbers, already transposed.
    plain: Array,
    /// See `convert.zig`.
    affine: struct { values: Array, scales: Array, biases: Array, bits: u8 },
    q6_k: struct { kernels: *const q6k.Kernels, arrays: q6k.Arrays },
};

const Form = std.meta.Tag(Weights);

fn formOf(m: model_file.Matrix, on_gpu: bool) Form {
    if (convert.bitsFor(m.format) != null) return .affine;
    // The kernels need Metal.
    return if (m.format == .q6_k and on_gpu) .q6_k else .plain;
}

/// The fields of `model.Layer` with their contents in MLX's memory.
const Layer = struct {
    attn_norm: Array,
    attn_q: Weights,
    attn_k: Weights,
    attn_v: Weights,
    attn_q_norm: ?Array,
    attn_k_norm: ?Array,
    attn_output: Weights,
    ffn_norm: Array,
    ffn_gate: Weights,
    ffn_up: Weights,
    ffn_down: Weights,
};

/// A model that is ready to run. It must not move while sessions use it.
pub const Engine = struct {
    model: *const Model,
    precision: Precision,
    on_gpu: bool,
    /// Only on the GPU, for models that use Q6_K. In the arena, because matrices refer to it.
    q6k_kernels: ?*q6k.Kernels = null,
    /// How much memory the GPU can use without slowing down, or null if MLX does not say.
    memory_limit: ?u64,
    stream: c.mlx_stream,
    arena: std.heap.ArenaAllocator,
    /// Every array that `deinit` frees.
    owned: std.ArrayList(Array) = .empty,
    layers: []Layer = &.{},
    output_norm: Array = no_array,
    output: Weights = undefined,
    /// For models with position scaling: the angle between neighbouring positions, inverted as MLX
    /// expects it, and the factor on the rotated values.
    periods: Array = no_array,
    magnitude: f32 = 1,

    /// Copies all weights, so the pages of a mapped model file are only needed for the embedding.
    pub fn init(gpa: std.mem.Allocator, model: *const Model, precision: Precision, diag: *Diagnostic) Error!Engine {
        c.mlx_set_error_handler(onError, null, null);
        var on_gpu = false;
        if (c.mlx_metal_is_available(&on_gpu) != 0) return failure(diag);
        const memory_limit = if (on_gpu) try gpuMemory(diag) else null;
        try checkMemory(memory_limit, weightBytes(model, precision, on_gpu), "the weights need", "", diag);

        var e: Engine = .{
            .model = model,
            .precision = precision,
            .on_gpu = on_gpu,
            .memory_limit = memory_limit,
            .stream = if (on_gpu) c.mlx_default_gpu_stream_new() else c.mlx_default_cpu_stream_new(),
            .arena = .init(gpa),
        };
        errdefer e.deinit();
        if (on_gpu) {
            const kernels = try e.arena.allocator().create(q6k.Kernels);
            kernels.* = q6k.Kernels.init() orelse return failure(diag);
            e.q6k_kernels = kernels;
        }
        var loader: Loader = try .init(gpa, &e, diag);
        defer loader.deinit(gpa);
        e.layers = try e.arena.allocator().alloc(Layer, model.layers.len);
        for (model.layers, e.layers) |*from, *to| {
            inline for (@typeInfo(Layer).@"struct".fields) |field| {
                const source = @field(from, field.name);
                @field(to, field.name) = switch (field.type) {
                    Array => try loader.vector(source),
                    ?Array => if (source) |values| try loader.vector(values) else null,
                    Weights => try loader.matrix(source),
                    else => comptime unreachable,
                };
            }
        }
        e.output_norm = try loader.vector(model.output_norm);
        e.output = try loader.matrix(model.output);
        if (model.settings.position_scaling) |scaling| {
            const periods = try e.arena.allocator().alloc(f32, model.settings.head_size / 2);
            scalar.rotarySteps(model.settings.rope_base, scaling, periods);
            for (periods) |*p| p.* = 1 / p.*;
            e.periods = try loader.array(std.mem.sliceAsBytes(periods), &.{@intCast(periods.len)}, c.MLX_FLOAT32, c.MLX_FLOAT32);
            e.magnitude = scalar.yarnMagnitude(scaling);
        }
        // MLX keeps freed buffers for reuse, but those from loading have the wrong sizes.
        if (c.mlx_clear_cache() != 0) return failure(diag);
        return e;
    }

    /// The memory that the converted weights take in MLX.
    pub fn weightBytes(model: *const Model, precision: Precision, on_gpu: bool) u64 {
        var total = model.output_norm.len * precision.bytes() + matrixBytes(model.output, precision, on_gpu);
        for (model.layers) |*layer| inline for (@typeInfo(Layer).@"struct".fields) |field| {
            const source = @field(layer, field.name);
            total += switch (field.type) {
                Array => source.len * precision.bytes(),
                ?Array => if (source) |values| values.len * precision.bytes() else 0,
                Weights => matrixBytes(source, precision, on_gpu),
                else => comptime unreachable,
            };
        };
        if (model.settings.position_scaling != null) total += model.settings.head_size / 2 * @sizeOf(f32);
        return total;
    }

    fn matrixBytes(m: model_file.Matrix, precision: Precision, on_gpu: bool) u64 {
        return switch (formOf(m, on_gpu)) {
            .plain => @as(u64, m.rows) * m.cols * precision.bytes(),
            .affine => convert.Buffers.valueBytes(m) + 2 * convert.Buffers.groups(m) * precision.bytes(),
            .q6_k => q6k.Parts.size(m),
        };
    }

    pub fn deinit(e: *Engine) void {
        for (e.owned.items) |array| _ = c.mlx_array_free(array);
        if (e.q6k_kernels) |kernels| kernels.deinit();
        _ = c.mlx_clear_cache();
        _ = c.mlx_stream_free(e.stream);
        e.arena.deinit();
        e.* = undefined;
    }

    pub fn deviceName(e: *const Engine) []const u8 {
        return if (e.on_gpu) "Metal" else "CPU";
    }
};

fn failure(diag: *Diagnostic) Error {
    return diag.fail(error.BackendFailed, "MLX: {s}", .{message});
}

/// Metal's recommendation, which is about 2/3 to 3/4 of a Mac's memory. The rest is for the system.
fn gpuMemory(diag: *Diagnostic) Error!?u64 {
    const device = c.mlx_device_new_type(c.MLX_GPU, 0);
    defer _ = c.mlx_device_free(device);
    var info = c.mlx_device_info_new();
    defer _ = c.mlx_device_info_free(info);
    if (c.mlx_device_info_get(&info, device) != 0) return failure(diag);
    const key = "max_recommended_working_set_size";
    var known = false;
    if (c.mlx_device_info_has_key(&known, info, key) != 0) return failure(diag);
    if (!known) return null;
    var size: usize = 0;
    if (c.mlx_device_info_get_size(&size, info, key) != 0) return failure(diag);
    return size;
}

/// Fails if `needed` bytes do not fit beside what MLX already holds. The temporary buffers of a graph
/// are not counted, because MLX does not tell their size in advance. Public only for tests.
pub fn checkMemory(limit: ?u64, needed: u64, comptime what: []const u8, comptime advice: []const u8, diag: *Diagnostic) Error!void {
    var used: usize = 0;
    if (c.mlx_get_active_memory(&used) != 0) return failure(diag);
    const free = (limit orelse return) -| used;
    if (needed > free) return diag.fail(
        error.OutOfMemory,
        what ++ " {d:.2} GiB of memory but only {d:.2} GiB is available to the GPU" ++ advice,
        .{ session.gib(needed), session.gib(free) },
    );
}

/// Converts matrices on several threads and copies them to MLX one by one, so that the memory needed
/// besides the result is that of one matrix.
const Loader = struct {
    engine: *Engine,
    diag: *Diagnostic,
    threads: usize,
    buffers: convert.Buffers,
    /// One row for each thread.
    rows: []f32,
    longest_row: usize,

    fn init(gpa: std.mem.Allocator, engine: *Engine, diag: *Diagnostic) Error!Loader {
        var sizes: Sizes = .{ .engine = engine };
        for (engine.model.layers) |*layer| inline for (@typeInfo(model_file.Layer).@"struct".fields) |field| {
            if (field.type == model_file.Matrix) sizes.grow(@field(layer, field.name));
        };
        sizes.grow(engine.model.output);
        const threads = @min(max_threads, std.Thread.getCpuCount() catch 1);
        const values = try gpa.alignedAlloc(u8, .of(f32), sizes.bytes);
        errdefer gpa.free(values);
        const scales = try gpa.alloc(f32, sizes.groups);
        errdefer gpa.free(scales);
        const biases = try gpa.alloc(f32, sizes.groups);
        errdefer gpa.free(biases);
        return .{
            .engine = engine,
            .diag = diag,
            .threads = threads,
            .buffers = .{ .values = values, .scales = scales, .biases = biases },
            .rows = try gpa.alloc(f32, threads * sizes.longest_row),
            .longest_row = sizes.longest_row,
        };
    }

    const max_threads = 16;

    const Sizes = struct {
        engine: *const Engine,
        bytes: usize = 0,
        groups: usize = 0,
        longest_row: usize = 0,

        fn grow(s: *Sizes, m: model_file.Matrix) void {
            switch (formOf(m, s.engine.on_gpu)) {
                .plain => {
                    s.bytes = @max(s.bytes, @as(usize, m.rows) * m.cols * s.engine.precision.bytes());
                    s.longest_row = @max(s.longest_row, m.cols);
                },
                .affine => {
                    s.bytes = @max(s.bytes, convert.Buffers.valueBytes(m));
                    s.groups = @max(s.groups, convert.Buffers.groups(m));
                },
                .q6_k => s.bytes = @max(s.bytes, q6k.Parts.size(m)),
            }
        }
    };

    fn deinit(l: *Loader, gpa: std.mem.Allocator) void {
        gpa.free(@as([]align(@alignOf(f32)) u8, @alignCast(l.buffers.values)));
        gpa.free(l.buffers.scales);
        gpa.free(l.buffers.biases);
        gpa.free(l.rows);
    }

    /// Copies `data` and converts it to `wanted`. The engine frees the result.
    fn array(l: *Loader, data: []const u8, shape: []const c_int, stored: c.mlx_dtype, wanted: c.mlx_dtype) Error!Array {
        const e = l.engine;
        var g: Graph = .{ .stream = e.stream };
        defer g.release();
        const copy = g.own(c.mlx_array_new_data(data.ptr, shape.ptr, @intCast(shape.len), stored));
        const converted = if (stored == wanted) copy else g.op(c.mlx_astype, .{ copy, wanted });
        return l.finish(&g, converted);
    }

    fn finish(l: *Loader, g: *Graph, result: Array) Error!Array {
        // Calculated now, so that the original can be freed.
        g.evaluate(&.{result});
        const kept = g.keep(result);
        if (g.failed) return failure(l.diag);
        errdefer _ = c.mlx_array_free(kept);
        try l.engine.owned.append(l.engine.arena.allocator(), kept);
        return kept;
    }

    fn vector(l: *Loader, values: []const f32) Error!Array {
        return l.array(std.mem.sliceAsBytes(values), &.{@intCast(values.len)}, c.MLX_FLOAT32, l.engine.precision.dtype());
    }

    fn matrix(l: *Loader, m: model_file.Matrix) Error!Weights {
        const rows: c_int = @intCast(m.rows);
        const cols: c_int = @intCast(m.cols);
        const dtype = l.engine.precision.dtype();
        l.fill(m);
        const form = formOf(m, l.engine.on_gpu);
        if (form == .q6_k) {
            const parts = l.q6kParts(m);
            const blocks = @divExact(cols, 256);
            return .{ .q6_k = .{ .kernels = l.engine.q6k_kernels.?, .arrays = .{
                .values = try l.array(parts.values, &.{ rows, blocks * 48 }, c.MLX_UINT32, c.MLX_UINT32),
                .scales = try l.array(std.mem.sliceAsBytes(parts.scales), &.{ rows, blocks * 16 }, c.MLX_INT8, c.MLX_INT8),
                .factors = try l.array(std.mem.sliceAsBytes(parts.factors), &.{ rows, blocks }, c.MLX_FLOAT16, c.MLX_FLOAT16),
                .rows = rows,
                .cols = cols,
            } } };
        }
        if (form == .plain) {
            const size = @as(usize, m.rows) * m.cols * l.engine.precision.bytes();
            const plain = try l.array(l.buffers.values[0..size], &.{ rows, cols }, dtype, dtype);
            var g: Graph = .{ .stream = l.engine.stream };
            defer g.release();
            return .{ .plain = try l.finish(&g, g.op(c.mlx_transpose, .{plain})) };
        }
        const bits = convert.bitsFor(m.format).?;
        const groups = [_]c_int{ rows, @divExact(cols, convert.group) };
        const count_groups = convert.Buffers.groups(m);
        return .{ .affine = .{
            .values = try l.array(l.buffers.values[0..convert.Buffers.valueBytes(m)], &.{ rows, @divExact(cols * bits, 32) }, c.MLX_UINT32, c.MLX_UINT32),
            .scales = try l.array(std.mem.sliceAsBytes(l.buffers.scales[0..count_groups]), &groups, c.MLX_FLOAT32, dtype),
            .biases = try l.array(std.mem.sliceAsBytes(l.buffers.biases[0..count_groups]), &groups, c.MLX_FLOAT32, dtype),
            .bits = bits,
        } };
    }

    fn q6kParts(l: *Loader, m: model_file.Matrix) q6k.Parts {
        return .init(m, @alignCast(l.buffers.values));
    }

    /// Converts `m` into `buffers`, to the form of `formOf`.
    fn fill(l: *Loader, m: model_file.Matrix) void {
        const Work = struct {
            matrix: model_file.Matrix,
            loader: *Loader,
            next: std.atomic.Value(usize) = .init(0),

            const piece = 32;

            fn run(w: *@This(), thread: usize) void {
                while (true) {
                    const begin = w.next.fetchAdd(piece, .monotonic);
                    if (begin >= w.matrix.rows) return;
                    const end = @min(begin + piece, w.matrix.rows);
                    const out = w.loader.buffers;
                    switch (formOf(w.matrix, w.loader.engine.on_gpu)) {
                        .affine => convert.convertRows(w.matrix, out, begin, end),
                        .q6_k => w.loader.q6kParts(w.matrix).convertRows(w.matrix, begin, end),
                        .plain => switch (w.loader.engine.precision) {
                            .f16 => w.decode(f16, thread, begin, end),
                            .f32 => w.decode(f32, thread, begin, end),
                        },
                    }
                }
            }

            fn decode(w: *@This(), comptime T: type, thread: usize, begin: usize, end: usize) void {
                const cols = w.matrix.cols;
                const all: []T = @alignCast(std.mem.bytesAsSlice(T, w.loader.buffers.values));
                const row = w.loader.rows[thread * w.loader.longest_row ..][0..cols];
                for (begin..end) |index| {
                    decodeRow(w.matrix, index, row);
                    for (all[index * cols ..][0..cols], row) |*to, value| to.* = @floatCast(value);
                }
            }
        };
        var work: Work = .{ .matrix = m, .loader = l };
        var started: [max_threads]std.Thread = undefined;
        var count: usize = 0;
        while (count + 1 < l.threads) : (count += 1) started[count] = std.Thread.spawn(.{}, Work.run, .{ &work, count + 1 }) catch break;
        work.run(0);
        for (started[0..count]) |t| t.join();
    }
};

pub const Options = struct {
    /// Like in `session.Options`.
    context: ?u32 = null,
    batch: u32 = session.default_batch,
    /// The largest number of tokens for which `processAll` can return scores.
    score_rows: u32 = 1,
    /// Looked at between batches. MLX cannot stop a calculation that has begun.
    cancel: ?*const std.atomic.Value(bool) = null,
};

/// One conversation. Offers the same functions as `session.Session`.
pub const Session = struct {
    engine: *const Engine,
    gpa: std.mem.Allocator,
    diag: *Diagnostic,
    cancel: ?*const std.atomic.Value(bool),
    context: u32,
    batch: u32,
    score_rows: u32,
    /// Number of tokens in the cache.
    position: u32 = 0,
    /// Two arrays for each layer, keys and values: 1 x key/value heads x context x head size.
    caches: []Array,
    /// One place for each cache and one for the scores.
    results: []Array,
    embeddings: []f32,
    scores: []f32,
    temperatures: []f32,

    /// `engine` and `diag` must outlive the session.
    pub fn init(gpa: std.mem.Allocator, engine: *const Engine, options: Options, diag: *Diagnostic) (Error || error{ContextTooLarge})!Session {
        const settings = &engine.model.settings;
        const context = try session.contextSize(options.context, settings.context_limit, diag);
        const batch = std.math.clamp(options.batch, 1, context);
        try checkMemory(engine.memory_limit, cacheBytes(engine.model, context), "the context needs", "; try a smaller --context", diag);
        const caches = try gpa.alloc(Array, 2 * engine.layers.len);
        errdefer gpa.free(caches);
        const results = try gpa.alloc(Array, caches.len + 1);
        errdefer gpa.free(results);
        const embeddings = try gpa.alloc(f32, @as(usize, batch) * settings.width);
        errdefer gpa.free(embeddings);
        const score_rows = std.math.clamp(options.score_rows, 1, batch);
        const scores = try gpa.alloc(f32, @as(usize, settings.vocabulary) * score_rows);
        errdefer gpa.free(scores);
        const temperatures = try gpa.alloc(f32, batch);
        errdefer gpa.free(temperatures);

        const shape = [_]c_int{ 1, @intCast(settings.kv_heads), @intCast(context), @intCast(settings.head_size) };
        var g: Graph = .{ .stream = engine.stream };
        var done: usize = 0;
        errdefer for (caches[0..done]) |cache| {
            _ = c.mlx_array_free(cache);
        };
        for (caches) |*cache| {
            defer g.release();
            // `contiguous` makes MLX reserve the memory. Zeros alone share a single value.
            const zeros = g.op(c.mlx_zeros, .{ &shape, shape.len, @as(c.mlx_dtype, c.MLX_FLOAT16) });
            const reserved = g.op(c.mlx_contiguous, .{ zeros, false });
            g.evaluate(&.{reserved});
            cache.* = g.keep(reserved);
            if (g.failed) return failure(diag);
            done += 1;
        }
        return .{
            .engine = engine,
            .gpa = gpa,
            .diag = diag,
            .cancel = options.cancel,
            .context = context,
            .batch = batch,
            .score_rows = score_rows,
            .caches = caches,
            .results = results,
            .embeddings = embeddings,
            .scores = scores,
            .temperatures = temperatures,
        };
    }

    pub fn deinit(s: *Session) void {
        for (s.caches) |cache| _ = c.mlx_array_free(cache);
        inline for (.{ s.caches, s.results, s.embeddings, s.scores, s.temperatures }) |buffer| s.gpa.free(buffer);
        s.* = undefined;
    }

    /// The memory that the key/value cache takes in MLX.
    pub fn cacheBytes(model: *const Model, context: u32) u64 {
        const settings = &model.settings;
        return 2 * @as(u64, settings.layers) * settings.kv_heads * settings.head_size * context * Precision.f16.bytes();
    }

    /// See `session.Session.process`. After `BackendFailed`, the session cannot be used any more.
    pub fn process(s: *Session, tokens: []const Token) error{ Interrupted, BackendFailed }![]const f32 {
        std.debug.assert(tokens.len > 0 and tokens.len <= s.context - s.position);
        var rest = tokens;
        while (rest.len > 0) {
            if (s.cancel) |cancel| if (cancel.load(.monotonic)) return error.Interrupted;
            const part = rest[0..@min(rest.len, s.batch)];
            rest = rest[part.len..];
            if (!s.run(part, @intFromBool(rest.len == 0)))
                return s.diag.fail(error.BackendFailed, "MLX: {s}", .{message});
            s.position += @intCast(part.len);
        }
        return s.scores[0..s.engine.model.settings.vocabulary];
    }

    /// See `session.Session.processAll`: returns the scores after every token, for at most `score_rows`
    /// of them.
    pub fn processAll(s: *Session, tokens: []const Token) error{ Interrupted, BackendFailed }![]const f32 {
        std.debug.assert(tokens.len > 0 and tokens.len <= s.score_rows and tokens.len <= s.context - s.position);
        if (s.cancel) |cancel| if (cancel.load(.monotonic)) return error.Interrupted;
        if (!s.run(tokens, tokens.len))
            return s.diag.fail(error.BackendFailed, "MLX: {s}", .{message});
        s.position += @intCast(tokens.len);
        return s.scores[0 .. tokens.len * s.engine.model.settings.vocabulary];
    }

    /// Calculates the scores after each of the last `score_rows` tokens. Returns false if MLX failed.
    fn run(s: *Session, tokens: []const Token, score_rows: usize) bool {
        const e = s.engine;
        const settings = &e.model.settings;
        const width: usize = settings.width;
        const n: c_int = @intCast(tokens.len);
        var g: Graph = .{ .stream = e.stream };
        defer g.release();

        for (tokens, 0..) |token, i| decodeRow(e.model.token_embd, token, s.embeddings[i * width ..][0..width]);
        const input = g.own(c.mlx_array_new_data(s.embeddings.ptr, &[_]c_int{ 1, n, @intCast(width) }, 3, c.MLX_FLOAT32));
        var hidden = g.keep(g.op(c.mlx_astype, .{ input, e.precision.dtype() }));
        defer _ = c.mlx_array_free(hidden);

        const factors = s.queryFactors(&g, tokens.len);
        defer _ = c.mlx_array_free(factors);

        for (e.layers, 0..) |*layer, index| {
            const attended = g.op(c.mlx_add, .{ hidden, s.attention(&g, layer, index, hidden, factors, n) });
            const x = g.norm(attended, layer.ffn_norm, settings.norm_epsilon);
            const gate = g.multiply(x, layer.ffn_gate);
            const open = g.op(c.mlx_multiply, .{ gate, g.op(c.mlx_sigmoid, .{gate}) });
            const down = g.multiply(g.op(c.mlx_multiply, .{ open, g.multiply(x, layer.ffn_up) }), layer.ffn_down);
            const next = g.keep(g.op(c.mlx_add, .{ attended, down }));
            _ = c.mlx_array_free(hidden);
            hidden = next;
            g.release();
        }

        @memcpy(s.results[0..s.caches.len], s.caches);
        if (score_rows == 0) {
            g.evaluate(s.results[0..s.caches.len]);
            return !g.failed;
        }
        const first: c_int = n - @as(c_int, @intCast(score_rows));
        const last = g.op(c.mlx_slice, .{
            hidden, &[_]c_int{ 0, first, 0 }, 3, &[_]c_int{ 1, n, @as(c_int, @intCast(width)) }, 3, &[_]c_int{ 1, 1, 1 }, 3,
        });
        const product = g.multiply(g.norm(last, e.output_norm, settings.norm_epsilon), e.output);
        const scores = g.op(c.mlx_astype, .{ product, @as(c.mlx_dtype, c.MLX_FLOAT32) });
        s.results[s.caches.len] = scores;
        g.evaluate(s.results);
        if (g.failed) return false;
        const values = c.mlx_array_data_float32(scores);
        if (values == null) return false;
        const count = score_rows * settings.vocabulary;
        @memcpy(s.scores[0..count], values[0..count]);
        return true;
    }

    /// The factor on the queries for each position, or no array if it is 1 everywhere. The caller
    /// frees it.
    fn queryFactors(s: *Session, g: *Graph, n: usize) Array {
        var needed = false;
        for (s.temperatures[0..n], s.position..) |*t, position| {
            t.* = attentionTemperature(&s.engine.model.settings, position);
            needed = needed or t.* != 1;
        }
        if (!needed) return no_array;
        const values = g.own(c.mlx_array_new_data(s.temperatures.ptr, &[_]c_int{ 1, 1, @intCast(n), 1 }, 4, c.MLX_FLOAT32));
        return g.keep(g.op(c.mlx_astype, .{ values, s.engine.precision.dtype() }));
    }

    fn attention(s: *Session, g: *Graph, layer: *const Layer, index: usize, hidden: Array, factors: Array, n: c_int) Array {
        const settings = &s.engine.model.settings;
        const heads: c_int = @intCast(settings.heads);
        const kv_heads: c_int = @intCast(settings.kv_heads);
        const size: c_int = @intCast(settings.head_size);
        const epsilon = settings.norm_epsilon;
        const x = g.norm(hidden, layer.attn_norm, epsilon);

        var query = g.reshape(g.multiply(x, layer.attn_q), &.{ 1, n, heads, size });
        if (layer.attn_q_norm) |weights| query = g.norm(query, weights, epsilon);
        query = s.rotate(g, g.swapMiddle(query));
        if (factors.ctx != null) query = g.op(c.mlx_multiply, .{ query, factors });

        var key = g.reshape(g.multiply(x, layer.attn_k), &.{ 1, n, kv_heads, size });
        if (layer.attn_k_norm) |weights| key = g.norm(key, weights, epsilon);
        key = s.rotate(g, g.swapMiddle(key));
        const value = g.swapMiddle(g.reshape(g.multiply(x, layer.attn_v), &.{ 1, n, kv_heads, size }));

        const keys = s.store(g, &s.caches[2 * index], key, n);
        const values = s.store(g, &s.caches[2 * index + 1], value, n);
        const scale = 1 / @sqrt(@as(f32, @floatFromInt(size)));
        const mixed = g.op(c.mlx_fast_scaled_dot_product_attention, .{
            query, keys, values, scale, -1, @as([*:0]const u8, if (n > 1) "causal" else ""), no_array, no_array, false,
        });
        return g.multiply(g.reshape(g.swapMiddle(mixed), &.{ 1, n, heads * size }), layer.attn_output);
    }

    fn rotate(s: *Session, g: *Graph, x: Array) Array {
        const e = s.engine;
        const settings = &e.model.settings;
        const scaled = e.periods.ctx != null;
        const rotated = g.op(c.mlx_fast_rope, .{
            x,
            @as(c_int, @intCast(settings.head_size)),
            // MLX calls it traditional to turn neighbouring values instead of two halves.
            settings.architecture == .mistral3,
            c.mlx_optional_float{ .value = settings.rope_base, .has_value = !scaled },
            1,
            @as(c_int, @intCast(s.position)),
            e.periods,
        });
        if (e.magnitude == 1) return rotated;
        const magnitude = g.op(c.mlx_astype, .{ g.own(c.mlx_array_new_float32(e.magnitude)), e.precision.dtype() });
        return g.op(c.mlx_multiply, .{ rotated, magnitude });
    }

    /// Adds `n` positions to a cache and returns all positions so far. The cache keeps its memory if
    /// nothing else refers to the old version when the graph is calculated. On Metal, MLX frees the
    /// buffers of a calculation shortly after its results are ready, so now and then the previous
    /// token still refers to it, and MLX copies the cache once. Waiting for the GPU first would
    /// prevent that, but costs more time than the copies; see specs/006-mlx-backend/plan.md.
    fn store(s: *Session, g: *Graph, cache: *Array, update: Array, n: c_int) Array {
        const settings = &s.engine.model.settings;
        const kv_heads: c_int = @intCast(settings.kv_heads);
        const size: c_int = @intCast(settings.head_size);
        const begin: c_int = @intCast(s.position);
        const ones = [_]c_int{ 1, 1, 1, 1 };
        const end = [_]c_int{ 1, kv_heads, begin + n, size };
        const rounded = g.op(c.mlx_astype, .{ update, @as(c.mlx_dtype, c.MLX_FLOAT16) });
        const updated = g.op(c.mlx_slice_update, .{ cache.*, rounded, &[_]c_int{ 0, 0, begin, 0 }, 4, &end, 4, &ones, 4 });
        if (g.failed) return no_array;
        const kept = g.keep(updated);
        if (g.failed) return no_array;
        _ = c.mlx_array_free(cache.*);
        cache.* = kept;
        return g.op(c.mlx_slice, .{ updated, &[_]c_int{ 0, 0, 0, 0 }, 4, &end, 4, &ones, 4 });
    }
};

test "Q6_K kernels against the scalar decoding" {
    const formats = @import("../kernels/formats.zig");
    const gpa = std.testing.allocator;
    c.mlx_set_error_handler(onError, null, null);
    var on_gpu = false;
    try std.testing.expectEqual(0, c.mlx_metal_is_available(&on_gpu));
    if (!on_gpu) return error.SkipZigTest;
    errdefer std.debug.print("last message of MLX: {s}\n", .{message});
    const stream = c.mlx_default_gpu_stream_new();
    defer _ = c.mlx_stream_free(stream);
    const kernels = q6k.Kernels.init().?;
    defer kernels.deinit();
    var prng: std.Random.DefaultPrng = .init(5);
    const random = prng.random();

    // Rows that are not a multiple of 4, and columns that do not fill the lanes of a SIMD group.
    for ([_][2]u32{ .{ 4, 256 }, .{ 7, 512 }, .{ 261, 768 }, .{ 33, 2560 } }) |size| {
        const rows, const cols = size;
        const blocks = try gpa.alloc(formats.Q6K, rows * cols / 256);
        defer gpa.free(blocks);
        random.bytes(std.mem.sliceAsBytes(blocks));
        for (blocks) |*b| b.d = @floatCast(1e-4 * (1 + random.float(f32)));
        const m: model_file.Matrix = .{ .format = .q6_k, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(blocks) };
        const buffer = try gpa.alignedAlloc(u8, .of(f32), q6k.Parts.size(m));
        defer gpa.free(buffer);
        const parts: q6k.Parts = .init(m, buffer);
        // In two pieces, as threads do it.
        parts.convertRows(m, 2, rows);
        parts.convertRows(m, 0, 2);

        const exact = try gpa.alloc(f32, rows * cols);
        defer gpa.free(exact);
        for (0..rows) |row| decodeRow(m, row, exact[row * cols ..][0..cols]);

        for ([_]c_int{ 1, 3, q6k.max_direct, q6k.max_direct + 1, 70 }) |n| for ([_]Precision{ .f16, .f32 }) |precision| {
            const count: usize = @intCast(n);
            // Small whole numbers are exact in F16.
            const x = try gpa.alloc(f32, count * cols);
            defer gpa.free(x);
            for (x) |*v| v.* = @floatFromInt(random.intRangeAtMost(i32, -8, 8));

            var g: Graph = .{ .stream = stream };
            defer g.release();
            const r: c_int = @intCast(rows);
            const k: c_int = @intCast(cols);
            const input = g.op(c.mlx_astype, .{ g.own(c.mlx_array_new_data(x.ptr, &[_]c_int{ 1, n, k }, 3, c.MLX_FLOAT32)), precision.dtype() });
            const weights: Weights = .{ .q6_k = .{ .kernels = &kernels, .arrays = .{
                .values = g.own(c.mlx_array_new_data(parts.values.ptr, &[_]c_int{ r, @divExact(k * 3, 16) }, 2, c.MLX_UINT32)),
                .scales = g.own(c.mlx_array_new_data(parts.scales.ptr, &[_]c_int{ r, @divExact(k, 16) }, 2, c.MLX_INT8)),
                .factors = g.own(c.mlx_array_new_data(parts.factors.ptr, &[_]c_int{ r, @divExact(k, 256) }, 2, c.MLX_FLOAT16)),
                .rows = r,
                .cols = k,
            } } };
            const product = g.op(c.mlx_astype, .{ g.multiply(input, weights), @as(c.mlx_dtype, c.MLX_FLOAT32) });
            const contiguous = g.op(c.mlx_contiguous, .{ product, false });
            g.evaluate(&.{contiguous});
            try std.testing.expect(!g.failed);
            const results = c.mlx_array_data_float32(contiguous)[0 .. count * rows];
            for (0..count) |i| for (0..rows) |row| {
                var expected: f64 = 0;
                var magnitude: f64 = 0;
                for (exact[row * cols ..][0..cols], x[i * cols ..][0..cols]) |w, v| {
                    expected += @as(f64, w) * v;
                    magnitude += @abs(@as(f64, w) * v);
                }
                // F16 rounds to 11 bits, both the unpacked weights and the result.
                const tolerance = magnitude * @as(f64, if (precision == .f16) 1.0 / 1024.0 else 1e-6);
                try std.testing.expectApproxEqAbs(expected, results[i * rows + row], tolerance);
            };
        };
    }
}
