//! One conversation with a model: the reserved memory and the position in the context.

const std = @import("std");
const Diagnostic = @import("Diagnostic.zig");
const formats = @import("kernels/formats.zig");
const forward = @import("forward.zig");
const Kernels = @import("kernels/kernels.zig").Kernels;
const Q8K = @import("kernels/kernels.zig").Q8K;
const Q80 = @import("kernels/kernels.zig").Q80;
const Model = @import("model.zig").Model;
const pack = @import("pack.zig");
const Pool = @import("threads.zig").Pool;
const Runtime = @import("runtime.zig").Runtime;
const Token = @import("tokenizer.zig").Token;

pub const default_context = 4096;
pub const default_batch = 512;

/// How keys and values are stored. Q8_0 takes about half the memory of F16, and changes the scores slightly.
pub const CacheFormat = enum { f16, q8_0 };

pub const Options = struct {
    cache_format: CacheFormat = .f16,
    /// Null means 4,096 tokens, or the model's limit if that is smaller.
    context: ?u32 = null,
    batch: u32 = default_batch,
    /// Set to true by another thread or a signal handler to stop the calculation.
    cancel: ?*const std.atomic.Value(bool) = null,
    /// Null means that the calling thread does all the work.
    pool: ?*Pool = null,
    threads: usize = 1,
    threads_batch: usize = 1,
    /// The largest number of tokens for which `processAll` can return scores.
    score_rows: u32 = 1,

    /// The options that run a session on the threads of `runtime`.
    pub fn on(runtime: *const Runtime) Options {
        return .{ .pool = runtime.pool, .threads = runtime.threads, .threads_batch = runtime.threads_batch };
    }
};

/// Creation is the only step that allocates. The slices from `hidden` on are scratch memory.
pub const Session = struct {
    model: *const Model,
    kernels: *const Kernels,
    cancel: ?*const std.atomic.Value(bool),
    context: u32,
    batch: u32,
    score_rows: u32,
    pool: ?*Pool,
    threads: usize,
    threads_batch: usize,
    /// Number of tokens in the cache.
    position: u32 = 0,
    cache_format: CacheFormat,

    /// Indexed by layer, then key/value head, then position; see `cacheRows`. Empty with Q8_0.
    cached_keys: []f16,
    cached_values: []f16,
    /// The same with Q8_0; see `keyGroups` and `valueRows`. Empty with F16.
    cached_key_groups: []pack.Q8_0x8,
    cached_value_blocks: []formats.Q8_0,
    /// The output scores of the last processed tokens, one row of the vocabulary's size for each.
    scores: []f32,

    // From here on, each buffer has a row for each token of a batch.
    /// The state between layers.
    hidden: []f32,
    normed: []f32,
    result: []f32,
    query: []f32,
    key: []f32,
    value: []f32,
    attended: []f32,
    gate: []f32,
    up: []f32,
    cos: []f32,
    sin: []f32,
    /// For each thread, a row for each query that it handles at once.
    attention_weights: []f32,
    attention_queries: []f32,
    attention_results: []f32,
    attention_quantized: []Q80,
    /// The input of a product in the forms of `Format.InputForm`. Only those that the model
    /// uses have memory.
    quantized: []Q8K,
    quantized_q8_0: []Q80,

    pub const InitError = error{ ContextTooLarge, UnsupportedCache, OutOfMemory };

    /// Reserves all memory. `model` and `kernels` must outlive the session.
    pub fn init(
        gpa: std.mem.Allocator,
        model: *const Model,
        kernels: *const Kernels,
        options: Options,
        diag: *Diagnostic,
    ) InitError!Session {
        const context = try contextSize(options.context, model.settings.context_limit, diag);

        var s: Session = undefined;
        s.model = model;
        s.kernels = kernels;
        s.cancel = options.cancel;
        s.context = context;
        s.batch = std.math.clamp(options.batch, 1, context);
        s.position = 0;
        s.cache_format = options.cache_format;
        if (s.cache_format == .q8_0 and model.settings.head_size % 32 != 0)
            return diag.fail(error.UnsupportedCache, "a Q8_0 cache needs heads of a multiple of 32 values, not {d}", .{model.settings.head_size});
        s.pool = options.pool;
        s.threads = options.threads;
        s.threads_batch = options.threads_batch;
        s.score_rows = std.math.clamp(options.score_rows, 1, s.batch);

        const sizes: Sizes = .init(model, s.cache_format, s.context, s.batch, s.score_rows, @max(s.threads, s.threads_batch));
        var done: usize = 0;
        errdefer inline for (buffers, 0..) |name, i| {
            if (i < done) gpa.free(@field(s, name));
        };
        inline for (buffers) |name| {
            const Element = std.meta.Elem(@FieldType(Session, name));
            const buffer = gpa.alloc(Element, @field(sizes, name)) catch
                return diag.fail(error.OutOfMemory, "cannot reserve {d:.2} GiB for a context of {d} tokens; try a smaller --context", .{ gib(sizes.bytes()), context });
            // Touching the memory makes the system provide it now, and not during generation.
            @memset(std.mem.sliceAsBytes(buffer), 0);
            @field(s, name) = buffer;
            done += 1;
        }
        return s;
    }

    pub fn deinit(s: *Session, gpa: std.mem.Allocator) void {
        inline for (buffers) |name| gpa.free(@field(s, name));
        s.* = undefined;
    }

    /// The memory that `init` would reserve, in bytes.
    pub fn requiredBytes(model: *const Model, options: Options) u64 {
        const c = options.context orelse @min(default_context, model.settings.context_limit);
        const batch = std.math.clamp(options.batch, 1, @max(1, c));
        return Sizes.init(model, options.cache_format, c, batch, options.score_rows, @max(options.threads, options.threads_batch)).bytes();
    }

    /// Adds `tokens` to the context, and returns the scores for the token that follows them. The
    /// result is valid until the next call. The caller checks that the tokens fit.
    ///
    /// If this is interrupted, the tokens of the unfinished batch are not in the context.
    pub fn process(s: *Session, tokens: []const Token) error{Interrupted}![]const f32 {
        std.debug.assert(tokens.len > 0 and tokens.len <= s.context - s.position);
        var rest = tokens;
        while (rest.len > 0) {
            const part = rest[0..@min(rest.len, s.batch)];
            rest = rest[part.len..];
            try forward.run(s, part, @intFromBool(rest.len == 0));
            s.position += @intCast(part.len);
        }
        return s.scores[0..s.model.settings.vocabulary];
    }

    /// Like `process`, but returns a row of scores for each of the tokens. There may be at most
    /// `score_rows` of them.
    pub fn processAll(s: *Session, tokens: []const Token) error{Interrupted}![]const f32 {
        std.debug.assert(tokens.len > 0 and tokens.len <= s.score_rows and tokens.len <= s.context - s.position);
        try forward.run(s, tokens, tokens.len);
        s.position += @intCast(tokens.len);
        return s.scores[0 .. tokens.len * s.model.settings.vocabulary];
    }

    /// The place in `cache` for `count` positions of one head.
    pub fn cacheRows(s: *const Session, cache: []f16, layer: usize, head: usize, position: usize, count: usize) []f16 {
        const c = &s.model.settings;
        const row = (layer * c.kv_heads + head) * s.context + position;
        return cache[row * c.head_size ..][0 .. count * c.head_size];
    }

    /// Takes over the first `count` positions of a session with the same model, context and cache format.
    pub fn copyCache(s: *Session, from: *const Session, count: usize) void {
        std.debug.assert(s.model == from.model and s.context == from.context and s.cache_format == from.cache_format);
        std.debug.assert(count <= from.position);
        for (0..s.model.layers.len) |layer| for (0..s.model.settings.kv_heads) |head| switch (s.cache_format) {
            .f16 => {
                @memcpy(s.cacheRows(s.cached_keys, layer, head, 0, count), from.cacheRows(from.cached_keys, layer, head, 0, count));
                @memcpy(s.cacheRows(s.cached_values, layer, head, 0, count), from.cacheRows(from.cached_values, layer, head, 0, count));
            },
            .q8_0 => {
                const groups = std.math.divCeil(usize, count, 8) catch unreachable;
                @memcpy(s.keyGroups(layer, head, 0, groups), from.keyGroups(layer, head, 0, groups));
                @memcpy(s.valueRows(layer, head, 0, count), from.valueRows(layer, head, 0, count));
            },
        };
        s.position = @intCast(count);
    }

    /// The keys of one head in Q8_0, for `count` groups of 8 positions.
    pub fn keyGroups(s: *const Session, layer: usize, head: usize, group: usize, count: usize) []pack.Q8_0x8 {
        const c = &s.model.settings;
        const blocks = c.head_size / 32;
        const at = (layer * c.kv_heads + head) * (s.weightStride() / 8) + group;
        return s.cached_key_groups[at * blocks ..][0 .. count * blocks];
    }

    /// Like `cacheRows`, for values in Q8_0.
    pub fn valueRows(s: *const Session, layer: usize, head: usize, position: usize, count: usize) []formats.Q8_0 {
        const c = &s.model.settings;
        const blocks = c.head_size / 32;
        const at = (layer * c.kv_heads + head) * s.context + position;
        return s.cached_value_blocks[at * blocks ..][0 .. count * blocks];
    }

    /// The length of a row in `attention_weights`: the context in whole groups of 8 positions.
    pub fn weightStride(s: *const Session) usize {
        return std.mem.alignForward(usize, s.context, 8);
    }

    pub fn threadsFor(s: *const Session, tokens: usize) usize {
        return if (tokens == 1) s.threads else s.threads_batch;
    }

    /// See `Pool.forRanges`. `tokens` is the number of tokens in the batch.
    pub fn forRanges(
        s: *const Session,
        tokens: usize,
        items: usize,
        piece: usize,
        context: anytype,
        comptime function: fn (context: @TypeOf(context), begin: usize, end: usize, thread: usize) void,
    ) void {
        if (s.pool) |pool| return pool.forRanges(s.threadsFor(tokens), items, piece, context, function);
        if (items > 0) function(context, 0, items, 0);
    }

    pub fn isCancelled(s: *const Session) bool {
        return if (s.cancel) |cancel| cancel.load(.monotonic) else false;
    }

    pub fn checkCancelled(s: *const Session) error{Interrupted}!void {
        if (s.isCancelled()) return error.Interrupted;
    }
};

/// The names of the fields that `init` allocates.
const buffers = blk: {
    var names: []const []const u8 = &.{};
    for (@typeInfo(Sizes).@"struct".fields) |field| names = names ++ .{field.name};
    break :blk names;
};

/// Number of elements in each buffer of a session. The limits on the model settings keep every
/// product far below 2^64.
const Sizes = struct {
    cached_keys: usize,
    cached_values: usize,
    cached_key_groups: usize,
    cached_value_blocks: usize,
    scores: usize,
    hidden: usize,
    normed: usize,
    result: usize,
    query: usize,
    key: usize,
    value: usize,
    attended: usize,
    gate: usize,
    up: usize,
    cos: usize,
    sin: usize,
    attention_weights: usize,
    attention_queries: usize,
    attention_results: usize,
    attention_quantized: usize,
    quantized: usize,
    quantized_q8_0: usize,

    fn init(model: *const Model, format: CacheFormat, context: u32, batch: u32, score_rows: usize, threads: usize) Sizes {
        const c = &model.settings;
        const width: usize = c.width;
        const heads = @as(usize, c.heads) * c.head_size;
        const kv_heads = @as(usize, c.kv_heads) * c.head_size;
        const cache = if (format == .f16) @as(usize, c.layers) * kv_heads * context else 0;
        const blocks = if (format == .q8_0) @as(usize, c.layers) * kv_heads / 32 else 0;
        const stride = std.mem.alignForward(usize, context, 8);
        const queries = threads * forward.Heads.rowsAtOnce(c, batch);
        return .{
            .cached_keys = cache,
            .cached_values = cache,
            .cached_key_groups = blocks * (stride / 8),
            .cached_value_blocks = blocks * context,
            .scores = @as(usize, c.vocabulary) * score_rows,
            .hidden = width * batch,
            .normed = width * batch,
            .result = width * batch,
            .query = heads * batch,
            .key = kv_heads * batch,
            .value = kv_heads * batch,
            .attended = heads * batch,
            .gate = @as(usize, c.ff_width) * batch,
            .up = @as(usize, c.ff_width) * batch,
            .cos = @as(usize, c.head_size / 2) * batch,
            .sin = @as(usize, c.head_size / 2) * batch,
            .attention_weights = stride * queries,
            .attention_queries = queries * c.head_size,
            .attention_results = queries * c.head_size,
            .attention_quantized = if (format == .q8_0) queries * (c.head_size / 32) else 0,
            // For the longest vector that is multiplied by a quantised matrix.
            .quantized = if (model.usesInput(.q8k)) @max(width, heads, c.ff_width) / 256 * batch else 0,
            .quantized_q8_0 = if (model.usesInput(.q8_0)) @max(width, heads, c.ff_width) / 32 * batch else 0,
        };
    }

    fn bytes(sizes: Sizes) u64 {
        var total: u64 = 0;
        inline for (buffers) |name| {
            total += @field(sizes, name) * @sizeOf(std.meta.Elem(@FieldType(Session, name)));
        }
        return total;
    }
};

/// The number of tokens to reserve memory for, if the model allows that many.
pub fn contextSize(wanted: ?u32, limit: u32, diag: *Diagnostic) error{ContextTooLarge}!u32 {
    const context = wanted orelse @min(default_context, limit);
    if (context < 1 or context > limit)
        return diag.fail(error.ContextTooLarge, "the context size {d} is outside 1 to {d}, the model's limit", .{ context, limit });
    return context;
}

pub fn gib(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1 << 30);
}

/// The token with the highest score, and the first one if several are equal.
pub fn greedy(scores: []const f32) Token {
    return @intCast(std.mem.indexOfMax(f32, scores));
}
