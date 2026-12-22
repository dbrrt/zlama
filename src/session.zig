//! One conversation with a model: the reserved memory and the position in the context.

const std = @import("std");
const Diagnostic = @import("Diagnostic.zig");
const forward = @import("forward.zig");
const Kernels = @import("kernels/kernels.zig").Kernels;
const Q8K = @import("kernels/kernels.zig").Q8K;
const Model = @import("model.zig").Model;
const Token = @import("tokenizer.zig").Token;

pub const default_context = 4096;
pub const default_batch = 512;

pub const Options = struct {
    /// Null means 4,096 tokens, or the model's limit if that is smaller.
    context: ?u32 = null,
    batch: u32 = default_batch,
    /// Set to true by another thread or a signal handler to stop the calculation.
    cancel: ?*const std.atomic.Value(bool) = null,
};

/// Creation is the only step that allocates. The slices from `hidden` on are scratch memory.
pub const Session = struct {
    model: *const Model,
    kernels: *const Kernels,
    cancel: ?*const std.atomic.Value(bool),
    context: u32,
    batch: u32,
    /// Number of tokens in the cache.
    position: u32 = 0,

    /// Indexed by layer, then key/value head, then position; see `cacheRow`.
    cached_keys: []f16,
    cached_values: []f16,
    /// The output scores of the last processed token, one for each token of the vocabulary.
    scores: []f32,

    /// The state between layers, for each token of a batch.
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
    attention_weights: []f32,
    query_f16: []f16,
    quantized: []Q8K,

    pub const InitError = error{ ContextTooLarge, OutOfMemory };

    /// Reserves all memory. `model` and `kernels` must outlive the session.
    pub fn init(
        gpa: std.mem.Allocator,
        model: *const Model,
        kernels: *const Kernels,
        options: Options,
        diag: *Diagnostic,
    ) InitError!Session {
        const limit = model.settings.context_limit;
        const context = options.context orelse @min(default_context, limit);
        if (context < 1 or context > limit)
            return diag.fail(error.ContextTooLarge, "the context size {d} is outside 1 to {d}, the model's limit", .{ context, limit });

        var s: Session = undefined;
        s.model = model;
        s.kernels = kernels;
        s.cancel = options.cancel;
        s.context = context;
        s.batch = std.math.clamp(options.batch, 1, context);
        s.position = 0;

        const sizes: Sizes = .init(model, s.context, s.batch);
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
    pub fn requiredBytes(model: *const Model, context: ?u32) u64 {
        const c = context orelse @min(default_context, model.settings.context_limit);
        return Sizes.init(model, c, @min(default_batch, c)).bytes();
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
            try forward.run(s, part, rest.len == 0);
            s.position += @intCast(part.len);
        }
        return s.scores;
    }

    /// The place in `cache` for one head at one position.
    pub fn cacheRow(s: *const Session, cache: []f16, layer: usize, head: usize, position: usize) []f16 {
        const c = &s.model.settings;
        const row = (layer * c.kv_heads + head) * s.context + position;
        return cache[row * c.head_size ..][0..c.head_size];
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
    query_f16: usize,
    quantized: usize,

    fn init(model: *const Model, context: u32, batch: u32) Sizes {
        const c = &model.settings;
        const width: usize = c.width;
        const heads = @as(usize, c.heads) * c.head_size;
        const kv_heads = @as(usize, c.kv_heads) * c.head_size;
        const cache = @as(usize, c.layers) * kv_heads * context;
        return .{
            .cached_keys = cache,
            .cached_values = cache,
            .scores = c.vocabulary,
            .hidden = width * batch,
            .normed = width,
            .result = width,
            .query = heads,
            .key = kv_heads,
            .value = kv_heads,
            .attended = heads,
            .gate = c.ff_width,
            .up = c.ff_width,
            .cos = c.head_size / 2,
            .sin = c.head_size / 2,
            .attention_weights = context,
            .query_f16 = c.head_size,
            // The longest vector that is multiplied by a quantised matrix.
            .quantized = @max(width, heads, c.ff_width) / 256,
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

pub fn gib(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1 << 30);
}

/// The token with the highest score, and the first one if several are equal.
pub fn greedy(scores: []const f32) Token {
    return @intCast(std.mem.indexOfMax(f32, scores));
}
