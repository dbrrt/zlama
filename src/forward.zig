//! The layers of Qwen3 and Mistral 3. Works entirely in memory that the session has reserved.

const std = @import("std");
const Format = @import("kernels/formats.zig").Format;
const kernels = @import("kernels/kernels.zig");
const Session = @import("session.zig").Session;
const Token = @import("tokenizer.zig").Token;
const Layer = @import("model.zig").Layer;
const Matrix = @import("model.zig").Matrix;
const Settings = @import("model.zig").Settings;

/// Processes `tokens`, which must fit in one batch and in the context. Fills the cache for their
/// positions, and computes the output scores after each of the last `score_rows` tokens.
pub fn run(s: *Session, tokens: []const Token, score_rows: usize) error{Interrupted}!void {
    const n = tokens.len;
    std.debug.assert(n <= s.batch and s.position + n <= s.context and score_rows <= n);

    s.forRanges(n, n, 8, Start{ .s = s, .tokens = tokens }, Start.range);
    for (s.model.layers, 0..) |*layer, index| {
        try s.checkCancelled();
        // After the last layer, only the tokens with scores matter. The others still fill the cache.
        const needed = if (index + 1 == s.model.layers.len) score_rows else n;
        attention(s, layer, index, n, needed);
        feedForward(s, layer, n, needed);
    }
    // An interrupt leaves parts of the last layer undone.
    try s.checkCancelled();
    if (score_rows == 0) return;
    const width = s.model.settings.width;
    normalise(s, s.model.output_norm, s.hidden[(n - score_rows) * width ..], score_rows);
    multiply(s, score_rows, s.normed, &.{.{ .matrix = s.model.output, .out = s.scores }});
    try s.checkCancelled();
}

/// The embedding of each token, and the angles for each position.
const Start = struct {
    s: *Session,
    tokens: []const Token,

    fn range(c: Start, begin: usize, end: usize, _: usize) void {
        const s = c.s;
        const settings = &s.model.settings;
        const half = settings.head_size / 2;
        for (c.tokens[begin..end], begin..) |token, i| {
            kernels.decodeRow(s.model.token_embd, token, row(s.hidden, i, settings.width));
            const position = s.position + @as(u32, @intCast(i));
            s.kernels.rotaryAngles(position, settings.rope_base, settings.position_scaling, row(s.cos, i, half), row(s.sin, i, half));
        }
    }
};

fn row(buffer: []f32, index: usize, size: usize) []f32 {
    return buffer[index * size ..][0..size];
}

/// normed = norm(x), for each of `n` tokens.
fn normalise(s: *Session, weights: []const f32, x: []f32, n: usize) void {
    const Work = struct {
        s: *Session,
        weights: []const f32,
        x: []f32,
        fn range(c: @This(), begin: usize, end: usize, _: usize) void {
            const width = c.weights.len;
            for (begin..end) |i| {
                c.s.kernels.rmsNorm(row(c.x, i, width), c.weights, c.s.model.settings.norm_epsilon, row(c.s.normed, i, width));
            }
        }
    };
    s.forRanges(n, n, 16, Work{ .s = s, .weights = weights, .x = x }, Work.range);
}

/// hidden += result, for each of the last `needed` of `n` tokens. The results begin with theirs.
fn addResult(s: *Session, n: usize, needed: usize) void {
    const Work = struct {
        s: *Session,
        first: usize,
        fn range(c: @This(), begin: usize, end: usize, _: usize) void {
            const width = c.s.model.settings.width;
            for (begin..end) |i| c.s.kernels.add(row(c.s.hidden, c.first + i, width), row(c.s.result, i, width));
        }
    };
    s.forRanges(needed, needed, 16, Work{ .s = s, .first = n - needed }, Work.range);
}

const Product = struct { matrix: Matrix, out: []f32 };

/// Multiplies several matrices with the same `n` rows of input.
fn multiply(s: *Session, n: usize, x: []const f32, products: []const Product) void {
    const Work = struct {
        s: *Session,
        n: usize,
        x: []const f32,
        products: []const Product,
        /// Pieces of all products together.
        pieces: usize,

        /// Few enough tokens that their quantised values stay in the second-level cache, and a multiple of
        /// the number of rows that the kernels multiply at once.
        const block = 126;

        fn quantize(c: @This(), begin: usize, end: usize, _: usize) void {
            const cols = c.products[0].matrix.cols;
            for (begin..end) |i| {
                const values = c.x[i * cols ..][0..cols];
                if (c.uses(.q8k)) c.s.kernels.quantizeQ8K(values, c.s.quantized[i * (cols / 256) ..][0 .. cols / 256]);
                if (c.uses(.q8_0)) c.s.kernels.quantizeQ80(values, c.s.quantized_q8_0[i * (cols / 32) ..][0 .. cols / 32]);
            }
        }

        fn uses(c: @This(), form: Format.InputForm) bool {
            for (c.products) |p| if (p.matrix.format.inputForm() == form) return true;
            return false;
        }

        /// Item i is one piece for one block of tokens.
        fn range(c: @This(), begin: usize, end: usize, _: usize) void {
            if (c.s.isCancelled()) return;
            for (begin..end) |item| {
                const first = item / c.pieces * block;
                const count = @min(block, c.n - first);
                var piece = item % c.pieces;
                const product = for (c.products) |p| {
                    const own = kernels.Kernels.pieces(p.matrix);
                    if (piece < own) break p;
                    piece -= own;
                } else unreachable;
                const m = product.matrix;
                c.s.kernels.multiplyPiece(
                    m,
                    piece,
                    .{ .floats = c.x, .q8k = c.s.quantized, .q8_0 = c.s.quantized_q8_0, .first = first },
                    count,
                    product.out.ptr + first * m.rows,
                );
            }
        }
    };
    var pieces: usize = 0;
    for (products) |p| {
        std.debug.assert(p.matrix.cols == products[0].matrix.cols and p.out.len >= n * p.matrix.rows);
        pieces += kernels.Kernels.pieces(p.matrix);
    }
    const work: Work = .{ .s = s, .n = n, .x = x, .products = products, .pieces = pieces };
    if (work.uses(.q8k) or work.uses(.q8_0)) s.forRanges(n, n, 8, work, Work.quantize);
    const items = pieces * (std.math.divCeil(usize, n, Work.block) catch unreachable);
    // Small enough to share work evenly between fast and slow cores, and large enough that
    // claiming pieces costs little.
    const size = if (n == 1) @max(1, items / (16 * s.threadsFor(n))) else 4;
    s.forRanges(n, items, size, work, Work.range);
}

/// hidden += attention(norm(hidden)), for each of the last `needed` of `n` tokens. Fills the cache for
/// all of them.
fn attention(s: *Session, layer: *const Layer, index: usize, n: usize, needed: usize) void {
    const first = n - needed;
    const width = s.model.settings.width;
    normalise(s, layer.attn_norm, s.hidden, n);
    const keys: Product = .{ .matrix = layer.attn_k, .out = s.key };
    const values: Product = .{ .matrix = layer.attn_v, .out = s.value };
    const queries: Product = .{ .matrix = layer.attn_q, .out = s.query };
    if (first == 0) {
        multiply(s, n, s.normed, &.{ queries, keys, values });
    } else {
        multiply(s, n, s.normed, &.{ keys, values });
        if (needed > 0) multiply(s, needed, s.normed[first * width ..], &.{queries});
    }
    const work: Heads = .{ .s = s, .layer = layer, .index = index, .first = first, .needed = needed };
    s.forRanges(n, n, 8, work, Heads.prepare);
    if (needed == 0) return;
    s.forRanges(needed, s.model.settings.kv_heads * work.blocks(), 1, work, Heads.attend);
    multiply(s, needed, s.attended, &.{.{ .matrix = layer.attn_output, .out = s.result }});
    addResult(s, n, needed);
}

pub const Heads = struct {
    s: *Session,
    layer: *const Layer,
    index: usize,
    /// The first token whose result is needed. The rows of queries and results begin with it.
    first: usize,
    needed: usize,

    /// Rotates queries and keys, and stores keys and values in the cache.
    fn prepare(c: Heads, begin: usize, end: usize, _: usize) void {
        const s = c.s;
        const k = s.kernels;
        const settings = &s.model.settings;
        const size: usize = settings.head_size;
        const rotate = switch (settings.architecture) {
            .qwen3 => k.rotateHalves,
            .mistral3 => k.rotateNeighbours,
        };
        for (begin..end) |i| {
            const position = s.position + i;
            const cos = row(s.cos, i, size / 2);
            const sin = row(s.sin, i, size / 2);
            for (0..settings.kv_heads) |h| {
                const key = row(s.key, i * settings.kv_heads + h, size);
                if (c.layer.attn_k_norm) |norm| k.rmsNorm(key, norm, settings.norm_epsilon, key);
                rotate(key, cos, sin);
                const value = row(s.value, i * settings.kv_heads + h, size);
                switch (s.cache_format) {
                    .f16 => {
                        k.toF16(key, s.cacheRows(s.cached_keys, c.index, h, position, 1));
                        k.toF16(value, s.cacheRows(s.cached_values, c.index, h, position, 1));
                    },
                    .q8_0 => {
                        var quantized: [max_blocks]kernels.Q80 = undefined;
                        k.quantizeQ80(key, quantized[0 .. size / 32]);
                        for (s.keyGroups(c.index, h, position / 8, 1), quantized[0 .. size / 32]) |*to, *from| to.setRow(position % 8, &from.q, @floatCast(from.d));
                        k.quantizeQ80(value, quantized[0 .. size / 32]);
                        for (s.valueRows(c.index, h, position, 1), quantized[0 .. size / 32]) |*to, *from| to.* = .{ .d = @floatCast(from.d), .q = from.q };
                    },
                }
            }
            if (i < c.first) continue;
            const temperature = attentionTemperature(settings, position);
            for (0..settings.heads) |h| {
                const query = row(s.query, (i - c.first) * settings.heads + h, size);
                if (c.layer.attn_q_norm) |norm| k.rmsNorm(query, norm, settings.norm_epsilon, query);
                rotate(query, cos, sin);
                if (temperature != 1) for (query) |*q| {
                    q.* *= temperature;
                };
                // The reference also rounds the query to F16 when it processes a single token, but not for
                // several at once. Here the result must not depend on that, so it is always rounded.
                if (s.cache_format == .f16) for (query) |*q| {
                    q.* = @as(f16, @floatCast(q.*));
                };
            }
        }
    }

    /// The most 32-value blocks in a head, from the limit on its size.
    const max_blocks = 4096 / 32;

    /// About how many queries are handled at once. All queries of an item read the same cached keys and
    /// values, so these come from memory only once for them. A multiple of the rows that the kernels for
    /// Q8_0 multiply at once.
    const queries_at_once = 12;

    /// The number of tokens in an item, for sessions with batches of up to `batch` tokens.
    fn tokensAtOnce(settings: *const Settings, batch: usize) usize {
        return @min(batch, @max(1, queries_at_once / sharing(settings)));
    }

    /// The number of heads that use the same keys and values.
    fn sharing(settings: *const Settings) usize {
        return settings.heads / settings.kv_heads;
    }

    /// The largest number of queries in an item.
    pub fn rowsAtOnce(settings: *const Settings, batch: usize) usize {
        return sharing(settings) * tokensAtOnce(settings, batch);
    }

    fn blocks(c: Heads) usize {
        return std.math.divCeil(usize, c.needed, tokensAtOnce(&c.s.model.settings, c.s.batch)) catch unreachable;
    }

    /// Item i is one key/value head for one block of tokens, with all the heads that share it.
    fn attend(c: Heads, begin: usize, end: usize, thread: usize) void {
        for (begin..end) |item| {
            if (c.s.isCancelled()) return;
            c.attendBlock(item / c.blocks(), item % c.blocks(), thread);
        }
    }

    fn attendBlock(c: Heads, kv_head: usize, block: usize, thread: usize) void {
        const s = c.s;
        const k = s.kernels;
        const settings = &s.model.settings;
        const size: usize = settings.head_size;
        const scale = 1 / @sqrt(@as(f32, @floatFromInt(size)));
        const share = sharing(settings);
        const i = block * tokensAtOnce(settings, s.batch);
        const tokens = @min(tokensAtOnce(settings, s.batch), c.needed - i);
        const count = share * tokens;

        // Row t * share + h is for head h of the group and token t.
        const most = rowsAtOnce(settings, s.batch);
        const queries: kernels.Rows = .{ .data = s.attention_queries[thread * most * size ..].ptr, .stride = size, .count = count };
        const out: kernels.Rows = .{ .data = s.attention_results[thread * most * size ..].ptr, .stride = size, .count = count };
        const stride = s.weightStride();
        const weights: kernels.Rows = .{ .data = s.attention_weights[thread * most * stride ..].ptr, .stride = stride, .count = count };
        for (0..tokens) |t| {
            const from = s.query[((i + t) * settings.heads + kv_head * share) * size ..][0 .. share * size];
            @memcpy(queries.data[t * share * size ..][0 .. share * size], from);
        }

        // All of these tokens see the positions up to the first of them. The later ones also see
        // those in between.
        const shared = s.position + c.first + i + 1;
        switch (s.cache_format) {
            .f16 => {
                k.dotKeys(s.cacheRows(s.cached_keys, c.index, kv_head, 0, shared), size, queries, scale, weights);
                for (1..tokens) |t| {
                    k.dotKeys(s.cacheRows(s.cached_keys, c.index, kv_head, shared, t), size, queries.part(t * share, share), scale, weights.part(t * share, share).from(shared));
                }
            },
            .q8_0 => {
                const quantized = s.attention_quantized[thread * most * (size / 32) ..][0 .. count * (size / 32)];
                k.quantizeQ80(queries.data[0 .. count * size], quantized);
                // Whole groups of positions. Weights of positions that a token does not see are not used.
                const groups = std.math.divCeil(usize, shared + tokens - 1, 8) catch unreachable;
                k.dotKeysQ80(s.keyGroups(c.index, kv_head, 0, groups), quantized, scale, weights);
            },
        }
        for (0..count) |r| k.softmax(weights.row(r, shared + r / share));
        @memset(out.data[0 .. count * size], 0);
        for (0..tokens) |t| {
            // First the positions that all tokens see, and then those that only later tokens do.
            const rows, const first, const positions = if (t == 0) .{ count, 0, shared } else .{ share, shared, t };
            const some = weights.part(t * share, rows).from(first);
            switch (s.cache_format) {
                .f16 => k.mixValues(s.cacheRows(s.cached_values, c.index, kv_head, first, positions), size, some, out.part(t * share, rows)),
                .q8_0 => k.mixValuesQ80(s.valueRows(c.index, kv_head, first, positions), size, some, out.part(t * share, rows)),
            }
        }
        for (0..tokens) |t| {
            const to = s.attended[((i + t) * settings.heads + kv_head * share) * size ..][0 .. share * size];
            @memcpy(to, out.data[t * share * size ..][0 .. share * size]);
        }
    }
};

/// Grows with the logarithm of the number of original contexts before `position`.
pub fn attentionTemperature(c: *const Settings, position: usize) f32 {
    if (c.temperature_scale == 0) return 1;
    const contexts: f64 = @floatFromInt(position / c.position_scaling.?.original_context);
    return @floatCast(@log(contexts + 1) * c.temperature_scale + 1);
}

/// hidden += down(silu(gate(x)) * up(x)) with x = norm(hidden), for each of the last `needed` of `n`
/// tokens.
fn feedForward(s: *Session, layer: *const Layer, n: usize, needed: usize) void {
    if (needed == 0) return;
    normalise(s, layer.ffn_norm, s.hidden[(n - needed) * s.model.settings.width ..], needed);
    multiply(s, needed, s.normed, &.{
        .{ .matrix = layer.ffn_gate, .out = s.gate },
        .{ .matrix = layer.ffn_up, .out = s.up },
    });
    const Gate = struct {
        fn range(c: *Session, begin: usize, end: usize, _: usize) void {
            const width = c.model.settings.ff_width;
            for (begin..end) |i| c.kernels.siluGate(row(c.gate, i, width), row(c.up, i, width), row(c.up, i, width));
        }
    };
    s.forRanges(needed, needed, 4, s, Gate.range);
    multiply(s, needed, s.up, &.{.{ .matrix = layer.ffn_down, .out = s.result }});
    addResult(s, n, needed);
}
