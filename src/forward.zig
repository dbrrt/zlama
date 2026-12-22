//! The layers of Qwen3 and Mistral 3. Works entirely in memory that the session has reserved.

const std = @import("std");
const Session = @import("session.zig").Session;
const Token = @import("tokenizer.zig").Token;
const Layer = @import("model.zig").Layer;
const Settings = @import("model.zig").Settings;

/// Processes `tokens`, which must fit in one batch and in the context. Fills the cache for their
/// positions, and computes the output scores after the last one if `want_scores` is set.
pub fn run(s: *Session, tokens: []const Token, want_scores: bool) error{Interrupted}!void {
    const width = s.model.settings.width;
    const k = s.kernels;
    std.debug.assert(tokens.len <= s.batch and s.position + tokens.len <= s.context);

    for (tokens, 0..) |token, i| {
        k.decodeRow(s.model.token_embd, token, s.hidden[i * width ..][0..width]);
    }
    for (s.model.layers, 0..) |*layer, l| {
        for (0..tokens.len) |i| {
            if (s.cancel) |cancel| if (cancel.load(.monotonic)) return error.Interrupted;
            const hidden = s.hidden[i * width ..][0..width];
            attention(s, layer, l, s.position + @as(u32, @intCast(i)), hidden);
            feedForward(s, layer, hidden);
        }
    }
    if (want_scores) {
        const last = s.hidden[(tokens.len - 1) * width ..][0..width];
        k.rmsNorm(last, s.model.output_norm, s.model.settings.norm_epsilon, s.normed);
        k.multiply(s.model.output, s.normed, s.quantized, s.scores);
    }
}

/// hidden += attention(norm(hidden)), for one token.
fn attention(s: *Session, layer: *const Layer, layer_index: usize, position: u32, hidden: []f32) void {
    const k = s.kernels;
    const c = &s.model.settings;
    const size = c.head_size;

    k.rmsNorm(hidden, layer.attn_norm, c.norm_epsilon, s.normed);
    k.multiply(layer.attn_q, s.normed, s.quantized, s.query);
    k.multiply(layer.attn_k, s.normed, s.quantized, s.key);
    k.multiply(layer.attn_v, s.normed, s.quantized, s.value);

    k.rotaryAngles(position, c.rope_base, c.position_scaling, s.cos, s.sin);
    const rotate = switch (c.architecture) {
        .qwen3 => k.rotateHalves,
        .mistral3 => k.rotateNeighbours,
    };
    for (0..c.kv_heads) |h| {
        const key = s.key[h * size ..][0..size];
        if (layer.attn_k_norm) |norm| k.rmsNorm(key, norm, c.norm_epsilon, key);
        rotate(key, s.cos, s.sin);
        k.toF16(key, s.cacheRow(s.cached_keys, layer_index, h, position));
        k.toF16(s.value[h * size ..][0..size], s.cacheRow(s.cached_values, layer_index, h, position));
    }

    const temperature = attentionTemperature(c, position);
    const queries_per_key = c.heads / c.kv_heads;
    const scale = 1 / @sqrt(@as(f32, @floatFromInt(size)));
    const weights = s.attention_weights[0 .. position + 1];
    for (0..c.heads) |h| {
        const query = s.query[h * size ..][0..size];
        if (layer.attn_q_norm) |norm| k.rmsNorm(query, norm, c.norm_epsilon, query);
        rotate(query, s.cos, s.sin);
        if (temperature != 1) for (query) |*q| {
            q.* *= temperature;
        };
        // The reference also rounds the query to F16 before comparing it with the F16 keys.
        k.toF16(query, s.query_f16);

        const kv_head = h / queries_per_key;
        for (weights, 0..) |*w, p| {
            w.* = scale * k.dotF16(s.cacheRow(s.cached_keys, layer_index, kv_head, p), s.query_f16);
        }
        k.softmax(weights);
        const mixed = s.attended[h * size ..][0..size];
        @memset(mixed, 0);
        for (weights, 0..) |w, p| {
            k.addScaledF16(mixed, s.cacheRow(s.cached_values, layer_index, kv_head, p), w);
        }
    }
    k.multiply(layer.attn_output, s.attended, s.quantized, s.result);
    k.add(hidden, s.result);
}

/// hidden += down(silu(gate(x)) * up(x)) with x = norm(hidden), for one token.
fn feedForward(s: *Session, layer: *const Layer, hidden: []f32) void {
    const k = s.kernels;
    k.rmsNorm(hidden, layer.ffn_norm, s.model.settings.norm_epsilon, s.normed);
    k.multiply(layer.ffn_gate, s.normed, s.quantized, s.gate);
    k.multiply(layer.ffn_up, s.normed, s.quantized, s.up);
    k.siluGate(s.gate, s.up, s.up);
    k.multiply(layer.ffn_down, s.up, s.quantized, s.result);
    k.add(hidden, s.result);
}

/// Grows with the logarithm of the number of original contexts before `position`.
fn attentionTemperature(c: *const Settings, position: u32) f32 {
    if (c.temperature_scale == 0) return 1;
    const contexts: f64 = @floatFromInt(position / c.position_scaling.?.original_context);
    return @floatCast(@log(contexts + 1) * c.temperature_scale + 1);
}
