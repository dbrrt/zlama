//! Generation, with tokens proposed by a repeat in the text so far or by an optional smaller model.
//!
//! The large model checks several proposed tokens in one pass over its weights, which costs little
//! more than a pass for one token. Only tokens that the large model would have chosen itself are kept,
//! also when it draws them at random, because the draw depends only on the scores, the seed and the place,
//! and on the CPU its scores do not depend on how tokens are divided into batches. So the output is the
//! same as without any proposals.
//!
//! MLX calculates a batch with other kernels than a single token, so its scores differ in their last
//! bits. There, another token can be chosen where two scores are almost equal.

const std = @import("std");
const Diagnostic = @import("Diagnostic.zig");
const Model = @import("model.zig").Model;
const Sampler = @import("sampling.zig").Sampler;
const session = @import("session.zig");
const Session = session.Session;
const Token = @import("tokenizer.zig").Token;

pub const max_proposals = 32;

/// Generation on the CPU.
pub const Generator = GeneratorFor(Session);

/// `S` is the session of a backend: `session.Session`, or the one of MLX.
pub fn GeneratorFor(comptime S: type) type {
    return struct {
        target: *S,
        draft: ?Draft,
        /// Null always takes the best token.
        sampler: ?*Sampler = null,
        /// The largest number of tokens to propose from a repeat in the text. 0 turns this off.
        lookup: u32,
        /// After a full set of proposals from a repeat was right, twice as many can be proposed next, up to
        /// this number. Copied text goes on for long, and more tokens in a pass cost little. The first wrong
        /// proposal ends this.
        longest_lookup: u32,
        current_lookup: u32,
        /// All tokens so far. The last one has not been processed by the target.
        history: []Token,
        len: usize = 0,
        /// The tokens of the last prompt that were already in the cache.
        reused: usize = 0,
        proposed: usize = 0,
        accepted: usize = 0,
        /// The same for tokens from repeats, which are not counted above.
        repeats_proposed: usize = 0,
        repeats_accepted: usize = 0,

        pub const Draft = struct {
            session: *S,
            /// The largest number of tokens to propose at once. The target needs one more score row.
            proposals: u32,
            /// Stop proposing after a token to which the draft model gives a smaller probability.
            min_probability: f32,
        };

        /// `history` needs one more place than the context has.
        pub fn init(target: *S, draft: ?Draft, lookup: u32, history: []Token) Self {
            std.debug.assert(history.len > target.context);
            if (draft) |d| std.debug.assert(d.proposals <= max_proposals and
                d.proposals < target.score_rows and d.session.context >= target.context);
            std.debug.assert(lookup <= max_proposals and lookup < target.score_rows);
            return .{ .target = target, .draft = draft, .lookup = lookup, .longest_lookup = lookup, .current_lookup = lookup, .history = history };
        }

        /// Processes the prompt and returns the first new token. Tokens at the beginning that are the same as
        /// in the text so far are not processed again. This can be called again after an interrupt.
        pub fn start(g: *Self, prompt: []const Token) !Token {
            std.debug.assert(prompt.len > 0 and prompt.len <= g.target.context);
            // At least the last token is processed, because its scores are needed.
            g.reused = @min(g.commonWith(prompt), prompt.len - 1);
            g.target.position = @intCast(g.reused);
            if (g.draft) |d| d.session.position = @min(d.session.position, g.target.position);
            @memcpy(g.history[g.reused..prompt.len], prompt[g.reused..]);
            g.len = prompt.len;
            g.current_lookup = g.lookup;
            if (g.draft) |d| _ = try d.session.process(prompt[d.session.position..]);
            g.append(g.choose(try g.target.process(prompt[g.reused..]), g.len));
            return g.history[g.len - 1];
        }

        /// Continues a text whose first tokens are already in `history` and in the cache of the target.
        pub fn restore(g: *Self, tokens: usize) void {
            std.debug.assert(g.len == 0 and g.target.position <= tokens);
            g.len = tokens;
        }

        /// The number of tokens at the beginning of `prompt` that are in the cache.
        pub fn commonWith(g: *const Self, prompt: []const Token) usize {
            const cached = g.history[0..g.target.position];
            return std.mem.indexOfDiff(Token, cached, prompt) orelse prompt.len;
        }

        /// The token for place `index` of the text.
        fn choose(g: *Self, scores: []const f32, index: usize) Token {
            return if (g.sampler) |sampler| sampler.choose(scores, index) else session.greedy(scores);
        }

        /// Whether the context has no room for the last token, so `next` must not be called.
        pub fn isFull(g: *const Self) bool {
            return g.target.position == g.target.context;
        }

        /// Returns the tokens that follow, at least one. They are valid until the next call.
        pub fn next(g: *Self) ![]const Token {
            const begin = g.len;
            std.debug.assert(g.target.position + 1 == begin);
            // A repeat costs nothing to find, so the draft model only runs without one.
            const repeats = g.proposeRepeat();
            const count = if (repeats > 0) repeats else if (g.draft) |d| try g.propose(d) else 0;
            // The proposals already follow the last token in `history`.
            const scores = if (count == 0)
                try g.target.process(g.history[begin - 1 ..][0..1])
            else
                try g.target.processAll(g.history[begin - 1 ..][0 .. count + 1]);
            const vocabulary = scores.len / (count + 1);

            var kept: usize = 0;
            const last = while (true) : (kept += 1) {
                const own = g.choose(scores[kept * vocabulary ..][0..vocabulary], begin + kept);
                if (kept == count or own != g.history[begin + kept]) break own;
            };
            g.len = begin + kept;
            g.append(last);
            if (repeats > 0) {
                g.repeats_proposed += count;
                g.repeats_accepted += kept;
                if (kept < count) {
                    g.current_lookup = g.lookup;
                } else if (count == g.current_lookup) {
                    g.current_lookup = @min(g.longest_lookup, 2 * g.current_lookup);
                }
            } else {
                g.proposed += count;
                g.accepted += kept;
            }
            // Forgetting tokens only needs a lower position. The cache is overwritten later.
            g.target.position = @intCast(g.len - 1);
            if (g.draft) |d| d.session.position = @min(d.session.position, g.target.position);
            return g.history[begin..g.len];
        }

        fn append(g: *Self, token: Token) void {
            g.history[g.len] = token;
            g.len += 1;
        }

        /// The number of tokens that fit in the context after the last one.
        fn room(g: *const Self) usize {
            return g.target.context - g.target.position - 1;
        }

        /// Like `propose`, with the tokens that followed the same text earlier.
        fn proposeRepeat(g: *Self) usize {
            const repeat = findRepeat(g.history[0..g.len], g.current_lookup) orelse return 0;
            // The longer the repeat, the more likely it is to go on.
            const count = @min(repeat.length, g.room());
            // One at a time, because the proposals can overlap the text that they are copied from.
            for (0..count) |i| g.history[g.len + i] = g.history[repeat.end + i];
            return count;
        }

        /// Writes proposals behind the tokens in `history`, and returns their number.
        fn propose(g: *Self, d: Draft) !usize {
            const limit = @min(d.proposals, g.room());
            var count: usize = 0;
            while (count < limit) : (count += 1) {
                const end = g.len + count;
                const scores = try d.session.process(g.history[d.session.position..end]);
                const token = session.greedy(scores);
                if (d.min_probability > 0 and probability(scores, token) < d.min_probability) break;
                g.history[end] = token;
            }
            return count;
        }

        const Self = @This();
    };
}

/// Shorter repeats are mostly chance.
const min_repeat = 3;

const Repeat = struct {
    /// The place after the earlier occurrence.
    end: usize,
    length: usize,
};

/// Finds the longest earlier occurrence of the last tokens of `text`, and the latest of these if
/// several are equally long. Tokens beyond `max_length` are not compared.
fn findRepeat(text: []const Token, max_length: usize) ?Repeat {
    if (max_length < min_repeat or text.len <= min_repeat) return null;
    var best: ?Repeat = null;
    var end = text.len - 1;
    while (end >= min_repeat) : (end -= 1) {
        const limit = @min(max_length, end);
        var length: usize = 0;
        while (length < limit and text[end - 1 - length] == text[text.len - 1 - length]) length += 1;
        if (length < min_repeat or (best != null and length <= best.?.length)) continue;
        best = .{ .end = end, .length = length };
        if (length == max_length) break;
    }
    return best;
}

/// The softmax of `scores` at `token`, which has the highest score.
fn probability(scores: []const f32, token: Token) f32 {
    const V = @Vector(8, f32);
    const highest = scores[token];
    var sums: V = @splat(0);
    var i: usize = 0;
    while (i + 8 <= scores.len) : (i += 8) {
        const distance = @as(V, scores[i..][0..8].*) - @as(V, @splat(highest));
        // Most scores are far below the highest one and add nothing.
        if (@reduce(.Max, distance) > -20) sums += @exp(distance);
    }
    var sum = @reduce(.Add, sums);
    for (scores[i..]) |score| sum += @exp(score - highest);
    return 1 / sum;
}

/// Checks that every token means the same in both models.
pub fn checkVocabularies(target: *const Model, draft: *const Model, diag: *Diagnostic) error{Incompatible}!void {
    const t = &target.file.metadata;
    const d = &draft.file.metadata;
    if (target.settings.vocabulary != draft.settings.vocabulary)
        return diag.fail(error.Incompatible, "the draft model has {d} tokens and the model has {d}; both need the same vocabulary", .{ draft.settings.vocabulary, target.settings.vocabulary });
    // Model loading has checked that these are lists of strings.
    var ours = t.get("tokenizer.ggml.tokens").?.array.strings();
    var theirs = d.get("tokenizer.ggml.tokens").?.array.strings();
    var index: usize = 0;
    while (ours.next()) |text| : (index += 1) {
        const other = theirs.next().?;
        if (!std.mem.eql(u8, text, other))
            return diag.fail(error.Incompatible, "token {d} is {f} in the draft model and {f} in the model; both need the same vocabulary", .{ index, Diagnostic.quoted(other), Diagnostic.quoted(text) });
    }
}

test "the longest and latest repeat is found" {
    const expect = std.testing.expectEqualDeep;
    try expect(null, findRepeat(&.{}, 8));
    try expect(null, findRepeat(&.{ 1, 2, 9, 1, 2 }, 8));
    try expect(null, findRepeat(&.{ 1, 2, 3, 9, 1, 2, 3 }, 0));
    try expect(Repeat{ .end = 3, .length = 3 }, findRepeat(&.{ 1, 2, 3, 9, 1, 2, 3 }, 8));
    // The latest of equal ones.
    try expect(Repeat{ .end = 7, .length = 3 }, findRepeat(&.{ 1, 2, 3, 8, 1, 2, 3, 9, 1, 2, 3 }, 8));
    // A longer one that is further back, unless the extra length does not count.
    const text = [_]Token{ 7, 1, 2, 3, 8, 1, 2, 3, 7, 1, 2, 3 };
    try expect(Repeat{ .end = 4, .length = 4 }, findRepeat(&text, 8));
    try expect(Repeat{ .end = 8, .length = 3 }, findRepeat(&text, 3));
    // The occurrences may overlap.
    try expect(Repeat{ .end = 4, .length = 4 }, findRepeat(&.{ 5, 5, 5, 5, 5 }, 8));
}

test "probability of the best token" {
    var scores: [19]f32 = @splat(-100);
    scores[3] = 2;
    scores[17] = 2;
    try std.testing.expectApproxEqAbs(0.5, probability(&scores, 3), 1e-6);
    scores[17] = 2 - @log(3.0);
    try std.testing.expectApproxEqAbs(0.75, probability(&scores, 3), 1e-6);
}
