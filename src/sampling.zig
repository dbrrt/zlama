//! Choosing the next token from the scores: the best one, or one drawn at random.

const std = @import("std");
const session = @import("session.zig");
const Token = @import("tokenizer.zig").Token;

pub const Settings = struct {
    /// 0 always takes the best token. Then nothing else here has an effect.
    temperature: f32 = 0,
    /// Only this many of the best tokens can be drawn. 0 means all.
    top_k: u32 = 40,
    /// Only the best tokens that together reach this probability can be drawn.
    top_p: f32 = 0.95,
    /// Only tokens with at least this part of the best token's probability can be drawn.
    min_p: f32 = 0.05,
    seed: u64 = 0,
};

/// The limits are applied in the order of llama.cpp, before the temperature: `top_k`, `top_p`, `min_p`.
pub const Sampler = struct {
    settings: Settings,
    /// Room for every token of the vocabulary, so that choosing never allocates.
    candidates: []Candidate,

    const Candidate = struct {
        score: f32,
        token: Token,

        fn better(_: void, a: Candidate, b: Candidate) bool {
            return if (a.score != b.score) a.score > b.score else a.token < b.token;
        }
    };

    /// Tokens this far below the best score are never drawn. Together, a million of them would have a
    /// probability below 1e-7.
    const negligible = 30;

    pub fn init(gpa: std.mem.Allocator, settings: Settings, vocabulary: usize) error{OutOfMemory}!Sampler {
        return .{ .settings = settings, .candidates = try gpa.alloc(Candidate, vocabulary) };
    }

    pub fn deinit(s: *Sampler, gpa: std.mem.Allocator) void {
        gpa.free(s.candidates);
        s.* = undefined;
    }

    /// The token at place `index` of the text. The random number depends only on the seed and the place,
    /// so the text does not depend on how many tokens are checked at once.
    pub fn choose(s: *Sampler, scores: []const f32, index: usize) Token {
        const best = session.greedy(scores);
        if (s.settings.temperature <= 0) return best;
        const kept = s.keep(scores, scores[best]);
        // Damaged weights can give scores that are not numbers.
        if (kept.len == 0) return best;

        const temperature = s.settings.temperature;
        var total: f64 = 0;
        for (kept) |c| total += weight(c.score, kept[0].score, temperature);
        var prng: std.Random.DefaultPrng = .init(s.settings.seed ^ std.hash.int(@as(u64, index)));
        var left = prng.random().float(f64) * total;
        for (kept) |c| {
            left -= weight(c.score, kept[0].score, temperature);
            if (left < 0) return c.token;
        }
        return kept[kept.len - 1].token;
    }

    fn weight(score: f32, highest: f32, temperature: f32) f64 {
        return @exp((@as(f64, score) - highest) / temperature);
    }

    /// The tokens that can be drawn, best first.
    fn keep(s: *Sampler, scores: []const f32, highest: f32) []const Candidate {
        const lowest = highest - negligible * @max(1, s.settings.temperature);
        var count: usize = 0;
        for (scores, 0..) |score, token| if (score >= lowest) {
            s.candidates[count] = .{ .score = score, .token = @intCast(token) };
            count += 1;
        };
        std.mem.sortUnstable(Candidate, s.candidates[0..count], {}, Candidate.better);
        if (s.settings.top_k > 0) count = @min(count, s.settings.top_k);
        const sorted = s.candidates[0..count];

        if (s.settings.top_p < 1) {
            var total: f64 = 0;
            for (sorted) |c| total += weight(c.score, highest, 1);
            var sum: f64 = 0;
            for (sorted, 1..) |c, n| {
                sum += weight(c.score, highest, 1);
                if (sum >= s.settings.top_p * total) {
                    count = n;
                    break;
                }
            }
        }
        while (count > 1 and weight(sorted[count - 1].score, highest, 1) < s.settings.min_p) count -= 1;
        return sorted[0..count];
    }
};

fn frequenciesOf(settings: Settings, scores: []const f32, comptime draws: usize) ![8]f64 {
    var s: Sampler = try .init(std.testing.allocator, settings, scores.len);
    defer s.deinit(std.testing.allocator);
    var frequencies: [8]f64 = @splat(0);
    for (0..draws) |i| frequencies[s.choose(scores, i)] += 1.0 / @as(f64, draws);
    return frequencies;
}

test "frequencies match the probabilities" {
    // Probabilities 0.5, 0.25, 0.125 and 0.125.
    const scores = [_]f32{ @log(0.125), @log(0.5), @log(0.25), -100, @log(0.125) };
    const open: Settings = .{ .temperature = 1, .top_k = 0, .top_p = 1, .min_p = 0, .seed = 1 };
    // 40,000 draws have a standard deviation of at most 0.0025.
    const tolerance = 0.012;
    const Case = struct { Settings, [5]f64 };
    var hot = open;
    hot.temperature = 2;
    const roots = @sqrt(0.5) + @sqrt(0.25) + 2 * @sqrt(0.125);
    var two = open;
    two.top_k = 2;
    var nucleus = open;
    nucleus.top_p = 0.7;
    var relative = open;
    relative.min_p = 0.4;
    for ([_]Case{
        .{ open, .{ 0.125, 0.5, 0.25, 0, 0.125 } },
        .{ hot, .{ @sqrt(0.125) / roots, @sqrt(0.5) / roots, @sqrt(0.25) / roots, 0, @sqrt(0.125) / roots } },
        .{ two, .{ 0, 2.0 / 3.0, 1.0 / 3.0, 0, 0 } },
        .{ nucleus, .{ 0, 2.0 / 3.0, 1.0 / 3.0, 0, 0 } },
        .{ relative, .{ 0, 2.0 / 3.0, 1.0 / 3.0, 0, 0 } },
        .{ .{}, .{ 0, 1, 0, 0, 0 } },
    }) |case| {
        const settings, const expected = case;
        const found = try frequenciesOf(settings, &scores, 40_000);
        for (expected, found[0..5]) |e, f| try std.testing.expectApproxEqAbs(e, f, tolerance);
    }
}

test "the seed decides, and damaged scores are survived" {
    const flat: [8]f32 = @splat(0);
    var s: Sampler = try .init(std.testing.allocator, .{ .temperature = 1, .top_k = 0, .top_p = 1, .min_p = 0 }, 8);
    defer s.deinit(std.testing.allocator);
    var texts: [3][64]Token = undefined;
    for (&texts, [_]u64{ 5, 5, 6 }) |*text, seed| {
        s.settings.seed = seed;
        for (text, 0..) |*token, i| token.* = s.choose(&flat, i);
    }
    try std.testing.expectEqualSlices(Token, &texts[0], &texts[1]);
    try std.testing.expect(!std.mem.eql(Token, &texts[0], &texts[2]));

    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |odd| {
        const scores: [8]f32 = @splat(odd);
        try std.testing.expect(s.choose(&scores, 0) < 8);
    }
}
