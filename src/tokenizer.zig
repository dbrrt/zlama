//! Converts text to tokens and back: byte-level BPE with the `qwen2` splitting rules.
//!
//! The behaviour follows llama.cpp, which is the reference, including for invalid UTF-8.

const std = @import("std");
const Diagnostic = @import("Diagnostic.zig");
const gguf = @import("gguf.zig");
const tables = @import("unicode_tables.zig");
const Allocator = std.mem.Allocator;
const quoted = Diagnostic.quoted;

pub const Token = u32;

/// Token types, numbered as in GGUF files.
const Kind = enum(u8) {
    normal = 1,
    unknown = 2,
    control = 3,
    user_defined = 4,
    unused = 5,
    byte = 6,
};

/// Tokens that end the output, besides the one named in the metadata.
const end_texts = [_][]const u8{
    "<|im_end|>", "<|endoftext|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>",
};

/// Shown in place of invalid bytes.
const replacement = "\u{FFFD}";

pub const Tokenizer = struct {
    arena: std.heap.ArenaAllocator,
    /// The bytes that each token stands for.
    texts: []const []const u8,
    kinds: []const Kind,
    /// Tokens found by searching the text before it is split, longest first.
    special: []const Token,
    byte_tokens: [256]Token,
    merges: std.AutoHashMapUnmanaged([2]Token, Merge),
    end_tokens: []const Token,
    /// Placed before every prompt if set.
    start_token: ?Token,

    const Merge = struct { rank: u32, result: Token };

    pub fn init(gpa: Allocator, file: *const gguf.Gguf, diag: *Diagnostic) gguf.ParseError!Tokenizer {
        @setRuntimeSafety(true);
        const meta = file.metadata;
        for ([_][2][]const u8{
            .{ "tokenizer.ggml.model", "gpt2" },
            .{ "tokenizer.ggml.pre", "qwen2" },
        }) |required| {
            const value = meta.get(required[0]) orelse
                return diag.fail(error.MalformedModel, "metadata '{s}' is missing", .{required[0]});
            if (value != .string)
                return diag.fail(error.MalformedModel, "metadata '{s}' has the wrong type", .{required[0]});
            if (!std.mem.eql(u8, value.string, required[1]))
                return diag.fail(error.UnsupportedModel, "tokeniser {f} is not supported ('{s}' must be '{s}')", .{ quoted(value.string), required[0], required[1] });
        }
        if (flag(meta, "tokenizer.ggml.add_eos_token"))
            return diag.fail(error.UnsupportedModel, "models that add an end token to the prompt are not supported", .{});

        const token_list = try stringArray(meta, "tokenizer.ggml.tokens", diag);
        const merge_list = try stringArray(meta, "tokenizer.ggml.merges", diag);
        if (token_list.len == 0 or token_list.len > std.math.maxInt(Token))
            return diag.fail(error.MalformedModel, "the vocabulary has {d} tokens", .{token_list.len});
        const count: usize = @intCast(token_list.len);

        const kind_list = blk: {
            const value = meta.get("tokenizer.ggml.token_type") orelse
                return diag.fail(error.MalformedModel, "metadata 'tokenizer.ggml.token_type' is missing", .{});
            if (value != .array or value.array.type != .i32 or value.array.len != count)
                return diag.fail(error.MalformedModel, "metadata 'tokenizer.ggml.token_type' does not match the vocabulary", .{});
            break :blk value.array;
        };

        var arena: std.heap.ArenaAllocator = .init(gpa);
        errdefer arena.deinit();
        const allocator = arena.allocator();

        const texts = try allocator.alloc([]const u8, count);
        const kinds = try allocator.alloc(Kind, count);
        // Only needed while loading.
        var by_text: std.StringHashMapUnmanaged(Token) = .empty;
        defer by_text.deinit(gpa);
        try by_text.ensureTotalCapacity(gpa, @intCast(count));

        var special: std.ArrayList(Token) = .empty;
        var end_tokens: std.ArrayList(Token) = .empty;
        var strings = token_list.strings();
        for (texts, kinds, 0..) |*text, *kind, i| {
            const id: Token = @intCast(i);
            const encoded = strings.next().?;
            const kind_id = kind_list.int(i);
            kind.* = if (std.math.cast(u8, kind_id)) |k| std.enums.fromInt(Kind, k) orelse .unused else .unused;
            switch (kind.*) {
                .normal => {
                    text.* = try decodeBytes(allocator, encoded) orelse
                        return diag.fail(error.MalformedModel, "token {d} ({f}) is not in the byte-level alphabet", .{ i, quoted(encoded) });
                    by_text.putAssumeCapacity(text.*, id);
                },
                .control, .unknown, .user_defined => {
                    text.* = encoded;
                    if (encoded.len > 0) try special.append(allocator, id);
                },
                .unused => text.* = "",
                .byte => return diag.fail(error.UnsupportedModel, "byte tokens are not supported", .{}),
            }
            if (kind.* == .control) for (end_texts) |end| {
                if (std.mem.eql(u8, encoded, end)) try end_tokens.append(allocator, id);
            };
        }
        const Longer = struct {
            fn longer(t: []const []const u8, a: Token, b: Token) bool {
                return t[a].len > t[b].len;
            }
        };
        std.mem.sort(Token, special.items, @as([]const []const u8, texts), Longer.longer);

        const end = try tokenId(meta, "tokenizer.ggml.eos_token_id", count, diag) orelse
            return diag.fail(error.MalformedModel, "metadata 'tokenizer.ggml.eos_token_id' is missing", .{});
        if (std.mem.indexOfScalar(Token, end_tokens.items, end) == null)
            try end_tokens.append(allocator, end);
        _ = try tokenId(meta, "tokenizer.ggml.padding_token_id", count, diag);
        const start = try tokenId(meta, "tokenizer.ggml.bos_token_id", count, diag);
        const adds_start = flag(meta, "tokenizer.ggml.add_bos_token");
        if (adds_start and start == null)
            return diag.fail(error.MalformedModel, "metadata 'tokenizer.ggml.bos_token_id' is missing", .{});

        var byte_tokens: [256]Token = undefined;
        for (&byte_tokens, 0..) |*token, byte| {
            token.* = by_text.get(&.{@intCast(byte)}) orelse
                return diag.fail(error.MalformedModel, "the vocabulary has no token for byte {d}", .{byte});
        }

        var merges: std.AutoHashMapUnmanaged([2]Token, Merge) = .empty;
        if (merge_list.len > std.math.maxInt(u31))
            return diag.fail(error.MalformedModel, "the vocabulary has {d} merges", .{merge_list.len});
        try merges.ensureTotalCapacity(allocator, @intCast(merge_list.len));
        var joined: std.ArrayList(u8) = .empty;
        defer joined.deinit(gpa);
        var lines = merge_list.strings();
        var rank: u32 = 0;
        while (lines.next()) |line| : (rank += 1) {
            // The alphabet has no space, so the only one separates the two parts.
            const space = std.mem.indexOfScalar(u8, line, ' ') orelse line.len;
            const left = try lookUp(gpa, &by_text, line[0..space], &joined, 0);
            const right = try lookUp(gpa, &by_text, line[@min(space + 1, line.len)..], &joined, joined.items.len);
            const result = by_text.get(joined.items);
            joined.clearRetainingCapacity();
            if (left == null or right == null or result == null)
                return diag.fail(error.MalformedModel, "merge {d} ({f}) refers to an unknown token", .{ rank, quoted(line) });
            // The first of two equal merges counts.
            const entry = merges.getOrPutAssumeCapacity(.{ left.?, right.? });
            if (!entry.found_existing) entry.value_ptr.* = .{ .rank = rank, .result = result.? };
        }

        return .{
            .arena = arena,
            .texts = texts,
            .kinds = kinds,
            .special = special.items,
            .byte_tokens = byte_tokens,
            .merges = merges,
            .end_tokens = end_tokens.items,
            .start_token = if (adds_start) start else null,
        };
    }

    pub fn deinit(t: *Tokenizer) void {
        t.arena.deinit();
        t.* = undefined;
    }

    pub fn isEnd(t: *const Tokenizer, token: Token) bool {
        return std.mem.indexOfScalar(Token, t.end_tokens, token) != null;
    }

    /// The bytes to print for a token. Empty for control tokens, such as chat markers.
    pub fn printable(t: *const Tokenizer, token: Token) []const u8 {
        return switch (t.kinds[token]) {
            .control, .unknown => "",
            else => t.texts[token],
        };
    }

    /// Finds a control token by its text.
    pub fn control(t: *const Tokenizer, text: []const u8) ?Token {
        for (t.special) |token| {
            if (t.kinds[token] == .control and std.mem.eql(u8, t.texts[token], text)) return token;
        }
        return null;
    }

    pub const ControlTokens = enum {
        /// Text that spells a control token becomes that token.
        recognise,
        /// Text that spells a control token is ordinary text.
        ignore,
    };

    /// Appends the tokens of `text` to `out`, without a start token.
    pub fn encode(
        t: *const Tokenizer,
        gpa: Allocator,
        text: []const u8,
        control_tokens: ControlTokens,
        out: *std.ArrayList(Token),
    ) Allocator.Error!void {
        const Fragment = union(enum) { text: []const u8, token: Token };
        var fragments: std.ArrayList(Fragment) = .empty;
        defer fragments.deinit(gpa);
        var next: std.ArrayList(Fragment) = .empty;
        defer next.deinit(gpa);
        if (text.len > 0) try fragments.append(gpa, .{ .text = text });

        for (t.special) |token| {
            if (control_tokens == .ignore and t.kinds[token] != .user_defined) continue;
            const needle = t.texts[token];
            if (std.mem.indexOf(u8, text, needle) == null) continue;
            next.clearRetainingCapacity();
            for (fragments.items) |fragment| switch (fragment) {
                .token => try next.append(gpa, fragment),
                .text => |whole| {
                    var rest = whole;
                    while (std.mem.indexOf(u8, rest, needle)) |at| {
                        if (at > 0) try next.append(gpa, .{ .text = rest[0..at] });
                        try next.append(gpa, .{ .token = token });
                        rest = rest[at + needle.len ..];
                    }
                    if (rest.len > 0) try next.append(gpa, .{ .text = rest });
                },
            };
            std.mem.swap(std.ArrayList(Fragment), &fragments, &next);
        }

        var words: WordEncoder = .{ .tokenizer = t, .gpa = gpa, .out = out };
        defer words.deinit();
        for (fragments.items) |fragment| switch (fragment) {
            .token => |token| try out.append(gpa, token),
            .text => |part| {
                const chars = try decodeUtf8(gpa, part);
                defer gpa.free(chars);
                var splitter: Splitter = .{ .chars = chars };
                while (splitter.next()) |word| try words.encode(word);
            },
        };
    }
};

fn flag(meta: anytype, key: []const u8) bool {
    const value = meta.get(key) orelse return false;
    return value == .bool and value.bool;
}

fn stringArray(meta: anytype, key: []const u8, diag: *Diagnostic) gguf.ParseError!gguf.Array {
    const value = meta.get(key) orelse
        return diag.fail(error.MalformedModel, "metadata '{s}' is missing", .{key});
    if (value != .array or value.array.type != .string)
        return diag.fail(error.MalformedModel, "metadata '{s}' has the wrong type", .{key});
    return value.array;
}

/// Reads an optional token id and checks that it is inside the vocabulary.
fn tokenId(meta: anytype, key: []const u8, count: usize, diag: *Diagnostic) gguf.ParseError!?Token {
    const value = meta.get(key) orelse return null;
    if (value != .int or value.int < 0 or value.int >= count)
        return diag.fail(error.MalformedModel, "metadata '{s}' is not a token of the vocabulary", .{key});
    return @intCast(value.int);
}

/// Appends the bytes of `encoded` to `joined`, and finds the token that stands for them.
fn lookUp(
    gpa: Allocator,
    by_text: *const std.StringHashMapUnmanaged(Token),
    encoded: []const u8,
    joined: *std.ArrayList(u8),
    start: usize,
) Allocator.Error!?Token {
    const bytes = try decodeBytes(gpa, encoded) orelse return null;
    defer gpa.free(bytes);
    try joined.appendSlice(gpa, bytes);
    return by_text.get(joined.items[start..]);
}

/// Byte-level vocabularies store each byte as a printable character. Printable Latin-1 bytes stand
/// for themselves, and the other 68 bytes are shifted to U+0100 and above, in order.
fn isShifted(byte: usize) bool {
    return switch (byte) {
        '!'...'~', 0xA1...0xAC, 0xAE...0xFF => false,
        else => true,
    };
}

const shifted_bytes = blk: {
    var bytes: [68]u8 = undefined;
    var n = 0;
    for (0..256) |byte| {
        if (isShifted(byte)) {
            bytes[n] = byte;
            n += 1;
        }
    }
    std.debug.assert(n == bytes.len);
    break :blk bytes;
};

/// Turns a stored token text into the bytes that it stands for. Null if it has other characters.
fn decodeBytes(allocator: Allocator, encoded: []const u8) Allocator.Error!?[]u8 {
    const buffer = try allocator.alloc(u8, encoded.len);
    var len: usize = 0;
    var i: usize = 0;
    const ok = while (i < encoded.len) {
        const char = decodeChar(encoded[i..]) orelse break false;
        i += char.len;
        buffer[len] = if (char.value >= 0x100 and char.value - 0x100 < shifted_bytes.len)
            shifted_bytes[char.value - 0x100]
        else if (char.value < 0x100 and !isShifted(char.value))
            @intCast(char.value)
        else
            break false;
        len += 1;
    } else true;
    if (!ok) {
        allocator.free(buffer);
        return null;
    }
    return try allocator.realloc(buffer, len);
}

const Char = struct { value: u21, len: u3 };

/// Reads the character at the start of `bytes`, or returns null if it is not valid. Unlike
/// `std.unicode`, this accepts encoded surrogates, as the reference does.
fn decodeChar(bytes: []const u8) ?Char {
    const len: u3 = switch (bytes[0]) {
        0x00...0x7F => return .{ .value = bytes[0], .len = 1 },
        0xC0...0xDF => 2,
        0xE0...0xEF => 3,
        0xF0...0xF7 => 4,
        else => return null,
    };
    if (bytes.len < len) return null;
    var value: u21 = bytes[0] & (@as(u8, 0x7F) >> len);
    for (bytes[1..len]) |b| {
        if (b & 0xC0 != 0x80) return null;
        value = value << 6 | (b & 0x3F);
    }
    const smallest: u21 = switch (len) {
        2 => 0x80,
        3 => 0x800,
        else => 0x10000,
    };
    if (value < smallest or value > 0x10FFFF) return null;
    return .{ .value = value, .len = len };
}

/// Each invalid byte becomes one replacement character.
fn decodeUtf8(gpa: Allocator, text: []const u8) Allocator.Error![]u21 {
    var chars: std.ArrayList(u21) = try .initCapacity(gpa, text.len);
    errdefer chars.deinit(gpa);
    var i: usize = 0;
    while (i < text.len) {
        const char = decodeChar(text[i..]) orelse Char{ .value = 0xFFFD, .len = 1 };
        chars.appendAssumeCapacity(char.value);
        i += char.len;
    }
    return chars.toOwnedSlice(gpa);
}

const Class = enum { letter, number, whitespace, other, end };

fn classify(char: u21) Class {
    if (inTable(&tables.letters, char)) return .letter;
    if (inTable(&tables.numbers, char)) return .number;
    if (inTable(&tables.whitespace, char)) return .whitespace;
    return .other;
}

fn inTable(table: []const tables.Range, char: u21) bool {
    const order = struct {
        fn order(c: u21, range: tables.Range) std.math.Order {
            if (c < range.first) return .lt;
            return if (c > range.last) .gt else .eq;
        }
    }.order;
    return std.sort.binarySearch(tables.Range, table, char, order) != null;
}

/// Splits text into the words that BPE works on, by the rules of this expression:
///
///     (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N}
///     | ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
const Splitter = struct {
    chars: []const u21,
    pos: usize = 0,

    fn class(s: Splitter, pos: usize) Class {
        return if (pos < s.chars.len) classify(s.chars[pos]) else .end;
    }

    fn isNewline(s: Splitter, pos: usize) bool {
        return pos < s.chars.len and (s.chars[pos] == '\r' or s.chars[pos] == '\n');
    }

    fn next(s: *Splitter) ?[]const u21 {
        if (s.pos == s.chars.len) return null;
        const start = s.pos;
        s.pos = s.wordEnd(start);
        return s.chars[start..s.pos];
    }

    fn wordEnd(s: Splitter, start: usize) usize {
        if (s.contraction(start)) |len| return start + len;

        // Letters, with at most one other character before them.
        const first = s.class(start);
        if (first != .number and !s.isNewline(start) and
            (first == .letter or s.class(start + 1) == .letter))
        {
            var end = start + 1;
            while (s.class(end) == .letter) end += 1;
            return end;
        }

        if (first == .number) return start + 1;

        // Symbols, with at most one space before them, and any newlines after them.
        const symbols = start + @intFromBool(s.chars[start] == ' ');
        if (s.class(symbols) == .other) {
            var end = symbols;
            while (s.class(end) == .other) end += 1;
            while (s.isNewline(end)) end += 1;
            return end;
        }

        var end = start;
        var after_newline = start;
        while (s.class(end) == .whitespace) {
            end += 1;
            if (s.isNewline(end - 1)) after_newline = end;
        }
        // Whitespace up to the last newline.
        if (after_newline > start) return after_newline;
        // Before a word, leave the last space for that word.
        if (end - start > 1 and end < s.chars.len) return end - 1;
        return end;
    }

    fn contraction(s: Splitter, start: usize) ?usize {
        const rest = s.chars[start..];
        if (rest[0] != '\'') return null;
        for ([_][]const u8{ "s", "t", "m", "d", "re", "ve", "ll" }) |suffix| {
            if (rest.len <= suffix.len) continue;
            for (rest[1..][0..suffix.len], suffix) |char, expected| {
                if (char != expected and char != std.ascii.toUpper(expected)) break;
            } else return 1 + suffix.len;
        }
        return null;
    }
};

/// Turns one word into tokens by joining the pair with the lowest rank until none is left.
const WordEncoder = struct {
    tokenizer: *const Tokenizer,
    gpa: Allocator,
    out: *std.ArrayList(Token),
    parts: std.ArrayList(Part) = .empty,
    queue: Queue = .empty,

    const none = std.math.maxInt(u32);
    const Part = struct {
        token: Token,
        prev: u32,
        next: u32,
        /// Joined into the part before it.
        gone: bool = false,
    };
    const Pair = struct {
        left: u32,
        right: u32,
        /// What the parts held when the pair was found. A pair whose parts have changed is skipped.
        tokens: [2]Token,
        merge: Tokenizer.Merge,

        fn order(_: void, a: Pair, b: Pair) std.math.Order {
            return std.math.order(a.merge.rank, b.merge.rank).differ() orelse
                std.math.order(a.left, b.left);
        }
    };
    const Queue = std.PriorityQueue(Pair, void, Pair.order);

    fn deinit(w: *WordEncoder) void {
        w.parts.deinit(w.gpa);
        w.queue.deinit(w.gpa);
    }

    fn encode(w: *WordEncoder, word: []const u21) Allocator.Error!void {
        w.parts.clearRetainingCapacity();
        w.queue.clearRetainingCapacity();
        for (word) |char| {
            var buffer: [4]u8 = undefined;
            for (encodeChar(char, &buffer)) |byte| {
                const index: u32 = @intCast(w.parts.items.len);
                try w.parts.append(w.gpa, .{
                    .token = w.tokenizer.byte_tokens[byte],
                    .prev = if (index == 0) none else index - 1,
                    .next = index + 1,
                });
            }
        }
        const parts = w.parts.items;
        parts[parts.len - 1].next = none;

        for (0..parts.len - 1) |i| try w.addPair(@intCast(i), @intCast(i + 1));
        while (w.queue.pop()) |pair| {
            const left = &parts[pair.left];
            const right = &parts[pair.right];
            if (left.gone or right.gone or
                left.token != pair.tokens[0] or right.token != pair.tokens[1]) continue;
            left.token = pair.merge.result;
            left.next = right.next;
            right.gone = true;
            if (right.next != none) parts[right.next].prev = pair.left;
            try w.addPair(left.prev, pair.left);
            try w.addPair(pair.left, left.next);
        }

        var i: u32 = 0;
        while (i != none) : (i = parts[i].next) try w.out.append(w.gpa, parts[i].token);
    }

    fn addPair(w: *WordEncoder, left: u32, right: u32) Allocator.Error!void {
        if (left == none or right == none) return;
        const tokens: [2]Token = .{ w.parts.items[left].token, w.parts.items[right].token };
        const merge = w.tokenizer.merges.get(tokens) orelse return;
        try w.queue.push(w.gpa, .{ .left = left, .right = right, .tokens = tokens, .merge = merge });
    }
};

fn encodeChar(char: u21, buffer: *[4]u8) []const u8 {
    // Also encodes surrogates, which `std.unicode` refuses.
    if (char < 0x80) {
        buffer[0] = @intCast(char);
        return buffer[0..1];
    }
    const len: u3 = if (char < 0x800) 2 else if (char < 0x10000) 3 else 4;
    var rest = char;
    var i: usize = len - 1;
    while (i > 0) : (i -= 1) {
        buffer[i] = 0x80 | @as(u8, @intCast(rest & 0x3F));
        rest >>= 6;
    }
    buffer[0] = ~(@as(u8, 0xFF) >> len) | @as(u8, @intCast(rest));
    return buffer[0..len];
}

/// Passes on text as it is generated, holding back a character until all its bytes have arrived.
pub const TextStream = struct {
    pending: [4]u8 = undefined,
    len: u3 = 0,

    pub fn write(s: *TextStream, bytes: []const u8, out: *std.Io.Writer) std.Io.Writer.Error!void {
        for (bytes) |byte| {
            s.pending[s.len] = byte;
            s.len += 1;
            // Usually one round. A byte that cannot follow the pending ones starts anew.
            while (s.len > 0) {
                const pending = s.pending[0..s.len];
                if (std.unicode.utf8ValidateSlice(pending)) {
                    try out.writeAll(pending);
                    s.len = 0;
                } else if (couldContinue(pending)) {
                    break;
                } else {
                    try out.writeAll(replacement);
                    std.mem.copyForwards(u8, s.pending[0..], pending[1..]);
                    s.len -= 1;
                }
            }
        }
    }

    /// Call after the last write. A character that was never completed is shown as replaced.
    pub fn finish(s: *TextStream, out: *std.Io.Writer) std.Io.Writer.Error!void {
        if (s.len > 0) try out.writeAll(replacement);
        s.len = 0;
    }

    fn couldContinue(bytes: []const u8) bool {
        const len = std.unicode.utf8ByteSequenceLength(bytes[0]) catch return false;
        if (bytes.len >= len) return false;
        for (bytes[1..]) |b| if (b & 0xC0 != 0x80) return false;
        return true;
    }
};

fn expectWords(text: []const u8, expected: []const []const u8) !void {
    const gpa = std.testing.allocator;
    const chars = try decodeUtf8(gpa, text);
    defer gpa.free(chars);
    var splitter: Splitter = .{ .chars = chars };
    for (expected) |word| {
        var bytes: std.ArrayList(u8) = .empty;
        defer bytes.deinit(gpa);
        var buffer: [4]u8 = undefined;
        for (splitter.next() orelse return error.TooFewWords) |c|
            try bytes.appendSlice(gpa, encodeChar(c, &buffer));
        try std.testing.expectEqualStrings(word, bytes.items);
    }
    try std.testing.expectEqual(null, splitter.next());
}

test "splitting" {
    try expectWords("", &.{});
    try expectWords("Hello world", &.{ "Hello", " world" });
    // Contractions, in any case, but only after an apostrophe
    try expectWords("I'll we'RE it's 'tis", &.{ "I", "'ll", " we", "'RE", " it", "'s", " '", "tis" });
    try expectWords("'", &.{"'"});
    // Digits are single
    try expectWords("a1234 5", &.{ "a", "1", "2", "3", "4", " ", "5" });
    // Whitespace runs leave one space for the next word
    try expectWords("a   b", &.{ "a", "  ", " b" });
    try expectWords("a \n\n  b", &.{ "a", " \n\n", " ", " b" });
    try expectWords("a  ", &.{ "a", "  " });
    // Symbols take a space before them and newlines after them
    try expectWords("x += 1;\n\n}", &.{ "x", " +=", " ", "1", ";\n\n", "}" });
    try expectWords("(foo)", &.{ "(foo", ")" });
    // Several languages, and emoji
    try expectWords("Zürich est là", &.{ "Zürich", " est", " là" });
    try expectWords("你好,世界", &.{ "你好", ",世界" });
    try expectWords("ok 👍🏽!", &.{ "ok", " 👍🏽!" });
    // Invalid bytes
    try expectWords("a\xFFb\xE2\x82", &.{ "a", "\u{FFFD}b", "\u{FFFD}\u{FFFD}" });
}

test "byte alphabet" {
    const gpa = std.testing.allocator;
    const bytes = (try decodeBytes(gpa, "ĠaĊÿĀ")).?;
    defer gpa.free(bytes);
    try std.testing.expectEqualStrings(" a\n\xFF\x00", bytes);
    try std.testing.expectEqual(null, try decodeBytes(gpa, "a b"));
    try std.testing.expectEqual(null, try decodeBytes(gpa, "€"));
}

fn expectStream(expected: []const u8, pieces: []const []const u8) !void {
    var buffer: [64]u8 = undefined;
    var out: std.Io.Writer = .fixed(&buffer);
    var stream: TextStream = .{};
    for (pieces) |piece| {
        try stream.write(piece, &out);
        // Whatever has been printed so far is complete.
        try std.testing.expect(std.unicode.utf8ValidateSlice(out.buffered()));
    }
    try stream.finish(&out);
    try std.testing.expectEqualStrings(expected, out.buffered());
}

test "characters split across tokens" {
    try expectStream("a👍b", &.{ "a\xF0", "\x9F\x91", "\x8Db" });
    try expectStream("é", &.{ "\xC3", "\xA9" });
    try expectStream("\u{FFFD}\u{FFFD}a", &.{ "\xE2\x82", "a" });
    try expectStream("x\u{FFFD}", &.{ "x", "\xF0\x9F" });
}
