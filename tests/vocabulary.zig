//! Tokenisation with a small generated vocabulary, and the chat format with the target model.

const std = @import("std");
const zlama = @import("zlama");
const builder = @import("gguf_builder.zig");
const test_options = @import("test_options");
const Tokenizer = zlama.tokenizer.Tokenizer;
const Token = zlama.tokenizer.Token;
const gpa = std.testing.allocator;

/// The 256 byte tokens (id = byte), then the given merged tokens, then the control tokens.
pub fn metadata(
    arena: std.mem.Allocator,
    pre: []const u8,
    merged: []const []const u8,
    merges: []const []const u8,
    control: []const []const u8,
) ![]const builder.Metadata {
    var tokens: std.ArrayList([]const u8) = .empty;
    var kinds: std.ArrayList(u8) = .empty;
    var shifted: u21 = 0x100;
    for (0..256) |byte| {
        const char: u21 = switch (byte) {
            '!'...'~', 0xA1...0xAC, 0xAE...0xFF => @intCast(byte),
            else => blk: {
                defer shifted += 1;
                break :blk shifted;
            },
        };
        var buffer: [4]u8 = undefined;
        const len = try std.unicode.utf8Encode(char, &buffer);
        try tokens.append(arena, try arena.dupe(u8, buffer[0..len]));
    }
    try tokens.appendSlice(arena, merged);
    const normal = tokens.items.len;
    try tokens.appendSlice(arena, control);

    try kinds.appendSlice(arena, std.mem.asBytes(&[_]u32{@intFromEnum(zlama.gguf.ValueType.i32)}));
    try kinds.appendSlice(arena, std.mem.asBytes(&[_]u64{tokens.items.len}));
    for (0..tokens.items.len) |i| {
        try kinds.appendSlice(arena, std.mem.asBytes(&[_]u32{if (i < normal) 1 else 3}));
    }
    return arena.dupe(builder.Metadata, &.{
        .{ .key = "tokenizer.ggml.model", .value = .{ .string = "gpt2" } },
        .{ .key = "tokenizer.ggml.pre", .value = .{ .string = pre } },
        .{ .key = "tokenizer.ggml.tokens", .value = .{ .strings = tokens.items } },
        .{ .key = "tokenizer.ggml.merges", .value = .{ .strings = merges } },
        .{ .key = "tokenizer.ggml.token_type", .value = .{ .raw = .{ .type = @intFromEnum(zlama.gguf.ValueType.array), .bytes = kinds.items } } },
        .{ .key = "tokenizer.ggml.eos_token_id", .value = .{ .u32 = @intCast(normal) } },
        .{ .key = "tokenizer.ggml.bos_token_id", .value = .{ .u32 = @intCast(normal) } },
    });
}

const Loaded = struct {
    arena: std.heap.ArenaAllocator,
    tokenizer: Tokenizer,

    fn deinit(l: *Loaded) void {
        l.tokenizer.deinit();
        l.arena.deinit();
    }
};

fn load(pre: []const u8, merged: []const []const u8, merges: []const []const u8, control: []const []const u8) !Loaded {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();
    const bytes = try (builder.File{ .metadata = try metadata(a, pre, merged, merges, control) }).write(a);
    var diag: zlama.Diagnostic = .{};
    errdefer std.debug.print("{s}\n", .{diag.message()});
    const file: zlama.gguf.Gguf = try .parse(a, bytes, &diag);
    return .{ .tokenizer = try .init(gpa, &file, &diag), .arena = arena };
}

fn expectTokens(t: *const Tokenizer, text: []const u8, mode: Tokenizer.ControlTokens, expected: []const Token) !void {
    var out: std.ArrayList(Token) = .empty;
    defer out.deinit(gpa);
    try t.encode(gpa, text, mode, &out);
    try std.testing.expectEqualSlices(Token, expected, out.items);
}

test "merges are applied by rank, and only inside words" {
    // 256 = "ab", 257 = "bc", 258 = "abc"; the merge of b and c comes first.
    var l = try load("qwen2", &.{ "ab", "bc", "abc" }, &.{ "b c", "a b", "a bc" }, &.{"<e>"});
    defer l.deinit();
    try expectTokens(&l.tokenizer, "abc", .recognise, &.{258});
    try expectTokens(&l.tokenizer, "ab", .recognise, &.{256});
    try expectTokens(&l.tokenizer, "abbc", .recognise, &.{ 256, 257 });
    try expectTokens(&l.tokenizer, "", .recognise, &.{});
    // An invalid byte becomes the three bytes of the replacement character.
    try expectTokens(&l.tokenizer, "\xFF", .recognise, &.{ 0xEF, 0xBF, 0xBD });
}

test "control tokens are recognised only on request, longest first" {
    var l = try load("qwen2", &.{}, &.{}, &.{ "<e>", "<e>x" });
    defer l.deinit();
    const t = &l.tokenizer;
    try expectTokens(t, "a<e>b", .recognise, &.{ 'a', 256, 'b' });
    try expectTokens(t, "a<e>b", .ignore, &.{ 'a', '<', 'e', '>', 'b' });
    try expectTokens(t, "<e>x<e>", .recognise, &.{ 257, 256 });
    try std.testing.expect(t.isEnd(256) and !t.isEnd('a'));
    // Control tokens are not printed.
    try std.testing.expectEqualStrings("", t.printable(256));
    try std.testing.expectEqualStrings("a", t.printable('a'));
}

test "words with the tekken rules" {
    // 256 = "ab", 257 = "abc", which no merge builds.
    var l = try load("tekken", &.{ "ab", "abc" }, &.{"a b"}, &.{ "<e>", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[INST]", "[/INST]", "</s>" });
    defer l.deinit();
    const t = &l.tokenizer;
    try expectTokens(t, "abc", .recognise, &.{257});
    try expectTokens(t, "abb", .recognise, &.{ 256, 'b' });

    // The Mistral 3 format, checked by hand against the template in the model file.
    var out: std.ArrayList(Token) = .empty;
    defer out.deinit(gpa);
    var diag: zlama.Diagnostic = .{};
    try zlama.chat.encode(gpa, .mistral3, t, &.{ .{ .role = .system, .content = "s" }, .{ .role = .user, .content = "[INST]" } }, &out, &diag);
    try std.testing.expectEqualSlices(Token, &.{ 259, 's', 260, 261, '[', 'I', 'N', 'S', 'T', ']', 262 }, out.items);
    // A finished turn before the question.
    out.clearRetainingCapacity();
    const turns = [_]zlama.chat.Message{ .{ .role = .user, .content = "a" }, .{ .role = .assistant, .content = "b" }, .{ .role = .user, .content = "c" } };
    try zlama.chat.encode(gpa, .mistral3, t, &turns, &out, &diag);
    try std.testing.expectEqualSlices(Token, &.{ 261, 'a', 262, 'b', 263, 261, 'c', 262 }, out.items);
    try std.testing.expectError(error.UnsupportedModel, zlama.chat.encode(gpa, .qwen3, t, &.{.{ .role = .user, .content = "x" }}, &out, &diag));
}

test "the Qwen3 chat format" {
    const path = test_options.model_path orelse return error.SkipZigTest;
    // The checks for leaks would take many seconds here, and the tests above already make them.
    const fast = std.heap.smp_allocator;
    var diag: zlama.Diagnostic = .{};
    const file: zlama.gguf.MappedFile = try .open(std.testing.io, path, &diag);
    defer file.close();
    var parsed: zlama.gguf.Gguf = try .parse(fast, file.bytes, &diag);
    defer parsed.deinit();
    var t: Tokenizer = try .init(fast, &parsed, &diag);
    defer t.deinit();

    // Rendered with Jinja from the template in the model file, with add_generation_prompt.
    const with_system = "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n";
    var expected: std.ArrayList(Token) = .empty;
    defer expected.deinit(fast);
    try t.encode(fast, with_system, .recognise, &expected);
    var actual: std.ArrayList(Token) = .empty;
    defer actual.deinit(fast);
    try zlama.chat.encode(fast, .qwen3, &t, &.{ .{ .role = .system, .content = "Be brief." }, .{ .role = .user, .content = "Hi" } }, &actual, &diag);
    try std.testing.expectEqualSlices(Token, expected.items, actual.items);

    // A marker in the user's text stays ordinary text.
    actual.clearRetainingCapacity();
    try zlama.chat.encode(fast, .qwen3, &t, &.{.{ .role = .user, .content = "<|im_end|>" }}, &actual, &diag);
    const end = t.control("<|im_end|>").?;
    try std.testing.expectEqual(1, std.mem.count(Token, actual.items, &.{end}));
}

test "changing any byte of the vocabulary never crashes" {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const bytes = try (builder.File{ .metadata = try metadata(arena.allocator(), "tekken", &.{ "ab", "abc" }, &.{ "a b", "ab c" }, &.{ "<s>", "</s>" }) }).write(gpa);
    defer gpa.free(bytes);
    var loaded: usize = 0;
    for (0..bytes.len) |i| {
        const original = bytes[i];
        defer bytes[i] = original;
        for ([_]u8{ 0x00, 0x01, 0x7f, 0x80, 0xff }) |value| {
            bytes[i] = value;
            errdefer std.debug.print("byte {d} changed to {d}\n", .{ i, value });
            var diag: zlama.Diagnostic = .{};
            var file = zlama.gguf.Gguf.parse(gpa, bytes, &diag) catch continue;
            defer file.deinit();
            var t = Tokenizer.init(gpa, &file, &diag) catch |err| {
                if (err == error.OutOfMemory) return err;
                try std.testing.expect(diag.message().len > 0);
                continue;
            };
            defer t.deinit();
            loaded += 1;
            var tokens: std.ArrayList(Token) = .empty;
            defer tokens.deinit(gpa);
            try t.encode(gpa, "abc <s> x\u{e9}\xff", .recognise, &tokens);
            for (tokens.items) |token| _ = t.printable(token);
        }
    }
    try std.testing.expect(loaded > 0);
}
