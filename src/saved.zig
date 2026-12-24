//! A conversation on disk: the tokens and the key/value cache, so that a later run does not process them
//! again. The file holds what was said, so only its owner can read it.
//!
//! The file is not trusted. Its size must be exactly the one that follows from the header, and the tokens
//! must be in the vocabulary. The cached numbers can have any value without harm to memory.

const std = @import("std");
const Diagnostic = @import("Diagnostic.zig");
const Model = @import("model.zig").Model;
const Session = @import("session.zig").Session;
const Token = @import("tokenizer.zig").Token;
const quoted = Diagnostic.quoted;

const Header = extern struct {
    magic: [8]u8 = "zlamaKV1".*,
    model: [32]u8,
    /// A `CacheFormat`.
    format: u32,
    tokens: u32,
    /// How many of the tokens are in the cache.
    cached: u32,
};

/// Tells models apart. Reading a whole file would take longer than processing a short prompt, so this
/// uses its size, its beginning and samples of the rest.
fn fingerprint(model: *const Model) [32]u8 {
    const bytes = model.file.bytes;
    var hash: std.crypto.hash.sha2.Sha256 = .init(.{});
    hash.update(std.mem.asBytes(&@as(u64, bytes.len)));
    hash.update(bytes[0..@min(bytes.len, 1 << 16)]);
    const samples = 256;
    for (0..samples) |i| {
        const at = bytes.len / samples * i;
        hash.update(bytes[at..@min(bytes.len, at + 1024)]);
    }
    return hash.finalResult();
}

/// The parts of the cache that hold the first `tokens` positions.
const Parts = struct {
    s: *const Session,
    tokens: usize,
    index: usize = 0,

    fn next(p: *Parts) ?[]u8 {
        const heads = p.s.model.settings.kv_heads;
        const layer = p.index / 2 / heads;
        if (layer == p.s.model.layers.len) return null;
        const head = p.index / 2 % heads;
        const is_key = p.index % 2 == 0;
        p.index += 1;
        return switch (p.s.cache_format) {
            .f16 => std.mem.sliceAsBytes(p.s.cacheRows(if (is_key) p.s.cached_keys else p.s.cached_values, layer, head, 0, p.tokens)),
            .q8_0 => if (is_key)
                std.mem.sliceAsBytes(p.s.keyGroups(layer, head, 0, std.math.divCeil(usize, p.tokens, 8) catch unreachable))
            else
                std.mem.sliceAsBytes(p.s.valueRows(layer, head, 0, p.tokens)),
        };
    }

    fn fileSize(s: *const Session, tokens: usize, cached: usize) u64 {
        var parts: Parts = .{ .s = s, .tokens = cached };
        var size: u64 = @sizeOf(Header) + tokens * @sizeOf(Token);
        while (parts.next()) |part| size += part.len;
        return size;
    }
};

/// Replaces the file at `path` with `tokens`, the first `cached` of which are in the cache of `s`.
pub fn save(io: std.Io, path: []const u8, s: *const Session, tokens: []const Token, cached: usize, diag: *Diagnostic) error{SessionFile}!void {
    std.debug.assert(cached <= tokens.len and cached <= s.position and tokens.len <= s.context);
    write(io, path, s, tokens, cached) catch |err|
        return diag.fail(error.SessionFile, "cannot save the session to {f}: {t}", .{ quoted(path), err });
}

fn write(io: std.Io, path: []const u8, s: *const Session, tokens: []const Token, cached: usize) !void {
    // A failure leaves an earlier file as it was.
    var atomic = try std.Io.Dir.cwd().createFileAtomic(io, path, .{ .replace = true, .permissions = .fromMode(0o600) });
    defer atomic.deinit(io);
    var buffer: [1 << 16]u8 = undefined;
    var writer = atomic.file.writer(io, &buffer);
    const out = &writer.interface;
    try out.writeAll(std.mem.asBytes(&Header{
        .model = fingerprint(s.model),
        .format = @intFromEnum(s.cache_format),
        .tokens = @intCast(tokens.len),
        .cached = @intCast(cached),
    }));
    try out.writeAll(std.mem.sliceAsBytes(tokens));
    var parts: Parts = .{ .s = s, .tokens = cached };
    while (parts.next()) |part| try out.writeAll(part);
    try out.flush();
    try atomic.replace(io);
}

/// Reads the cache into an empty session, and the tokens into `history`. Returns the number of tokens, or 0 if
/// there is no such file. A file for another model or cache format is an error, because it would be
/// overwritten later.
pub fn load(io: std.Io, path: []const u8, s: *Session, history: []Token, diag: *Diagnostic) error{SessionFile}!usize {
    const count = read(io, path, s, history) catch |err| return switch (err) {
        error.FileNotFound => 0,
        error.OtherModel => diag.fail(error.SessionFile, "the session in {f} belongs to another model", .{quoted(path)}),
        error.OtherFormat => diag.fail(error.SessionFile, "the session in {f} was saved with another --cache-type", .{quoted(path)}),
        error.TooLong => diag.fail(error.SessionFile, "the session in {f} does not fit in the context of {d} tokens", .{ quoted(path), s.context }),
        error.Damaged, error.EndOfStream => diag.fail(error.SessionFile, "{f} is not a saved session, or it is damaged", .{quoted(path)}),
        else => diag.fail(error.SessionFile, "cannot read the session from {f}: {t}", .{ quoted(path), err }),
    };
    return count;
}

fn read(io: std.Io, path: []const u8, s: *Session, history: []Token) !usize {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const size = (try file.stat(io)).size;
    if (size < @sizeOf(Header)) return error.Damaged;
    var buffer: [1 << 16]u8 = undefined;
    var reader = file.reader(io, &buffer);
    const in = &reader.interface;
    var header: Header = undefined;
    try in.readSliceAll(std.mem.asBytes(&header));
    if (!std.mem.eql(u8, &header.magic, "zlamaKV1")) return error.Damaged;
    if (!std.mem.eql(u8, &header.model, &fingerprint(s.model))) return error.OtherModel;
    if (header.format != @intFromEnum(s.cache_format)) return error.OtherFormat;
    if (header.tokens > s.context) return error.TooLong;
    if (header.cached > header.tokens or size != Parts.fileSize(s, header.tokens, header.cached)) return error.Damaged;

    const tokens = history[0..header.tokens];
    try in.readSliceAll(std.mem.sliceAsBytes(tokens));
    for (tokens) |token| if (token >= s.model.settings.vocabulary) return error.Damaged;
    var parts: Parts = .{ .s = s, .tokens = header.cached };
    while (parts.next()) |part| try in.readSliceAll(part);
    s.position = header.cached;
    return tokens.len;
}
