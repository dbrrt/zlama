//! Checks that a GGUF file holds a Qwen3 text model that zlama can run, and finds its parts.

const std = @import("std");
const Diagnostic = @import("Diagnostic.zig");
const Format = @import("kernels/formats.zig").Format;
const gguf = @import("gguf.zig");
const quoted = Diagnostic.quoted;

pub const LoadError = gguf.ParseError;

/// Formats that the kernels can compute with.
pub const supported_formats = [_]Format{ .f32, .q4_k, .q6_k };

pub const Settings = struct {
    layers: u32,
    width: u32,
    ff_width: u32,
    heads: u32,
    kv_heads: u32,
    head_size: u32,
    context_limit: u32,
    vocabulary: u32,
    rope_base: f32,
    norm_epsilon: f32,

    /// Limits that keep all later size calculations far from overflow. They are well above any
    /// published Qwen3 model.
    const max_layers = 1024;
    const max_width = 1 << 17;
    const max_ff_width = 1 << 20;
    const max_heads = 1024;
    const max_head_size = 4096;
    const max_context = 1 << 24;
    const max_vocabulary = 1 << 24;

    fn read(file: *const gguf.Gguf, diag: *Diagnostic) LoadError!Settings {
        const m: Metadata = .{ .file = file, .diag = diag };

        const architecture = try m.string("general.architecture");
        if (!std.mem.eql(u8, architecture, "qwen3"))
            return diag.fail(error.UnsupportedModel, "architecture {f} is not supported; only 'qwen3' is", .{quoted(architecture)});

        var keys = file.metadata.keyIterator();
        while (keys.next()) |key| {
            if (std.mem.startsWith(u8, key.*, "qwen3.rope.scaling."))
                return diag.fail(error.UnsupportedModel, "position scaling ({f}) is not supported", .{quoted(key.*)});
            if (std.mem.eql(u8, key.*, "qwen3.pooling_type"))
                return diag.fail(error.UnsupportedModel, "embedding and ranking models are not supported", .{});
        }

        const s: Settings = .{
            .layers = try m.int("qwen3.block_count", max_layers),
            .width = try m.int("qwen3.embedding_length", max_width),
            .ff_width = try m.int("qwen3.feed_forward_length", max_ff_width),
            .heads = try m.int("qwen3.attention.head_count", max_heads),
            .kv_heads = try m.int("qwen3.attention.head_count_kv", max_heads),
            .head_size = try m.int("qwen3.attention.key_length", max_head_size),
            .context_limit = try m.int("qwen3.context_length", max_context),
            .vocabulary = @intCast((try m.strings("tokenizer.ggml.tokens", max_vocabulary)).len),
            .rope_base = try m.float("qwen3.rope.freq_base"),
            .norm_epsilon = try m.float("qwen3.attention.layer_norm_rms_epsilon"),
        };

        if (try m.int("qwen3.attention.value_length", max_head_size) != s.head_size)
            return diag.fail(error.UnsupportedModel, "key and value heads of different sizes are not supported", .{});
        if (file.metadata.contains("qwen3.rope.dimension_count") and
            try m.int("qwen3.rope.dimension_count", max_head_size) != s.head_size)
            return diag.fail(error.UnsupportedModel, "position encoding of only part of a head is not supported", .{});
        if (s.head_size % 2 != 0)
            return diag.fail(error.MalformedModel, "the head size {d} is odd", .{s.head_size});
        if (s.heads % s.kv_heads != 0)
            return diag.fail(error.MalformedModel, "{d} heads cannot share {d} key/value heads", .{ s.heads, s.kv_heads });
        return s;
    }
};

/// Looks up required metadata and explains what is wrong with it.
const Metadata = struct {
    file: *const gguf.Gguf,
    diag: *Diagnostic,

    fn get(m: Metadata, key: []const u8) LoadError!gguf.Value {
        return m.file.metadata.get(key) orelse
            m.diag.fail(error.MalformedModel, "metadata '{s}' is missing", .{key});
    }

    fn wrongType(m: Metadata, key: []const u8) LoadError {
        return m.diag.fail(error.MalformedModel, "metadata '{s}' has the wrong type", .{key});
    }

    fn string(m: Metadata, key: []const u8) LoadError![]const u8 {
        const v = try m.get(key);
        return if (v == .string) v.string else m.wrongType(key);
    }

    fn strings(m: Metadata, key: []const u8, max: u64) LoadError!gguf.Array {
        const v = try m.get(key);
        if (v != .array or v.array.type != .string) return m.wrongType(key);
        if (v.array.len == 0 or v.array.len > max)
            return m.diag.fail(error.MalformedModel, "metadata '{s}' has {d} entries, outside 1 to {d}", .{ key, v.array.len, max });
        return v.array;
    }

    fn int(m: Metadata, key: []const u8, max: u32) LoadError!u32 {
        const v = try m.get(key);
        if (v != .int) return m.wrongType(key);
        if (v.int < 1 or v.int > max)
            return m.diag.fail(error.MalformedModel, "metadata '{s}' is {d}, outside 1 to {d}", .{ key, v.int, max });
        return @intCast(v.int);
    }

    fn float(m: Metadata, key: []const u8) LoadError!f32 {
        const v = try m.get(key);
        if (v != .float) return m.wrongType(key);
        const value: f32 = @floatCast(v.float);
        if (!std.math.isFinite(value) or value <= 0)
            return m.diag.fail(error.MalformedModel, "metadata '{s}' must be above zero", .{key});
        return value;
    }
};

/// A weight matrix. Multiplying it by a vector of `cols` values gives `rows` values.
pub const Matrix = struct {
    format: Format,
    rows: u32,
    cols: u32,
    data: []const u8,

    pub fn rowBytes(m: Matrix) usize {
        return m.data.len / m.rows;
    }
};

pub const Layer = struct {
    attn_norm: []const f32,
    attn_q: Matrix,
    attn_k: Matrix,
    attn_v: Matrix,
    attn_q_norm: []const f32,
    attn_k_norm: []const f32,
    attn_output: Matrix,
    ffn_norm: []const f32,
    ffn_gate: Matrix,
    ffn_up: Matrix,
    ffn_down: Matrix,
};

/// A loaded model. It refers to the file's bytes, which must stay mapped.
pub const Model = struct {
    settings: Settings,
    layers: []const Layer,
    token_embd: Matrix,
    output_norm: []const f32,
    /// The same as `token_embd` in models that reuse the embedding for output.
    output: Matrix,
    ties_output: bool,
    /// Kept for the tokeniser's metadata.
    file: gguf.Gguf,

    pub fn load(gpa: std.mem.Allocator, bytes: []const u8, diag: *Diagnostic) LoadError!Model {
        var file: gguf.Gguf = try .parse(gpa, bytes, diag);
        errdefer file.deinit();

        const s: Settings = try .read(&file, diag);
        var t: Tensors = .{ .file = &file, .diag = diag };
        // The limits in Settings keep these products within 32 bits.
        const q_width = s.heads * s.head_size;
        const kv_width = s.kv_heads * s.head_size;

        const token_embd = try t.matrix("token_embd.weight", s.vocabulary, s.width);
        const ties_output = !file.tensors.contains("output.weight");

        // Checked before allocating, so that a false layer count cannot ask for a lot of memory.
        if (s.layers > file.tensors.count())
            return diag.fail(error.MalformedModel, "the file has too few tensors for {d} layers", .{s.layers});
        const layers = try file.arena.allocator().alloc(Layer, s.layers);
        for (layers, 0..) |*layer, i| {
            var b: [64]u8 = undefined;
            layer.* = .{
                .attn_norm = try t.vector(layerName(&b, i, "attn_norm"), s.width),
                .attn_q = try t.matrix(layerName(&b, i, "attn_q"), q_width, s.width),
                .attn_k = try t.matrix(layerName(&b, i, "attn_k"), kv_width, s.width),
                .attn_v = try t.matrix(layerName(&b, i, "attn_v"), kv_width, s.width),
                .attn_q_norm = try t.vector(layerName(&b, i, "attn_q_norm"), s.head_size),
                .attn_k_norm = try t.vector(layerName(&b, i, "attn_k_norm"), s.head_size),
                .attn_output = try t.matrix(layerName(&b, i, "attn_output"), s.width, q_width),
                .ffn_norm = try t.vector(layerName(&b, i, "ffn_norm"), s.width),
                .ffn_gate = try t.matrix(layerName(&b, i, "ffn_gate"), s.ff_width, s.width),
                .ffn_up = try t.matrix(layerName(&b, i, "ffn_up"), s.ff_width, s.width),
                .ffn_down = try t.matrix(layerName(&b, i, "ffn_down"), s.width, s.ff_width),
            };
        }

        const output_norm = try t.vector("output_norm.weight", s.width);
        const output = if (ties_output)
            token_embd
        else
            try t.matrix("output.weight", s.vocabulary, s.width);
        try t.checkAllUsed();

        return .{
            .settings = s,
            .layers = layers,
            .token_embd = token_embd,
            .output_norm = output_norm,
            .output = output,
            .ties_output = ties_output,
            .file = file,
        };
    }

    pub fn deinit(m: *Model) void {
        m.file.deinit();
        m.* = undefined;
    }

    /// Total size of the tensors in bytes.
    pub fn weightBytes(m: *const Model) u64 {
        var total: u64 = 0;
        for (m.file.tensors.values()) |t| total += t.data.len;
        return total;
    }
};

fn layerName(buffer: *[64]u8, layer: usize, part: []const u8) []const u8 {
    return std.fmt.bufPrint(buffer, "blk.{d}.{s}.weight", .{ layer, part }) catch unreachable;
}

/// Looks up tensors, checks their shape and format, and counts them.
const Tensors = struct {
    file: *const gguf.Gguf,
    diag: *Diagnostic,
    used: usize = 0,

    fn find(t: *Tensors, name: []const u8, dims: [gguf.max_dims]u64) LoadError!gguf.Tensor {
        const tensor = t.file.tensors.get(name) orelse
            return t.diag.fail(error.MalformedModel, "tensor '{s}' is missing", .{name});
        if (!std.mem.eql(u64, &tensor.dims, &dims))
            return t.diag.fail(error.MalformedModel, "tensor '{s}' has shape {any}, expected {any}", .{ name, tensor.dims, dims });
        t.used += 1;
        return tensor;
    }

    fn matrix(t: *Tensors, name: []const u8, rows: u32, cols: u32) LoadError!Matrix {
        const tensor = try t.find(name, .{ cols, rows, 1, 1 });
        const format = tensor.format orelse
            return t.diag.fail(error.UnsupportedModel, "tensor '{s}' uses format number {d}, which is not supported", .{ name, tensor.format_id });
        if (std.mem.indexOfScalar(Format, &supported_formats, format) == null)
            return t.diag.fail(error.UnsupportedModel, "tensor '{s}' uses format {s}, which is not supported yet", .{ name, format.name() });
        return .{ .format = format, .rows = rows, .cols = cols, .data = tensor.data };
    }

    fn vector(t: *Tensors, name: []const u8, len: u32) LoadError![]const f32 {
        const tensor = try t.find(name, .{ len, 1, 1, 1 });
        if (tensor.format != .f32)
            return t.diag.fail(error.UnsupportedModel, "tensor '{s}' must use format F32", .{name});
        // GGUF data is aligned to at least 8 bytes from the start of the file, but the caller
        // chooses where the file's bytes are in memory.
        if (!std.mem.isAligned(@intFromPtr(tensor.data.ptr), @alignOf(f32)))
            return t.diag.fail(error.MalformedModel, "tensor '{s}' is not aligned in memory", .{name});
        return @alignCast(std.mem.bytesAsSlice(f32, tensor.data));
    }

    /// A tensor that zlama ignores could change the output without notice, so reject the model.
    fn checkAllUsed(t: Tensors) LoadError!void {
        if (t.used == t.file.tensors.count()) return;
        for (t.file.tensors.keys()) |name| {
            if (!isExpected(name))
                return t.diag.fail(error.UnsupportedModel, "tensor {f} is not part of a supported Qwen3 model", .{quoted(name)});
        }
        return t.diag.fail(error.MalformedModel, "the file has tensors for more layers than it declares", .{});
    }

    fn isExpected(name: []const u8) bool {
        for ([_][]const u8{ "token_embd.weight", "output_norm.weight", "output.weight" }) |known| {
            if (std.mem.eql(u8, name, known)) return true;
        }
        var parts = std.mem.splitScalar(u8, name, '.');
        if (!std.mem.eql(u8, parts.first(), "blk")) return false;
        _ = std.fmt.parseInt(u32, parts.next() orelse return false, 10) catch return false;
        const part = parts.next() orelse return false;
        if (!std.mem.eql(u8, parts.rest(), "weight")) return false;
        inline for (@typeInfo(Layer).@"struct".fields) |field| {
            if (std.mem.eql(u8, part, field.name)) return true;
        }
        return false;
    }
};
