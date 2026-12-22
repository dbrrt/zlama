//! Checks that a GGUF file holds a Qwen3 or Mistral 3 text model that zlama can run, and finds its
//! parts.

const std = @import("std");
const Diagnostic = @import("Diagnostic.zig");
const Format = @import("kernels/formats.zig").Format;
const gguf = @import("gguf.zig");
const quoted = Diagnostic.quoted;

pub const LoadError = gguf.ParseError;

/// Formats that the kernels can compute with.
pub const supported_formats = [_]Format{ .f32, .q8_0, .q4_k, .q5_k, .q6_k };

/// Model families, named as in GGUF files.
pub const Architecture = enum {
    qwen3,
    mistral3,

    /// Whether queries and keys are normalised.
    fn hasHeadNorms(a: Architecture) bool {
        return a == .qwen3;
    }
};

/// How positions beyond the length that a model was first trained on are handled (YaRN). Slowly
/// turning pairs are slowed down by `factor`, fast ones are left alone, and `ramp` blends the two.
pub const PositionScaling = struct {
    factor: f32,
    original_context: u32,
    beta_fast: f32,
    beta_slow: f32,
    log_multiplier: f32,
};

pub const Settings = struct {
    architecture: Architecture,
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
    position_scaling: ?PositionScaling = null,
    /// Sharpens attention at positions from `position_scaling.original_context` on.
    temperature_scale: f32 = 0,

    /// Limits that keep all later size calculations far from overflow. They are well above any
    /// published model of these families.
    const max_layers = 1024;
    const max_width = 1 << 17;
    const max_ff_width = 1 << 20;
    const max_heads = 1024;
    const max_head_size = 4096;
    const max_context = 1 << 24;
    const max_vocabulary = 1 << 24;

    fn read(file: *const gguf.Gguf, diag: *Diagnostic) LoadError!Settings {
        const m: Metadata = .{ .file = file, .diag = diag };

        const name = try m.string("general.architecture");
        const architecture = std.meta.stringToEnum(Architecture, name) orelse
            return diag.fail(error.UnsupportedModel, "architecture {f} is not supported; only 'qwen3' and 'mistral3' are", .{quoted(name)});
        return switch (architecture) {
            inline else => |a| readFamily(a, m),
        };
    }

    fn readFamily(comptime architecture: Architecture, m: Metadata) LoadError!Settings {
        const prefix = @tagName(architecture) ++ ".";
        const file = m.file;
        const diag = m.diag;
        if (file.metadata.contains(prefix ++ "pooling_type"))
            return diag.fail(error.UnsupportedModel, "embedding and ranking models are not supported", .{});

        var s: Settings = .{
            .architecture = architecture,
            .layers = try m.int(prefix ++ "block_count", max_layers),
            .width = try m.int(prefix ++ "embedding_length", max_width),
            .ff_width = try m.int(prefix ++ "feed_forward_length", max_ff_width),
            .heads = try m.int(prefix ++ "attention.head_count", max_heads),
            .kv_heads = try m.int(prefix ++ "attention.head_count_kv", max_heads),
            .head_size = try m.int(prefix ++ "attention.key_length", max_head_size),
            .context_limit = try m.int(prefix ++ "context_length", max_context),
            .vocabulary = @intCast((try m.strings("tokenizer.ggml.tokens", max_vocabulary)).len),
            .rope_base = try m.float(prefix ++ "rope.freq_base"),
            .norm_epsilon = try m.float(prefix ++ "attention.layer_norm_rms_epsilon"),
        };

        if (try m.int(prefix ++ "attention.value_length", max_head_size) != s.head_size)
            return diag.fail(error.UnsupportedModel, "key and value heads of different sizes are not supported", .{});
        if (file.metadata.contains(prefix ++ "rope.dimension_count") and
            try m.int(prefix ++ "rope.dimension_count", max_head_size) != s.head_size)
            return diag.fail(error.UnsupportedModel, "position encoding of only part of a head is not supported", .{});
        try s.readScaling(prefix, m);
        if (s.head_size % 2 != 0)
            return diag.fail(error.MalformedModel, "the head size {d} is odd", .{s.head_size});
        if (s.heads % s.kv_heads != 0)
            return diag.fail(error.MalformedModel, "{d} heads cannot share {d} key/value heads", .{ s.heads, s.kv_heads });
        return s;
    }

    fn readScaling(s: *Settings, comptime prefix: []const u8, m: Metadata) LoadError!void {
        const scaling = prefix ++ "rope.scaling.";
        const known = [_][]const u8{
            "type",           "factor",         "original_context_length",
            "yarn_beta_fast", "yarn_beta_slow", "yarn_log_multiplier",
        };
        var present = false;
        var keys = m.file.metadata.keyIterator();
        next: while (keys.next()) |key| {
            if (!std.mem.startsWith(u8, key.*, scaling)) continue;
            present = true;
            if (s.architecture == .mistral3) for (known) |name| {
                if (std.mem.eql(u8, key.*[scaling.len..], name)) continue :next;
            };
            return m.diag.fail(error.UnsupportedModel, "position scaling ({f}) is not supported", .{quoted(key.*)});
        }
        if (present) {
            const kind = try m.string(scaling ++ "type");
            if (!std.mem.eql(u8, kind, "yarn"))
                return m.diag.fail(error.UnsupportedModel, "position scaling of type {f} is not supported; only 'yarn' is", .{quoted(kind)});
            const y: PositionScaling = .{
                .factor = try m.float(scaling ++ "factor"),
                .original_context = try m.int(scaling ++ "original_context_length", max_context),
                // The defaults of the reference.
                .beta_fast = try m.floatOr(scaling ++ "yarn_beta_fast", 32),
                .beta_slow = try m.floatOr(scaling ++ "yarn_beta_slow", 1),
                .log_multiplier = try m.floatOr(scaling ++ "yarn_log_multiplier", 0),
            };
            if (y.factor < 1)
                return m.diag.fail(error.UnsupportedModel, "a position scaling factor below 1 is not supported", .{});
            s.position_scaling = y;
        }
        const temperature = prefix ++ "attention.temperature_scale";
        if (m.file.metadata.contains(temperature)) {
            if (s.position_scaling == null)
                return m.diag.fail(error.UnsupportedModel, "attention temperature scaling needs position scaling", .{});
            s.temperature_scale = try m.float(temperature);
        }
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

    fn floatOr(m: Metadata, key: []const u8, default: f32) LoadError!f32 {
        return if (m.file.metadata.contains(key)) m.float(key) else default;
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
    /// The rows in groups of 8, arranged by `pack.zig`. Rows after the last full group are only in
    /// `data`. Null if the matrix has not been packed.
    groups: ?[]align(32) const u8 = null,

    pub fn rowBytes(m: Matrix) usize {
        return m.data.len / m.rows;
    }

    /// One row as stored in the file.
    pub fn blocks(m: Matrix, comptime T: type, row: usize) []const T {
        const size = m.rowBytes();
        // Model loading has checked the alignment.
        return @alignCast(std.mem.bytesAsSlice(T, m.data[row * size ..][0..size]));
    }
};

pub const Layer = struct {
    attn_norm: []const f32,
    attn_q: Matrix,
    attn_k: Matrix,
    attn_v: Matrix,
    /// Null in families that do not normalise queries and keys.
    attn_q_norm: ?[]const f32,
    attn_k_norm: ?[]const f32,
    attn_output: Matrix,
    ffn_norm: []const f32,
    ffn_gate: Matrix,
    ffn_up: Matrix,
    ffn_down: Matrix,
};

/// A loaded model. It refers to the file's bytes, which must stay mapped.
pub const Model = struct {
    settings: Settings,
    layers: []Layer,
    token_embd: Matrix,
    output_norm: []const f32,
    /// The same as `token_embd` in models that reuse the embedding for output.
    output: Matrix,
    ties_output: bool,
    /// Kept for the tokeniser's metadata.
    file: gguf.Gguf,
    /// Set this only if the file's bytes are a `gguf.MappedFile`. Its pages can then be given back to
    /// the system, which reads them again when needed. Ordinary memory would lose its contents.
    is_mapped: bool = false,

    pub fn load(gpa: std.mem.Allocator, bytes: []const u8, diag: *Diagnostic) LoadError!Model {
        var file: gguf.Gguf = try .parse(gpa, bytes, diag);
        errdefer file.deinit();

        const s: Settings = try .read(&file, diag);
        var t: Tensors = .{ .file = &file, .diag = diag };
        // The limits in Settings keep these products within 32 bits.
        const q_width = s.heads * s.head_size;
        const kv_width = s.kv_heads * s.head_size;

        const head_norms = s.architecture.hasHeadNorms();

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
                .attn_q_norm = if (head_norms) try t.vector(layerName(&b, i, "attn_q_norm"), s.head_size) else null,
                .attn_k_norm = if (head_norms) try t.vector(layerName(&b, i, "attn_k_norm"), s.head_size) else null,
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
        try t.checkAllUsed(head_norms);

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

    /// Whether a product with one of the tensors could need this form of input.
    pub fn usesInput(m: *const Model, form: Format.InputForm) bool {
        for (m.file.tensors.values()) |t| if (t.format.?.inputForm() == form) return true;
        return false;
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
    fn checkAllUsed(t: Tensors, head_norms: bool) LoadError!void {
        if (t.used == t.file.tensors.count()) return;
        for (t.file.tensors.keys()) |name| {
            if (!isExpected(name, head_norms))
                return t.diag.fail(error.UnsupportedModel, "tensor {f} is not part of a supported model", .{quoted(name)});
        }
        return t.diag.fail(error.MalformedModel, "the file has tensors for more layers than it declares", .{});
    }

    fn isExpected(name: []const u8, head_norms: bool) bool {
        for ([_][]const u8{ "token_embd.weight", "output_norm.weight", "output.weight" }) |known| {
            if (std.mem.eql(u8, name, known)) return true;
        }
        var parts = std.mem.splitScalar(u8, name, '.');
        if (!std.mem.eql(u8, parts.first(), "blk")) return false;
        _ = std.fmt.parseInt(u32, parts.next() orelse return false, 10) catch return false;
        const part = parts.next() orelse return false;
        if (!std.mem.eql(u8, parts.rest(), "weight")) return false;
        inline for (@typeInfo(Layer).@"struct".fields) |field| {
            const optional = @typeInfo(field.type) == .optional;
            if (std.mem.eql(u8, part, field.name)) return head_norms or !optional;
        }
        return false;
    }
};
