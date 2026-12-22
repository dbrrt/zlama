//! Products with Q6_K matrices on the GPU. MLX has no kernels for the groups of 16 that this format
//! uses, so these are written in Metal. The scalar reference is `Q6K.decode`.
//!
//! The weights keep their exact values and size. They are rearranged into three arrays, row by row:
//! the values as one stream of 6 bits each, so that a group of 16 fills three words; the scale of each
//! group; and the factor of each block of 256.

const std = @import("std");
const c = @import("mlx_c");
const formats = @import("../kernels/formats.zig");
const packBlock = @import("convert.zig").packBlock;
const Matrix = @import("../model.zig").Matrix;

/// The three arrays of a matrix, one after the other in `buffer`.
pub const Parts = struct {
    values: []u8,
    scales: []i8,
    factors: []f16,

    pub fn init(m: Matrix, buffer: []align(4) u8) Parts {
        const count = @as(usize, m.rows) * m.cols;
        const values = count * 6 / 8;
        const scales = count / 16;
        const factors = count / 256;
        return .{
            .values = buffer[0..values],
            .scales = @ptrCast(buffer[values..][0..scales]),
            .factors = @alignCast(std.mem.bytesAsSlice(f16, buffer[values + scales ..][0 .. factors * 2])),
        };
    }

    pub fn size(m: Matrix) usize {
        return @as(usize, m.rows) * m.cols / 256 * @sizeOf(formats.Q6K);
    }

    pub fn convertRows(p: Parts, m: Matrix, begin: usize, end: usize) void {
        const blocks = m.cols / 256;
        for (begin..end) |row| for (m.blocks(formats.Q6K, row), row * blocks..) |*b, at| {
            var q: [256]i32 = undefined;
            b.unpack(&q);
            packBlock(6, Unsigned{ .q = &q }, p.values[at * 192 ..][0..192]);
            p.scales[at * 16 ..][0..16].* = b.scales;
            p.factors[at] = b.d;
        };
    }
};

const Unsigned = struct {
    q: *const [256]i32,

    pub fn value(u: Unsigned, column: usize) u8 {
        return @intCast(u.q[column] + 32);
    }
};

/// Up to this many vectors are multiplied directly. For more, unpacking the matrix once is faster. Measured
/// on an M4 Pro, see specs/006-mlx-backend/plan.md.
pub const max_direct = 8;

const header =
    \\inline float4 four(uint bits) {
    \\    return float4((uint4(bits) >> uint4(0, 6, 12, 18)) & 63);
    \\}
;

/// Each SIMD group calculates R results of one vector, and each of its 32 lanes takes every 32nd group
/// of 16 columns. The last rows are calculated twice if R does not divide their number.
const direct_source =
    \\const uint groups = K / 16;
    \\const uint first = min(thread_position_in_grid.y * R, uint(M - R));
    \\const uint number = thread_position_in_grid.z;
    \\float sums[R] = {0};
    \\for (uint g = thread_index_in_simdgroup; g < groups; g += 32) {
    \\    const device T* v = x + number * K + g * 16;
    \\    const float4 v0 = float4(v[0], v[1], v[2], v[3]);
    \\    const float4 v1 = float4(v[4], v[5], v[6], v[7]);
    \\    const float4 v2 = float4(v[8], v[9], v[10], v[11]);
    \\    const float4 v3 = float4(v[12], v[13], v[14], v[15]);
    \\    // The stored values are 32 too large.
    \\    const float excess = 32 * dot(v0 + v1 + v2 + v3, float4(1));
    \\    for (uint r = 0; r < R; r++) {
    \\        const uint at = (first + r) * groups + g;
    \\        const uint a = values[at * 3], b = values[at * 3 + 1], c = values[at * 3 + 2];
    \\        const float sum = dot(v0, four(a)) + dot(v1, four(a >> 24 | b << 8)) +
    \\            dot(v2, four(b >> 16 | c << 16)) + dot(v3, four(c >> 8));
    \\        sums[r] += float(factors[at / 16]) * float(scales[at]) * (sum - excess);
    \\    }
    \\}
    \\for (uint r = 0; r < R; r++) {
    \\    const float sum = simd_sum(sums[r]);
    \\    if (thread_index_in_simdgroup == 0) out[number * M + first + r] = T(sum);
    \\}
;

/// Each thread unpacks one group of 16.
const unpack_source =
    \\const uint at = thread_position_in_grid.y * (K / 16) + thread_position_in_grid.x;
    \\const uint a = values[at * 3], b = values[at * 3 + 1], c = values[at * 3 + 2];
    \\const float scale = float(factors[at / 16]) * float(scales[at]);
    \\const float4 parts[4] = {four(a), four(a >> 24 | b << 8), four(b >> 16 | c << 16), four(c >> 8)};
    \\for (uint i = 0; i < 16; i++) out[at * 16 + i] = T(scale * (parts[i / 4][i % 4] - 32));
;

const rows_at_once = 4;
/// The number of lanes of a SIMD group on all Apple GPUs that MLX supports.
const lanes = 32;

/// Created once, because Metal compiles them when they are first used.
pub const Kernels = struct {
    direct: c.mlx_fast_metal_kernel,
    unpack: c.mlx_fast_metal_kernel,

    /// Only for machines with Metal. The kernels are invalid if this returns null.
    pub fn init() ?Kernels {
        const k: Kernels = .{
            .direct = create("zlama_q6k_direct", &.{ "x", "values", "scales", "factors" }, direct_source),
            .unpack = create("zlama_q6k_unpack", &.{ "values", "scales", "factors" }, unpack_source),
        };
        if (k.direct.ctx != null and k.unpack.ctx != null) return k;
        k.deinit();
        return null;
    }

    pub fn deinit(k: Kernels) void {
        inline for (.{ k.direct, k.unpack }) |kernel| if (kernel.ctx != null) c.mlx_fast_metal_kernel_free(kernel);
    }

    fn create(name: [*:0]const u8, comptime inputs: []const [*:0]const u8, source: [*:0]const u8) c.mlx_fast_metal_kernel {
        var input_names: [inputs.len][*c]const u8 = undefined;
        for (&input_names, inputs) |*to, from| to.* = from;
        var output_names = [_][*c]const u8{"out"};
        const in = c.mlx_vector_string_new_data(&input_names, input_names.len);
        defer _ = c.mlx_vector_string_free(in);
        const out = c.mlx_vector_string_new_data(&output_names, output_names.len);
        defer _ = c.mlx_vector_string_free(out);
        return c.mlx_fast_metal_kernel_new(name, in, out, source, header, true, false);
    }

    /// `x` holds `n` vectors of `cols` values. Returns 1 x n x rows. An array without contents means
    /// that MLX failed.
    pub fn multiply(k: Kernels, x: c.mlx_array, n: c_int, w: Arrays, dtype: c.mlx_dtype, stream: c.mlx_stream) c.mlx_array {
        return apply(k.direct, &.{ x, w.values, w.scales, w.factors }, w, .{
            .shape = &.{ 1, n, w.rows },
            .grid = .{ lanes, @divFloor(w.rows + rows_at_once - 1, rows_at_once), n },
            .thread_group = .{ lanes, 1, 1 },
        }, dtype, stream);
    }

    /// Returns rows x cols plain numbers.
    pub fn plain(k: Kernels, w: Arrays, dtype: c.mlx_dtype, stream: c.mlx_stream) c.mlx_array {
        return apply(k.unpack, &.{ w.values, w.scales, w.factors }, w, .{
            .shape = &.{ w.rows, w.cols },
            .grid = .{ @divExact(w.cols, 16), w.rows, 1 },
            .thread_group = .{ 16, 16, 1 },
        }, dtype, stream);
    }

    const Work = struct { shape: []const c_int, grid: [3]c_int, thread_group: [3]c_int };

    fn apply(kernel: c.mlx_fast_metal_kernel, inputs: []const c.mlx_array, w: Arrays, work: Work, dtype: c.mlx_dtype, stream: c.mlx_stream) c.mlx_array {
        const none: c.mlx_array = .{ .ctx = null };
        const config = c.mlx_fast_metal_kernel_config_new();
        defer c.mlx_fast_metal_kernel_config_free(config);
        const g = work.grid;
        const t = work.thread_group;
        const failed = c.mlx_fast_metal_kernel_config_add_output_arg(config, work.shape.ptr, work.shape.len, dtype) != 0 or
            c.mlx_fast_metal_kernel_config_set_grid(config, g[0], g[1], g[2]) != 0 or
            c.mlx_fast_metal_kernel_config_set_thread_group(config, t[0], t[1], t[2]) != 0 or
            c.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", dtype) != 0 or
            c.mlx_fast_metal_kernel_config_add_template_arg_int(config, "M", w.rows) != 0 or
            c.mlx_fast_metal_kernel_config_add_template_arg_int(config, "K", w.cols) != 0 or
            c.mlx_fast_metal_kernel_config_add_template_arg_int(config, "R", rows_at_once) != 0;
        if (failed) return none;
        const in = c.mlx_vector_array_new_data(inputs.ptr, inputs.len);
        defer _ = c.mlx_vector_array_free(in);
        var out = c.mlx_vector_array_new();
        defer _ = c.mlx_vector_array_free(out);
        if (c.mlx_fast_metal_kernel_apply(&out, kernel, in, config, stream) != 0) return none;
        var result = c.mlx_array_new();
        if (c.mlx_vector_array_get(&result, out, 0) != 0) {
            _ = c.mlx_array_free(result);
            return none;
        }
        return result;
    }
};

/// A matrix in MLX's memory.
pub const Arrays = struct {
    values: c.mlx_array,
    scales: c.mlx_array,
    factors: c.mlx_array,
    rows: c_int,
    cols: c_int,
};
