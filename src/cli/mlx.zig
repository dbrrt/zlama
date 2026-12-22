//! What the commands share to run on MLX. Without `-Dmlx`, only an explanation is left.

const std = @import("std");
const args = @import("args.zig");
const build_options = @import("build_options");
const Diagnostic = @import("../Diagnostic.zig");
const gib = @import("../session.zig").gib;
const Model = @import("../model.zig").Model;

pub const available = build_options.mlx;
pub const backend = if (available) @import("../mlx/backend.zig") else struct {
    pub const Error = error{ BackendFailed, OutOfMemory };
};

pub fn missing(diag: *Diagnostic) args.ExitCode {
    return diag.fail(args.ExitCode.usage, "this program was built without MLX; build it with -Dmlx=<prefix of mlx-c>", .{});
}

/// F16 is the default because it halves the memory traffic of everything but the weights.
pub fn init(gpa: std.mem.Allocator, model: *const Model, precision: ?args.MlxPrecision, diag: *Diagnostic) backend.Error!backend.Engine {
    return .init(gpa, model, switch (precision orelse .f16) {
        inline else => |p| @field(backend.Precision, @tagName(p)),
    }, diag);
}

/// Like `init`, and tells what does the calculations.
pub fn open(gpa: std.mem.Allocator, model: *const Model, precision: ?args.MlxPrecision, diag: *Diagnostic) backend.Error!backend.Engine {
    const engine = try init(gpa, model, precision, diag);
    std.debug.print("backend: MLX on {s}, {t}, {d:.2} GiB of weights\n\n", .{
        engine.deviceName(), engine.precision, gib(backend.Engine.weightBytes(model, engine.precision, engine.on_gpu)),
    });
    return engine;
}

pub fn exitCode(err: anytype) args.ExitCode {
    return switch (@as(backend.Error || error{ContextTooLarge}, err)) {
        error.BackendFailed => .failure,
        error.OutOfMemory => .out_of_memory,
        error.ContextTooLarge => .usage,
    };
}
