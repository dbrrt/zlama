//! zlama: text generation on the CPU for Qwen3 and Ministral 3 models.

pub const args = @import("cli/args.zig");
pub const generate = @import("cli/generate.zig");
pub const bench = @import("cli/bench.zig");
pub const verify = @import("cli/verify.zig");
pub const cpu = @import("cpu.zig");
pub const formats = @import("kernels/formats.zig");
pub const kernels = @import("kernels/kernels.zig");
pub const scalar = @import("kernels/scalar.zig");
pub const gguf = @import("gguf.zig");
pub const model = @import("model.zig");
pub const tokenizer = @import("tokenizer.zig");
pub const chat = @import("chat.zig");
pub const output = @import("output.zig");
pub const sampling = @import("sampling.zig");
pub const saved = @import("saved.zig");
pub const serve = @import("cli/serve.zig");
pub const chat_command = @import("cli/chat.zig");
pub const score = @import("cli/score.zig");
pub const pack = @import("pack.zig");
pub const threads = @import("threads.zig");
pub const runtime = @import("runtime.zig");
pub const speculative = @import("speculative.zig");
/// Only part of builds with `-Dmlx`.
pub const mlx = if (build_options.mlx) @import("mlx/backend.zig") else struct {};
pub const mlx_convert = @import("mlx/convert.zig");
pub const session = @import("session.zig");
pub const Diagnostic = @import("Diagnostic.zig");
pub const build_options = @import("build_options");

test {
    @import("std").testing.refAllDecls(@This());
}
