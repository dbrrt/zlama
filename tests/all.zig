//! All tests that use the library from outside, as one program.

const zlama = @import("zlama");

test {
    _ = @import("gguf_damaged.zig");
    _ = @import("model_loading.zig");
    _ = @import("no_alloc.zig");
    _ = @import("vocabulary.zig");
    _ = @import("kernels_diff.zig");
    _ = @import("engine.zig");
    _ = @import("speculative.zig");
    _ = @import("untrusted.zig");
    _ = @import("saved.zig");
    if (zlama.build_options.mlx) _ = @import("mlx.zig");
}
