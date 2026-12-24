//! Everything between a loaded model and the first token, shared by `generate`, `chat` and `serve`.

const std = @import("std");
const args = @import("args.zig");
const Diagnostic = @import("../Diagnostic.zig");
const gguf = @import("../gguf.zig");
const mlx = @import("mlx.zig");
const Model = @import("../model.zig").Model;
const runtime = @import("../runtime.zig");
const sampling = @import("../sampling.zig");
const session = @import("../session.zig");
const speculative = @import("../speculative.zig");
const Token = @import("../tokenizer.zig").Token;

const default_draft_tokens = 4;
/// In percent. Without a limit, most proposals for prose are wrong and cost more than they save.
const default_min_probability = 60;
/// With the last token, 7 are as many as the Metal kernels for Q6_K multiply directly (`max_direct` in
/// src/mlx/q6k.zig). One more is much slower; see specs/006-mlx-backend/plan.md.
const default_lookup_tokens: std.EnumArray(args.Backend, u32) = .init(.{ .cpu = 8, .mlx = 7 });

/// Creates `slots` generators with separate caches, and calls `use(context, generators)`. They share the
/// sampler, so only one may run at a time. Everything they need is reserved before `use` begins.
pub fn withGenerators(
    io: std.Io,
    gpa: std.mem.Allocator,
    options: args.Generate,
    slots: usize,
    cancel: *const std.atomic.Value(bool),
    model: *Model,
    diag: *Diagnostic,
    context: anytype,
    comptime use: anytype,
) !args.ExitCode {
    var draft_file: ?gguf.MappedFile = null;
    defer if (draft_file) |file| file.close();
    var draft_model: ?Model = null;
    defer if (draft_model) |*m| m.deinit();
    const draft_tokens = if (options.draft_model == null) 0 else options.draft_tokens orelse default_draft_tokens;
    if (options.draft_model) |path| {
        draft_file = gguf.MappedFile.open(io, path, diag) catch |err| return switch (err) {
            error.CannotReadModel => .failure,
            error.MalformedModel => .bad_model,
        };
        draft_model = try Model.load(gpa, draft_file.?.bytes, diag);
        draft_model.?.is_mapped = true;
        speculative.checkVocabularies(model, &draft_model.?, diag) catch return .bad_model;
    }
    const lookup_tokens = options.lookup_tokens orelse default_lookup_tokens.get(options.backend);
    // A number from the user is a limit. MLX gets slower with more tokens at once.
    const longest_lookup = if (options.lookup_tokens == null and options.backend == .cpu) speculative.max_proposals else lookup_tokens;
    const score_rows = @max(draft_tokens, longest_lookup) + 1;
    // Both contexts hold the same tokens.
    const draft_context = options.context orelse @min(session.default_context, model.settings.context_limit);

    var sampler = sampling.Sampler.init(gpa, .{
        .temperature = options.temperature,
        .top_k = options.top_k,
        .top_p = options.top_p,
        .min_p = options.min_p,
        .seed = options.seed orelse randomSeed(io),
    }, model.settings.vocabulary) catch return noMemory(diag);
    defer sampler.deinit(gpa);
    const common: Common = .{
        .gpa = gpa,
        .slots = slots,
        .sampler = &sampler,
        .draft_tokens = draft_tokens,
        .min_probability = @as(f32, @floatFromInt(options.draft_min_probability orelse default_min_probability)) / 100,
        .lookup = lookup_tokens,
        .longest_lookup = longest_lookup,
        .diag = diag,
    };

    if (options.backend == .mlx) {
        if (!mlx.available) return mlx.missing(diag);
        var engine = mlx.open(gpa, model, options.mlx_precision, diag) catch |err| return mlx.exitCode(err);
        defer engine.deinit();
        var draft_engine: ?mlx.backend.Engine = null;
        defer if (draft_engine) |*e| e.deinit();
        if (draft_model) |*m| draft_engine = mlx.init(gpa, m, options.mlx_precision, diag) catch |err| return mlx.exitCode(err);
        const Maker = struct {
            gpa: std.mem.Allocator,
            engine: *mlx.backend.Engine,
            draft: ?*mlx.backend.Engine,
            options: mlx.backend.Options,
            draft_context: u32,
            diag: *Diagnostic,

            pub const Session = mlx.backend.Session;
            fn target(m: @This()) !Session {
                return .init(m.gpa, m.engine, m.options, m.diag);
            }
            fn proposer(m: @This()) !?Session {
                return try .init(m.gpa, m.draft orelse return null, .{ .context = m.draft_context, .cancel = m.options.cancel }, m.diag);
            }
            fn close(_: @This(), s: *Session) void {
                s.deinit();
            }
        };
        return common.run(Maker{
            .gpa = gpa,
            .engine = &engine,
            .draft = if (draft_engine) |*e| e else null,
            .options = .{ .context = options.context, .score_rows = score_rows, .cancel = cancel },
            .draft_context = draft_context,
            .diag = diag,
        }, context, use);
    }

    var engine = runtime.Runtime.init(io, gpa, model, .{
        .threads = options.threads,
        .threads_batch = options.threads_batch,
        .scalar = options.scalar,
    }, diag) catch |err| return switch (err) {
        error.TooManyThreads => .usage,
        error.OutOfMemory => .out_of_memory,
    };
    defer engine.deinit();
    if (draft_model) |*m| engine.add(io, m, diag) catch return .out_of_memory;

    const Maker = struct {
        gpa: std.mem.Allocator,
        engine: *const runtime.Runtime,
        model: *const Model,
        draft: ?*const Model,
        options: session.Options,
        draft_options: session.Options,
        diag: *Diagnostic,

        pub const Session = session.Session;
        fn target(m: @This()) !Session {
            return .init(m.gpa, m.model, m.engine.kernels, m.options, m.diag);
        }
        fn proposer(m: @This()) !?Session {
            return try .init(m.gpa, m.draft orelse return null, m.engine.kernels, m.draft_options, m.diag);
        }
        fn close(m: @This(), s: *Session) void {
            s.deinit(m.gpa);
        }
    };
    var maker: Maker = .{
        .gpa = gpa,
        .engine = &engine,
        .model = model,
        .draft = if (draft_model) |*m| m else null,
        .options = .on(&engine),
        .draft_options = undefined,
        .diag = diag,
    };
    maker.options.context = options.context;
    maker.options.cache_format = options.cache_type orelse .f16;
    maker.options.cancel = cancel;
    maker.draft_options = maker.options;
    maker.draft_options.context = draft_context;
    maker.options.score_rows = score_rows;
    var required = session.Session.requiredBytes(model, maker.options);
    if (maker.draft) |m| required += session.Session.requiredBytes(m, maker.draft_options);
    required *= slots;
    if (runtime.availableMemory(io)) |available| {
        if (required > available and (options.context orelse 0) <= model.settings.context_limit)
            return diag.fail(args.ExitCode.out_of_memory, "this needs {d:.2} GiB of memory but only {d:.2} GiB is available; try a smaller --context", .{ session.gib(required), session.gib(available) });
    }
    return common.run(maker, context, use);
}

/// What does not depend on the backend.
const Common = struct {
    gpa: std.mem.Allocator,
    slots: usize,
    sampler: *sampling.Sampler,
    draft_tokens: u32,
    min_probability: f32,
    lookup: u32,
    longest_lookup: u32,
    diag: *Diagnostic,

    /// `maker` creates the sessions of a backend.
    fn run(c: Common, maker: anytype, context: anytype, comptime use: anytype) !args.ExitCode {
        const Session = @TypeOf(maker).Session;
        const Generator = speculative.GeneratorFor(Session);
        const Slot = struct { target: Session, draft: ?Session, history: []Token };
        const slots = c.gpa.alloc(Slot, c.slots) catch return noMemory(c.diag);
        defer c.gpa.free(slots);
        const generators = c.gpa.alloc(Generator, c.slots) catch return noMemory(c.diag);
        defer c.gpa.free(generators);

        var made: usize = 0;
        defer for (slots[0..made]) |*slot| {
            maker.close(&slot.target);
            if (slot.draft) |*d| maker.close(d);
            c.gpa.free(slot.history);
        };
        for (slots, generators) |*slot, *generator| {
            slot.target = maker.target() catch |err| return exitCode(err);
            slot.draft = maker.proposer() catch |err| {
                maker.close(&slot.target);
                return exitCode(err);
            };
            slot.history = c.gpa.alloc(Token, slot.target.context + 1) catch {
                maker.close(&slot.target);
                if (slot.draft) |*d| maker.close(d);
                return noMemory(c.diag);
            };
            made += 1;
            // A small context can have fewer rows.
            const most = slot.target.score_rows - 1;
            generator.* = .init(&slot.target, if (slot.draft) |*d| .{
                .session = d,
                .proposals = @min(c.draft_tokens, most),
                .min_probability = c.min_probability,
            } else null, @min(c.lookup, most), slot.history);
            generator.longest_lookup = @min(c.longest_lookup, most);
            generator.sampler = c.sampler;
        }
        return use(context, generators);
    }
};

fn exitCode(err: anyerror) args.ExitCode {
    return switch (err) {
        error.ContextTooLarge, error.UnsupportedCache => .usage,
        error.OutOfMemory => .out_of_memory,
        else => .failure,
    };
}

pub fn noMemory(diag: *Diagnostic) args.ExitCode {
    return diag.fail(args.ExitCode.out_of_memory, "there is not enough memory", .{});
}

pub fn randomSeed(io: std.Io) u32 {
    var bytes: [4]u8 = undefined;
    io.random(&bytes);
    return @bitCast(bytes);
}
