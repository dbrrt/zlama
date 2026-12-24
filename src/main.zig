const std = @import("std");
const zlama = @import("zlama");
const args = zlama.args;
const Diagnostic = zlama.Diagnostic;

const usage =
    \\Usage:
    \\  zlama generate -m <file> (-p <text> | -f <file>) [options]
    \\  zlama chat     -m <file> [options]
    \\  zlama serve    -m <file> [options]
    \\  zlama score    -m <file> -f <file> [options]
    \\  zlama bench    -m <file> [options]
    \\  zlama verify   -m <file> --reference <file> [options]
    \\  zlama --help | --version
    \\
    \\All commands:
    \\  -m, --model <file>        GGUF model file
    \\  -t, --threads <n>         threads for generation, and for prompts unless -tb is set
    \\  -tb, --threads-batch <n>  threads for prompt processing
    \\  --scalar                  use only the scalar reference calculations
    \\  --backend <cpu|mlx>       what does the calculations (default: cpu); mlx needs a build with -Dmlx
    \\  --mlx-precision <f16|f32> type of the numbers between the weights (default: f16)
    \\  --cache-type <f16|q8_0>   how the context is stored (default: f16); q8_0 halves its memory and is
    \\                            faster with long contexts, but changes the scores slightly
    \\
    \\generate only:
    \\  -p, --prompt <text>       prompt text
    \\  -f, --file <file>         read the prompt from a file; - means standard input
    \\  --chat                    send the prompt as a user message in the model's chat format
    \\
    \\generate and chat:
    \\  --system <text>           system message; generate requires --chat with it
    \\  --session <file>          keep the processed context in this file. chat continues the conversation in
    \\                            it, and generate does not process the same beginning of a prompt again
    \\
    \\generate, chat and serve:
    \\  -n, --max-tokens <n>      stop after this many tokens
    \\  -c, --context <n>         context size in tokens (default: 4096, or the model's limit)
    \\  --draft-model <file>      smaller model with the same vocabulary that proposes tokens
    \\  --draft-tokens <n>        most tokens to propose at once (default: 4)
    \\  --draft-min-probability <percent>
    \\                            stop proposing below this probability (default: 60)
    \\  --lookup-tokens <n>       most tokens to propose from a repeat in the text (default: 8, and up
    \\                            to 32 while all are right; 7 with --backend mlx; 0 turns it off)
    \\  --temperature <t>         draw tokens at random, more freely the higher this is (default: 0, which
    \\                            always takes the best token)
    \\  --top-k <n>               draw only from this many of the best tokens (default: 40; 0 means all)
    \\  --top-p <p>               draw only from the best tokens that reach this probability (default: 0.95)
    \\  --min-p <p>               leave out tokens below this part of the best probability (default: 0.05)
    \\  --seed <n>                the same seed gives the same text on the CPU (default: random)
    \\  --stop <text>             end the answer before this text
    \\  Proposals change only the speed. With --backend mlx, they can also change a token where two are
    \\  almost equally good.
    \\
    \\serve:
    \\  --host <address>          address to listen on (default: 127.0.0.1). There is no password, so others
    \\                            on the network can use the server if you change this
    \\  --port <n>                port (default: 8080; 0 takes a free one)
    \\  --slots <n>               conversations that stay in memory (default: 1). Each needs its own context
    \\
    \\score:
    \\  -f, --file <file>         text to predict; - means standard input
    \\
    \\bench:
    \\  --prompt-tokens <n>       prompt length (default: 512; 0 skips the test)
    \\  --gen-tokens <n>          generation length (default: 128; 0 skips the test)
    \\  -r, --repetitions <n>     timed repetitions (default: 5)
    \\  --depth <n>               tokens already in the context before each test (default: 0)
    \\  --json                    JSON output
    \\
    \\verify:
    \\  --reference <file>        reference data for this model
    \\  --only <id,id,...>        check only these prompts
    \\
;

pub fn main(init: std.process.Init) u8 {
    return @intFromEnum(run(init) catch |err| blk: {
        std.debug.print("error: {t}\n", .{err});
        break :blk args.ExitCode.failure;
    });
}

fn run(init: std.process.Init) !args.ExitCode {
    var diag: Diagnostic = .{};
    const argv = try init.minimal.args.toSlice(init.arena.allocator());
    const command_args = try init.arena.allocator().alloc([]const u8, argv.len -| 1);
    for (command_args, 1..) |*arg, i| arg.* = argv[i];

    const command = args.parse(command_args, &diag) catch {
        std.debug.print("error: {s}\nRun 'zlama --help' for the options.\n", .{diag.message()});
        return .usage;
    };
    if (zlama.cpu.missingFeature()) |name| {
        std.debug.print("error: this program was built for a processor with {s}, which is not available here; build it on this machine\n", .{name});
        return .failure;
    }
    switch (command) {
        .help => try print(init.io, usage, .{}),
        .version => try print(init.io, "zlama {s} ({s})\n", .{
            zlama.build_options.version,
            zlama.build_options.commit,
        }),
        .generate => |options| {
            const code = try withModel(init, options, &diag, zlama.generate.run);
            if (diag.message().len > 0) std.debug.print("error: {s}\n", .{diag.message()});
            return code;
        },
        inline .chat, .serve => |options, tag| {
            const command_run = if (tag == .chat) zlama.chat_command.run else zlama.serve.run;
            const code = try withModel(init, options, &diag, command_run);
            if (diag.message().len > 0) std.debug.print("error: {s}\n", .{diag.message()});
            return code;
        },
        .score => |options| {
            const code = try withModel(init, options, &diag, zlama.score.run);
            if (diag.message().len > 0) std.debug.print("error: {s}\n", .{diag.message()});
            return code;
        },
        .bench => |options| {
            const code = try withModel(init, options, &diag, zlama.bench.run);
            if (diag.message().len > 0) std.debug.print("error: {s}\n", .{diag.message()});
            return code;
        },
        .verify => |options| {
            if (zlama.verify.modelIsMissing(init.io, options.model)) {
                std.debug.print("skipped: the model file {f} is missing\n", .{Diagnostic.quoted(options.model)});
                return .skipped;
            }
            const code = try withModel(init, options, &diag, zlama.verify.run);
            if (diag.message().len > 0) std.debug.print("error: {s}\n", .{diag.message()});
            return code;
        },
    }
    return .success;
}

/// Loads the model, prints a summary to standard error and runs the command. Failures are
/// explained in `diag`.
fn withModel(init: std.process.Init, options: anytype, diag: *Diagnostic, command: anytype) !args.ExitCode {
    const file = zlama.gguf.MappedFile.open(init.io, if (@hasField(@TypeOf(options), "model")) options.model else options.generate.model, diag) catch |err| return switch (err) {
        error.CannotReadModel => .failure,
        error.MalformedModel => .bad_model,
    };
    defer file.close();
    var model = zlama.model.Model.load(init.gpa, file.bytes, diag) catch |err| return modelError(err, diag);
    defer model.deinit();
    model.is_mapped = true;

    const s = model.settings;
    std.debug.print(
        "model: {d} layers, width {d}, {d} heads ({d} key/value), {d} tokens, {d} tensors, {d:.2} GiB\n\n",
        .{ s.layers, s.width, s.heads, s.kv_heads, s.vocabulary, model.file.tensors.count(), zlama.session.gib(model.weightBytes()) },
    );
    // Not every command can fail in all the ways that are handled here.
    const result: anyerror!args.ExitCode = command(init.io, init.gpa, options, &model, diag);
    return result catch |err| switch (err) {
        error.MalformedModel, error.UnsupportedModel, error.OutOfMemory => |e| modelError(e, diag),
        // Explained in `diag`.
        error.BackendFailed => .failure,
        else => return err,
    };
}

fn modelError(err: zlama.model.LoadError, diag: *Diagnostic) args.ExitCode {
    return switch (err) {
        error.MalformedModel, error.UnsupportedModel => .bad_model,
        error.OutOfMemory => diag.fail(args.ExitCode.out_of_memory, "there is not enough memory", .{}),
    };
}

fn print(io: std.Io, comptime fmt: []const u8, values: anytype) !void {
    var buffer: [4096]u8 = undefined;
    var writer = std.Io.File.stdout().writer(io, &buffer);
    try writer.interface.print(fmt, values);
    try writer.interface.flush();
}
