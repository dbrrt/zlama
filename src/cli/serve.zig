//! The `serve` command: a part of the OpenAI chat API over HTTP. The contract is in
//! specs/009-server/contract.md.
//!
//! The main thread answers one request at a time, because an answer uses the whole processor. Every
//! connection has a thread of its own that reads the request, waits its turn and sends the answer, so a
//! slow client never holds up the calculation.
//!
//! Requests are not trusted: their size is limited, and every field is checked before it is used.

const std = @import("std");
const answer = @import("answer.zig");
const args = @import("args.zig");
const chat = @import("../chat.zig");
const Diagnostic = @import("../Diagnostic.zig");
const Model = @import("../model.zig").Model;
const Output = @import("../output.zig").Output;
const sampling = @import("../sampling.zig");
const Session = @import("../session.zig").Session;
const setup = @import("setup.zig");
const threads = @import("../threads.zig");
const tokenizer = @import("../tokenizer.zig");
const Token = tokenizer.Token;

const max_body = 16 << 20;
const max_connections = 64;
const max_stops = 4;
/// Text that waits for its client. One that falls further behind is given up.
const max_waiting = 1 << 16;

pub fn run(io: std.Io, gpa: std.mem.Allocator, options: args.Serve, model: *Model, diag: *Diagnostic) !args.ExitCode {
    var vocabulary: tokenizer.Tokenizer = try .init(gpa, &model.file, diag);
    defer vocabulary.deinit();
    const address = std.Io.net.IpAddress.parse(options.host, @intCast(options.port)) catch
        return diag.fail(args.ExitCode.usage, "--host must be an IP address, not {f}", .{Diagnostic.quoted(options.host)});
    // Before the model is made ready, so that a port in use is reported at once.
    var listener = address.listen(io, .{ .reuse_address = true }) catch |err|
        return diag.fail(args.ExitCode.failure, "cannot listen on {f}: {t}", .{ address, err });
    defer listener.deinit(io);

    const server = try gpa.create(Server);
    defer gpa.destroy(server);
    server.* = .{
        .io = io,
        .gpa = gpa,
        .options = options,
        .model = model,
        .vocabulary = &vocabulary,
        .name = std.fs.path.stem(options.generate.model),
        .cpus = .current(),
        .listener = &listener,
        .waiting = undefined,
    };
    server.waiting = .init(&server.waiting_buffer);
    var none: std.atomic.Value(bool) = .init(false);
    return setup.withGenerators(io, gpa, options.generate, options.slots, &none, model, diag, server, Server.serve);
}

/// A request that has been checked, and its answer.
const Job = struct {
    prompt: []const Token,
    max_tokens: ?u32,
    stops: []const []const u8,
    sampling: sampling.Settings,
    /// Set when the client is gone.
    cancelled: std.atomic.Value(bool) = .init(false),
    /// The text of the answer. Closed at its end, after `result` is set.
    text: std.Io.Queue(u8),
    result: error{Failed}!answer.Answer = error.Failed,
};

const Server = struct {
    io: std.Io,
    gpa: std.mem.Allocator,
    options: args.Serve,
    model: *const Model,
    vocabulary: *const tokenizer.Tokenizer,
    name: []const u8,
    cpus: threads.AllowedCpus,
    listener: *std.Io.net.Server,
    context: u32 = 0,
    waiting: std.Io.Queue(*Job),
    waiting_buffer: [max_connections]*Job = undefined,
    connections: std.atomic.Value(u32) = .init(0),
    /// Held while a job is finished. A connection takes it too before it frees the job.
    finishing: std.Io.Mutex = .init,

    fn serve(server: *Server, generators: anytype) !args.ExitCode {
        const gpa = server.gpa;
        server.context = generators[0].target.context;
        const last_used = try gpa.alloc(u64, generators.len);
        defer gpa.free(last_used);
        @memset(last_used, 0);
        const longest = server.vocabulary.longest();
        // The text of one token, with what a stop text has held back.
        const text = try gpa.alloc(u8, 3 * (longest + 4) + max_body);
        defer gpa.free(text);

        const thread = try std.Thread.spawn(.{}, accept, .{server});
        thread.detach();
        std.debug.print("listening on http://{f}\n", .{server.listener.socket.address});

        var clock: u64 = 0;
        while (true) {
            const job = server.waiting.getOneUncancelable(server.io) catch unreachable; // Never closed.
            clock += 1;
            const slot = choose(generators, last_used, job.prompt);
            last_used[slot] = clock;
            const result = server.work(&generators[slot], job, text, longest);
            server.finishing.lockUncancelable(server.io);
            defer server.finishing.unlock(server.io);
            job.result = result;
            job.text.close(server.io);
        }
    }

    /// Finds the cache for a prompt: the one that it continues, or the one that was not used for longest. That
    /// one first takes over the beginning that another cache shares, such as a long system message.
    fn choose(generators: anytype, last_used: []const u64, prompt: []const Token) usize {
        var closest: usize = 0;
        var oldest: usize = 0;
        for (generators, 0..) |*g, i| {
            if (g.commonWith(prompt) > generators[closest].commonWith(prompt)) closest = i;
            if (last_used[i] < last_used[oldest]) oldest = i;
        }
        const from = &generators[closest];
        const common = from.commonWith(prompt);
        // Otherwise most of that conversation would be lost.
        if (2 * common >= from.target.position or closest == oldest) return closest;
        const to = &generators[oldest];
        if (@TypeOf(to.target.*) == Session and common > to.commonWith(prompt)) {
            to.target.copyCache(from.target, common);
            @memcpy(to.history[0..common], prompt[0..common]);
            to.len = common;
        }
        return oldest;
    }

    fn work(server: *Server, generator: anytype, job: *Job, text: []u8, longest: usize) error{Failed}!answer.Answer {
        if (job.cancelled.load(.monotonic)) return error.Failed;
        generator.target.cancel = &job.cancelled;
        if (generator.draft) |d| d.session.cancel = &job.cancelled;
        generator.sampler.?.settings = job.sampling;

        var sink: Sink = .{ .server = server, .job = job, .buffer = .fixed(text) };
        var output = Output.init(server.gpa, &sink.buffer, job.stops, longest) catch return error.Failed;
        defer output.deinit(server.gpa);
        return answer.run(server.io, generator, server.vocabulary, job.prompt, job.max_tokens, &output, &sink) catch error.Failed;
    }

    /// Passes text on to the thread of the connection.
    const Sink = struct {
        server: *Server,
        job: *Job,
        buffer: std.Io.Writer,

        pub fn flush(sink: *Sink) error{}!void {
            const text = sink.buffer.buffered();
            defer sink.buffer.end = 0;
            if (text.len == 0) return;
            const sent = sink.job.text.putUncancelable(sink.server.io, text, 0) catch unreachable; // Closed only later.
            if (sent < text.len) sink.job.cancelled.store(true, .monotonic);
        }
    };

    fn accept(server: *Server) void {
        // The main thread is tied to one CPU, which it needs for itself.
        server.cpus.apply();
        while (true) {
            const stream = server.listener.accept(server.io) catch |err| {
                std.debug.print("cannot accept a connection: {t}\n", .{err});
                server.io.sleep(.fromMilliseconds(100), .awake) catch {};
                continue;
            };
            if (server.connections.fetchAdd(1, .monotonic) >= max_connections) {
                server.disconnect(stream);
                continue;
            }
            const thread = std.Thread.spawn(.{ .stack_size = 1 << 20 }, connection, .{ server, stream }) catch {
                server.disconnect(stream);
                continue;
            };
            thread.detach();
        }
    }

    fn disconnect(server: *Server, stream: std.Io.net.Stream) void {
        stream.close(server.io);
        _ = server.connections.fetchSub(1, .monotonic);
    }

    fn connection(server: *Server, stream: std.Io.net.Stream) void {
        defer server.disconnect(stream);
        var in_buffer: [16 << 10]u8 = undefined;
        var out_buffer: [16 << 10]u8 = undefined;
        var reader = stream.reader(server.io, &in_buffer);
        var writer = stream.writer(server.io, &out_buffer);
        var http: std.http.Server = .init(&reader.interface, &writer.interface);
        var request = http.receiveHead() catch return;
        server.respond(&request) catch {};
    }

    fn respond(server: *Server, request: *std.http.Server.Request) !void {
        const target = request.head.target;
        const path = target[0 .. std.mem.indexOfScalar(u8, target, '?') orelse target.len];
        const Route = enum { @"/health", @"/v1/models", @"/v1/chat/completions" };
        const route = std.meta.stringToEnum(Route, path) orelse
            return refuse(request, .not_found, "there is nothing at this address");
        const expected: std.http.Method = if (route == .@"/v1/chat/completions") .POST else .GET;
        if (request.head.method != expected)
            return refuse(request, .method_not_allowed, "this address needs another method");
        switch (route) {
            .@"/health" => try server.sendJson(request, .{ .status = "ok" }),
            .@"/v1/models" => try server.sendJson(request, .{
                .object = "list",
                .data = .{.{ .id = server.name, .object = "model", .created = 0, .owned_by = "zlama" }},
            }),
            .@"/v1/chat/completions" => try server.complete(request),
        }
    }

    fn complete(server: *Server, request: *std.http.Server.Request) !void {
        // Web pages can only send this type to another site if that site allows it, and this one never does.
        const kind = request.head.content_type orelse "";
        if (!std.ascii.startsWithIgnoreCase(kind, "application/json"))
            return refuse(request, .unsupported_media_type, "the Content-Type must be application/json");

        var arena_state: std.heap.ArenaAllocator = .init(server.gpa);
        defer arena_state.deinit();
        const arena = arena_state.allocator();
        var body_buffer: [4096]u8 = undefined;
        const body_reader = try request.readerExpectContinue(&body_buffer);
        const body = body_reader.allocRemaining(arena, .limited(max_body)) catch |err| return switch (err) {
            error.StreamTooLong => refuse(request, .payload_too_large, "the request is too large"),
            else => |e| e,
        };

        var diag: Diagnostic = .{};
        const parsed = Parsed.parse(arena, body, server.options.generate, &diag) catch |err| return switch (err) {
            error.Refused => refuse(request, .bad_request, diag.message()),
            error.OutOfMemory => refuse(request, .internal_server_error, "there is not enough memory"),
        };
        var prompt: std.ArrayList(Token) = .empty;
        if (server.vocabulary.start_token) |token| try prompt.append(arena, token);
        chat.encode(arena, server.model.settings.architecture, server.vocabulary, parsed.messages, &prompt, &diag) catch |err| return switch (err) {
            error.UnsupportedModel => refuse(request, .bad_request, diag.message()),
            error.OutOfMemory => refuse(request, .internal_server_error, "there is not enough memory"),
        };
        if (prompt.items.len > server.context) {
            diag.fail(error.Refused, "the messages have {d} tokens, which do not fit in the context of {d}", .{ prompt.items.len, server.context }) catch {};
            return refuse(request, .bad_request, diag.message());
        }

        const job = try arena.create(Job);
        job.* = .{
            .prompt = prompt.items,
            .max_tokens = parsed.max_tokens,
            .stops = parsed.stops,
            .sampling = parsed.sampling,
            .text = .init(try arena.alloc(u8, max_waiting)),
        };
        if (job.sampling.temperature > 0 and !parsed.has_seed) job.sampling.seed = setup.randomSeed(server.io);
        // There is a place for every connection, so this never waits.
        server.waiting.putOneUncancelable(server.io, job) catch unreachable;
        // The main thread uses the job until it is finished, also when this one gives up.
        defer server.awaitEnd(job);
        errdefer job.cancelled.store(true, .monotonic);

        const id: Id = .{ .created = std.Io.Clock.real.now(server.io).toSeconds(), .model = server.name };
        if (parsed.stream) return server.sendStream(request, job, id, parsed.include_usage);
        // An answer that is not sent yet can be long.
        var text: std.ArrayList(u8) = .empty;
        var buffer: [4096]u8 = undefined;
        while (job.text.getUncancelable(server.io, &buffer, 1)) |n| {
            try text.appendSlice(arena, buffer[0..n]);
        } else |_| {}
        const a = job.result catch return refuse(request, .internal_server_error, "the calculation failed");
        try server.sendJson(request, .{
            .id = "chatcmpl-zlama",
            .object = "chat.completion",
            .created = id.created,
            .model = id.model,
            .choices = .{.{
                .index = 0,
                .message = .{ .role = "assistant", .content = text.items },
                .finish_reason = finishReason(a),
            }},
            .usage = Usage.of(a),
        });
    }

    fn awaitEnd(server: *Server, job: *Job) void {
        var rest: [4096]u8 = undefined;
        while (job.text.getUncancelable(server.io, &rest, 1)) |_| {} else |_| {}
        server.finishing.lockUncancelable(server.io);
        server.finishing.unlock(server.io);
    }

    const Id = struct { created: i64, model: []const u8 };

    fn sendStream(server: *Server, request: *std.http.Server.Request, job: *Job, id: Id, include_usage: bool) !void {
        var buffer: [8 << 10]u8 = undefined;
        var body = try request.respondStreaming(&buffer, .{ .respond_options = .{
            .keep_alive = false,
            .extra_headers = &.{
                .{ .name = "content-type", .value = "text/event-stream" },
                .{ .name = "cache-control", .value = "no-cache" },
            },
        } });
        const Delta = struct { role: ?[]const u8 = null, content: ?[]const u8 = null };
        const send = struct {
            fn event(b: *std.http.BodyWriter, i: Id, delta: Delta, reason: ?[]const u8) !void {
                try data(b, .{
                    .id = "chatcmpl-zlama",
                    .object = "chat.completion.chunk",
                    .created = i.created,
                    .model = i.model,
                    .choices = .{.{ .index = 0, .delta = delta, .finish_reason = @as(?[]const u8, reason) }},
                });
            }

            fn data(b: *std.http.BodyWriter, value: anytype) !void {
                try b.writer.writeAll("data: ");
                try std.json.Stringify.value(value, .{ .emit_null_optional_fields = false }, &b.writer);
                try b.writer.writeAll("\n\n");
                try b.flush();
            }
        };
        try send.event(&body, id, .{ .role = "assistant", .content = "" }, null);
        var text: [4096]u8 = undefined;
        var len: usize = 0;
        while (job.text.getUncancelable(server.io, text[len..], 1)) |n| {
            len += n;
            // The rest of a character can still be on its way.
            const whole = wholeCharacters(text[0..len]);
            if (whole > 0) try send.event(&body, id, .{ .content = text[0..whole] }, null);
            std.mem.copyForwards(u8, &text, text[whole..len]);
            len -= whole;
        } else |_| {}
        if (job.result) |a| {
            try send.event(&body, id, .{}, finishReason(a));
            if (include_usage) try send.data(&body, .{
                .id = "chatcmpl-zlama",
                .object = "chat.completion.chunk",
                .created = id.created,
                .model = id.model,
                .choices = [0]u8{},
                .usage = Usage.of(a),
            });
        } else |_| {
            try send.data(&body, .{ .@"error" = .{ .message = "the calculation failed", .type = "server_error" } });
        }
        try body.writer.writeAll("data: [DONE]\n\n");
        try body.end();
    }

    fn sendJson(server: *Server, request: *std.http.Server.Request, value: anytype) !void {
        const text = try std.json.Stringify.valueAlloc(server.gpa, value, .{});
        defer server.gpa.free(text);
        try request.respond(text, .{ .keep_alive = false, .extra_headers = &json_type });
    }
};

const json_type = [_]std.http.Header{.{ .name = "content-type", .value = "application/json" }};

fn refuse(request: *std.http.Server.Request, status: std.http.Status, message: []const u8) !void {
    var buffer: [2048]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buffer);
    const kind = if (status.class() == .server_error) "server_error" else "invalid_request_error";
    try std.json.Stringify.value(.{ .@"error" = .{ .message = message, .type = kind } }, .{}, &w);
    try request.respond(w.buffered(), .{ .status = status, .keep_alive = false, .extra_headers = &json_type });
}

fn finishReason(a: answer.Answer) []const u8 {
    return switch (a.reason) {
        .end, .stop => "stop",
        .limit, .context, .interrupted => "length",
    };
}

const Usage = struct {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
    prompt_tokens_details: struct { cached_tokens: usize },

    fn of(a: answer.Answer) Usage {
        return .{
            .prompt_tokens = a.prompt_tokens,
            .completion_tokens = a.count,
            .total_tokens = a.prompt_tokens + a.count,
            .prompt_tokens_details = .{ .cached_tokens = a.reused },
        };
    }
};

/// The length of `text` without a character that has only begun. `text` begins with a whole one.
fn wholeCharacters(text: []const u8) usize {
    for (1..@min(4, text.len + 1)) |back| {
        const at = text.len - back;
        if (text[at] & 0xC0 == 0x80) continue;
        const size = std.unicode.utf8ByteSequenceLength(text[at]) catch return text.len;
        return if (size > back) at else text.len;
    }
    return text.len;
}

/// The fields of a request that zlama understands. Those that would change the answer in a way it cannot
/// provide are refused, and others are ignored.
const Parsed = struct {
    messages: []const chat.Message,
    stream: bool = false,
    include_usage: bool = false,
    max_tokens: ?u32 = null,
    stops: []const []const u8 = &.{},
    sampling: sampling.Settings,
    has_seed: bool = false,

    const Error = error{ Refused, OutOfMemory };

    fn parse(arena: std.mem.Allocator, body: []const u8, defaults: args.Generate, diag: *Diagnostic) Error!Parsed {
        const root = std.json.parseFromSliceLeaky(std.json.Value, arena, body, .{}) catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => diag.fail(error.Refused, "the request is not valid JSON", .{}),
        };
        if (root != .object) return diag.fail(error.Refused, "the request must be a JSON object", .{});
        const o = root.object;

        for ([_][]const u8{ "tools", "functions", "response_format", "logprobs", "audio" }) |name| {
            const value = o.get(name) orelse continue;
            const is_empty = switch (value) {
                .null => true,
                .bool => |b| !b,
                .array => |a| a.items.len == 0,
                // The default of `response_format`.
                .object => |f| if (f.get("type")) |t| t == .string and std.mem.eql(u8, t.string, "text") else false,
                else => false,
            };
            if (!is_empty) return diag.fail(error.Refused, "'{s}' is not supported", .{name});
        }
        if (try number(o, "n", 1, 1 << 20, diag)) |n| if (n != 1)
            return diag.fail(error.Refused, "only one answer at a time is supported, so 'n' must be 1", .{});

        var p: Parsed = .{
            .messages = try readMessages(arena, o, diag),
            .max_tokens = defaults.max_tokens,
            .sampling = .{
                .temperature = defaults.temperature,
                .top_k = defaults.top_k,
                .top_p = defaults.top_p,
                .min_p = defaults.min_p,
                .seed = defaults.seed orelse 0,
            },
            .has_seed = defaults.seed != null,
        };
        p.stream = try flag(o, "stream", diag);
        if (o.get("stream_options")) |options| if (options == .object) {
            p.include_usage = try flag(options.object, "include_usage", diag);
        };
        for ([_][]const u8{ "max_tokens", "max_completion_tokens" }) |name| {
            if (try number(o, name, 1, std.math.maxInt(u32), diag)) |n| p.max_tokens = @intFromFloat(n);
        }
        if (try number(o, "temperature", 0, 10, diag)) |t| p.sampling.temperature = @floatCast(t);
        if (try number(o, "top_p", 0, 1, diag)) |t| p.sampling.top_p = @floatCast(t);
        if (try number(o, "min_p", 0, 1, diag)) |t| p.sampling.min_p = @floatCast(t);
        if (try number(o, "top_k", 0, 1 << 24, diag)) |t| p.sampling.top_k = @intFromFloat(t);
        if (o.get("seed")) |seed| switch (seed) {
            .null => {},
            .integer => |i| {
                p.sampling.seed = @bitCast(i);
                p.has_seed = true;
            },
            else => return diag.fail(error.Refused, "'seed' must be a whole number", .{}),
        };
        p.stops = try readStops(arena, o, defaults, diag);
        return p;
    }

    fn flag(o: std.json.ObjectMap, name: []const u8, diag: *Diagnostic) Error!bool {
        const value = o.get(name) orelse return false;
        return switch (value) {
            .null => false,
            .bool => |b| b,
            else => diag.fail(error.Refused, "'{s}' must be true or false", .{name}),
        };
    }

    fn number(o: std.json.ObjectMap, name: []const u8, min: f64, max: f64, diag: *Diagnostic) Error!?f64 {
        const value: f64 = switch (o.get(name) orelse return null) {
            .null => return null,
            .integer => |i| @floatFromInt(i),
            .float => |f| f,
            else => std.math.nan(f64),
        };
        if (value >= min and value <= max) return value;
        return diag.fail(error.Refused, "'{s}' must be a number from {d} to {d}", .{ name, min, max });
    }

    fn readStops(arena: std.mem.Allocator, o: std.json.ObjectMap, defaults: args.Generate, diag: *Diagnostic) Error![]const []const u8 {
        var stops: std.ArrayList([]const u8) = .empty;
        if (defaults.stop) |stop| try stops.append(arena, stop);
        const limit = stops.items.len + max_stops;
        switch (o.get("stop") orelse .null) {
            .null => {},
            .string => |s| try stops.append(arena, s),
            .array => |a| for (a.items) |item| {
                if (item != .string or stops.items.len == limit)
                    return diag.fail(error.Refused, "'stop' must be a text or up to {d} texts", .{max_stops});
                try stops.append(arena, item.string);
            },
            else => return diag.fail(error.Refused, "'stop' must be a text or up to {d} texts", .{max_stops}),
        }
        for (stops.items) |stop| if (stop.len == 0)
            return diag.fail(error.Refused, "a text in 'stop' is empty", .{});
        return stops.items;
    }

    fn readMessages(arena: std.mem.Allocator, o: std.json.ObjectMap, diag: *Diagnostic) Error![]const chat.Message {
        const list = o.get("messages") orelse std.json.Value.null;
        if (list != .array or list.array.items.len == 0)
            return diag.fail(error.Refused, "'messages' must be a list with at least one message", .{});
        const messages = try arena.alloc(chat.Message, list.array.items.len);
        for (messages, list.array.items, 0..) |*m, item, i| {
            if (item != .object) return diag.fail(error.Refused, "message {d} is not an object", .{i});
            const role = item.object.get("role") orelse std.json.Value.null;
            if (role != .string) return diag.fail(error.Refused, "message {d} has no 'role'", .{i});
            m.role = std.meta.stringToEnum(chat.Role, role.string) orelse
                if (std.mem.eql(u8, role.string, "developer")) .system else return diag.fail(error.Refused, "the role {f} is not supported", .{Diagnostic.quoted(role.string)});
            m.content = try readContent(arena, item.object.get("content") orelse .null, i, diag);
        }
        if (messages[messages.len - 1].role == .assistant)
            return diag.fail(error.Refused, "the last message must not be from the assistant", .{});
        return messages;
    }

    fn readContent(arena: std.mem.Allocator, content: std.json.Value, index: usize, diag: *Diagnostic) Error![]const u8 {
        switch (content) {
            .string => |s| return s,
            .array => |parts| {
                var text: std.ArrayList(u8) = .empty;
                for (parts.items) |part| {
                    const piece = if (part == .object) part.object.get("text") orelse std.json.Value.null else std.json.Value.null;
                    if (piece != .string) return diag.fail(error.Refused, "message {d} has a part that is not text, such as an image, which is not supported", .{index});
                    try text.appendSlice(arena, piece.string);
                }
                return text.items;
            },
            else => return diag.fail(error.Refused, "message {d} has no text in 'content'", .{index}),
        }
    }
};

test "requests are checked" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var diag: Diagnostic = .{};
    const p = try Parsed.parse(a,
        \\{"model":"x","messages":[{"role":"system","content":"s"},{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}],
        \\ "stream":true,"stream_options":{"include_usage":true},"max_tokens":7,"temperature":0.5,"seed":-3,"stop":["x","y"],"unknown":{},"tools":[]}
    , .{ .stop = "z" }, &diag);
    try std.testing.expectEqualDeep(&[_]chat.Message{ .{ .role = .system, .content = "s" }, .{ .role = .user, .content = "ab" } }, p.messages);
    try std.testing.expect(p.stream and p.include_usage and p.has_seed);
    try std.testing.expectEqual(7, p.max_tokens.?);
    try std.testing.expectEqual(0.5, p.sampling.temperature);
    try std.testing.expectEqualDeep(&[_][]const u8{ "z", "x", "y" }, p.stops);

    const hi = "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]";
    for ([_][]const u8{
        "",                                                              "[]",                                   "{}",                                                    "{" ++ hi,
        "{" ++ hi ++ ",\"n\":2}",                                        "{" ++ hi ++ ",\"tools\":[{}]}",        "{" ++ hi ++ ",\"temperature\":-1}",                     "{" ++ hi ++ ",\"temperature\":\"1\"}",
        "{" ++ hi ++ ",\"max_tokens\":0}",                               "{" ++ hi ++ ",\"max_tokens\":1e300}",  "{" ++ hi ++ ",\"stop\":\"\"}",                          "{" ++ hi ++ ",\"stop\":[1]}",
        "{" ++ hi ++ ",\"stream\":1}",                                   "{" ++ hi ++ ",\"seed\":0.5}",          "{\"messages\":[]}",                                     "{\"messages\":[1]}",
        "{\"messages\":[{\"role\":\"a\"}]}",                             "{\"messages\":[{\"role\":\"user\"}]}", "{\"messages\":[{\"role\":\"tool\",\"content\":\"\"}]}", "{\"messages\":[{\"role\":\"assistant\",\"content\":\"x\"}]}",
        "{" ++ hi ++ ",\"response_format\":{\"type\":\"json_object\"}}",
    }) |bad| {
        diag = .{};
        try std.testing.expectError(error.Refused, Parsed.parse(a, bad, .{}, &diag));
        try std.testing.expect(diag.message().len > 0);
    }
}

test "characters are sent whole" {
    try std.testing.expectEqual(0, wholeCharacters(""));
    try std.testing.expectEqual(3, wholeCharacters("abc"));
    try std.testing.expectEqual(4, wholeCharacters("a€"));
    try std.testing.expectEqual(1, wholeCharacters("a€"[0..3]));
    try std.testing.expectEqual(1, wholeCharacters("a€"[0..2]));
    try std.testing.expectEqual(0, wholeCharacters("😀"[0..3]));
    try std.testing.expectEqual(4, wholeCharacters("😀"));
}
