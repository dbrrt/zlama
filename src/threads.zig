//! Threads that share out the work of one calculation, pinned to cores of different speeds.
//!
//! Work is claimed in small pieces from a shared counter, so slower cores simply take fewer pieces.

const std = @import("std");
const builtin = @import("builtin");
const linux = std.os.linux;
const Diagnostic = @import("Diagnostic.zig");

pub const max_threads = 256;

const is_linux = builtin.os.tag == .linux;
const Affinity = if (is_linux) linux.cpu_set_t else void;

/// Sleeping until another thread changes a value.
const futex = struct {
    /// Returns at the latest when `wake` is called. Does not sleep if the value is not `expected`.
    fn wait(value: *std.atomic.Value(u32), expected: u32) void {
        if (is_linux) {
            _ = linux.futex_4arg(&value.raw, .{ .cmd = .WAIT, .private = true }, expected, null);
        } else if (builtin.os.tag.isDarwin()) {
            _ = std.c.__ulock_wait2(.{ .op = .COMPARE_AND_WAIT, .NO_ERRNO = true }, &value.raw, expected, 0, 0);
        } else @compileError("zlama does not support this operating system");
    }

    fn wake(value: *std.atomic.Value(u32)) void {
        if (is_linux) {
            _ = linux.futex_3arg(&value.raw, .{ .cmd = .WAKE, .private = true }, 1);
        } else _ = std.c.__ulock_wake(.{ .op = .COMPARE_AND_WAIT, .NO_ERRNO = true }, &value.raw, 0);
    }
};

/// The CPUs that the calling thread may run on. A pool pins the thread that creates it, and threads that this
/// one starts later would inherit that.
pub const AllowedCpus = struct {
    set: Affinity,

    pub fn current() AllowedCpus {
        var a: AllowedCpus = .{ .set = if (is_linux) @splat(0) else {} };
        if (is_linux) _ = linux.sched_getaffinity(0, @sizeOf(linux.cpu_set_t), &a.set);
        return a;
    }

    /// Lets the calling thread run on all of them.
    pub fn apply(a: *const AllowedCpus) void {
        if (is_linux) linux.sched_setaffinity(0, &a.set) catch {};
    }
};

/// The CPUs of this machine in the order in which threads are placed on them.
pub const Topology = struct {
    order: [max_threads]u16 = undefined,
    /// CPUs that may be used at all.
    count: usize = 0,
    /// One CPU per fast core comes first, then one per efficient core.
    performance: usize = 0,
    efficient: usize = 0,

    /// Reads the layout from `/sys`. CPUs that this process may not run on are left out.
    /// Other systems than Linux only tell the number of CPUs.
    pub fn detect(io: std.Io) Topology {
        if (!is_linux) return .uniform(std.Thread.getCpuCount() catch 1);
        var allowed: linux.cpu_set_t = @splat(0);
        _ = linux.sched_getaffinity(0, @sizeOf(linux.cpu_set_t), &allowed);
        var efficient: CpuSet = .initEmpty();
        readCpuList(io, "/sys/devices/cpu_atom/cpus", &efficient);

        var t: Topology = .{};
        // 0: fast cores, 1: efficient cores, 2: second threads of a core, 3: cores without L3.
        var kinds: [max_threads]u8 = undefined;
        for (&kinds, 0..) |*kind, cpu| kind.* = if (isAllowed(&allowed, cpu)) kindOf(io, cpu, &efficient) else 255;
        for (0..4) |wanted| for (kinds, 0..) |kind, cpu| {
            if (kind != wanted) continue;
            t.order[t.count] = @intCast(cpu);
            t.count += 1;
            if (kind == 0) t.performance += 1;
            if (kind == 1) t.efficient += 1;
        };
        return t;
    }

    fn uniform(cpus: usize) Topology {
        var t: Topology = .{ .count = @min(cpus, max_threads) };
        t.performance = t.count;
        for (&t.order, 0..) |*cpu, i| cpu.* = @intCast(i);
        return t;
    }

    /// For prompts, where the calculation is the limit: one thread per core, without the slow cores that
    /// lack L3.
    pub fn defaultCount(t: *const Topology) usize {
        return @max(1, t.performance + t.efficient);
    }

    /// For generation, where memory is the limit. More efficient cores add no bandwidth, but every step
    /// waits for the slowest of them. The measured sweeps are in
    /// specs/001-qwen3-cpu-inference/benchmarks.md.
    pub fn defaultGeneration(t: *const Topology) usize {
        return if (t.performance == 0) t.defaultCount() else t.performance + t.efficient / 4;
    }

    const CpuSet = std.StaticBitSet(max_threads);

    fn isAllowed(set: *const linux.cpu_set_t, cpu: usize) bool {
        const bits = @bitSizeOf(usize);
        return cpu / bits < set.len and set[cpu / bits] >> @intCast(cpu % bits) & 1 == 1;
    }

    fn kindOf(io: std.Io, cpu: usize, efficient: *const CpuSet) u8 {
        var path: [96]u8 = undefined;
        var siblings: CpuSet = .initEmpty();
        readCpuList(io, std.fmt.bufPrint(&path, "/sys/devices/system/cpu/cpu{d}/topology/thread_siblings_list", .{cpu}) catch unreachable, &siblings);
        const l3 = std.fmt.bufPrint(&path, "/sys/devices/system/cpu/cpu{d}/cache/index3", .{cpu}) catch unreachable;
        const has_l3 = if (std.Io.Dir.cwd().access(io, l3, .{})) true else |_| false;
        // Without any L3 in the machine, its absence says nothing. Only hybrid machines have both.
        if (!has_l3 and efficient.isSet(cpu)) return 3;
        if (siblings.findFirstSet()) |first| if (first != cpu) return 2;
        return @intFromBool(efficient.isSet(cpu));
    }

    fn readCpuList(io: std.Io, path: []const u8, set: *CpuSet) void {
        var buffer: [1024]u8 = undefined;
        parseCpuList(std.Io.Dir.cwd().readFile(io, path, &buffer) catch return, set);
    }

    /// Parses lists such as "0-3,8,10-11".
    fn parseCpuList(text: []const u8, set: *CpuSet) void {
        var parts = std.mem.tokenizeAny(u8, text, ", \n");
        while (parts.next()) |part| {
            const dash = std.mem.indexOfScalar(u8, part, '-');
            const first = std.fmt.parseInt(usize, part[0 .. dash orelse part.len], 10) catch return;
            const last = if (dash) |d| std.fmt.parseInt(usize, part[d + 1 ..], 10) catch return else first;
            if (last >= max_threads or first > last) return;
            for (first..last + 1) |cpu| set.set(cpu);
        }
    }
};

/// The calling thread takes part as thread 0, so a pool of one starts no thread.
pub const Pool = struct {
    gpa: std.mem.Allocator,
    workers: []Worker,
    old_affinity: Affinity,

    /// Job number in the upper bits and number of active threads in the lower ones. Together they
    /// tell a thread whether it takes part, so one that does not never looks at `job`.
    ticket: std.atomic.Value(u32) align(std.atomic.cache_line) = .init(0),
    job: Job = undefined,
    /// The next piece of work to claim.
    next: std.atomic.Value(usize) align(std.atomic.cache_line) = .init(0),
    pending: std.atomic.Value(u32) align(std.atomic.cache_line) = .init(0),

    const Job = struct {
        context: *const anyopaque,
        run: *const fn (context: *const anyopaque, thread: usize) void,
    };

    const Worker = struct {
        handle: std.Thread = undefined,
        cpu: u16,
        asleep: std.atomic.Value(u32) align(std.atomic.cache_line) = .init(0),
    };

    const active_bits = 10;
    const active_mask = (1 << active_bits) - 1;
    /// About 0.1 ms, which covers the gaps between operations and between tokens.
    const spins = 4000;

    /// Starts one thread on each of the first `count` CPUs of `topology`.
    pub fn init(gpa: std.mem.Allocator, topology: *const Topology, count: usize) !*Pool {
        std.debug.assert(count >= 1 and count <= topology.count);
        const pool = try gpa.create(Pool);
        errdefer gpa.destroy(pool);
        const workers = try gpa.alloc(Worker, count);
        errdefer gpa.free(workers);
        for (workers, topology.order[0..count]) |*worker, cpu| worker.* = .{ .cpu = cpu };
        pool.* = .{ .gpa = gpa, .workers = workers, .old_affinity = if (is_linux) @splat(0) else {} };
        if (is_linux) _ = linux.sched_getaffinity(0, @sizeOf(linux.cpu_set_t), &pool.old_affinity);

        var started: usize = 1;
        errdefer pool.stop(started);
        while (started < count) : (started += 1) {
            workers[started].handle = try std.Thread.spawn(.{ .stack_size = 1 << 20 }, work, .{ pool, started });
        }
        pin(workers[0].cpu);
        return pool;
    }

    pub fn deinit(pool: *Pool) void {
        pool.stop(pool.workers.len);
        if (is_linux) linux.sched_setaffinity(0, &pool.old_affinity) catch {};
        pool.gpa.free(pool.workers);
        pool.gpa.destroy(pool);
    }

    fn stop(pool: *Pool, started: usize) void {
        // No thread belongs to a job without threads, so it means the end.
        pool.publish(0, started);
        for (pool.workers[1..started]) |*worker| worker.handle.join();
    }

    /// Runs `function(context, begin, end, thread)` on up to `threads` threads until all of `items`
    /// is covered by ranges of at most `piece` items. Returns when all are done.
    pub fn forRanges(
        pool: *Pool,
        threads: usize,
        items: usize,
        piece: usize,
        context: anytype,
        comptime function: fn (context: @TypeOf(context), begin: usize, end: usize, thread: usize) void,
    ) void {
        if (items == 0) return;
        const active = @min(threads, pool.workers.len, std.math.divCeil(usize, items, piece) catch unreachable);
        if (active <= 1) return function(context, 0, items, 0);

        const Shared = struct {
            pool: *Pool,
            items: usize,
            piece: usize,
            context: @TypeOf(context),

            fn run(erased: *const anyopaque, thread: usize) void {
                const s: *const @This() = @ptrCast(@alignCast(erased));
                while (true) {
                    const begin = s.pool.next.fetchAdd(s.piece, .monotonic);
                    if (begin >= s.items) return;
                    function(s.context, begin, @min(begin + s.piece, s.items), thread);
                }
            }
        };
        const shared: Shared = .{ .pool = pool, .items = items, .piece = piece, .context = context };
        pool.job = .{ .context = &shared, .run = Shared.run };
        pool.next.store(0, .monotonic);
        pool.pending.store(@intCast(active - 1), .monotonic);
        pool.publish(active, active);
        Shared.run(&shared, 0);

        var waited: usize = 0;
        while (pool.pending.load(.acquire) != 0) : (waited += 1) {
            std.atomic.spinLoopHint();
            // Another program may have taken the core of a thread that has work left.
            if (waited > spins) std.Thread.yield() catch {};
        }
    }

    fn publish(pool: *Pool, active: usize, wake: usize) void {
        const old = pool.ticket.load(.monotonic);
        pool.ticket.store((old | active_mask) +% 1 | @as(u32, @intCast(active)), .seq_cst);
        for (pool.workers[1..@max(1, wake)]) |*worker| {
            if (worker.asleep.load(.seq_cst) == 0) continue;
            worker.asleep.store(0, .seq_cst);
            futex.wake(&worker.asleep);
        }
    }

    fn work(pool: *Pool, index: usize) void {
        const worker = &pool.workers[index];
        pin(worker.cpu);
        var seen: u32 = 0;
        while (true) {
            const ticket = pool.waitForTicket(worker, seen);
            seen = ticket;
            const active = ticket & active_mask;
            if (active == 0) return;
            if (index >= active) continue;
            pool.job.run(pool.job.context, index);
            _ = pool.pending.fetchSub(1, .release);
        }
    }

    fn waitForTicket(pool: *Pool, worker: *Worker, seen: u32) u32 {
        while (true) {
            for (0..spins) |_| {
                const ticket = pool.ticket.load(.acquire);
                if (ticket != seen) return ticket;
                std.atomic.spinLoopHint();
            }
            // Either this sees the new ticket, or `publish` sees that this thread is asleep.
            worker.asleep.store(1, .seq_cst);
            if (pool.ticket.load(.seq_cst) == seen)
                futex.wait(&worker.asleep, 1);
            worker.asleep.store(0, .seq_cst);
        }
    }

    fn pin(cpu: u16) void {
        if (!is_linux) return;
        const bits = @bitSizeOf(usize);
        var set: linux.cpu_set_t = @splat(0);
        set[cpu / bits] = @as(usize, 1) << @intCast(cpu % bits);
        // Without permission to pin, the threads still work, only less evenly.
        linux.sched_setaffinity(0, &set) catch {};
    }
};

/// Finds the thread counts for generation and for prompts, and checks the ones the user chose.
pub fn counts(t: *const Topology, generation: ?u32, batch: ?u32, diag: *Diagnostic) error{TooManyThreads}![2]usize {
    for ([_]?u32{ generation, batch }) |wanted| {
        if ((wanted orelse 1) > t.count)
            return diag.fail(error.TooManyThreads, "{d} threads were requested, but only {d} CPUs are available", .{ wanted.?, t.count });
    }
    return .{
        generation orelse t.defaultGeneration(),
        batch orelse generation orelse t.defaultCount(),
    };
}

test "every item is processed once, for changing numbers of threads" {
    const gpa = std.testing.allocator;
    const topology: Topology = .detect(std.testing.io);
    try std.testing.expect(topology.count >= 1);
    const pool: *Pool = try .init(gpa, &topology, @min(8, topology.count));
    defer pool.deinit();

    const Counter = struct {
        visits: [1000]std.atomic.Value(u32) = @splat(.init(0)),
        fn visit(c: *@This(), begin: usize, end: usize, _: usize) void {
            for (c.visits[begin..end]) |*v| _ = v.fetchAdd(1, .monotonic);
        }
    };
    var counter: Counter = .{};
    for (0..3000) |round| {
        // Some pauses are long enough for the threads to fall asleep.
        if (round % 1000 == 999) try std.testing.io.sleep(.fromMilliseconds(5), .awake);
        pool.forRanges(1 + round % 9, counter.visits.len, 1 + round % 40, &counter, Counter.visit);
    }
    for (&counter.visits) |*v| try std.testing.expectEqual(3000, v.load(.monotonic));
}

test "CPU lists, and thread counts" {
    var set: Topology.CpuSet = .initEmpty();
    Topology.parseCpuList("0-2,5,10-11\n", &set);
    try std.testing.expectEqual(6, set.count());
    try std.testing.expect(set.isSet(11) and !set.isSet(3));

    var diag: Diagnostic = .{};
    const t: Topology = .{ .count = 22, .performance = 6, .efficient = 8 };
    try std.testing.expectEqual([2]usize{ 8, 14 }, try counts(&t, null, null, &diag));
    try std.testing.expectEqual([2]usize{ 3, 3 }, try counts(&t, 3, null, &diag));
    try std.testing.expectEqual([2]usize{ 3, 22 }, try counts(&t, 3, 22, &diag));
    try std.testing.expectError(error.TooManyThreads, counts(&t, 23, null, &diag));
}
