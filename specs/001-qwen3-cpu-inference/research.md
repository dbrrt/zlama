# Research: Qwen3 Text Generation on CPU

**Date**: 2026-12-22. Measurements were taken on the reference machine, on mains power, in the
"balanced" power profile, with other programs running (load average 7 to 14). They use two
repetitions and 32 generated tokens. Treat them as **provisional**: they guide the design, and are
not the baseline for SC-003 and SC-004.

## R1. Reference build

**Decision**: pin llama.cpp `v1.2.0`, commit `7b923e60af99239b876f33c192b736623ab573cf`, built with
`GGML_NATIVE=ON`, `CMAKE_BUILD_TYPE=Release`, CPU backend only.

**Rationale**: it is the latest release (2026-12-16) and builds on the reference machine with the
installed GCC. It contains a dedicated AVX-VNNI kernel for Q4_K, so it is a fair opponent.

**Alternatives considered**: an older commit without that kernel would be easier to beat, but the
comparison would mislead.

## R2. Provisional baseline and limits

Target model, llama.cpp at the pinned commit:

| Threads | Repacking | pp512 (tokens/s) | tg32 (tokens/s) | Peak memory |
|--------:|-----------|-----------------:|----------------:|------------:|
| 6 | on | 87.28 ± 1.50 | 12.94 ± 0.21 | not measured |
| 14 | on | 114.75 ± 0.53 | 13.91 ± 0.13 | not measured |
| 14 (second run) | on | 113.47 ± 2.36 | 13.59 ± 0.25 | 4.16 GiB |
| 14 | off | 80.68 ± 1.91 | 13.97 ± 0.14 | 2.53 GiB |

Read bandwidth, measured with a Zig probe pinned to one thread per core (best of 4):

| Cores | GB/s |
|-------|-----:|
| 1 performance core | 23.7 |
| 6 performance cores | 55.3 |
| 8 efficient cores | 38.1 |
| 6 performance + 8 efficient | 60.8 |

Findings:

- The weights take 2.49 GB: 1,765 MB in Q4_K, 725 MB in Q6_K and 1 MB in F32. Each generated token
  reads nearly all of them, so 60.8 GB/s limits generation to about 24 tokens/s on this machine.
- llama.cpp generates at about 14 tokens/s, or roughly 35 GB/s. Generation therefore has headroom
  below the bandwidth limit. We do not yet know what holds llama.cpp back.
- Repacking raises its prompt processing by about 41%, does not help its generation, and adds about
  1.6 GiB of peak memory, because the original and the packed weights are both resident.
- On x86, llama.cpp repacks Q4_K but not Q6_K. Q6_K holds 29% of the bytes (`ffn_down` in some
  layers, the embedding, and some `attn_v`), so its prompt processing still uses one-row dot
  products there.

## R3. Weight layout

**Decision**: pack Q4_K and Q6_K matrices at load time into groups of 8 rows, interleaved in 4-byte
steps along each row. Use the same packed data for prompt processing and generation. Pack into
anonymous memory, and release the file's pages with `madvise` after each tensor is packed. Keep the
token embedding mapped in its original layout for row lookup, and pack a second copy for output.

**Rationale**: `vpdpbusd` consumes 4 bytes per 32-bit lane. llama.cpp interleaves in 8-byte steps
and so has to shuffle every weight vector before use; 4-byte steps remove that work. Releasing file
pages avoids holding the weights twice, which is where llama.cpp spends its extra 1.6 GiB. The
packed form keeps 4-bit and 6-bit values, since widening them would raise memory traffic.

**Alternatives considered**: using the file layout directly gives the fastest start and lowest
memory, but R2 shows what it costs in prompt processing. Caching packed weights on disk would
remove the packing time, but adds a file format and cache invalidation; reconsider it if load time
becomes a problem.

## R4. Activation format

**Decision**: quantise activations exactly as llama.cpp does: its Q8_K scheme (blocks of 256, one
float scale, sums of 16) for Q4_K and Q6_K weights, its Q8_0 scheme for Q8_0 weights, and
conversion to F16 for F16 weights.

**Rationale**: the integer part of each dot product is then identical to the reference, so
differences come only from the order of floating-point sums and from approximated functions. This
makes FR-020 achievable and verification failures easier to trace.

**Alternatives considered**: per-row 8-bit activation scales are cheaper but change the results.

## R5. SIMD from Zig

**Decision**: use `@Vector` for general code. Use one small inline-assembly wrapper for
`vpdpbusd`, with a `vpmaddubsw` + `vpmaddwd` path when AVX-VNNI is absent. Select the path at
compile time from the target CPU, and check at startup that the CPU supports it. Always build with
the LLVM backend (`use_llvm = true`).

**Rationale**, all checked with Zig 0.16.0:

- LLVM turned a plain widening `@Vector` dot product into `vpdpbusd` by itself, but relying on
  pattern matching in the hot path is fragile. The wrapper makes the instruction explicit.
- Zig's own x86-64 backend, the default in Debug mode, rejects the `{vex}` prefix that AVX-VNNI
  needs ("invalid mnemonic"). Debug and test builds must therefore use LLVM too.
- The fallback cannot saturate: the largest pair sum is 2 × 63 × 128 = 16,128, below 32,767.

**Alternatives considered**: choosing the path at run time suits distributed binaries, but this
version is built from source on the machine that runs it.

## R6. Threads on hybrid cores

**Decision**: a persistent pool with threads pinned to cores. Work is claimed in small chunks from
an atomic counter, with chunk edges aligned to 8 rows. Threads spin briefly between operations,
then sleep on a futex. The default uses one thread per physical core and leaves out cores without
L3. Prompt processing and generation have separate thread counts.

**Rationale**: the machine has 6 performance cores with two hardware threads each (CPUs 0–11), 8
efficient cores (12–19) and 2 low-power cores without L3 (20–21). Efficient cores are slower, so
equal shares would leave performance cores waiting. Six cores already reach 91% of peak bandwidth,
so generation may do best with fewer threads than prompt processing. Core types are read from
`/sys/devices/cpu_core/cpus`, `/sys/devices/cpu_atom/cpus` and the per-CPU cache entries;
`cpu_capacity` is not usable, as it reports 1024 for every CPU.

**Alternatives considered**: `std.Io` task scheduling targets I/O concurrency and gives no control
over pinning or spinning. Unpinned threads could land on the low-power cores.

## R7. Memory during generation

**Decision**: compute all sizes from the model settings, context size, batch size and thread count,
then reserve them once at session creation. Functions that process or generate tokens take no
allocator. The key/value cache stores F16. The prompt is processed in batches of up to 512 tokens.

**Rationale**: F16 and 512 match the `llama-bench` defaults. The cache for the target model takes
604 MB at 4,096 tokens, and would take about 38.7 GB at the model's full 262,144, which is why
FR-014 limits the default. Memory is touched when reserved, so failures appear before generation.

**Alternatives considered**: growing the cache on demand breaks principle IV.

## R8. Tokeniser

**Decision**: implement byte-level BPE with the `qwen2` splitting rules by hand, without a regular
expression engine. Accept only `tokenizer.ggml.model = gpt2` with `tokenizer.ggml.pre = qwen2`.
Generate the Unicode letter, number and whitespace tables from the pinned llama.cpp source, with a
script whose output is committed.

**Rationale**: Zig's standard library has no Unicode category tables. Taking them from the
reference makes tokenisation comparable character by character. llama.cpp also uses a hand-written
splitter for this pattern.

**Alternatives considered**: tables from the current Unicode release could disagree with the
reference on newer characters.

## R9. Verification data

**Decision**: a small C++ development tool, linked to the pinned llama.cpp library, writes for each
prompt its tokens, the greedy output, and the 16 highest scores at each generated position. The
result is committed as JSON Lines. `zlama verify` feeds the reference tokens to zlama and compares
its choice at each position. The near-tie tolerance is set from measurements once the scalar
version runs, and recorded with the data.

**Rationale**: feeding reference tokens keeps later positions comparable after a difference. Sixteen
scores suffice: a zlama choice outside the reference's top 16 is a failure in any case.

**Alternatives considered**: comparing printed text hides everything after the first difference.
Full score lists would need about 600 KB per position.

## R10. Benchmark definitions

**Decision**: follow `test_prompt` and `test_gen` in the pinned `llama-bench`: random tokens, no
tokenising or sampling in the timed section, an empty cache for each repetition, an untimed warm-up,
and one token at a time for generation. Defaults are 512, 128 and 5 repetitions. A comparison script
alternates the two programs, never runs them together, and sweeps thread counts for each.

**Rationale**: any other definition would not be comparable. Alternating spreads the effect of
temperature changes over both programs.

## R11. Test models

**Decision**: `Qwen3-0.6B-Q8_0.gguf` (639 MB, from `Qwen/Qwen3-0.6B-GGUF`) for quick tests and Q8_0,
and `Qwen3-0.6B-f16.gguf` (1.5 GB, from `ggml-org/Qwen3-0.6B-GGUF`) for F16.

**Rationale**: both exist today and have the same architecture as the target model. They will be
downloaded during implementation, checked by SHA-256 and kept outside the repository.
