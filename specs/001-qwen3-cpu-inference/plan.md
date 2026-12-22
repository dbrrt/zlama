# Implementation Plan: Qwen3 Text Generation on CPU

**Branch**: `001-qwen3-cpu-inference` | **Date**: 2026-12-22 | **Spec**: [spec.md](./spec.md)

## Summary

Build a Zig command-line program that runs Qwen3 GGUF models on the CPU, matches a pinned llama.cpp
build token for token (apart from reported near-ties), and is at least as fast. A scalar version
comes first and is verified against the reference. Performance then comes from three choices backed
by [research.md](./research.md): weights packed for AVX-VNNI in both Q4_K and Q6_K, dynamic work
sharing pinned to the hybrid cores, and a single resident copy of the weights.

## Technical Context

**Language/Version**: Zig 0.16.0 (pinned), always using the LLVM backend

**Primary Dependencies**: Zig standard library only. Development tooling also uses llama.cpp
`v1.2.0` (`7b923e60af99239b876f33c192b736623ab573cf`), CMake and a C++ compiler.

**Storage**: read-only memory-mapped GGUF files

**Testing**: `zig build test` for unit, differential and damaged-file tests; `zlama verify` against
committed reference data

**Target Platform**: Linux on x86-64 with AVX2; AVX-VNNI used when the build target has it

**Project Type**: command-line program

**Performance Goals**: at least the reference build's speed for pp512 and tg128 on the reference
machine. Provisional reference values are 114 and 14 tokens/s. Memory bandwidth limits generation
to about 24 tokens/s.

**Constraints**: no heap allocation after a session is created; peak memory at most 10% above the
reference build with the same context size; model files are untrusted

**Scale/Scope**: one model family, five tensor formats, one prompt at a time, context of 4,096
tokens by default

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Principle | How the plan meets it | Before research | After design |
|-----------|-----------------------|:---:|:---:|
| I. Measured Performance | `zlama bench` and a comparison script against the pinned build (R1, R10). Research measurements are marked provisional. | Pass | Pass |
| II. Correct Before Fast | Milestone 2 verifies the scalar version. No optimised kernel is written before it passes. | Pass | Pass |
| III. Scalar Reference | `kernels/scalar.zig` implements every operation. Differential tests cover each SIMD kernel, and `--scalar` runs a whole model. | Pass | Pass |
| IV. No Allocation | Sessions reserve everything up front, and token functions take no allocator (R7). A test runs generation with an allocator that fails if called. | Pass | Pass |
| V. Standard Library Only | The program links nothing. C++ appears only in `tools/reference/`, which the normal build does not touch. | Pass | Pass |
| Constraints | Versions are pinned (R1). Parsers use explicit bounds checks and keep Zig's runtime safety on in every build mode. Models stay out of the repository. | Pass | Pass |

There are no violations.

## Milestones

Each milestone ends in something that can be checked.

1. **Load**: GGUF parsing, model validation and tokeniser. *Check*: damaged files are rejected
   (SC-008) and tokenisation matches the reference (SC-001).
2. **Correct**: scalar kernels for F32, Q4_K and Q6_K, single-threaded, with the `generate` and
   `verify` commands. *Check*: SC-002 passes with `--scalar`. The near-tie tolerance is set here.
3. **Measured**: the `bench` command and the comparison script. *Check*: a clean baseline for the
   reference build on an idle machine, with a thread sweep, replaces the provisional numbers.
4. **Fast**: thread pool, packed weights, then SIMD kernels, one change at a time with before and
   after results. The order follows profiling, starting with Q4_K and Q6_K matrix products.
   *Check*: SC-002 still passes, and SC-003 to SC-007 are met.
5. **More formats**: Q8_0 and F16. *Check*: User Story 4 passes with the 0.6B models.

## Project Structure

### Documentation (this feature)

```text
specs/001-qwen3-cpu-inference/
├── spec.md
├── plan.md                  # This file
├── research.md              # Decisions and measurements
├── data-model.md            # Data structures and validation rules
├── quickstart.md            # How to check that the feature works
├── contracts/
│   ├── cli.md               # Commands, options, output and exit codes
│   └── reference-data.md    # Verification file format
├── checklists/requirements.md
└── tasks.md                 # Created by /speckit-tasks
```

### Source Code (repository root)

```text
build.zig
build.zig.zon
src/
├── main.zig                 # Command dispatch
├── root.zig                 # Module shared by the program and the tests
├── Diagnostic.zig           # Readable error messages
├── cli/                     # generate.zig, bench.zig, verify.zig, args.zig
├── gguf.zig                 # File parsing and bounds checks
├── model.zig                # Qwen3 settings, tensor lookup, validation
├── tokenizer.zig            # Byte-level BPE, qwen2 splitting, streaming decode
├── unicode_tables.zig       # Generated from the pinned llama.cpp
├── chat.zig                 # Qwen3 single-message format
├── session.zig              # Reserved memory, key/value cache, token loop
├── forward.zig              # Qwen3 layers
├── threads.zig              # Core detection, pool, work sharing
├── pack.zig                 # Load-time weight packing
└── kernels/
    ├── formats.zig          # Block layouts
    ├── scalar.zig           # Reference implementation of every operation
    ├── x86.zig              # AVX2 and AVX-VNNI versions
    └── kernels.zig          # Selection between them
tests/
├── kernels_diff.zig         # SIMD against scalar
├── gguf_builder.zig         # Writes small GGUF files for the tests
├── gguf_damaged.zig         # Generated damaged files
├── model_loading.zig        # Tiny generated models and the target model
├── no_alloc.zig             # Generation with a failing allocator
└── reference/               # Prompts and committed reference data
tools/
├── reference/               # C++ tool, llama.cpp pin and build script
├── gen_unicode_tables.py
└── compare_bench.sh         # zlama against llama-bench
```

**Structure Decision**: one Zig package with one executable. Kernels are separate from the model
code, so each can be tested alone and the scalar version can be swapped in. Everything that needs
llama.cpp is under `tools/`.

## Main Risks

| Risk | Response |
|------|----------|
| Prompt processing parity: the reference already has a tuned AVX-VNNI kernel | Pack Q6_K as well and avoid the reference's shuffle step (R3). Profile before tuning further. |
| Generation may be limited by something other than what R2 suggests | Profile both programs in milestone 3 before choosing what to optimise. |
| Different rounding causes many near-ties | Keep the integer arithmetic identical (R4), and follow the reference's sum order in the scalar version where a difference shows up. |
| Laptop heat and background programs disturb results | Alternate the programs, record load and power profile, and repeat a run whose spread is too large. |
| Zig 0.16 differs from older documentation | Check the installed standard library source, not examples from the web. |
