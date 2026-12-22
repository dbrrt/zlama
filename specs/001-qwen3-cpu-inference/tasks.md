# Tasks: Qwen3 Text Generation on CPU

**Input**: Design documents from `specs/001-qwen3-cpu-inference/`

**Prerequisites**: plan.md, spec.md, research.md, data-model.md, contracts/, quickstart.md

**Tests**: included, because the constitution and the spec require them (principles III and IV,
FR-017 to FR-021, SC-007, SC-008).

**Organization**: grouped by user story. The phases follow the plan's milestones: US1 and US2 cover
"load" and "correct", US3 covers "measured" and "fast", and US4 covers "more formats".

## Format: `[ID] [P?] [Story] Description`

- **[P]**: can run in parallel (different files, no dependency on an unfinished task)
- **[Story]**: the user story the task belongs to
- `data-model.md` citations use `Entity.field`. The rules themselves are in that file.

## Phase 1: Setup

**Purpose**: a project that builds and runs its tests

- [ ] T001 Create `build.zig` and `build.zig.zon`: executable `zlama`, minimum Zig 0.16.0, `use_llvm = true` for every artifact including tests, a `test` step covering `src/` and `tests/`, and the git commit (with `-dirty`) and CPU features passed in as build options
- [ ] T002 Create `src/main.zig` with command dispatch, `--help` and `--version` as defined in `contracts/cli.md`
- [ ] T003 [P] Create `.gitignore` covering `.zig-cache/`, `zig-out/`, `*.gguf` and the llama.cpp checkout and build under `tools/reference/`
- [ ] T004 [P] Create `README.md` with the project's purpose, supported platform, build command and current status, with no performance claims

**Checkpoint**: `zig build` and `zig build test` succeed.

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: read and validate a model file, and define the scalar calculations

**⚠️ CRITICAL**: no user story can start before this phase is complete

- [ ] T005 Implement option parsing and the exit codes from `contracts/cli.md` in `src/cli/args.zig`, with unit tests for missing, repeated, conflicting and out-of-range options
- [ ] T006 Implement read-only file mapping and GGUF parsing in `src/gguf.zig`, with runtime safety on in every build mode. Enforce `data-model.md` `Model file.magic, version`, `Model file.metadata count, tensor count`, `Model file.metadata`, `Model file.tensors` and `Model file.alignment`
- [ ] T007 [P] Define the F32, F16, Q8_0, Q4_K and Q6_K block layouts in `src/kernels/formats.zig`, with compile-time size checks against `data-model.md` `Weights.Formats` and scalar decoding of one block of each
- [ ] T008 Implement damaged-file tests in `tests/gguf_damaged.zig`: build a small valid GGUF in memory, derive at least 50 damaged variants (truncation, oversized counts and lengths, bad offsets, overflow, duplicates), and require an error for each with no crash (SC-008)
- [ ] T009 Implement `src/model.zig`: read the settings, find the tensors, and enforce `data-model.md` `Model settings.layers`, `Model settings.width`, `Model settings.feed-forward width`, `Model settings.heads, key/value heads`, `Model settings.head size`, `Model settings.position base`, `Model settings.norm epsilon`, `Model settings.context limit` and `Model settings.vocabulary`, along with the architecture, position scaling, shape and row-length rules there. Reuse `token_embd` when `output` is absent, and name any unsupported item in the error (FR-005)
- [ ] T010 [P] Implement `tools/reference/build.sh`: fetch llama.cpp at the commit in `research.md` R1 into an ignored folder, check the commit hash, and build it with the flags from R1. Record the pin in `tools/reference/PIN`

**Checkpoint**: the target model's settings and tensors load, and damaged files are rejected.

---

## Phase 3: User Story 1 - Generate text from a prompt (Priority: P1) 🎯 MVP

**Goal**: one command turns a prompt into text, using scalar calculations only

**Independent Test**: `quickstart.md` step 1 with the target model. Expect slow but coherent output.

### Tests for User Story 1

- [ ] T011 [P] [US1] Write tokeniser tests in `src/tokenizer.zig`: contractions, digits, whitespace runs, several languages, emoji, invalid UTF-8, special tokens on and off, and characters split across tokens
- [ ] T012 [P] [US1] Write the no-allocation test in `tests/no_alloc.zig`: a tiny generated model, a session created normally, then prompt processing and generation with an allocator that fails if called, and a check that memory mappings do not grow (SC-007)

### Implementation for User Story 1

- [ ] T013 [US1] Write `tools/gen_unicode_tables.py`, which reads the pinned llama.cpp source from T010 and writes letter, number and whitespace range tables to `src/unicode_tables.zig`; commit the output
- [ ] T014 [US1] Implement `src/tokenizer.zig`: `qwen2` splitting, byte-level BPE, special-token handling, and streaming decode that holds back incomplete characters. Enforce the `data-model.md` `Tokeniser` rules, and accept only the tokeniser named in `research.md` R8
- [ ] T015 [P] [US1] Implement the Qwen3 single-message format in `src/chat.zig`, with an optional system message and user text kept free of special tokens (FR-009, FR-010). Test it against text rendered from the template in the target model
- [ ] T016 [P] [US1] Implement the scalar operations in `src/kernels/scalar.zig`: Q8_K activation quantisation as in `research.md` R4, dot products for F32, Q4_K × Q8_K and Q6_K × Q8_K, row decoding, RMS norm, rotary position encoding, softmax, SiLU and F16 conversion. Add unit tests with hand-checked values
- [ ] T017 [US1] Create `src/kernels/kernels.zig` as the single point through which the model code reaches the kernels, offering only the scalar set for now
- [ ] T018 [US1] Implement `src/session.zig`: size and reserve all memory at creation, touch it, and enforce `data-model.md` `Session.context size`, `Session.batch size`, `Session.key/value cache`, `Session.scratch memory` and `Session.position` and the session states. Report oversized prompts and failed reservations before generation (FR-015)
- [ ] T019 [US1] Implement the Qwen3 layers in `src/forward.zig`, single-threaded: attention with query and key norms, grouped key/value heads and the F16 cache, the gated feed-forward step, and the output scores
- [ ] T020 [US1] Implement `src/cli/generate.zig` per `contracts/cli.md`: prompt from argument, file or standard input, greedy choice, streamed output, all four stop reasons, interrupt handling and statistics on standard error. Accept `--scalar`
- [ ] T021 [US1] Run `quickstart.md` step 1 with the target model, check that two runs give the same text, and fix what fails

**Checkpoint**: zlama generates coherent text. T011 and T012 pass.

---

## Phase 4: User Story 2 - Verify output against llama.cpp (Priority: P2)

**Goal**: one command shows whether zlama agrees with the pinned reference build

**Independent Test**: `quickstart.md` step 4 passes, and fails with a position after a deliberate error

### Tests for User Story 2

- [ ] T022 [P] [US2] Write tests in `src/cli/verify.zig` using small made-up reference files: match, mismatch, near-tie on both sides of the tolerance, token outside the listed scores, wrong model hash, and missing model (exit code 77)

### Implementation for User Story 2

- [ ] T023 [P] [US2] Write at least 20 prompts with ids in `tests/reference/prompts.jsonl`, covering everything in FR-018
- [ ] T024 [P] [US2] Implement the C++ tool in `tools/reference/dump.cpp`, and `tools/reference/generate.sh` to run it on all prompts, writing the format in `contracts/reference-data.md`
- [ ] T025 [US2] Generate and commit `tests/reference/qwen3-4b-q4_k_m.jsonl` with the tolerance at 0. Run it twice, and with two thread counts, to learn whether the reference agrees with itself; record the result in `tests/reference/README.md`
- [ ] T026 [US2] Implement `src/cli/verify.zig` with the rules in `contracts/reference-data.md` and the options, output and exit codes in `contracts/cli.md`
- [ ] T027 [US2] Verify tokenisation of every prompt against the reference data, and fix differences in `src/tokenizer.zig` (SC-001)
- [ ] T028 [US2] Run `zlama verify --scalar` on the target model over all prompts, split with `--only` across processes. Trace each mismatch to its cause and fix it in `src/forward.zig` or `src/kernels/scalar.zig` (SC-002)
- [ ] T029 [US2] Set `near_tie_tolerance` from the score differences measured in T028, and explain the value in `tests/reference/README.md`. The tolerance must not hide an unexplained mismatch
- [ ] T030 [US2] Introduce a deliberate error in a local copy of `src/kernels/scalar.zig`, confirm that `verify` fails and names the position, and restore the file

**Checkpoint**: scalar output is verified. Optimisation may start (constitution, principle II).

---

## Phase 5: User Story 3 - Measure speed against llama.cpp (Priority: P3)

**Goal**: trustworthy comparisons, then at least the reference build's speed

**Independent Test**: `quickstart.md` step 5 reports both ratios at 1.0 or above

### Measuring

- [ ] T031 [P] [US3] Implement `src/cli/bench.zig` with the definitions in `research.md` R10 and the options and JSON in `contracts/cli.md`, with tests for the statistics and the JSON fields
- [ ] T032 [P] [US3] Implement `tools/compare_bench.sh`: alternate zlama and `llama-bench`, sweep thread counts for each, measure peak memory at equal context sizes, record load and power profile, and print the ratios (FR-026)
- [ ] T033 [US3] On an idle machine, record the reference build's baseline and zlama's scalar speed in `specs/001-qwen3-cpu-inference/benchmarks.md`, replacing the provisional values from `research.md` R2 as the target. Needs the user to close other programs
- [ ] T034 [US3] Profile both programs with `perf` for prompt processing and generation, record where the time goes in `specs/001-qwen3-cpu-inference/benchmarks.md`, and reorder T037 to T042 if the profile suggests it

### Tests for the optimised code

- [ ] T035 [P] [US3] Write the differential test harness in `tests/kernels_diff.zig`: random and extreme inputs, lengths that are not a multiple of the vector width, exact equality for integer results, and a written tolerance for floating-point results
- [ ] T036 [P] [US3] Write packing tests in `src/pack.zig`: every value survives packing, for row counts that are and are not multiples of 8, as required by `data-model.md` `Weights.Packed matrix`

### Making it fast

Each task records before and after results in `specs/001-qwen3-cpu-inference/benchmarks.md`, passes
the differential tests, and passes `zlama verify`.

- [ ] T037 [US3] Implement `src/threads.zig`: core detection, pinning, atomic chunk claiming, spin then futex sleep, and separate thread counts, following `research.md` R6 and the `data-model.md` `Thread pool` rules. Use it in `src/forward.zig`
- [ ] T038 [US3] Add AVX2 and AVX-VNNI dot products for Q4_K, Q6_K and F32 and the Q8_K quantiser in `src/kernels/x86.zig`, with the `vpdpbusd` wrapper from `research.md` R5. Select them in `src/kernels/kernels.zig`, keep `--scalar` working, and check CPU support at startup
- [ ] T039 [US3] Implement packing of Q4_K and Q6_K into 8-row groups in `src/pack.zig`, and release the file pages after each tensor as in `research.md` R3
- [ ] T040 [US3] Add packed matrix kernels for one activation row (generation) in `src/kernels/x86.zig`, with a scalar version of the same operation in `src/kernels/scalar.zig`
- [ ] T041 [US3] Add packed matrix kernels for several activation rows (prompt processing) in `src/kernels/x86.zig`, and process prompts in batches of 512 in `src/forward.zig`
- [ ] T042 [US3] Add SIMD versions of the remaining operations that the profile shows to matter (attention over the F16 cache, softmax, SiLU, RMS norm, rotary encoding) in `src/kernels/x86.zig`
- [ ] T043 [US3] Choose the default thread counts for both phases from a measured sweep, in `src/threads.zig`
- [ ] T044 [US3] On an idle machine, run `tools/compare_bench.sh` and record SC-003 to SC-006 in `specs/001-qwen3-cpu-inference/benchmarks.md`. If a target is missed, profile again and add tasks; do not change the target

**Checkpoint**: SC-002 still passes and SC-003 to SC-007 are met.

---

## Phase 6: User Story 4 - Use other Qwen3 precisions (Priority: P4)

**Goal**: Qwen3 models in Q8_0 and F16 work and are verified

**Independent Test**: `quickstart.md` step 6

- [ ] T045 [P] [US4] Write `tools/fetch_test_models.sh`, which downloads the two 0.6B models from `research.md` R11 to a folder outside the repository and checks recorded SHA-256 values. Ask the user before the first download (about 2.1 GB)
- [ ] T046 [US4] Add scalar Q8_0 activation quantisation, Q8_0 × Q8_0 and F16 dot products in `src/kernels/scalar.zig`, matching `research.md` R4, and accept both formats in `src/model.zig`
- [ ] T047 [US4] Generate and commit `tests/reference/qwen3-0.6b-q8_0.jsonl` and `tests/reference/qwen3-0.6b-f16.jsonl`, and pass `zlama verify --scalar` with both
- [ ] T048 [US4] Add SIMD versions for Q8_0 and F16 in `src/kernels/x86.zig`, extend `tests/kernels_diff.zig`, and pass `zlama verify` with both models

**Checkpoint**: all four user stories work.

---

## Phase 7: Polish & Cross-Cutting Concerns

- [ ] T049 [P] Review `src/gguf.zig`, `src/model.zig` and `src/tokenizer.zig` for unchecked arithmetic on file data, and add a fuzz test for the parser in `tests/gguf_damaged.zig`
- [ ] T050 [P] Test the edge cases listed in `spec.md` that no earlier task covers, in `tests/edge_cases.zig`
- [ ] T051 Check SC-009 from a fresh clone, and update `README.md` with usage and measured results that link to `specs/001-qwen3-cpu-inference/benchmarks.md`
- [ ] T052 Run every step of `specs/001-qwen3-cpu-inference/quickstart.md`, and correct the guide or the program where they disagree

---

## Dependencies & Execution Order

### Phase Dependencies

```text
Setup → Foundational → US1 → US2 → US3 → US4 → Polish
```

### User Story Dependencies

- **US1** depends only on the foundational phase.
- **US2** needs US1's token loop. T023 and T024 can start after T010.
- **US3**: measuring (T031, T032) needs only US1. Optimising (T037 to T044) must wait for US2,
  because of principle II.
- **US4**: T045 to T047 need only US2. T048 needs T038.

### Within the Phases

- T006 → T008 and T009. T010 → T013 → T014. T016 → T017 → T019. T018 → T019 → T020 → T021.
- T024 → T025 → T026 to T029, with T027 before T028.
- T033 → T034 → T037 to T042. T035 before T038, T036 before T039, and T039 before T040 and T041.

### Parallel Opportunities

- Setup: T003 and T004.
- Foundational: T007 and T010, alongside T005 and T006.
- US1: T015 and T016, alongside the tokeniser work (T011, T013, T014).
- US2: T022, T023 and T024.
- US3: T031 and T032, then T035 and T036. Benchmarks never run in parallel with anything else.

## Parallel Example: User Story 1

```text
Tokeniser:  T011 → T013 → T014
Chat:       T015
Arithmetic: T016 → T017
```

## Implementation Strategy

### MVP First

Complete phases 1 to 3, then stop and try it: zlama generates text, slowly. Phase 4 follows
directly, since unverified output is not a base to build on.

### Incremental Delivery

1. Phases 1 to 3: text generation works.
2. Phase 4: output is known to be correct.
3. Phase 5, measuring: the real gap to llama.cpp is known.
4. Phase 5, optimising: the gap is closed, one measured change at a time.
5. Phases 6 and 7: more formats, then a final check.

## Notes

- Commit after each task or small group of related tasks.
- Mark a task done only after its check has been run.
