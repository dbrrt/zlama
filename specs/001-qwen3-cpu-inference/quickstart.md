# Quickstart: Checking the Feature

These commands describe the finished feature. None of them work until it is implemented.

## Before you start

- Linux on x86-64 with AVX2, and Zig 0.16.0
- A Qwen3 GGUF file. Set `MODEL` to its path.
- For steps 3 and 5 only: CMake and a C++ compiler, to build the pinned llama.cpp

## 1. Generate text (User Story 1)

```sh
zig build -Doptimize=ReleaseFast
./zig-out/bin/zlama generate -m "$MODEL" --chat -p "Why is the sky blue?" -n 200
```

Expect a coherent answer that appears gradually, no chat markers, and a stop reason on standard
error. Run it twice: the text is identical.

## 2. Run the tests

```sh
zig build test
```

Expect all tests to pass. They cover the kernels against the scalar versions, damaged model files
(SC-008) and allocation during generation (SC-007). Tests without their model file report a skip.

## 3. Rebuild the reference data (only when the llama.cpp pin changes)

```sh
tools/reference/build.sh
tools/reference/generate.sh "$MODEL"
```

Expect no change in `tests/reference/` if the pin and the model are unchanged.

## 4. Verify against llama.cpp (User Story 2)

```sh
./zig-out/bin/zlama verify -m "$MODEL" --reference tests/reference/qwen3-4b-q4_k_m.jsonl
```

Expect exit code 0, no mismatches, and a list of any near-ties (SC-001, SC-002). Repeat with
`--scalar`; it also passes, but is much slower.

## 5. Compare speed (User Story 3)

Close other programs and connect the charger first.

```sh
tools/compare_bench.sh "$MODEL"
```

Expect the best speed of each program, the thread counts used, the ratio for pp512 and tg128, and
the peak memory of both. Both ratios are at least 1.0 (SC-003, SC-004), and zlama's peak memory is
at most 10% higher (SC-006).

## 6. Other formats (User Story 4)

Repeat steps 1 and 4 with `Qwen3-0.6B-Q8_0.gguf` and `Qwen3-0.6B-f16.gguf`. Sources are in
[research.md](./research.md), section R11.

The commands are defined in [contracts/cli.md](./contracts/cli.md).
