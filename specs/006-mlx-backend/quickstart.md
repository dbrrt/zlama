# Quickstart: MLX Backend on a Mac

Everything runs from the root of the repository. `$MODEL` is Qwen3-4B-Instruct-2507 Q4_K_M.
Run on a Mac mini M4 Pro on 2026-12-22. Zig 0.16.0 comes from ziglang.org, because Homebrew has a newer one.

```sh
brew install mlx mlx-c cmake jq
brew list --versions mlx mlx-c        # T007: plan.md was written for MLX 0.32.5 and mlx-c 0.8.0
zig version                           # must be 0.16.0

# T006
zig build test -Dmlx=/opt/homebrew -Dtest-model="$MODEL" --summary all

# T008: reference data from llama.cpp on Metal, with variants that show its own variation
tools/reference/build.sh
export DUMP_GPU=1
tools/reference/generate.sh "$MODEL" /tmp/metal.jsonl
DUMP_FLASH=1 tools/reference/generate.sh "$MODEL" /tmp/metal-flash.jsonl /tmp/metal.jsonl
DUMP_BATCH=64 tools/reference/generate.sh "$MODEL" /tmp/metal-batch.jsonl /tmp/metal.jsonl
tools/reference/finish.py /tmp/metal.jsonl /tmp/metal-flash.jsonl /tmp/metal-batch.jsonl \
    > tests/reference/qwen3-4b-q4_k_m-metal.jsonl

# T009
zig build -Doptimize=ReleaseFast -Dmlx=/opt/homebrew
for p in f16 f32; do
    zig-out/bin/zlama verify -m "$MODEL" --backend mlx --mlx-precision $p \
        --reference tests/reference/qwen3-4b-q4_k_m-metal.jsonl
done

# T010
tools/compare_mlx.sh "$MODEL"
```
