# zlama

zlama is an LLM inference engine written in Zig. Its goal is to run Qwen3 models on the CPU at least
as fast as [llama.cpp](https://github.com/ggml-org/llama.cpp), with the same output.

**Status**: early development. zlama can read and check a Qwen3 GGUF file. It cannot generate text
yet.

## Requirements

- Linux on x86-64 with AVX2; or macOS on Apple Silicon, where only the MLX backend is meant to be fast
- Zig 0.16.0

## Build and test

```sh
zig build -Doptimize=ReleaseFast
./zig-out/bin/zlama --help

zig build test
zig build test -Dtest-model=/path/to/Qwen3-4B-Instruct-2507-Q4_K_M.gguf
```

Tests that need the model are skipped unless you give its path.

`tools/reference/build.sh` fetches and builds the llama.cpp version that zlama is compared with. It
needs CMake and a C++ compiler, and is only used for verification and benchmarks.

### MLX backend (experimental)

On a Mac, [MLX](https://github.com/ml-explore/mlx) can run the model on the GPU. This needs
[mlx-c](https://github.com/ml-explore/mlx-c), for example from Homebrew. It has been verified
against llama.cpp on an M4 Pro with Qwen3 4B and Ministral 3 3B in Q4_K_M, and runs at about its speed;
see the [measurements](specs/006-mlx-backend/spec.md#success-criteria).

```sh
brew install mlx-c
zig build -Doptimize=ReleaseFast -Dmlx=/opt/homebrew
./zig-out/bin/zlama generate --backend mlx -m <file> -p <text>
```

## Project documents

- [Constitution](.specify/memory/constitution.md): the rules the project follows
- [Current feature](specs/001-qwen3-cpu-inference/spec.md), its
  [plan](specs/001-qwen3-cpu-inference/plan.md) and
  [tasks](specs/001-qwen3-cpu-inference/tasks.md)
