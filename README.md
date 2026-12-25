<p align="center"><img src="docs/logo.svg" alt="" width="96" height="96" /></p>

<h1 align="center">zlama</h1>

<p align="center">
<b>Fast local text generation for Qwen3 and Ministral 3, written in Zig.</b>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" /></a>
  <a href="https://ziglang.org/download/"><img alt="Zig 0.16.0" src="https://img.shields.io/badge/zig-0.16.0-f7a41d.svg" /></a>
</p>

<p align="center">
<a href="#install">Install</a> ·
<a href="#features">Features</a> ·
<a href="#quick-start">Quick start</a> ·
<a href="#usage">Usage</a> ·
<a href="#build-from-source">Build from source</a> ·
<a href="#benchmarks">Benchmarks</a> ·
<a href="#license">License</a>
</p>

```bash
zlama generate -m Ministral-3-3B-Instruct-2512-Q4_K_M.gguf --chat -p "Why is the sky blue?"
```

## Install

Zig 0.16.0 is required. zlama runs on Linux with an x86-64 processor that has AVX2, and on the GPU of a Mac with Apple Silicon.

```bash
git clone https://github.com/dbrrt/zlama.git
cd zlama
zig build -Doptimize=ReleaseFast
```

The binary is `zig-out/bin/zlama`.

On a Mac, install [mlx-c](https://github.com/ml-explore/mlx-c) first, and add `--backend mlx` when you run zlama.

```bash
brew install mlx-c
zig build -Doptimize=ReleaseFast -Dmlx=/opt/homebrew
```

## Features

- Runs Qwen3 and Ministral 3 models from GGUF files.
- Runs Q4_K_M, Q5_K_M and Q8_0 files. Q4_K_M writes fastest.
- Needs no other library on Linux.
- Answers chat apps through a server with the OpenAI chat API.
- Holds conversations in the terminal, and continues them later.
- Speeds up text that repeats itself, such as code edits.
- Lets a small model speed up a larger one.
- Reserves all its memory before it starts, and says so when a model does not fit.

## Quick start

Two steps take you from a build to an answer.

Download Ministral 3 3B (2.1 GB):

```bash
curl -LO https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-GGUF/resolve/main/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf
```

Ask a question:

```bash
./zig-out/bin/zlama generate -m Ministral-3-3B-Instruct-2512-Q4_K_M.gguf --chat -p "Why is the sky blue?"
```

## Usage

Have a conversation in the terminal, and continue it the next time:

```bash
zlama chat -m Ministral-3-3B-Instruct-2512-Q4_K_M.gguf --session talk.zlama
```

Serve chat apps at `http://127.0.0.1:8080/v1` ([what it supports](docs/server.mdx)):

```bash
zlama serve -m Ministral-3-3B-Instruct-2512-Q4_K_M.gguf
```

Speed up a large model with a small one from the same family:

```bash
zlama generate -m Ministral-3-14B-Instruct-2512-Q4_K_M.gguf --draft-model Ministral-3-3B-Instruct-2512-Q4_K_M.gguf --chat -p "Write a haiku"
```

Measure the speed on your machine:

```bash
zlama bench -m Ministral-3-3B-Instruct-2512-Q4_K_M.gguf
```

These are the options of `generate` that you are most likely to need. The [command line reference](docs/cli.mdx) has them all.

| Name | What it does |
| --- | --- |
| `-m, --model <file>` | The GGUF file to run |
| `-p, --prompt <text>` | The prompt |
| `-f, --file <file>` | Reads the prompt from a file, or from standard input with `-` |
| `--chat` | Sends the prompt as a chat message |
| `--system <text>` | Adds a system message to the chat |
| `-n, --max-tokens <n>` | Stops after this many tokens |
| `-c, --context <n>` | Sets how many tokens the prompt and the answer can use together (default 4096) |
| `-t, --threads <n>` | Sets the number of threads |
| `--temperature <t>` | Varies the answers. The default of 0 always takes the best token |
| `--cache-type q8_0` | Halves the memory for the context and speeds up long ones, a little less exactly |
| `--draft-model <file>` | Speeds up the model with a smaller one |
| `--backend mlx` | Runs on the GPU of a Mac |

## Build from source

Run these in a checkout.

| Task | Description |
| --- | --- |
| `zig build -Doptimize=ReleaseFast` | Builds `zig-out/bin/zlama` |
| `zig build test` | Runs the tests |
| `zig build test -Dtest-model=<file>` | Also runs the tests that need Qwen3-4B-Instruct-2507 in Q4_K_M |

## Benchmarks

Each cell is tokens per second for reading a prompt of 512 tokens or writing 128 tokens, and higher is better. Other programs were running, so read these as a guide and not as a ranking.

Intel Core Ultra 7 165H, on the CPU ([method](docs/benchmarks.mdx#linux-on-the-processor)):

| Library | Ministral 3 3B, prompt | Ministral 3 3B, writing | Qwen3 4B, prompt | Qwen3 4B, writing |
| --- | ---: | ---: | ---: | ---: |
| zlama f90c52f | 186 | 24.7 | 129 | 20.5 |
| llama.cpp v1.2.0 | 133 | 19.3 | 103 | 13.4 |

Mac mini M4 Pro, on the GPU ([method](docs/benchmarks.mdx#mac-on-the-gpu)):

| Library | Ministral 3 3B, prompt | Ministral 3 3B, writing | Qwen3 4B, prompt | Qwen3 4B, writing |
| --- | ---: | ---: | ---: | ---: |
| zlama eadf37a | 805 | 90.2 | 622 | 74.3 |
| llama.cpp v1.2.0 | 792 | 88.5 | 608 | 73.1 |

## License

[Apache-2.0](LICENSE). Contributions submitted for inclusion in zlama are licensed as Apache-2.0, with no additional terms.
