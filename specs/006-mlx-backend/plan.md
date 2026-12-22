# Implementation Plan: MLX Backend

**Spec**: [spec.md](./spec.md)

## Findings from MLX 0.32.5 and mlx-c 0.8.0

Read from the source, unless stated otherwise.

- `quantized_matmul` in affine mode has kernels for groups of 32, 64 and 128 values, with 1 to 6 and 8 bits.
  Q4_K, Q5_K and Q8_0 fit exactly. Q6_K uses groups of 16, which do not exist.
- According to the documentation, MLX's own GGUF loader turns formats that it does not support into F16.
  zlama therefore keeps its own loader.
- mlx-c ends the program on an error unless a handler is set.
- MLX's CPU mode uses about one core here (0.5 tokens/s for Qwen3 4B). It serves to check results on Linux,
  and says nothing about the speed on Metal.

## Design

- `src/mlx/convert.zig` turns GGUF blocks into MLX's form. It does not depend on MLX, so its tests always
  run.
- `src/mlx/backend.zig` holds `Engine` (weights) and `Session` (cache and position). `Session` offers the
  same `process` as the CPU engine, so the commands share their code.
- The whole pass over the layers is one MLX graph. Single operations sent to the GPU would be slow.
- The embedding is looked up on the CPU, from the mapped file.
- **Q6_K**: kept exactly, at 6.6 bits for each value, and multiplied by Metal kernels of our own in
  `src/mlx/q6k.zig`. Up to 8 vectors are multiplied directly. For more, the matrix is unpacked to the chosen precision
  and MLX multiplies it. Without Metal, Q6_K becomes plain numbers.

  Qwen3 4B Q4_K_M on the M4 Pro. Speeds are means of 4 rounds of 2 repetitions in which the versions took turns,
  because the same program varies by up to 10% between runs at different times:

  | Q6_K weights | Verification | Prompt (512) | Generation (128) | Peak memory |
  |---|---|---|---|---|
  | F16 | passes | 678 tokens/s | 58 tokens/s | 4.97 GiB |
  | **direct up to 8 vectors, else unpacked** | passes | 666 tokens/s | 77 tokens/s | 3.80 GiB |
  | direct up to 8 vectors, else in tiles of 64 x 32 | passes | 641 tokens/s | 76 tokens/s | 3.56 GiB |
  | llama.cpp | | 634 tokens/s | 76 tokens/s | |

  Rejected: rounding to 8 bits in groups of 32 (4 mismatches, score difference 0.063 with a limit of 0.048), the tiles,
  and fast maths or 16-bit indices in the tile kernel (no improvement).

  The limit of 8 vectors, in tokens/s: at 6, direct 257 and unpacked 237; at 8, 304 and 302; at 12, 292 and 318.
- **Precision**: F16 between the weights by default, F32 with `--mlx-precision f32`. The cache is always F16.
- **Memory check**: against `max_recommended_working_set_size`, less what MLX already holds. The temporary
  buffers of a graph are not counted. Without Metal, MLX reports no limit and nothing is checked.
- On macOS, threads are not pinned, and all CPUs count as equal.
- **The CPU's share of a token** is too small to be worth moving the choice of the token to the GPU. Measured
  with a temporary build that timed each step, in ms for one generated token on the M4 Pro:

  | Model | Building the graph | Calculating it on the GPU | Copying the scores |
  |---|---|---|---|
  | Qwen3 4B Q4_K_M | 0.56 | 15.62 | 0.02 |
  | Ministral 3 3B Q4_K_M | 0.20 | 11.87 | 0.01 |
  | Qwen3 0.6B Q8_0 | 0.18 | 4.26 | 0.01 |

  The GPU reads all weights for every token: 2.50 GiB in 13 ms is about 200 GB/s, which is what the memory of
  this Mac delivers. llama.cpp reaches the same speed. Only checking several tokens in one pass can go beyond it.
- **The cache is sometimes copied on Metal.** MLX frees the buffers of a calculation shortly after its results
  are ready. If that has not happened when the next token starts, the old cache still has a second owner, and
  MLX copies it instead of updating it in place: about one update in 1200 in `tests/mlx.zig`. Memory does not
  grow. Waiting for the GPU before each token (`mlx_synchronize`) prevents the copies, but generation was
  slower in all 6 pairs of runs, by about 1% (Qwen3 4B: 68.6 against 69.5 tokens/s; Qwen3 0.6B: 214.6 against
  216.0). So the copies are accepted, and the test allows a few.

## Proposed tokens

`src/speculative.zig` works with the sessions of both backends. `Session.processAll` returns the scores of every
token in a batch.

MLX calculates a batch with other kernels than a single token, so the scores differ in their last bits, and a
proposal can change a token where two scores are almost equal. `tests/mlx.zig` limits how far a chosen token may be
from the best one. On the CPU, the output is always the same.

Measured on the M4 Pro on 2026-12-22 with `generate --chat` in F16: 4 rounds in which the settings took turns, at most
200 tokens. Other programs were running (load 5 to 15). The numbers are the mean and the range of the ratio to the
speed without proposals in the same round. There was one prompt of each kind, so they show the direction rather than
what to expect: an explanation (prose), a Python function with tests (code), and a text to repeat with two spelling
mistakes corrected (edit).

**Repeats in the text** (`--lookup-tokens`). The text was the same in every run.

| Model | Prompt | 4 | **7** | 8 | 16 |
|---|---|---|---|---|---|
| Qwen3 4B | prose | 1.00 (0.94 to 1.08) | 1.00 (0.97 to 1.03) | 0.98 (0.93 to 1.03) | 0.99 (0.95 to 1.03) |
| Qwen3 4B | code | 1.07 (1.05 to 1.09) | 1.08 (1.04 to 1.15) | 1.04 (1.00 to 1.13) | 1.09 (1.02 to 1.15) |
| Qwen3 4B | edit | 1.98 (1.87 to 2.22) | 2.26 (2.09 to 2.55) | 1.50 (1.39 to 1.77) | 1.64 (1.25 to 2.23) |
| Ministral 3 3B | prose | 1.03 (1.00 to 1.08) | 1.03 (1.00 to 1.08) | 1.04 (1.01 to 1.08) | 1.01 (1.00 to 1.05) |
| Ministral 3 3B | code | 1.12 (1.08 to 1.16) | 1.14 (1.10 to 1.17) | 0.97 (0.92 to 1.07) | 1.07 (1.06 to 1.09) |
| Ministral 3 3B | edit | 1.79 (1.76 to 1.84) | 2.01 (1.95 to 2.08) | 1.45 (1.33 to 1.55) | 1.49 (1.31 to 1.67) |

7 is the default with MLX. With 8, a pass has 9 tokens, and Q6_K is unpacked instead of multiplied directly.
`--lookup-tokens 0` rules out that a proposal changes the output.

**A draft model** (`--draft-model`): Qwen3 0.6B Q8_0 for Qwen3 4B Q4_K_M, with `--lookup-tokens 0`.

| Most tokens, least probability | prose | code | edit |
|---|---|---|---|
| 4, 60% (default) | 0.82 (0.79 to 0.84) | 1.09 (1.00 to 1.23) | 1.37 (1.29 to 1.47) |
| 2, 60% | 0.87 (0.82 to 0.89) | 1.08 (1.00 to 1.23) | 1.22 (1.20 to 1.27) |
| 8, 60% | 0.71 (0.68 to 0.75) | 0.98 (0.91 to 1.09) | 1.12 (1.08 to 1.18) |
| 4, 80% | 0.87 (0.83 to 0.91) | 1.09 (0.98 to 1.30) | 1.40 (1.37 to 1.47) |
| 8, 80% | 0.87 (0.85 to 0.88) | 1.05 (0.98 to 1.11) | 1.14 (1.11 to 1.16) |
| 4, 0% | 0.66 (0.64 to 0.67) | 1.09 (1.01 to 1.21) | 1.28 (1.03 to 1.42) |

For this pair, the draft model is not worth using: it slows prose down, and repeats gain about as much for code and more
for edits, without a second model. One token of the draft model takes about a third of the time of one of the large model. For
prose, five of these six settings gave a text that differs from the one without a draft model. A larger model with a
relatively smaller draft model, such as Ministral 3 14B with 3B, has not been measured on Metal.

## Constitution Check

| Principle | How it is met |
|-----------|---------------|
| I | No claim about speed until it is measured on the Mac |
| II | Checked against exact weights and llama.cpp before any tuning |
| III | The Metal kernels for Q6_K are compared with the scalar decoding in `src/mlx/backend.zig`, and the whole engine with the scalar one in `tests/mlx.zig` |
| IV | **Exception**, see below |
| V | Off by default. Only `src/mlx/backend.zig` and `src/mlx/q6k.zig` use MLX, through its C interface |

**Exception to principle IV**: MLX allocates graph nodes and temporary buffers for every token, and offers no
way to prevent it. The weights and the cache are reserved in advance, and zlama's own code allocates
nothing. The simpler alternative, Metal without MLX, would follow the principle, but needs all kernels to be
written by hand.
