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
