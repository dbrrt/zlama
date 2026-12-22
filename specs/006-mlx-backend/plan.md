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
- **Q6_K**: stored as plain numbers in the chosen precision, so 16 bits for each value instead of 6.6. Results
  for Qwen3 4B Q4_K_M in F16 on the M4 Pro (`verify`; `bench` with 256 and 64 tokens, 3 repetitions):

  | Q6_K weights | Mismatches | Score difference (limit 0.048) | Prompt | Generation |
  |---|---|---|---|---|
  | rounded to 8 bits in groups of 32 | 4 | 0.063, fails | 695 tokens/s | 72 tokens/s |
  | F16 | 0 | 0.027, passes | 628 tokens/s | 58 tokens/s |

  Not tried yet: a Metal kernel of our own for groups of 16, which would keep the exact 6.6 bits.
- **Precision**: F16 between the weights by default, F32 with `--mlx-precision f32`. The cache is always F16.
- **Memory check**: against `max_recommended_working_set_size`, less what MLX already holds. The temporary
  buffers of a graph are not counted. Without Metal, MLX reports no limit and nothing is checked.
- On macOS, threads are not pinned, and all CPUs count as equal.

## Constitution Check

| Principle | How it is met |
|-----------|---------------|
| I | No claim about speed until it is measured on the Mac |
| II | Checked against exact weights and llama.cpp before any tuning |
| III | There are no SIMD kernels of our own. The scalar engine is the reference in `tests/mlx.zig` |
| IV | **Exception**, see below |
| V | Off by default. Only `src/mlx/backend.zig` uses MLX, through its C interface |

**Exception to principle IV**: MLX allocates graph nodes and temporary buffers for every token, and offers no
way to prevent it. The weights and the cache are reserved in advance, and zlama's own code allocates
nothing. The simpler alternative, Metal without MLX, would follow the principle, but needs all kernels to be
written by hand.
