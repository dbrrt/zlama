# Feature Specification: MLX Backend for Apple Silicon

**Created**: 2026-12-22 | **Status**: In progress | **Input**: "I'd like to leverage Apple MLX for zlama
on macOS ARM"

The target machine is a Mac mini with an M4 Pro and 24 GB of memory.

## User Scenarios & Testing

### User Story 1 - Generate text on the GPU of a Mac (Priority: P1)

A developer with an Apple Silicon Mac runs the same GGUF file and the same commands as on Linux, and the
GPU does the calculations.

**Acceptance Scenarios**:

1. **Given** a build with `-Dmlx`, **When** `zlama generate --backend mlx` runs Qwen3 4B Q4_K_M, **Then** the
   text is correct and standard error says that MLX runs on Metal.
2. **Given** reference data, **When** `zlama verify --backend mlx` runs, **Then** it reports how far the scores
   are from llama.cpp.
3. **Given** a build without `-Dmlx`, **When** `--backend mlx` is used, **Then** zlama explains how to get it.

### User Story 2 - Know whether MLX is worth using (Priority: P2)

A developer compares the speed with llama.cpp's Metal backend on the same Mac.

## Requirements

- **FR-001**: The backend MUST be off by default, and a build without it MUST NOT need MLX.
- **FR-002**: The backend MUST run Qwen3 and Mistral 3 files in every format that the CPU engine reads.
- **FR-003**: Weights MUST keep their exact values, except that Q6_K MAY be rounded to the chosen precision.
- **FR-004**: The weights and the whole key/value cache MUST be reserved before the first token.
- **FR-005**: Errors from MLX MUST be reported as messages, and MUST NOT end the program abruptly.
- **FR-006**: The CPU core MUST also build and run on macOS, at least with the scalar kernels.
- **FR-007**: Options that have no effect with MLX (`--scalar`, `-t`, `-tb`) MUST be refused.
- **FR-008**: Weights or a context that do not fit in the memory that Metal recommends MUST be refused before
  they are reserved, with the sizes in the message.

## Success Criteria

- **SC-001**: On random models, the scores match those of the exact weights within the limits in
  `tests/mlx.zig`.
- **SC-002**: `zlama verify --backend mlx` has no mismatches for Qwen3 4B Q4_K_M, with limits measured from
  llama.cpp's Metal backend.
- **SC-003**: The target speed is set from a measured baseline of llama.cpp with Metal on the M4 Pro.
  *Baseline (2026-12-22, `tools/compare_mlx.sh`, Qwen3 4B Q4_K_M, 512 prompt and 128 generated tokens, 3 rounds of
  3 repetitions, MLX 0.33.0, mlx-c 0.8.0, llama.cpp 7b923e60, other programs were running):*

  | | llama.cpp Metal | zlama MLX F16 | Ratio |
  |---|---|---|---|
  | Prompt | 659.81 ± 4.58 tokens/s | 677.00 ± 5.70 tokens/s | 1.026 |
  | Generation | 77.51 ± 0.83 tokens/s | 58.35 ± 0.65 tokens/s | 0.753 |

  *Target: not decided yet.*
