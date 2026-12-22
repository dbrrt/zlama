# Feature Specification: Fast Q5_K and Q8_0

**Created**: 2026-12-22 | **Status**: In progress | **Input**: wave 4 of the [roadmap](../roadmap.md)

## User Scenarios & Testing

### User Story 1 - Run Q5_K_M files (Priority: P1)

A developer who prefers higher quality runs Ministral 3 3B in Q5_K_M, and gets output that agrees with
the reference build.

**Acceptance Scenarios**:

1. **Given** the Q5_K_M file, **When** `zlama verify` runs with and without `--scalar`, **Then** both pass.
2. **Given** an idle machine, **When** `tools/compare_bench.sh` runs, **Then** the prompt and generation
   targets below are met.

### User Story 2 - Run Q8_0 files (Priority: P2)

The same for Q8_0.

## Requirements

- **FR-001**: The system MUST run models whose matrices use Q5_K or Q8_0, alone or mixed with Q4_K, Q6_K
  and F32.
- **FR-002**: Activations MUST be quantised as in the reference: 256 values at a time for Q5_K, and 32 at
  a time with a scale stored as F16 for Q8_0.
- **FR-003**: Fast kernels MUST give exactly the same results as the scalar versions of the same packed
  product.
- **FR-004**: A processor without AVX-VNNI MUST give the same results, without saturation.
- **FR-005**: F16 and BF16 matrices stay unsupported, and are named when a file has them. BF16 was
  considered in place of F16: the 3B file needs 6.9 GB per token, which limits generation to about 9
  tokens/s on this machine whatever the kernel does.

## Success Criteria

- **SC-001**: `zlama verify` passes for both files.
- **SC-002**: The targets are set from a measured baseline of the reference build before any kernel is
  tuned. *Provisional baseline, on a busy
  machine: see [benchmarks.md](./benchmarks.md). The targets are open until an idle measurement.*
- **SC-003**: Results for Q4_K_M do not change, and its speed does not fall by more than the spread.
