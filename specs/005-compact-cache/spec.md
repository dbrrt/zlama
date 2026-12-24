# Feature Specification: Compact Key/Value Cache

**Created**: 2026-12-24 | **Status**: Built, except for the measurement at 32,768 tokens | **Input**: wave 10 of the
[roadmap](../roadmap.md)

## Requirements

- **FR-001**: `--cache-type q8_0` MUST store keys and values in Q8_0. F16 MUST stay the default.
- **FR-002**: `verify` MUST pass against llama.cpp with the same cache format.
- **FR-003**: Writing with 32,768 tokens in the cache MUST be measurably faster than with F16.
- **FR-004**: Scores MUST NOT depend on how tokens are divided into batches.

## Design

Keys are stored in groups of 8 positions, like packed weights, so that the kernels for Q8_0 rows can be used for them.
Values are stored as plain Q8_0 rows. A number takes 8.5 bits instead of 16. The size of a head must be a multiple of
32. MLX has its own cache and refuses the option.

## Results on 2026-12-24, Ministral 3 3B Q4_K_M

- **Verification: passes.** 9 prompts, 576 positions, 0 mismatches, 16 near-ties, score difference 0.141 with a limit
  of 0.161. A first run failed with one mismatch (`long-01`, position 22, 0.172 below the best score). Its reference had
  a variant with batches of 64 in place of the documented one with single tokens, which gave a tolerance of 0.106. With
  the documented variant, the tolerance is 0.196.
- **Quality: no loss seen.** `zlama score`, perplexity with F16 and Q8_0: 7.020 and 7.024 for a part of a specification
  (1,284 tokens), 3.777 and 3.764 for the README (1,518 tokens).
- **Speed**: 6.2 to 7.0 tokens/s against 4.5 to 5.1 with 8,000 tokens in the cache
  ([benchmarks](../013-speed/benchmarks.md)). FR-003 is open, because 32,768 tokens have not been measured.
