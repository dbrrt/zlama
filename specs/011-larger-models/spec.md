# Feature Specification: Larger Models

**Created**: 2026-12-24 | **Status**: In progress | **Input**: wave 11 of the [roadmap](../roadmap.md)

## Requirements

- **FR-001**: Ministral 3 14B Q4_K_M MUST pass `verify` on the CPU.
- **FR-002**: Ministral 3 8B Q4_K_M MUST pass `verify` on the CPU.
- **FR-003**: Devstral Small 2 24B MUST run, or be refused with a message.

## Results

- **14B: passes** (2026-12-24). 6 prompts with 48 tokens each, 288 positions, 0 mismatches, 6 near-ties, score difference
  0.118 with a limit of 0.153. The data in `tests/reference/ministral3-14b-q4_k_m.jsonl` comes from the procedure in
  `tests/reference/README.md`, with fewer prompts and tokens than for the 3B.
- **8B and Devstral: open.** Neither file has been downloaded.
