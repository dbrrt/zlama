# Implementation Plan: Ministral 3 Support

**Date**: 2026-12-22 | **Spec**: [spec.md](./spec.md)

## Findings from the pinned llama.cpp

- **Position scaling**: factor 16, original context 16,384, fast 32, slow 1, log multiplier 1. The blend
  between scaled and unscaled angles depends on the pair, not on the position, so short prompts are
  affected too. With a log multiplier of 1, the change in length cancels out.
- **Rotation**: `mistral3` rotates neighbouring values (2i, 2i + 1). Qwen3 rotates value i of the first
  half with value i of the second.
- **Temperature**: queries are multiplied by `1 + 0.1 ln(floor(position / 16384) + 1)` after rotation.
- **Splitting**: the reference adapts the original expression and looks only at the case of *ASCII*
  letters. Letters outside ASCII fit both cases. So one new Unicode table (combining marks) is enough,
  where the roadmap expected one for each case.
- **Whole words**: with `tekken`, a word that is itself a token is used directly, without merges.

## Design

| Part | Change |
|------|--------|
| `model.zig` | `Architecture`, `PositionScaling`, optional query and key norms, settings read by family |
| `kernels/scalar.zig` | scaled angles, rotation of neighbours |
| `forward.zig` | rotation by family, temperature |
| `tokenizer.zig` | `Rules` with `tekken`, whole words |
| `chat.zig` | formats by family |

## Constitution Check

| Principle | How it is met |
|-----------|---------------|
| I | No performance claims |
| II | Verified before kernels are tuned for it. The long prompt is checked with the fast kernels, because the scalar run would take hours. Their matrix products are exactly equal to the scalar ones, and short prompts are checked with both. |
| III | The new operations exist only as scalar versions |
| IV | No new memory during generation |
| V | No new dependencies |
