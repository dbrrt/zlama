# Feature Specification: Sampling

**Created**: 2026-12-24 | **Status**: Built | **Input**: wave 9 of the [roadmap](../roadmap.md), with wave 20

## Requirements

- **FR-001**: The best token MUST stay the default (`--temperature 0`).
- **FR-002**: `--temperature`, `--top-k`, `--top-p`, `--min-p` and `--seed` MUST work in `generate`, `chat` and `serve`.
- **FR-003**: The same seed MUST give the same text on the CPU, with and without proposed tokens.
- **FR-004**: `--stop` MUST end the text before the stop text, also when that is divided over several tokens.

## Design

The random number for a token depends only on the seed and on the place of the token in the text. So it does not matter
how many tokens are checked in one pass, and proposals keep working: a token is drawn from the scores of the
large model and compared with the proposed one. The filters are applied in the order top-k, top-p, min-p.

## Checked

`src/sampling.zig` tests the frequencies of drawn tokens against the calculated probabilities. `tests/saved.zig`
compares drawn texts without proposals, with a draft model and with repeats. How many proposals still match at higher
temperatures has not been measured.
