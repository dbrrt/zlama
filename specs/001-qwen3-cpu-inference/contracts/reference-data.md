# Contract: Reference Data

One JSON Lines file per model in `tests/reference/`, written by the tool in `tools/reference/`.
Files are generated and never edited by hand.

First line:

```json
{"format": 1, "llama_cpp_commit": "7b923e60af99239b876f33c192b736623ab573cf",
 "model_name": "Qwen3 4B Instruct 2507", "model_sha256": "…", "top_k": 16,
 "near_tie_tolerance": 0.0, "score_difference_limit": 0.0}
```

One line for each prompt:

```json
{"id": "en-short-01", "text": "…", "parse_special": false, "prompt_tokens": [0],
 "output_tokens": [0], "top": [[[0, 0.0]]], "gaps": [[0.0]]}
```

- `output_tokens` holds the reference's greedy output: at least 128 tokens, or fewer if the model
  ends earlier.
- `top[i]` lists the `top_k` highest-scoring tokens for output position `i` as `[token, score]`,
  highest first. Scores are the raw model outputs before any normalisation.
- `gaps[i][k]` is the smallest distance between the reference's choice and candidate `k` in any of the
  reference's equivalent runs. These use the same build, weights and tokens, but calculate in another
  way: without repacking, with the combined attention operation, or one prompt token at a time.

## Rules for `zlama verify`

1. If the model's SHA-256 differs from `model_sha256`, stop with exit code 5.
2. Tokenise `text`. Any difference from `prompt_tokens` is a mismatch.
3. Process `prompt_tokens`, then feed `output_tokens` one at a time. At each position, compare
   zlama's highest-scoring token with `output_tokens[i]`.
4. If they differ, find zlama's token in `top[i]`. If it is there and its gap is at most
   `near_tie_tolerance`, report a near-tie. Otherwise report a mismatch.
5. Calculate the root mean square of the differences between zlama's scores and those in `top`, over
   all positions checked. Fail if it is above `score_difference_limit`. This finds a small error that
   affects every score, even if no choice changes.

`tools/reference/finish.py` calculates the gaps and both limits from the equivalent runs.
`tests/reference/README.md` explains the values.

**Changed on 2026-12-22**: `gaps`, rule 5 and `score_difference_limit` were added. The first
comparison showed that llama.cpp's own equivalent runs choose different tokens in places, sometimes
where a single run looks certain, so one run's margin is not a sound measure of a tie.
