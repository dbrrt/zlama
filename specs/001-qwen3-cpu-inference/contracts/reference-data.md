# Contract: Reference Data

One JSON Lines file per model in `tests/reference/`, written by the tool in `tools/reference/`.
Files are generated and never edited by hand.

First line:

```json
{"format": 1, "llama_cpp_commit": "7b923e60af99239b876f33c192b736623ab573cf",
 "model_name": "Qwen3 4B Instruct 2507", "model_sha256": "…", "top_k": 16,
 "near_tie_tolerance": 0.0}
```

One line for each prompt:

```json
{"id": "en-short-01", "text": "…", "parse_special": false, "prompt_tokens": [0],
 "output_tokens": [0], "top": [[[0, 0.0]]]}
```

- `output_tokens` holds the reference's greedy output: at least 128 tokens, or fewer if the model
  ends earlier.
- `top[i]` lists the `top_k` highest-scoring tokens for output position `i` as `[token, score]`,
  highest first. Scores are the raw model outputs before any normalisation.

## Rules for `zlama verify`

1. If the model's SHA-256 differs from `model_sha256`, stop with exit code 5.
2. Tokenise `text`. Any difference from `prompt_tokens` is a mismatch.
3. Process `prompt_tokens`, then feed `output_tokens` one at a time. At each position, compare
   zlama's highest-scoring token with `output_tokens[i]`.
4. If they differ, find zlama's token in `top[i]`. If it is there and its score is within
   `near_tie_tolerance` of the first entry, report a near-tie. Otherwise report a mismatch.

The tolerance starts at 0. It is set in milestone 2 from measured score differences, and the reason
for the value is written down in `tests/reference/README.md`.
