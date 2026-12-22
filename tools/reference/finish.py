#!/usr/bin/env python3
"""Combines reference data with variants of it, and writes the result for `zlama verify`.

Usage: finish.py <reference.jsonl> <variant.jsonl>... > <result.jsonl>

The variants come from the same llama.cpp build, which followed the same tokens but calculated in
another equivalent way (see dump.cpp). For each candidate token, the result holds the smallest gap to
the best score in any of these runs. The two limits come from the same runs; tests/reference/README.md
explains them.
"""

import json
import math
import sys


def load(path):
    with open(path) as lines:
        return [json.loads(line) for line in lines]


def main():
    header, *prompts = load(sys.argv[1])
    variants = [{e["id"]: e for e in load(path) if "id" in e} for path in sys.argv[2:]]
    margins = [0.0]
    limit = 0.0
    for variant in variants:
        squares = count = 0
        for prompt in prompts:
            other = variant[prompt["id"]]
            assert other["prompt_tokens"] == prompt["prompt_tokens"]
            assert other["output_tokens"] == prompt["output_tokens"]
            for top, other_top in zip(prompt["top"], other["top"], strict=True):
                scores = dict(map(tuple, other_top))
                for token, score in top:
                    if token in scores:
                        squares += (score - scores[token]) ** 2
                        count += 1
        limit = max(limit, math.sqrt(squares / count))

    for prompt in prompts:
        prompt["gaps"] = []
        for i, top in enumerate(prompt["top"]):
            runs = [top] + [variant[prompt["id"]]["top"][i] for variant in variants]
            gaps = {token: top[0][1] - score for token, score in top}
            for run in runs[1:]:
                scores = dict(map(tuple, run))
                own = scores.get(top[0][0])
                for token in gaps:
                    if own is not None and token in scores:
                        gaps[token] = min(gaps[token], max(0.0, own - scores[token]))
                # How far a run can be from the reference where the two choose differently.
                if run[0][0] != top[0][0]:
                    reference = dict(map(tuple, top))
                    margins.append(top[0][1] - reference.get(run[0][0], top[-1][1]))
            prompt["gaps"].append([round(gaps[token], 5) for token, _ in top])

    # Ignores the few largest margins, which belong to positions that the gaps already cover.
    margins.sort()
    header["near_tie_tolerance"] = round(margins[int(0.95 * (len(margins) - 1))], 3)
    header["score_difference_limit"] = round(1.25 * limit, 3)
    print(f"{len(margins) - 1} other choices, margins: median {margins[len(margins) // 2]:.3f}, "
          f"95% {header['near_tie_tolerance']}, largest {margins[-1]:.3f}; "
          f"score differences up to {limit:.3f}", file=sys.stderr)
    for entry in [header, *prompts]:
        print(json.dumps(entry, ensure_ascii=False, separators=(",", ":")))


main()
