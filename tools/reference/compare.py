#!/usr/bin/env python3
"""Compares files from dump.cpp that follow the same output tokens.

Usage: compare.py <reference.jsonl> <variant.jsonl>...

Prints how far the scores of the variants are from the reference, how often another token has the
highest score, and by how much the reference preferred its own token in those cases.
"""

import json
import math
import sys


def load(path):
    with open(path) as lines:
        entries = [json.loads(line) for line in lines]
    return {e["id"]: e for e in entries if "id" in e}


def main():
    reference = load(sys.argv[1])
    for path in sys.argv[2:]:
        positions = 0
        differences = []
        flips = []
        for name, entry in load(path).items():
            for i, (top, other) in enumerate(zip(reference[name]["top"], entry["top"])):
                positions += 1
                scores = dict(map(tuple, top))
                differences += [scores[t] - s for t, s in other if t in scores]
                choice = other[0][0]
                if choice != top[0][0]:
                    margin = top[0][1] - scores.get(choice, -math.inf)
                    flips.append((round(margin, 3), name, i))
        flips.sort(reverse=True)
        rms = math.sqrt(sum(d * d for d in differences) / len(differences))
        print(f"{path}: {positions} positions, score difference rms {rms:.3f} "
              f"max {max(map(abs, differences)):.2f}, {len(flips)} other choices")
        print("  largest margins:", ", ".join(f"{m} ({n} {i})" for m, n, i in flips[:6]))


main()
