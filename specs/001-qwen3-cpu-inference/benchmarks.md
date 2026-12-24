# Benchmarks: CPU

Measured on 2026-12-22 with `tools/compare_bench.sh`. The two programs took turns.

- **Machine**: Intel Core Ultra 7 165H, 64 GB, Linux 6.17, connected to power, `balanced` power profile
- **zlama**: f90c52f, ReleaseFast
- **llama.cpp**: v1.2.0 (7b923e60), built with `tools/reference/build.sh`
- **Work**: 512 prompt tokens and 128 generated tokens, 2 rounds of 3 repetitions
- **Threads**: 8 and 14 for zlama; 6, 8 and 14 for llama.cpp

**Other programs were running**, among them a file check that used one core, so this is not the baseline
that T033 and T044 ask for. `bench` does not use repeat lookup or a draft model.

Tokens per second, mean and standard deviation:

| Model, Q4_K_M | Test | Threads | zlama | llama.cpp |
|---|---|---:|---:|---:|
| Ministral 3 3B | prompt | 6 | | 97.64 ± 22.45 |
| | prompt | 8 | 166.28 ± 7.98 | 105.46 ± 24.14 |
| | prompt | 14 | **185.61 ± 11.23** | **132.55 ± 1.70** |
| | generation | 6 | | 15.74 ± 1.75 |
| | generation | 8 | **24.66 ± 0.91** | 14.59 ± 2.78 |
| | generation | 14 | 23.45 ± 3.69 | **19.25 ± 0.68** |
| Qwen3 4B | prompt | 6 | | 69.39 ± 17.64 |
| | prompt | 8 | 121.59 ± 6.84 | 81.40 ± 3.81 |
| | prompt | 14 | **128.97 ± 17.12** | **103.03 ± 1.72** |
| | generation | 6 | | 11.80 ± 2.18 |
| | generation | 8 | **20.45 ± 0.66** | **13.38 ± 0.83** |
| | generation | 14 | 18.41 ± 2.47 | 13.05 ± 0.82 |

Peak memory with a context of 512 tokens: 2.35 GiB against 3.55 GiB for Ministral 3 3B, and 2.67 GiB against
4.16 GiB for Qwen3 4B.

## Faster prompts, 2026-12-23

Before is 6afaa56 and after is the change that adds this section, both ReleaseFast on the same machine. Ministral 3
3B Q4_K_M, 14 threads. The two builds took turns, with one timed repetition in each round.

**Not comparable with the table above**: the power profile was `power-saver`, and other programs were running (load
average 12 to 19, part of it from the benchmark itself).

| Test | Rounds | Before, tokens/s | After, tokens/s | Change |
|---|---:|---:|---:|---:|
| Prompt of 512 | 4 | 65.8 (64.1 to 69.1) | 73.7 (69.2 to 76.6) | +12% |
| Prompt of 1,024 | 3 | 59.6 (56.7 to 61.6) | 66.1 (62.5 to 70.2) | +11% |
| Generation of 32, first series | 4 | 11.5 (10.9 to 12.4) | 12.3 (12.0 to 12.5) | none shown |
| Generation of 32, second series | 3 | 11.7 (11.5 to 11.8) | 11.3 (10.5 to 11.9) | none shown |

Only the prompts of 512 were measured with the final code. The other rows are from before two changes: sums are added
up in the old order again, and the last layer calculates results only for tokens whose scores are needed.

Scores and the key/value cache are the same as before, bit for bit: compared for Q4_K_M, Q5_K_M and Q8_0, with a
prompt of 700 tokens and then passes of 1 to 9 tokens. Adding the parts of a sum in the order of llama.cpp instead
was tried, and made `verify` fail for Q5_K_M with one mismatch.

One thread, best of many runs, as time before divided by time after:

| Kernel | Performance core | Efficient core |
|---|---:|---:|
| Q4_K, 120 rows | 1.08 | 0.97 |
| Q5_K, 120 rows | 1.10 | 1.05 |
| Q6_K, 120 rows | 1.28 | 1.28 |
| Q6_K, 1 row | 1.25 | 1.10 |
| Q8_0, 120 rows | 1.04 | 1.08 |
| `dotKeys`, 1 query over 2,048 keys | 1.12 | 0.93 |
| `dotKeys`, 8 queries over 2,048 keys | 1.01 | 1.95 |
| `mixValues`, 8 queries over 2,048 values | 1.24 | 2.86 |

The rows for Q4_K and Q5_K were measured before `vpackssdw` replaced `vphaddw` in `addBlock`.

Centring the sums of Q4_K and Q5_K like those of Q6_K was tried too. It was slower, down to 0.80, so it is not used.

### Tried and not used: learning how many tokens to propose

The number of tokens proposed from a repeat depended on how often repeats of the same length had been right in the
text so far, and repeats of 1 and 2 tokens were used too. The output stayed the same.

Replayed on recorded texts, this was 1% to 6% faster than the current rule, assuming that one more token in a pass
costs 0.15 or 0.27 of a pass for one token. Runs with `generate`, in pairs that took turns, did not confirm it. They
used the `power-saver` profile, where the speed of equal runs differed by up to a factor of 2:

| Text | Pairs | Speed after / before |
|---|---:|---|
| CSV to JSON | 3 | 1.10 to 1.13 (sorted runs) |
| Renaming in code, first series | 3 | 0.67 to 0.81 (sorted runs) |
| Renaming in code, second series | 6 | 0.55, 0.95, 1.00, 1.19, 1.02, 1.02 |
| Adding comments to code | 6 | 0.90, 1.20, 0.84, 1.88, 1.16, 0.96 |
| Essay | 3 | 0.96 to 1.09 (sorted runs) |

It is worth another measurement on an idle machine in the `balanced` profile.
