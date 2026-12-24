# Benchmarks: Waves 10 and 12 to 16

Measured on 2026-12-24 with Ministral 3 3B Q4_K_M. **Before** is commit e63134d. The two builds took turns.

- **Machine**: Intel Core Ultra 7 165H, 64 GB, Linux 6.17, `power-saver` profile
- **Other programs were running** all the time, with a load average of 17 to 37. Equal runs differed by up to a factor
  of 2, so only differences where the ranges do not overlap are counted as results. Absolute speeds are far below
  those of an idle machine in the `balanced` profile, and must not be compared with other tables
- For a cache that is not empty, the build before was given the same option as `bench --depth`, and nothing else

## Results

| What | Before | After | Runs each |
|---|---:|---:|---:|
| Start with the file in memory, to the first token | 6.5 to 7.8 s | 3.5 to 4.7 s | 3 |
| The same, user CPU time | 37 to 39 s | 6.3 s | 3 |
| Writing with 8,000 tokens in the cache, tokens/s | 1.8 to 2.9 | 4.5 to 5.1 | 3 |
| The same with `--cache-type q8_0`, tokens/s | | 6.2 to 7.0 | 3 |
| Writing with 8 threads (new default) instead of 14 (old), tokens/s | 3.7 to 4.5 | 7.2 to 7.6 | 3 |
| Copying code with one name changed, tokens/s: up to 32 proposals instead of 8 | 23.5 to 29.0 | 30.8 to 31.6 | 2 |

Earlier the same day, with fewer other programs, the start took 2.4 to 2.9 s before and 1.1 s after.

- **Start (wave 12)**: weights are packed with vector instructions.
- **Long contexts (wave 13)**: all threads work on attention, and heads that share keys and values read them together.
  Before, only 2 threads had work in it while writing, and shared rows were read 4 times.
- **Threads (wave 15)**: other programs make this difference larger, because each step waits for the slowest thread. On a
  calmer machine it was 24.7 against 23.5 tokens/s ([feature 001](../001-qwen3-cpu-inference/benchmarks.md)).
- **Repeats (wave 14)**: the text is the same. Without repeats, this took 6.7 to 10.3 tokens/s.

## No difference shown

With an empty cache, the ranges overlap:

| Test, tokens/s | Before | After | After, `q8_0` |
|---|---:|---:|---:|
| Prompt of 256 tokens | 35 to 52 | 40 to 52 | 28 to 52 |
| Writing 16 tokens | 8.0 to 10.3 | 8.1 to 11.0 | 6.4 to 9.9 |
| Prompt of 128 tokens after 8,000 | 12 to 22 | 10 to 20 | 22 to 28 |

## Still open

On an idle machine: all of the above, 32,768 tokens in the cache (the target of wave 10), and llama.cpp.
