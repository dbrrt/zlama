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
