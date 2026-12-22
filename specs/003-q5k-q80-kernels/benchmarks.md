# Benchmarks: Q5_K_M and Q8_0 on the CPU

Measured on 2026-12-22 with Ministral 3 3B on an Intel Core Ultra 7 165H. **Other programs were running** (load
average 17 to 24), so this is not the idle baseline that T005 asks for.

- **Work**: 512 prompt tokens and 64 generated tokens, 3 rounds of 2 repetitions, the programs taking turns
- **Threads**: 8 and 14; each cell is the mean of the rounds at the faster count
- **Before**: 16d5b87, 14 threads, one round. Q5_K_M and Q8_0 used 64 prompt and 16 generated tokens, because
  they were slow
- **llama.cpp**: v1.2.0 (7b923e60)

| File | Test | Before | After | llama.cpp |
|---|---|---:|---:|---:|
| Q5_K_M | prompt | 4.4 | 144 | 86 |
| | generation | 3.3 | 20.8 | 16.1 |
| Q8_0 | prompt | 21 | 187 | 54 |
| | generation | 13.1 | 16.5 | 10.8 |

Q4_K_M, before and after in 3 rounds at 14 threads: prompt 161 and 179, generation 21.3 and 24.6. The spread
between rounds is larger than these differences, so they show no slowdown and no gain.
