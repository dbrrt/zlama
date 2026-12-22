# Roadmap: Mistral Models and Optimisation Waves

**Date**: 2026-12-22. **Status**: proposal. Each wave becomes its own Spec Kit feature, unless it is
marked as part of feature 001. Speed limits below are calculated, not measured (see "Numbers").

## Target models

| Model | Released | Fits this machine? | Decision |
|-------|----------|--------------------|----------|
| Ministral 3 3B, 8B, 14B | Dec 2025 | Yes: 2.2, 5.2 and 8.2 GB in Q4_K_M | **Main target**, starting with 3B |
| Devstral Small 2 24B | Dec 2025 | Yes, slowly | Same layer design as Ministral 3; check it once 14B works |
| Shieldstral 1.0 3B | Jul 2026 | Yes | Built on Ministral 3 3B; its text part is expected to work |
| Mistral Small 4 119B | Mar 2026 | No: 32 GB even at about 1 bit per weight | Not planned |
| Mistral 5 Nano 95B (NemoChonk, preview) | Dec 2026 | No: 53 GB in its native MXFP4, with 62 GB of memory in total | Wave 6, needs a decision |
| Mistral Large 4 1T | Sep 2026 | No | Not planned |

Ministral 3 is the newest Mistral family that runs well here. Its Q4_K_M files use only F32, Q4_K and
Q6_K, the formats zlama already reads, so every kernel written for Qwen3 serves it too.

## Waves

### Wave 1: correct output (feature 001, T011 to T030)

Unchanged: Qwen3 generates text and matches llama.cpp. Nothing can be optimised before this
(constitution, principle II).

### Wave 2: Ministral 3 support (new feature 002)

Placed **before** optimisation, so that the kernels are tuned on both families at once.

Differences from Qwen3, read from the pinned llama.cpp and the 3B file:

- YaRN position scaling (factor 16, original context 16,384), which affects short prompts too
- Attention temperature scaling (0.1), which has an effect only from position 16,384
- No query and key norms
- `tekken` text splitting, which depends on upper and lower case, so the Unicode tables must hold
  more categories than Qwen3 needs
- A start-of-text token, and Mistral's own chat format
- 8B and 14B have a separate output matrix, which zlama already supports

*Done when*: `zlama verify` passes for Ministral 3 3B Q4_K_M, including one prompt longer than 16,384
tokens. Needs a 2.2 GB download.

### Wave 3: fast matrix products (feature 001, T031 to T044)

Threads, packed weights and AVX-VNNI kernels for Q4_K and Q6_K, as planned. Benchmarks cover
Qwen3 4B **and** Ministral 3 3B.

*Done when*: both models are at least as fast as llama.cpp.

### Wave 4: Q5_K, then Q8_0 (new feature 003)

Mistral publishes Ministral 3 in Q4_K_M, Q5_K_M, Q8_0 and BF16. In the pinned llama.cpp on x86, Q5_K
has neither packed weights nor a multi-row kernel: every row goes through a one-row product. For
Q4_K, turning packing off costs llama.cpp about 29% of its prompt speed (114 to 81 tokens/s). Q5_K_M
is therefore where zlama is most likely to win clearly on prompts. Q8_0 comes second, because
llama.cpp does have a multi-row kernel for it.

*Done when*: a target set from a measured Q5_K_M baseline is met. T045 to T048 (Q8_0 and F16 for
Qwen3) move here, with BF16 considered in place of F16.

### Wave 5: beyond the memory limit (new features 004 and 005)

Once wave 3 is done, memory bandwidth limits generation, and faster kernels stop helping.

- **Speculative decoding (004)**: Ministral 3 3B proposes tokens and 14B checks several in one pass
  over its weights. Both use the same tokeniser type and vocabulary size; the token lists must be
  compared first. With 4 proposed tokens, the estimate for 14B is 1.3× if 70% are accepted and 1.6×
  if 80% are. The real rate is unknown. Greedy output must stay identical. Compare with llama.cpp's
  own speculative decoding, not only its plain mode.
- **Compact key/value cache (005)**: every new token reads the whole cache. For the 3B at 32,768
  tokens, that is 3.5 GB in F16, more than the 2.1 GB of weights. Q8_0 would cut it to 1.9 GB and
  raise the limit at that length from about 11 to 15 tokens/s. This changes results slightly, so
  compare it with llama.cpp using the same cache format.

### Wave 6: decisions for later

- **Mistral 5 Nano (NemoChonk)**: only 6.7B of its 95B parameters are active per token, which suits a
  CPU. However, it needs a machine with more memory, a newer llama.cpp pin (v1.2.0 lacks it), MXFP4,
  expert routing, state-space layers and sparse attention. That is close to a second engine, and
  the model is still a preview.
- **GPU**: the RTX 500 Ada has 4 GB, enough for the 3B with a moderate context. Running the 3B there
  as the proposer for a 14B on the CPU would leave the CPU's memory bandwidth to the 14B. Consider it
  if wave 5 shows a good acceptance rate.

## Numbers

Read bandwidth is 60.8 GB/s (feature 001, `research.md` R2). The limit is that figure divided by the
bytes read per token, leaving out an embedding that is only used for lookup.

| Model, Q4_K_M | Read per token | Generation limit | F16 cache at 32,768 tokens |
|---------------|---------------:|-----------------:|---------------------------:|
| Qwen3 4B | 2.49 GB | 24 tokens/s | 4.8 GB |
| Ministral 3 3B | 2.14 GB | 28 tokens/s | 3.5 GB |
| Ministral 3 8B | 4.89 GB | 12 tokens/s | 4.6 GB |
| Ministral 3 14B | 7.85 GB | 8 tokens/s | 5.4 GB |

The limits assume a nearly empty cache. For comparison, llama.cpp reaches about 14 tokens/s with
Qwen3 4B, a provisional measurement.
