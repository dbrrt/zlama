# Roadmap: Mistral Models and Optimisation Waves

**Date**: 2026-12-22. **Status**: waves 1 to 5 are mostly built, and so are waves 7 to 26. Each wave
becomes its own Spec Kit feature, unless it is marked otherwise. Speed limits below are calculated, not
measured (see "Numbers").

## Target models

| Model | Released | Fits this machine? | Decision |
|-------|----------|--------------------|----------|
| Ministral 3 3B, 8B, 14B | Dec 2025 | Yes: 2.2, 5.2 and 8.2 GB in Q4_K_M | **Main target**, starting with 3B |
| Devstral Small 2 24B | Dec 2025 | Yes, slowly | Same layer design as Ministral 3; check it once 14B works |
| Shieldstral 1.0 3B | Jul 2026 | Yes | Built on Ministral 3 3B; its text part is expected to work |
| Mistral Small 4 119B | Mar 2026 | No: 32 GB even at about 1 bit per weight | Not planned |
| Mistral 5 Nano 95B (NemoChonk, preview) | Dec 2026 | Only at about 2 bits per weight (29 GB); 53 GB in its native MXFP4 is too much | Not planned for now, see "Later" |
| Mistral Large 4 1T | Sep 2026 | No | Not planned |

Ministral 3 is the newest Mistral family that runs well here. Its Q4_K_M files use only F32, Q4_K and
Q6_K, the formats zlama already reads, so every kernel written for Qwen3 serves it too.

## Where things stand

| Wave | Built | Still open |
|------|-------|------------|
| 1, correct output (001) | Yes | Qwen3 4B Q4_K_M passes `verify` on the CPU, with and without `--scalar`. The benchmarks on an idle machine |
| 2, Ministral 3 (002) | Yes | Q4_K_M passes `verify` on Metal, and with the fast kernels on the CPU, including the prompt of 17,555 tokens. `--scalar` has one mismatch in the short prompts |
| 3, fast products (001) | Yes | Faster than llama.cpp in every test, but measured on a busy machine |
| 4, Q5_K and Q8_0 (003) | Yes | Q5_K_M passes `verify`. Q8_0 does not: one mismatch with the fast kernels and two with `--scalar`, explained as rounding in attention |
| 5, speculative decoding (004) | Yes, with a draft model and from repeats | No spec of its own, and no comparison with the speculative decoding of llama.cpp |
| 5, compact cache (005) | Now wave 10 | |
| MLX on the Mac (006) | Yes, verified for both Q4_K_M models | The speed target |

## Waves 7 to 26

Built on 2026-12-24. Speeds are in [the benchmarks](013-speed/benchmarks.md), which were measured on a busy machine.

| Wave | What you get | State |
|------|--------------|-------|
| 7. Prove it | Tests on GitHub for every push, on three processor targets | Workflow written, but it has not run on GitHub yet. Benchmarks on an idle machine are open |
| 8. Server ([009](009-server/spec.md)) | `zlama serve`, a part of the OpenAI chat API | Built. Not tried with the official client |
| 9. Sampling ([010](010-sampling/spec.md)) | Temperature, top-k, top-p, min-p, seed | Built |
| 10. Compact cache ([005](005-compact-cache/spec.md)) | `--cache-type q8_0` | Built. Passes `verify`, and is faster with 8,000 tokens; 32,768 not measured |
| 11. Larger models ([011](011-larger-models/spec.md)) | Ministral 3 14B checked | 14B passes `verify`. 8B and Devstral are open: not downloaded |
| 12. Fast packing | A quicker start | Built, faster |
| 13. Attention on all threads | Faster writing with long contexts | Built, faster |
| 14. Growing repeats | Faster copying of long passages | Built, faster in 2 runs of one text |
| 15. Threads for writing | A better default | Built, faster |
| 16. `bench --depth` | Speed with a full cache | Built |
| 17. Prompt reuse | A new turn processes only what is new | Built |
| 18. Conversations of several turns | Any number of messages, in both chat formats | Built |
| 19. `zlama chat` ([012](012-conversations/spec.md)) | A conversation in the terminal | Built |
| 20. Stop texts | `--stop`, and `stop` in requests | Built |
| 21. Saved sessions | `--session` | Built, CPU only |
| 22. Server slots | Several conversations stay in memory | Built |
| 23. Forgetting the oldest turns | Conversations without end | Built, in `chat` only |
| 24. `zlama score` | How well a model predicts a text | Built, CPU only |
| 25. Damaged input | 4,000 models with random damage are loaded and run; damaged sessions | Built |
| 26. Faster tests | One program with optimisation: about a minute instead of 4 | Built |

The sections below are the original plans of waves 7 to 11.

### Wave 7: prove it (features 001, 002 and 003)

No new features.

1. Regenerate the CPU reference data for Qwen3 4B Q4_K_M, and pass `verify` with and without `--scalar`.
2. The same for Ministral 3 3B Q4_K_M, and the prompt of more than 16,384 tokens (002, T008 to T010).
3. Explain the Q8_0 mismatches (003, T010): compare the values after each layer with the reference.
4. Run the tests that need no model on GitHub for every push. There is no such check today. The machines
   there may lack AVX-VNNI, which also tests the path without it.
5. Bring `tasks.md` of feature 001 up to date with what is built.
6. On an idle machine, repeat the benchmarks and set the open targets (001 T044, 003 T005, 006 T010).

*Done when*: `verify` passes on the CPU for every format the README names, or the README says which one does not.

### Wave 8: server (new feature 009)

`zlama serve -m <file>` answers `POST /v1/chat/completions`, `GET /v1/models` and `GET /health`.

- **In**: whole and streamed answers, conversations of several turns, `max_tokens`, `stop`, token counts
- **Prompt reuse**: a new turn processes only the tokens that differ from the cached ones. Without this, every
  turn would process the whole conversation again. On the CPU this cannot change the output, because the scores do
  not depend on how tokens are divided into batches
- **One request at a time**: the others wait. `/health` still answers
- **Safe by default**: listens on 127.0.0.1 only. `--host` opens it to the network, without a password
- **Out**: tool calls, images, several answers at once, HTTPS. A request that needs one of these gets a clear
  error. `temperature` is ignored until wave 9, and the documentation says so
- **Principles**: only the standard library (V). Requests are read and checked before generation starts, which
  then allocates nothing (IV)

Order: conversations in `src/chat.zig`, then prompt reuse in `src/speculative.zig`, then the engine setup shared
with `generate`, then HTTP in `src/cli/serve.zig`.

*Done when*: a standard OpenAI client works against it in both modes, answers equal those of `zlama generate`, a
client that leaves stops a streamed answer, and a second turn processes only its new tokens.

### Wave 9: sampling (new feature 010)

Temperature, top-k, top-p, min-p and a seed, for `generate` and `serve`. The best token stays the default. Proposals
still work: a token is drawn from the large model's scores and compared with the proposed one, so the
probabilities do not change. Fewer proposals will match, so measure whether they still pay off.

*Done when*: the same seed gives the same text on the CPU, with and without proposals, and the frequencies of
drawn tokens match the calculated probabilities.

### Wave 10: compact key/value cache (feature 005)

As described under wave 5. It matters more once a server keeps long conversations. On the CPU first.

*Done when*: `verify` passes against llama.cpp with the same cache format, and generation at 32,768 tokens is
measurably faster than with F16. The estimate is 11 to 15 tokens/s for the 3B.

### Wave 11: larger models (new feature 011)

Reference data and `verify` for Ministral 3 8B and 14B, which only add a separate output matrix. Then try Devstral
Small 2 24B: at about 14 GB in Q4_K_M, reading it once per token limits generation to about 4 tokens/s before
proposals, so test it with the 3B as the draft model if the vocabularies match.

### Later

- **Mistral 5 Nano**: measured in llama.cpp b13598 with a 2-bit file, it writes 5.8 tokens/s on this CPU and 8.6 with
  part of it on the GPU. In zlama it is close to a second engine (see wave 6), for a model that is still a preview.
- **NVIDIA GPU**: useful here only as the proposer for a larger model on the CPU, because of its 4 GB.
- **Tool calls, and several requests at once**: after wave 8, if an app needs them.

## Earlier waves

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

### Wave 6: decisions for later (replaced by "Later" above)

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
