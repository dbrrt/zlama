# Data Model: Qwen3 Text Generation on CPU

## Model file

A read-only mapping of a GGUF file. Nothing in it is trusted.

| Field | Meaning | Validation |
|-------|---------|------------|
| magic, version | `GGUF`, 3 | Exact match |
| metadata count, tensor count | Number of entries | Must fit in the remaining file size |
| metadata | Key, type, value | Lengths checked against the file end; unknown keys ignored; duplicate keys rejected |
| tensors | Name, dimensions, format, offset | 1 to 4 dimensions; element count must not overflow; offset aligned; data inside the file; names unique |
| alignment | `general.alignment`, default 32 | Power of two, at least 8 |

## Model settings

Read from `qwen3.*` metadata. Values in the last column are from the target model.

| Field | Source | Target model |
|-------|--------|-------------:|
| layers | `block_count` | 36 |
| width | `embedding_length` | 2,560 |
| feed-forward width | `feed_forward_length` | 9,728 |
| heads, key/value heads | `attention.head_count`, `attention.head_count_kv` | 32, 8 |
| head size | `attention.key_length` (must equal `value_length`) | 128 |
| position base | `rope.freq_base` | 5,000,000 |
| norm epsilon | `attention.layer_norm_rms_epsilon` | 1e-6 |
| context limit | `context_length` | 262,144 |
| vocabulary | length of `tokenizer.ggml.tokens` | 151,936 |

Rules: `general.architecture` is `qwen3`; heads is a multiple of key/value heads; the head size is
even; every value is above zero and within a fixed upper limit; position scaling metadata, if
present, is rejected as unsupported.

## Weights

Per layer: `attn_norm`, `attn_q`, `attn_k`, `attn_v`, `attn_q_norm`, `attn_k_norm`, `attn_output`,
`ffn_norm`, `ffn_gate`, `ffn_up`, `ffn_down`. Global: `token_embd`, `output_norm` and optionally
`output`. If `output` is missing, `token_embd` is used in its place.

Each tensor's shape must match the settings. Formats:

| Format | Block | Bytes per block |
|--------|------:|----------------:|
| F32 | 1 | 4 |
| F16 | 1 | 2 |
| Q8_0 | 32 | 34 |
| Q4_K | 256 | 144 |
| Q6_K | 256 | 210 |

Row length must be a multiple of the block size. A tensor that is not listed above is rejected, since
ignoring it could change the output without notice.

**Packed matrix**: 8 rows interleaved in 4-byte steps. It has the same values as its source, and a
row count that is not a multiple of 8 leaves the last rows in the original layout.

## Tokeniser

Token strings, token types, merge ranks, and the end and padding token ids. Token ids in the
metadata must be inside the vocabulary. Merges must refer to known tokens.

## Session

| Field | Meaning |
|-------|---------|
| context size | Default is the smaller of 4,096 and the context limit |
| batch size | Up to 512 prompt tokens at a time |
| key/value cache | F16, sized layers × context × key/value heads × head size × 2 |
| scratch memory | Per batch and per thread, sized at creation |
| position | Number of tokens in the cache |

States:

```text
created → processing prompt → generating → finished (end marker | token limit | context full | interrupted)
```

Creation is the only step that allocates. Creation fails if the memory cannot be reserved. A prompt
that is empty or longer than the context is rejected in the `created` state.

## Thread pool

Performance cores, efficient cores and excluded cores (those without L3), plus separate thread
counts for prompt processing and generation. A count above the number of available CPUs is rejected.

## Reference data and benchmark report

See [contracts/reference-data.md](./contracts/reference-data.md) and
[contracts/cli.md](./contracts/cli.md).
