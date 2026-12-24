# Contract: Command Line

```text
zlama generate -m <file> [options]
zlama chat     -m <file> [options]
zlama serve    -m <file> [options]
zlama score    -m <file> -f <file> [options]
zlama bench    -m <file> [options]
zlama verify   -m <file> --reference <file> [options]
zlama --help | --version
```

Generated text and reports go to standard output. Messages, statistics and errors go to standard
error.

## Options for all commands

| Option | Default | Meaning |
|--------|---------|---------|
| `-m, --model <file>` | required | GGUF file |
| `-t, --threads <n>` | performance cores and a quarter of the efficient ones | Threads for generation, and for prompts unless `-tb` is set |
| `-tb, --threads-batch <n>` | performance and efficient cores | Threads for prompt processing |
| `--scalar` | off | Use only the scalar reference calculations |
| `--cache-type <f16\|q8_0>` | `f16` | Format of the key/value cache. `q8_0` needs about half the memory and is less exact (feature 005); CPU only |
| `--backend <cpu\|mlx>` | `cpu` | What does the calculations; `mlx` needs a build with `-Dmlx` (feature 006) |
| `--mlx-precision <f16\|f32>` | `f16` | Type of the numbers between the weights; requires `--backend mlx` |

## `generate`

| Option | Default | Meaning |
|--------|---------|---------|
| `-p, --prompt <text>` | | Prompt text |
| `-f, --file <path>` | | Read the prompt from a file; `-` means standard input |
| `--chat` | off | Send the prompt as a user message in the chat format of the model |
| `--system <text>` | none | System message; requires `--chat` |
| `-n, --max-tokens <n>` | until the context is full | Token limit |
| `-c, --context <n>` | smaller of 4096 and the model's limit | Context size in tokens |
| `--draft-model <file>` | none | Smaller model with the same vocabulary that proposes tokens |
| `--draft-tokens <n>` | 4 | Most tokens that the draft model proposes at once |
| `--draft-min-probability <percent>` | 60 | The draft model stops proposing below this probability |
| `--lookup-tokens <n>` | 8, growing to 32 while all are right; 7 with `--backend mlx` | Most tokens to propose from a repeat in the text so far; 0 turns this off |
| `--temperature <t>` | 0 | Draw tokens at random, more freely the higher this is; 0 always takes the best token |
| `--top-k <n>` | 40 | Draw only from this many of the best tokens; 0 means all |
| `--top-p <p>` | 0.95 | Draw only from the best tokens that reach this probability |
| `--min-p <p>` | 0.05 | Leave out tokens below this part of the best probability |
| `--seed <n>` | random | The same seed gives the same text on the CPU |
| `--stop <text>` | none | End the answer before this text |
| `--session <file>` | none | Keep the processed context in this file, so that the same beginning of a prompt is not processed again; CPU only |

Proposed tokens change only the speed on the CPU. With `--backend mlx`, a batch is calculated by other kernels
than a single token, so another token can be chosen where two scores are almost equal.

Exactly one of `-p` and `-f` is required. Without `--chat`, the prompt is sent unchanged and special
tokens in it are recognised, as `llama-completion` does. With `--chat`, special tokens inside the
user and system text are treated as ordinary text.

When generation ends, standard error shows the stop reason (`end`, `stop`, `limit`, `context` or
`interrupted`), the token counts and the speed of both phases.

## `chat`

A conversation in the terminal. Each line of standard input is a question. `/clear` begins again, `/exit` or Ctrl-D ends,
and Ctrl-C stops an answer. It takes the options of `generate`, except `-p`, `-f` and `--chat`. With `--session`, the
conversation is saved at the end and continued the next time. When the context is almost full, the oldest questions are
forgotten.

## `serve`

A server for chat apps. The interface is in [its own contract](../../009-server/contract.md). It takes the options of
`generate`, except `-p`, `-f`, `--chat`, `--system` and `--session`. Those for sampling are the defaults for requests.

| Option | Default | Meaning |
|--------|---------|---------|
| `--host <address>` | 127.0.0.1 | Address to listen on. There is no password |
| `--port <n>` | 8080 | Port; 0 takes a free one, which is printed |
| `--slots <n>` | 1 | Conversations that stay in memory. Each needs its own context |

## `score`

Prints the mean negative log-likelihood and the perplexity of a text, to compare formats of a model or of the cache. CPU
only.

| Option | Default | Meaning |
|--------|---------|---------|
| `-f, --file <path>` | required | The text; `-` means standard input |

## `bench`

| Option | Default | Meaning |
|--------|---------|---------|
| `--prompt-tokens <n>` | 512 | Prompt length; 0 skips the test |
| `--gen-tokens <n>` | 128 | Generation length; 0 skips the test |
| `-r, --repetitions <n>` | 5 | Timed repetitions |
| `--depth <n>` | 0 | Tokens in the cache before each test |
| `--json` | off | JSON output |

JSON output is one object:

```json
{
  "zlama_commit": "…", "build_mode": "ReleaseFast", "cpu_features": ["avx2", "avxvnni"],
  "cpu": "…", "model_file": "…", "model_bytes": 0, "scalar": false,
  "backend": "cpu", "cache_type": "f16", "depth": 0,
  "tests": [
    {"kind": "prompt", "tokens": 512, "threads": 14, "tokens_per_second": [0.0],
     "mean": 0.0, "stddev": 0.0}
  ]
}
```

`kind` is `prompt` or `generation`. The commit ends in `-dirty` if the working tree had changes.

## `verify`

| Option | Default | Meaning |
|--------|---------|---------|
| `--reference <file>` | required | Reference data for this model |
| `--only <id,id,…>` | all prompts | Check only these prompts, so that slow `--scalar` runs can be split |

Prints one line per prompt with the tokenisation result, the positions compared, the mismatches and
the near-ties, followed by a summary. For each mismatch and near-tie it prints the prompt id, the
position, both tokens and their scores. The format of the reference file is in
[reference-data.md](./reference-data.md).

## Exit codes

| Code | Meaning |
|-----:|---------|
| 0 | Success |
| 1 | Verification found a mismatch |
| 2 | Wrong command-line use |
| 3 | The model file is malformed or unsupported |
| 4 | Not enough memory, or the prompt does not fit in the context |
| 5 | Other failure, such as a file that cannot be read |
| 77 | `verify` skipped because the model file is missing |
| 130 | Interrupted by the user |
