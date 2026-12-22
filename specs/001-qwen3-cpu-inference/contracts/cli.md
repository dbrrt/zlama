# Contract: Command Line

```text
zlama generate -m <file> [options]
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
| `-t, --threads <n>` | chosen from the core types | Threads for generation, and for prompts unless `-tb` is set |
| `-tb, --threads-batch <n>` | chosen from the core types | Threads for prompt processing |
| `--scalar` | off | Use only the scalar reference calculations |
| `--backend <cpu\|mlx>` | `cpu` | What does the calculations; `mlx` needs a build with `-Dmlx` (feature 006) |
| `--mlx-precision <f16\|f32>` | `f16` | Type of the numbers between the weights; requires `--backend mlx` |

## `generate`

| Option | Default | Meaning |
|--------|---------|---------|
| `-p, --prompt <text>` | | Prompt text |
| `-f, --file <path>` | | Read the prompt from a file; `-` means standard input |
| `--chat` | off | Send the prompt as a user message in the Qwen3 chat format |
| `--system <text>` | none | System message; requires `--chat` |
| `-n, --max-tokens <n>` | until the context is full | Token limit |
| `-c, --context <n>` | smaller of 4096 and the model's limit | Context size in tokens |
| `--draft-model <file>` | none | Smaller model with the same vocabulary that proposes tokens |
| `--draft-tokens <n>` | 4 | Most tokens that the draft model proposes at once |
| `--draft-min-probability <percent>` | 60 | The draft model stops proposing below this probability |
| `--lookup-tokens <n>` | 8, or 7 with `--backend mlx` | Most tokens to propose from a repeat in the text so far; 0 turns this off |

Proposed tokens change only the speed on the CPU. With `--backend mlx`, a batch is calculated by other kernels
than a single token, so another token can be chosen where two scores are almost equal.

Exactly one of `-p` and `-f` is required. Without `--chat`, the prompt is sent unchanged and special
tokens in it are recognised, as `llama-completion` does. With `--chat`, special tokens inside the
user and system text are treated as ordinary text.

When generation ends, standard error shows the stop reason (`end`, `limit`, `context` or
`interrupted`), the token counts and the speed of both phases.

## `bench`

| Option | Default | Meaning |
|--------|---------|---------|
| `--prompt-tokens <n>` | 512 | Prompt length; 0 skips the test |
| `--gen-tokens <n>` | 128 | Generation length; 0 skips the test |
| `-r, --repetitions <n>` | 5 | Timed repetitions |
| `--json` | off | JSON output |

JSON output is one object:

```json
{
  "zlama_commit": "…", "build_mode": "ReleaseFast", "cpu_features": ["avx2", "avxvnni"],
  "cpu": "…", "model_file": "…", "model_bytes": 0, "scalar": false,
  "backend": "cpu",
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
