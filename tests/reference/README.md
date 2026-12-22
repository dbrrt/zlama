# Reference Data

What llama.cpp calculates, for `zlama verify`. The format and the rules are in the
[contract](../../specs/001-qwen3-cpu-inference/contracts/reference-data.md). The files are generated, never edited.

## How to generate a file

`tools/reference/build.sh` builds the pinned llama.cpp. Then, with `$MODEL` and an empty directory `$D`:

```sh
tools/reference/generate.sh "$MODEL" $D/base.jsonl
DUMP_PLAIN=1 tools/reference/generate.sh "$MODEL" $D/plain.jsonl $D/base.jsonl
DUMP_FLASH=1 tools/reference/generate.sh "$MODEL" $D/flash.jsonl $D/base.jsonl
DUMP_BATCH=1 tools/reference/generate.sh "$MODEL" $D/one.jsonl $D/base.jsonl
tools/reference/finish.py $D/base.jsonl $D/plain.jsonl $D/flash.jsonl $D/one.jsonl > $D/result.jsonl
```

The last three follow the tokens of the first, but calculate without repacking, with the combined attention
operation, and one prompt token at a time. Do not change `base.jsonl` while they run. For the files with `metal` in
their name, see the [MLX quickstart](../../specs/006-mlx-backend/quickstart.md).

## Where the limits come from

llama.cpp does not agree with itself exactly, so zlama is allowed about as much difference as there is between
llama.cpp's own runs. `finish.py` prints how large that is, and sets both limits from it.

For Qwen3 4B Q4_K_M on the CPU, these runs differ by a root mean square of about 0.3, and chose another token than the
base run 159 times in 3 x 3200 positions. A repeated base run gave exactly the
same data, and so did three of its prompts with another number of threads. On Metal, where the
activations are not rounded to 8 bits, the runs differ much less, and so the limits are lower.

`en-contractions-01` differs most. The model repeats itself there, and small differences grow: up to 13.9 for a single
score between two runs of llama.cpp, and 13.0 between zlama and the base run. Checked alone with `--only`, this prompt
exceeds the score limit, which applies to all prompts together.
