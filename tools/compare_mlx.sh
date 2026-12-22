#!/usr/bin/env bash
# Compares the speed of zlama's MLX backend and the pinned llama.cpp with Metal, on the same Mac. Run
# tools/reference/build.sh first and close other programs. Works with the old bash of macOS.
#
#   tools/compare_mlx.sh <model.gguf> [output folder]
#
# The programs take turns and never run together. The output folder receives the raw results, the
# conditions and summary.txt.
#
# Environment (defaults in brackets):
#   MLX_PREFIX [/opt/homebrew]  where mlx-c is installed
#   PRECISIONS [f16 f32]        values of --mlx-precision to measure
#   PROMPT_TOKENS [512], GEN_TOKENS [128], ROUNDS [3], REPETITIONS [3]
#   LLAMA_BENCH                 [tools/reference/build/bin/llama-bench]
set -euo pipefail
export LC_ALL=C

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "usage: tools/compare_mlx.sh <model.gguf> [output folder]" >&2
    exit 2
fi
model=$1
output=${2:-$root/zig-out/bench/mlx-$(date +%Y%m%d-%H%M%S)}
prefix=${MLX_PREFIX:-/opt/homebrew}
precisions=${PRECISIONS:-f16 f32}
prompt_tokens=${PROMPT_TOKENS:-512}
gen_tokens=${GEN_TOKENS:-128}
rounds=${ROUNDS:-3}
repetitions=${REPETITIONS:-3}
zlama=$root/zig-out/bin/zlama
llama=${LLAMA_BENCH:-$root/tools/reference/build/bin/llama-bench}

fail() { echo "error: $*" >&2; exit 1; }
for tool in jq zig; do
    command -v "$tool" >/dev/null || fail "$tool is required"
done
[[ -r $model ]] || fail "cannot read $model"
[[ -x $llama ]] || fail "$llama is missing; run tools/reference/build.sh"
mkdir -p "$output"
[[ -z $(ls -A "$output") ]] || fail "$output is not empty"

(cd "$root" && zig build -Doptimize=ReleaseFast "-Dmlx=$prefix")

sha256=(sha256sum)
command -v sha256sum >/dev/null || sha256=(shasum -a 256)
pinned=$(sed -n 's/^commit=//p' "$root/tools/reference/PIN")
{
    echo "model: $model"
    echo "model sha256: $("${sha256[@]}" "$model" | cut -d' ' -f1)"
    echo "zlama: $("$zlama" --version), ReleaseFast"
    echo "llama.cpp: $pinned (flags in tools/reference/build.sh), all layers on the GPU"
    echo "machine: $(sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m), $(uname -sr)"
    echo "mlx: $(brew list --versions mlx mlx-c 2>/dev/null | tr '\n' ' ' || true)"
    echo "tokens: $prompt_tokens prompt, $gen_tokens generated; $rounds rounds of $repetitions repetitions"
    echo "start: $(date), $(uptime)"
} >"$output/conditions.txt"

run() { # <llama or precision> <round>
    local name=$output/$1-r$2
    echo "round $2 of $rounds: $1" >&2
    if [[ $1 == llama ]]; then
        "$llama" -m "$model" -p "$prompt_tokens" -n "$gen_tokens" -r "$repetitions" -ngl 99 -o json
    else
        "$zlama" bench -m "$model" --backend mlx --mlx-precision "$1" \
            --prompt-tokens "$prompt_tokens" --gen-tokens "$gen_tokens" -r "$repetitions" --json
    fi >"$name.json" 2>"$name.log" || fail "$1 failed; see $name.log"
}
for ((round = 1; round <= rounds; round++)); do
    # Every second round starts with the other program.
    if ((round % 2 == 1)); then run llama "$round"; fi
    for precision in $precisions; do run "$precision" "$round"; done
    if ((round % 2 == 0)); then run llama "$round"; fi
done
echo "end: $(date), $(uptime)" >>"$output/conditions.txt"

actual=$(jq -r '.[0].build_commit' "$output/llama-r1.json")
[[ ${#actual} -ge 7 && $pinned == "$actual"* ]] || fail "$llama is version $actual, not the pinned $pinned"

jq -n '
    def stats: (add / length) as $mean | {mean: $mean, stddev:
        (if length < 2 then 0 else (map((. - $mean) * (. - $mean)) | add / (length - 1) | sqrt) end)};
    [inputs | if type == "array"
        then .[] | {program: "llama.cpp, \(.backends)", kind: (if .n_prompt > 0 then "prompt" else "generation" end),
                    llama: true, samples: .samples_ts}
        else .backend as $b | .tests[] | {program: "zlama, \($b)", kind, llama: false, samples: .tokens_per_second} end]
    | group_by([.kind, .program])
    | map(.[0] + {samples: (map(.samples) | add)} | . + (.samples | stats))
    | . as $all | map(.kind as $k | . + {ratio: (.mean / ($all[] | select(.llama and .kind == $k) | .mean))})
' "$output"/*-r*.json >"$output/speeds.json"

{
    cat "$output/conditions.txt"
    echo
    printf '%-12s%-32s%-20s%s\n' test program tokens/s "relative to llama.cpp"
    jq -r '.[] | [.kind, .program, .mean, .stddev, .ratio] | @tsv' "$output/speeds.json" |
        while IFS=$'\t' read -r kind program mean stddev ratio; do
            printf '%-12s%-32s%8.2f +- %-8.2f%.3f\n' "$kind" "$program" "$mean" "$stddev" "$ratio"
        done
} | tee "$output/summary.txt"
echo "raw results: $output" >&2
