#!/usr/bin/env bash
# Compares the speed and peak memory of zlama and the pinned llama.cpp (FR-026). Run
# tools/reference/build.sh first, close other programs and connect the charger.
#
#   tools/compare_bench.sh <model.gguf> [output folder]
#
# The two programs take turns and never run together. Each is judged at its own fastest thread
# count. The output folder receives the raw results, the conditions and summary.txt.
#
# Environment (defaults in brackets):
#   ZLAMA_THREADS [4 6 8 14]    thread counts for zlama, separated by spaces
#   LLAMA_THREADS [4 6 8 14]    thread counts for llama-bench
#   PROMPT_TOKENS [512], GEN_TOKENS [128]
#   ROUNDS [3]                  times that every thread count is measured
#   REPETITIONS [3]             timed repetitions in each round
#   LLAMA_BENCH                 llama-bench of the pinned version [tools/reference/build/bin/llama-bench]
set -euo pipefail
export LC_ALL=C

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "usage: tools/compare_bench.sh <model.gguf> [output folder]" >&2
    exit 2
fi
model=$1
output=${2:-$root/zig-out/bench/$(date +%Y%m%d-%H%M%S)}
read -ra zlama_threads <<<"${ZLAMA_THREADS:-4 6 8 14}"
read -ra llama_threads <<<"${LLAMA_THREADS:-4 6 8 14}"
prompt_tokens=${PROMPT_TOKENS:-512}
gen_tokens=${GEN_TOKENS:-128}
rounds=${ROUNDS:-3}
repetitions=${REPETITIONS:-3}
zlama=$root/zig-out/bin/zlama
llama=${LLAMA_BENCH:-$root/tools/reference/build/bin/llama-bench}

fail() { echo "error: $*" >&2; exit 1; }
for tool in jq zig /usr/bin/time; do
    command -v "$tool" >/dev/null || fail "$tool is required"
done
[[ -r $model ]] || fail "cannot read $model"
[[ -x $llama ]] || fail "$llama is missing; run tools/reference/build.sh"
for number in "$prompt_tokens" "$gen_tokens" "$rounds" "$repetitions" "${zlama_threads[@]}" "${llama_threads[@]}"; do
    [[ $number =~ ^[1-9][0-9]*$ ]] || fail "'$number' is not a positive whole number"
done
mkdir -p "$output"
[[ -z $(ls -A "$output") ]] || fail "$output is not empty"

(cd "$root" && zig build -Doptimize=ReleaseFast)

conditions() {
    local online supplies=""
    for online in /sys/class/power_supply/*/online; do
        [[ -r $online ]] && supplies+="$(basename "$(dirname "$online")")=$(<"$online") "
    done
    printf '%s load=%s profile=%s governor=%s %s\n' "$(date +%FT%T%z)" \
        "$(cut -d' ' -f1-3 /proc/loadavg | tr ' ' ,)" \
        "$(powerprofilesctl get 2>/dev/null || echo unknown)" \
        "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo unknown)" \
        "$supplies"
}

run_zlama() { # <threads> <prompt tokens> <generated tokens> <repetitions>
    "${measure[@]}" "$zlama" bench -m "$model" -t "$1" --prompt-tokens "$2" --gen-tokens "$3" -r "$4" --json
}
run_llama() {
    "${measure[@]}" "$llama" -m "$model" -t "$1" -p "$2" -n "$3" -r "$4" -ngl 0 -o json
}
measure=()

log=$output/conditions.txt
{
    echo "model: $model"
    echo "model sha256: $(sha256sum "$model" | cut -d' ' -f1)"
    echo "zlama: $("$zlama" --version), ReleaseFast"
    echo "llama.cpp: $(sed -n 's/^commit=//p' "$root/tools/reference/PIN") (flags in tools/reference/build.sh)"
    echo "cpu: $(sed -n 's/^model name[^:]*: //p' /proc/cpuinfo | head -1)"
    echo "tokens: $prompt_tokens prompt, $gen_tokens generated; $rounds rounds of $repetitions repetitions"
    echo "threads: zlama ${zlama_threads[*]}; llama.cpp ${llama_threads[*]}"
    conditions
} >"$log"
if awk '{ exit !($1 > 1) }' /proc/loadavg; then
    echo "warning: other programs are using the CPU, so the results are not a baseline" | tee -a "$log" >&2
fi

pairs=${#zlama_threads[@]}
if ((${#llama_threads[@]} > pairs)); then pairs=${#llama_threads[@]}; fi
for ((round = 1; round <= rounds; round++)); do
    for ((i = 0; i < pairs; i++)); do
        # Every second round starts with the other program.
        order=(zlama llama)
        if ((round % 2 == 0)); then order=(llama zlama); fi
        for program in "${order[@]}"; do
            declare -n threads=${program}_threads
            if ((i >= ${#threads[@]})); then continue; fi
            t=${threads[i]}
            echo "round $round of $rounds: $program with $t threads" >&2
            echo "$program round=$round threads=$t $(conditions)" >>"$log"
            "run_$program" "$t" "$prompt_tokens" "$gen_tokens" "$repetitions" \
                >"$output/$program-t$t-r$round.json" 2>"$output/$program-t$t-r$round.log" ||
                fail "$program failed; see $output/$program-t$t-r$round.log"
        done
    done
done

# llama-bench gives a shortened commit.
actual=$(jq -r '.[0].build_commit' "$output/llama-t${llama_threads[0]}-r1.json")
pinned=$(sed -n 's/^commit=//p' "$root/tools/reference/PIN")
[[ ${#actual} -ge 7 && $pinned == "$actual"* ]] || fail "$llama is version $actual, not the pinned $pinned"

# Both formats become {program, kind, threads, samples}, joined over the rounds.
jq -n '
    def stats: (add / length) as $mean | {mean: $mean, stddev:
        (if length < 2 then 0 else (map((. - $mean) * (. - $mean)) | add / (length - 1) | sqrt) end)};
    [inputs | if type == "array"
        then .[] | {program: "llama.cpp", kind: (if .n_prompt > 0 then "prompt" else "generation" end),
                    threads: .n_threads, samples: .samples_ts}
        else .tests[] | {program: "zlama", kind, threads, samples: .tokens_per_second} end]
    | group_by([.kind, .program, .threads])
    | map(.[0] + {samples: (map(.samples) | add)} | . + (.samples | stats))
' "$output"/*-t*-r*.json >"$output/speeds.json"

fastest() { # <program> <kind> <field>
    jq -r --arg p "$1" --arg k "$2" --arg f "$3" \
        'map(select(.program == $p and .kind == $k)) | max_by(.mean)[$f]' "$output/speeds.json"
}

# Peak memory: one prompt, so that both programs have the same context size.
peak() { # <program> <name in speeds.json>
    local t file=$output/memory-$1.txt
    t=$(fastest "$2" prompt threads)
    measure=(/usr/bin/time -o "$file" -f %M)
    "run_$1" "$t" "$prompt_tokens" 0 1 >/dev/null 2>&1 || fail "the memory measurement of $1 failed"
    measure=()
    cat "$file"
}
echo "measuring peak memory" >&2
zlama_kib=$(peak zlama zlama)
llama_kib=$(peak llama llama.cpp)
echo "end $(conditions)" >>"$log"

{
    cat "$log"
    echo
    printf '%-12s%-12s%8s%22s\n' test program threads tokens/s
    jq -r '.[] | [.kind, .program, .threads, .mean, .stddev] | @tsv' "$output/speeds.json" |
        while IFS=$'\t' read -r kind program t mean stddev; do
            printf '%-12s%-12s%8d%13.2f ± %.2f\n' "$kind" "$program" "$t" "$mean" "$stddev"
        done
    echo
    echo "zlama / llama.cpp, each at its fastest thread count:"
    for kind in prompt generation; do
        awk -v k="$kind" -v z="$(fastest zlama $kind mean)" -v l="$(fastest llama.cpp $kind mean)" \
            -v zt="$(fastest zlama $kind threads)" -v lt="$(fastest llama.cpp $kind threads)" \
            'BEGIN { printf "  %-12s%.3f  (%.2f with %d threads / %.2f with %d threads)\n", k, z / l, z, zt, l, lt }'
    done
    awk -v z="$zlama_kib" -v l="$llama_kib" -v c="$prompt_tokens" \
        'BEGIN { printf "  %-12s%.3f  (%.2f GiB / %.2f GiB, context of %d)\n", "peak memory", z / l, z / 1048576, l / 1048576, c }'
} | tee "$output/summary.txt"
echo "raw results: $output" >&2
