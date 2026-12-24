#!/usr/bin/env bash
# Writes reference data for one model with the pinned llama.cpp. Run build.sh first.
#
#   tools/reference/generate.sh <model.gguf> <output.jsonl> [prompts.jsonl]
#
# DUMP_PLAIN, DUMP_FLASH, DUMP_CACHE, DUMP_BATCH and DUMP_GPU change how llama.cpp calculates; see dump.cpp.
# Environment: THREADS (default 6), OUTPUT_TOKENS (default 128), ONLY (prompt ids, comma-separated),
# TOLERANCE (near_tie_tolerance, default 0; see tests/reference/README.md).
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$here/../..
model=$1
output=$2
prompts=${3:-$root/tests/reference/prompts.jsonl}
source_dir=$here/llama.cpp
build_dir=$here/build
tool=$build_dir/bin/zlama-dump

if [[ ! -x $tool || $here/dump.cpp -nt $tool ]]; then
    if [[ $(uname) == Darwin ]]; then
        system=("$build_dir/ggml/src/ggml-metal/libggml-metal.a" -framework Foundation
            -framework Metal -framework MetalKit -framework Accelerate)
    else
        system=(-fopenmp -lpthread -ldl -lm)
    fi
    c++ -std=c++17 -O2 -o "$tool" "$here/dump.cpp" \
        -I "$source_dir/include" -I "$source_dir/ggml/include" -I "$source_dir/vendor" \
        "$build_dir/src/libllama.a" "$build_dir/ggml/src/libggml.a" \
        "$build_dir/ggml/src/libggml-cpu.a" "$build_dir/ggml/src/libggml-base.a" \
        "${system[@]}"
fi

commit=$(sed -n 's/^commit=//p' "$here/PIN")
sha256=(sha256sum)
command -v sha256sum >/dev/null || sha256=(shasum -a 256)
hash=$("${sha256[@]}" "$model" | cut -d' ' -f1)
header=$(printf '{"format": 1, "llama_cpp_commit": "%s", "model_name": "", "model_sha256": "%s", "top_k": 0, "near_tie_tolerance": %s}' \
    "$commit" "$hash" "${TOLERANCE:-0.0}")
"$tool" "$model" "$prompts" "$header" "${THREADS:-6}" "${OUTPUT_TOKENS:-128}" ${ONLY:+"$ONLY"} >"$output.part"
mv "$output.part" "$output"
