#!/usr/bin/env bash
# Fetches and builds the pinned llama.cpp. Only needed for verification data and benchmarks.
# The source goes to tools/reference/llama.cpp and the build to tools/reference/build.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source_dir=$here/llama.cpp
build_dir=$here/build

pin() { sed -n "s/^$1=//p" "$here/PIN"; }
repository=$(pin repository)
commit=$(pin commit)

if [[ ! -e $source_dir/.git ]]; then
    git init --quiet "$source_dir"
fi
# Naming the repository explicitly keeps git from falling back to zlama's own.
git=(git --git-dir="$source_dir/.git" --work-tree="$source_dir")

if ! "${git[@]}" cat-file -e "$commit^{commit}" 2>/dev/null; then
    "${git[@]}" fetch --quiet --depth 1 "$repository" "$commit"
fi
"${git[@]}" -c advice.detachedHead=false checkout --quiet "$commit"

actual=$("${git[@]}" rev-parse HEAD)
if [[ $actual != "$commit" ]]; then
    echo "error: expected llama.cpp $commit but found $actual" >&2
    exit 1
fi
if [[ -n $("${git[@]}" status --porcelain) ]]; then
    echo "error: $source_dir has local changes, so it is not the pinned version" >&2
    exit 1
fi

options=()
if [[ $(uname) == Darwin ]]; then
    # Metal is on by default there. Apple's compiler has no OpenMP, and BLAS is not used on the GPU.
    options=(-DGGML_OPENMP=OFF -DGGML_BLAS=OFF)
    jobs=$(sysctl -n hw.ncpu)
else
    jobs=$(nproc)
fi

cmake -S "$source_dir" -B "$build_dir" \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_NATIVE=ON \
    -DBUILD_SHARED_LIBS=OFF \
    -DLLAMA_CURL=OFF \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_SERVER=OFF \
    ${options[@]+"${options[@]}"}
cmake --build "$build_dir" --parallel "$jobs" \
    --target llama-bench llama-tokenize llama-completion

echo "llama.cpp $commit is ready in $build_dir/bin"
