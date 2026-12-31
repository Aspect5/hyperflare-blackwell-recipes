#!/bin/bash
# Compile-only. Rebuilds the QBNIGHT1 device modules that this folder has full
# source for. Needs the CUDA SDK and a checkout of the Flare engine.
#   FLARE_SRC=/path/to/hyperflare-inference NVCC=nvcc ./build.sh OUTDIR
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?output folder}; mkdir -p "$out"
nvcc=${NVCC:-nvcc}
abi=${FLARE_SRC:?engine checkout}/ignition/components/async_transfer/csrc
q=$here/qbnight1
"$nvcc" -O3 -std=c++20 --expt-relaxed-constexpr --use_fast_math -arch=sm_120a --cubin \
  -DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK -w -I"$abi" -I"$q/expert_step" "$q/expert_step/join.cu" -o "$out/expert_step.cubin" &
a=$!
"$nvcc" -O3 -std=c++20 -arch=sm_120a --cubin "$q/early_reads/touch.cu" -o "$out/early_reads.cubin" &
b=$!
wait $a; wait $b
if [[ -f $here/g12-8/dense_g12.cu ]]; then
  "$nvcc" -O3 -std=c++17 -arch=sm_120a --cubin "$here/g12-8/dense_g12.cu" -o "$out/dense.cubin"
fi
sha256sum "$out"/*.cubin
