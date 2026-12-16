#!/bin/sh
# Run on Linux with Rust, g++, the TensorRT 10.16 and CUDA 13 headers,
# and a matching libcudart. No GPU or TensorRT libraries needed to compile.
set -eu
cd "$(dirname "$0")"
: "${TRT_INCLUDE:?set TRT_INCLUDE to the directory containing NvInferRuntime.h}"
: "${CUDA_INCLUDE:?set CUDA_INCLUDE to the directory containing cuda_runtime_api.h}"
: "${CUDART:?set CUDART to the path of libcudart.so.13}"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
g++ -O2 -std=c++17 -isystem "$TRT_INCLUDE" -isystem "$CUDA_INCLUDE" \
    -c bridge.cpp -o "$tmp/bridge.o"
rustc --edition=2021 -O -C strip=symbols -C "link-arg=$tmp/bridge.o" \
    -C link-arg=-lstdc++ -C "link-arg=$CUDART" main.rs -o replay
