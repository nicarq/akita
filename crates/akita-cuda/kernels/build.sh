#!/usr/bin/env bash
# Compile the kernels and replace ../src/kernels.ptx, which the crate includes.
#
# Needs x86-64 Linux, the CUDA toolkit (CUDA_HOME), LLVM's tools and
# `cargo-oxide` 0.5.0 from the revision that Cargo.toml pins:
#
#   rustup toolchain install 1.99.1 -c rust-src,rustc-dev,llvm-tools
#   cargo install --git https://github.com/NVlabs/cuda-oxide --rev <revision> cargo-oxide
#
# `build.sh --check` compares instead, and fails if the committed file differs.
set -euo pipefail
cd "$(dirname "$0")"
output=$(mktemp -d)
trap 'rm -rf "$output"' EXIT
export CARGO_TARGET_DIR="$output/target" CUDA_OXIDE_PTX_DIR="$output"
cargo +1.99.1 oxide build --arch sm_75 -- --release --locked
if [[ "${1:-}" == --check ]]; then
    cmp "$output/akita_cuda_kernels.ptx" ../src/kernels.ptx
else
    cp "$output/akita_cuda_kernels.ptx" ../src/kernels.ptx
fi
