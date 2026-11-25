#!/usr/bin/env bash
set -e

# Ensure CUDA compiler / binaries are accessible in PATH on Arch Linux
if [ -d "/opt/cuda/bin" ] && [[ ":$PATH:" != *":/opt/cuda/bin:"* ]]; then
    export PATH="/opt/cuda/bin:$PATH"
fi

mkdir -p build && cd build && cmake .. && make train_loop
