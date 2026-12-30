#!/usr/bin/env bash
# Build on x86-64 Linux with Python 3.10.
set -euo pipefail
mkdir "${1:?pass a new build directory}"
cd "$1"
export TMPDIR="$PWD" UV_CACHE_DIR="$PWD/uv-cache" CCACHE_DISABLE=1
tvm=51bdaec6e35cddb8256f19a5cd2184b0bb7cb824
vta=d4a15f627d5cc9762a82270d1be60a136e6af9c2

fetch() {
    local url=$1 file=$2 sha=$3
    if [[ ! -f "$file" ]]; then
        curl --fail --location --silent --show-error --retry 2 "$url" -o "$file"
    fi
    printf '%s  %s\n' "$sha" "$file" | sha256sum --check
}

source_tree() {
    local repo=$1 rev=$2 dest=$3 sha=$4
    fetch "https://codeload.github.com/$repo/tar.gz/$rev" "$rev.tar.gz" "$sha"
    mkdir -p "$dest"
    tar --no-same-owner -xzf "$rev.tar.gz" --strip-components=1 -C "$dest"
}

source_tree apache/tvm "$tvm" tvm 11fe2aec18599736870aa1cce57a2978d490b27e0852dba778679e2baa7a308c
source_tree apache/tvm-vta "$vta" tvm/3rdparty/vta-hw a3652690937928a5aacf73fbb74f88c35bce1dff0267590b8c36ee9bcc1930ab
source_tree dmlc/dlpack e2bdd3bee8cb6501558042633fa59144cc8b7f5f tvm/3rdparty/dlpack a2be202a6fbb7b3a01519bce9d278c8a59c1cc33cf266bfbcc3bc951f6394fe1
source_tree dmlc/dmlc-core 09511cf9fe5ff103900a5eafb50870dc84cc17c8 tvm/3rdparty/dmlc-core 233f22dc6b321058c72f08425ec73256ec59a3b3b2c8aaf37198e9f2c7be3e24
source_tree agauniyal/rang cabe04d6d6b05356fa8f9741704924788f0dd762 tvm/3rdparty/rang 1f1cdf9016af45fbb37c8992041547c8ccc1edf2fc04d121d86c894c0e45a8b1

wheel=tlcpack_nightly-0.15.dev118+g51bdaec6e-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
fetch "https://github.com/tlc-pack/tlcpack/releases/download/v0.12.dev/${wheel/+/%2B}" "$wheel" ec43509e19df6b3319c5e2d4cedc6e5a66bc33d135cdb58a41910b663d624905
uv venv --python python3.10 venv
uv pip install --python venv/bin/python "$wheel" 'numpy==1.26.4' 'pytest==9.2.0'
export VTA_HW_PATH="$PWD/tvm/3rdparty/vta-hw" PATH="$PWD/venv/bin:$PATH"
# Link the simulator against the prebuilt compiler at import time. Match the wheel's C++ ABI.
cmake -S tvm -B tvm/build -G Ninja -DUSE_VTA_FSIM=ON -DUSE_LIBBACKTRACE=OFF \
    -DUSE_LLVM=OFF -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=0
cmake --build tvm/build --target vta_fsim -j4
