#!/usr/bin/env bash
# Build a second runtime against the compiler installed by build_vta.sh.
set -euo pipefail
here=$(dirname "$(realpath "$0")")
cd "${1:?pass the FSIM build directory}"
export PATH="$PWD/venv/bin:$PATH" TMPDIR="$PWD" CCACHE_DISABLE=1
case "$2" in
    lpn) engine=fsim; export VTA_HW_PATH="$PWD/tvm/3rdparty/vta-hw" ;;
    tsim) engine=tsim; export VTA_HW_PATH="$PWD/tsim/hw" ;;
    *) exit 2 ;;
esac
cmake -S tvm -B "$2/lib" -G Ninja "-DUSE_VTA_${engine^^}=ON" \
    -DCMAKE_PROJECT_INCLUDE="$here/trace.cmake" -DUSE_LIBBACKTRACE=OFF -DUSE_LLVM=OFF \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=0
cmake --build "$2/lib" --target "vta_$engine" -j"${JOBS:-4}"
