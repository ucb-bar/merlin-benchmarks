#!/usr/bin/env bash
# Requires Chipyard 1.14.0 riscv-tools and Python with NumPy and CPU PyTorch.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
python=$(command -v python3)
: "${CHIPYARD:?set CHIPYARD to the Chipyard 1.14.0 root}"
mkdir "${1:?pass a new output directory}"
cd "$1"
export TMPDIR=$PWD CCACHE_DISABLE=1 PYTHONDONTWRITEBYTECODE=1
rocc=$PWD/software/gemmini-rocc-tests
lib=$PWD/software/libgemmini
npu=$PWD/npu/baremetal/mxgemmini

{
    mkdir software
    "$python" "$here/../../../tools/source.py" export npu-exploration "$PWD/npu"
    "$python" "$here/../../../tools/source.py" export libgemmini "$lib"
    "$python" "$here/../../../tools/source.py" export gemmini-rocc-tests "$rocc"

    # git archive leaves nested submodules empty. Only the baremetal runtime is needed.
    runtime() {
        local url="https://codeload.github.com/$1/tar.gz/$2"
        curl -fsSL --retry 2 "$url" -o "$2.tar.gz"
        printf '%s  %s\n' "$4" "$2.tar.gz" | sha256sum -c -
        mkdir -p "$rocc/$3"
        tar -xzf "$2.tar.gz" --no-same-owner --strip-components=1 -C "$rocc/$3"
    }
    runtime ucb-bar/rocc-software 9492c0abd0ca04abb9cddf3737ba68232326fdae rocc-software \
        848d1c71f2b9faf06923f23a7a7c5e9b8e8fc218a828866ee9a152aa54eea0e7
    runtime riscv-software-src/riscv-tests c84daca8824635b7d896003c78f9c6245997cf7a riscv-tests \
        6c0980ce821757d5892a0f83ce34289f95dd1909462cc24da70572057f95bd4b
    runtime riscv/riscv-test-env 0666378f353599d01fc48562b431b1dd049faab5 riscv-tests/env \
        719d32813d67aad7c9ffe5b556e8966a861d7850fcc2b28f9d20ca9c41a4cef6

    # The generator reads the VPU tables at their old location. Only touch the exported copy.
    cp "$rocc/mx/include/vpu_ref.h" "$rocc/include/vpu_ref.h"
    mkdir -p params/include "$npu/data"
    export GEMMINI_PARAMS=$lib/params/mx_d16_fp4_e3m2x2_e4m3_lut_vpu.yaml
    "$python" "$rocc/mx/mxtests.py" --hw "$GEMMINI_PARAMS" params >params/include/gemmini_params.h

    tools=$CHIPYARD/.conda-env
    export RISCV=$tools/riscv-tools
    export PATH=$RISCV/bin:$tools/bin:$PATH
    export LD_LIBRARY_PATH=$tools/lib:$RISCV/lib
    make -C "$lib" libgemmini.so
    sha256sum "$RISCV/bin/spike" "$RISCV/bin/riscv64-unknown-elf-gcc" "$lib/libgemmini.so" "$GEMMINI_PARAMS"
} >&2
exec "$python" "$here/run.py"
