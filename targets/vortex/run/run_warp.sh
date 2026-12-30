#!/bin/bash
set -euo pipefail
build=$(realpath "${1:?pass the Vortex RV32 build directory}")
source_dir=$(dirname "$(realpath "$0")")
cc=${RISCV_CC:-riscv64-unknown-elf-gcc}
stamp="$build/sim/simx/simx_config.stamp"
grep -q -- '-DVX_CFG_XLEN=32 ' "$stamp"
if grep -q -- 'SIMX_FUNCTIONAL' "$stamp"; then
    echo "Need timed SimX for launch cycles" >&2
    exit 1
fi
unset SIMX_PCPROF
dir=$(mktemp -d "${TMPDIR:?set TMPDIR to a scratch folder}/warp.XXXXXXXX")
cd "$dir"
printf 'Results in %s\n' "$dir"
compile() {
    "$cc" -march=rv32im_zicsr -mabi=ilp32 -nostdlib -nostartfiles -no-pie -s \
        -Wl,--no-relax,-Ttext=0x80000000,-e,_start -I"$build/sw" "$source_dir/warp_add.S" "$@"
}
compile -DWRONG_EXPECTATION -o incorrect.elf
compile -o warp.elf
code=0
timeout 10 "$build/sim/simx/simx" incorrect.elf || code=$?
if [ "$code" -ne 3 ]; then printf 'Wrong-answer control returned %s, expected 3\n' "$code" >&2; exit 1; fi
SIMX_PCPROF=$dir timeout 10 "$build/sim/simx/simx" warp.elf
awk '$1=="L" && $2==0 && $3>0 {n++; print "SimX launch cycles:", $3} END {exit n!=1}' pcprof.*.txt
