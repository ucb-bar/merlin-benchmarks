#!/usr/bin/env bash
# Rebuild the same unmodified kernels at fixed upstream commits.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
if (( $# < 1 || $# > 2 )); then
    echo "Usage: $0 NEW_DIRECTORY [local vec_sgemm_nn source or object]" >&2
    exit 2
fi
candidate=
if (( $# == 2 )); then candidate=$(realpath "$2"); fi
mkdir "$1"
cd "$1"
export TMPDIR=$PWD
kernel=xnnpack/src/f32-gemm/gen/f32-gemm-7x4v-rvv.c

fetch() {
    local export="$here/../../../tools/source.py"
    local exo_path=kernels/RVV_128_LDX/fp32/4x4/loadAB/macc
    python3 "$export" export saturn saturn benchmarks/vec-sgemm/vec-sgemm.S LICENSE
    python3 "$export" export exo-rvv exo "$exo_path" LICENSE
    python3 "$export" export executorch-xnnpack xnnpack
    cp saturn/benchmarks/vec-sgemm/vec-sgemm.S .
    cp exo/"$exo_path"/kernels_RVV_4x4_fp32.{c,h} .
    local pool=15a6644ba1c45f1acc16ac1e883efc3e56c6bed2
    curl -fsSL --retry 2 "https://raw.githubusercontent.com/google/pthreadpool/$pool/include/pthreadpool.h" -o pthreadpool.h
    sha256sum -c <<'HASH'
2e60c6cd295f4724bd36069dc131055d731216ee513c3b735a582769a45fc191  kernels_RVV_4x4_fp32.c
ccb20436da1c62c559bbb2b1872c4a61cbc2dd1c744bc3c9936a531b94d05a4a  kernels_RVV_4x4_fp32.h
da13d6b18861354a97bf78122f9d43323c5429d8f28d216cb600c58d08d3fdb1  vec-sgemm.S
df51638a20dd71b6b520827aa99867684f8fc25c792c1cebd116c6f2510da773  pthreadpool.h
HASH
    echo "b6f3d24b0a1800d44f55f70f7af73801e3fbde44450d17a8df1d8dd082a79cb7  $kernel" | sha256sum -c
}

run() {
    local bits=$1 src=$2 variant=$3
    local elf="${src##*/}.$bits.$variant.elf" status=0
    local args=() xnnpack=0 exo_ldx=0
    case "$src" in
        "$kernel") xnnpack=1 ;;
        kernels_RVV_4x4_fp32.c) exo_ldx=1 ;;
    esac
    if [[ $variant == corrupt ]]; then args+=(-DCORRUPT); fi
    riscv64-unknown-elf-gcc -O2 -mcmodel=medany -fno-tree-vectorize -fno-tree-loop-distribute-patterns \
        -nostdlib -nostartfiles -ffreestanding -march=rv64gcv -mabi=lp64d -fno-common \
        -msmall-data-limit=0 -Wl,--no-relax -T "$here/linker.ld" -Ixnnpack/include -Ixnnpack -I. -DNDEBUG \
        -DXNNPACK="$xnnpack" -DEXO="$exo_ldx" -DVLEN="$bits" "${args[@]}" "$here/start.S" "$here/check.c" "$src" -o "$elf"
    timeout 15s spike "--isa=rv64gcv_zvl${bits}b" "$elf" > "$elf.log" 2>&1 || status=$?
    if [[ $variant == corrupt && $status == 11 ]]; then
        echo "$elf rejected one changed element"
    elif [[ $variant == clean && $status == 0 ]]; then
        echo "$elf passed five shapes"
    else
        cat "$elf.log"
        echo "$elf unexpected exit $status" >&2
        exit 1
    fi
}

if [[ -n ${candidate:-} ]]; then
    sources=("$candidate")
else
    fetch
    sources=(vec-sgemm.S "$kernel" kernels_RVV_4x4_fp32.c)
fi
for source in "${sources[@]}"; do
    for vlen in 128 256 512 1024; do
        run "$vlen" "$source" clean
    done
    run 256 "$source" corrupt
done
