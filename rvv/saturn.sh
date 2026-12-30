#!/usr/bin/env bash
# Build the pinned Iris functional reference and unmodified Saturn benchmarks.
# Requires riscv64-unknown-elf-gcc, host C/C++, dtc, Boost, curl, GNU make and tar.
set -euo pipefail
command -v riscv64-unknown-elf-gcc >/dev/null
mkdir "${1:?pass a new build directory}"
cd "$1"
export TMPDIR=$PWD
root=$PWD
archive() {
    local name=$1 repo=$2 rev=$3 digest=$4
    curl -fsSL --retry 2 "https://codeload.github.com/$repo/tar.gz/$rev" -o "$name.tar.gz"
    echo "$digest  $name.tar.gz" | sha256sum -c
    mkdir -p "$name"
    tar -xf "$name.tar.gz" --strip-components=1 -C "$name"
}
archive isa riscv-software-src/riscv-isa-sim f90d5af53f50b0feec7a7cbcb4411e1e0410c465 \
    5d764cf7d278a5d38778d5d72a4ff963768ca12f7a7a48be7009ca2536260229
archive softfloat ucb-bar/berkeley-softfloat-3 07ebd29db0cfb55723a79fbbffe99103ef38e305 \
    4b003e4983b53f11919c9375a589199f74b86339e4f746165812f3d9c18bfd78
cp -R softfloat/. isa/berkeley-softfloat-3/
mkdir build
(
    cd build
    ../isa/configure --prefix="$root/install"
    make -j"${JOBS:-4}" CFLAGS='-O2 -g0' CXXFLAGS='-O1 -g0' spike
) > spike-build.log 2>&1
# MSTATUS_MS for the VME startup code comes from the exact Spike revision.
echo "3359aceb08fcc9f2f5f475c2e8e41610d9ea0b4e50cfc866f5551639af7a6b8d  isa/riscv/encoding.h" | sha256sum -c
export CPATH="$root/isa/riscv"
repo=ucb-bar/saturn-vectors
archive iris "$repo" 536774bd4c5e3bcd7813a4a0dc72fc87e5818532 \
    a8bdab581594de21aa471f03e29741534fa7a82770bd6a940458c25623045050
archive systolic "$repo" d253f773ad5b43b139ab6455803de312b99ea888 \
    204ebdcb1cdfa412eb75cd6bd5fe73def02015a814bf39a16fe03a408f264a73
archive master "$repo" f90cc5bf73b401822d6361690d2f8272b1d799e9 \
    cc82bac0a5dbc57f6a4d6d41adf7de61fe9fd1d9236c5176a8fdedba4a152b1d
archive saturn "$repo" de04946ac1ce878c79a4d6e74e493c5f440908e2 \
    240107b379ebb8b5203fe78b53c360275f1cfde73e4ae18bdc245d95a248f3b6
archive opu "$repo" 4956f75a04e9740df3edea1857fdc9960501d26a \
    007da41418b1f3c397d4b8c9a0fbe9356f9414926c96c91fac32b972e75bc19e
archive mx "$repo" a49937a757b3c0c328e92a7f321689ab17752cf6 \
    89bf1e526ad01fee7c866a22a6b152633773357f1f757c18c7ae4e45c5d2eb83
for ref in iris systolic master saturn opu mx; do
    cmp master/benchmarks/vec-sgemm/vec-sgemm.S "$ref/benchmarks/vec-sgemm/vec-sgemm.S"
done
compile() {
    local source=$1 name=$2
    # Two upstream makefiles omit targets from bmarks, so select one explicitly.
    make -s -C "$source/benchmarks" bmarks="$name" "$name.riscv" > "$source-$name.build.log" 2>&1
    echo "$source/$name built"
}
core=rv64gcv_zfh_zvfh
mx_isa=${core}_zfbfmin_zvfbfmin_zvfbfwma_zvfbfa_zvfofp8min_zicntr_zihpm
run() {
    timeout 120 "$root/build/spike" --isa="$1" -p4 -m0x70020000:0x20000,0x80000000:0x10000000 \
        "$2/benchmarks/$3.riscv" > "$4" 2>&1
}
vme() {
    local source=$1 name=$2 bits count log expected
    compile "$source" "$name"
    for bits in 128 256 512; do
        log="$source-$name-$bits.log"
        run "${mx_isa}_zvl${bits}b_zvt$((bits/8))t_zvt8e_zvti8i32mm_zvtofp8fmm" "$source" "$name" "$log"
        if grep -q FAIL "$log"; then echo "Check $log" >&2; exit 1; fi
        case "$name" in
            mmt4d)
                grep -qx 'PASS rvv_f32' "$log"
                grep -qx 'PASS zvt_s8' "$log"
                grep -qx 'PASS test_mmt4d' "$log"
                echo "$source/$name VLEN=$bits passed RVV float and signed Zvt"
                continue ;;
            vme-directed)
                grep 'bit-exact vs sequential-FP32' "$log"
                expected=1 ;;
            vme-fused-*) expected=3 ;;
            *) expected=$((4 * (3 * (bits/32) - 1 + 8))) ;;
        esac
        count=$(grep -c '^PASSED' "$log")
        if [[ $count != "$expected" ]]; then
            echo "Check $log" >&2
            exit 1
        fi
        echo "$source/$name VLEN=$bits passed $count upstream checks"
    done
}
for name in vec-sgemm vec-igemm; do
    compile master "$name"
    run "$core" master "$name" "$name.log"
    if [[ $name == vec-igemm ]]; then grep -qx "Passed." "$name.log"; fi
    echo "master/$name exited successfully"
done
vme iris mmt4d
vme iris vme-i8-gemm
vme iris vme-fp8-gemm
vme iris vme-directed
vme systolic vme-fused-lm2-gemm-transpose-fp8
# Legacy BME and experimental xvt* extensions require different simulators.
# The Saturn pin lacks the opu-fp8-gemm dataset, so build FP8 at opu-fp8.
compile saturn opu-gemm
compile opu opu-fp8-gemm
compile mx vme-scale-directed
compile mx vme-mxfp8-gemm
