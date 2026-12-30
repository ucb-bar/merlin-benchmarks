#!/usr/bin/env bash
# Analyze the steady-state path through one four-row block. The last K iteration takes an exit.
set -euo pipefail
kernel=${1:?pass vec-sgemm.S from check.sh}
echo "da13d6b18861354a97bf78122f9d43323c5429d8f28d216cb600c58d08d3fdb1  $kernel" | sha256sum -c >&2
{
    # c_col_loop sets e32,m4 before entering k_loop.
    echo '# LLVM-MCA-RISCV-SEW E32'
    echo '# LLVM-MCA-RISCV-LMUL M4'
    riscv64-unknown-elf-gcc -E -P -march=rv64gcv -mabi=lp64d "$kernel" |
        sed -n '/^k_loop:/,/^ *j k_loop/p'
    echo '1:'  # forward exit label, no store in the repeated region
} | if [[ ${2:-} == --assembly ]]; then
    cat
else
    llvm-mca -mtriple=riscv64 -mcpu=sifive-x280 -mattr=+v -iterations=100 -json
fi
