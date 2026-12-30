#!/usr/bin/env bash
# Build the Compute128 schedulers without linking the board simulator.
set -euo pipefail
here=$(dirname "$(realpath "$0")")
mkdir "${1:?pass a new build directory}"
cd "$1"
model=036a9d835dd4bdc0ac2063c8e43ff40692b1c372
dev=7268497b6e2c8f6fb2cb58d9d40012b80a17f040
base=https://raw.githubusercontent.com/copparihollmann/riscv-isa-sim-gemmini
for name in rvv_integer_eg_source_v1 rvv_fadd_eg_source_v1 overlap_completion_command_queues_tk; do
    curl -fsSL --retry 2 "$base/$model/iris/timing/$name.hpp" -o "$name.hpp"
done
for name in rvv_integer_eg_source_v1 rvv_fadd_eg_source_v1; do
    curl -fsSL --retry 2 "$base/$dev/timing/${name}_guards.cpp" -o "${name}_guards.cpp"
done
sha256sum -c <<'HASH'
eeb8abc8d15b1275895709179ad634ea66c072294fd5eba4175e494bbb3ff232  rvv_fadd_eg_source_v1.hpp
41fa0b3b7fe9a6e5ff7788db6a1628f1952023457964792487407b82b3479b8c  rvv_integer_eg_source_v1.hpp
66d1db34cb94be76f89fed9e723ad2e09883d387c1a266bff55ea5ea134ac2a7  overlap_completion_command_queues_tk.hpp
b53581b5d89fdb1a8b86de0af67d4c476504a4a45fe2e6d6d0e08233794aac0d  rvv_integer_eg_source_v1_guards.cpp
05675f0b755b8ec2e1279a6aa3da23058821c1124b99810048cda5407240acdd  rvv_fadd_eg_source_v1_guards.cpp
HASH
for name in rvv_integer_eg_source_v1 rvv_fadd_eg_source_v1; do
    "${CXX:-c++}" -std=c++17 -O2 "${name}_guards.cpp" -o "${name}_guards"
    "./${name}_guards"
done
"${CXX:-c++}" -std=c++17 -O2 -I. "$here/timing.cc" -o timing
