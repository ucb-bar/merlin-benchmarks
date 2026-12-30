#!/usr/bin/env bash
# Build the Compute128 schedulers without linking the board simulator.
set -euo pipefail
here=$(dirname "$(realpath "$0")")
mkdir "${1:?pass a new build directory}"
cd "$1"
source_tool="$here/../../../tools/source.py"
python3 "$source_tool" export iris-spike headers iris/timing
python3 "$source_tool" export iris-guards checks \
    timing/rvv_integer_eg_source_v1_guards.cpp timing/rvv_fadd_eg_source_v1_guards.cpp
cp headers/iris/timing/{rvv_integer_eg_source_v1,rvv_fadd_eg_source_v1,overlap_completion_command_queues_tk}.hpp .
cp checks/timing/*_guards.cpp .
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
