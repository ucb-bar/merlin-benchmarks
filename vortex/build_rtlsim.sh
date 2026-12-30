#!/usr/bin/env bash
# Add the Verilator RTL backend to an existing build_simx.sh --sdk tree.
set -euo pipefail
build=$(realpath "${1:?pass the Vortex build directory}")
root=$(dirname "$build")
if [[ ! -f $build/sw/runtime/libvortex-simx.so || ! -f $build/sw/runtime/libsimx.so ]]; then
    echo "Build the SimX SDK first with build_simx.sh NEW_DIRECTORY --sdk" >&2
    exit 1
fi
unset CONFIGS PROFILE VORTEX_HOME XLEN TOOLDIR AXI_BUS DEBUG VERILATOR_ROOT
# Use Vortex's v3.0.13 toolchain. Older Verilator releases lack --replication-limit.
prebuilt=71ef312d76af61cfa0ef7a00851b2393a48c40a7
base="https://raw.githubusercontent.com/vortexgpgpu/vortex-toolchain-prebuilt/$prebuilt/verilator/ubuntu/focal"
mkdir -p "$root/tools/rtlsim-v3.0.13"
cd "$root/tools/rtlsim-v3.0.13"
export TMPDIR="${TMPDIR:-$PWD}"
for part in aa ab ac; do
    file="verilator.tar.bz2.part$part"
    if [[ ! -f $file ]]; then
        curl -fLsS --retry 2 "$base/$file" -o "$file.tmp"
        mv "$file.tmp" "$file"
    fi
done
sha256sum -c - <<'HASHES'
86c4c27d0bd3a3c9a15cbaedb8fe9300a7d1bdb2832ea0a09e05119013145107  verilator.tar.bz2.partaa
18a5b91e268cdbe1b9bf4952d99ce44413d862d639ad6cce6d1687d7b5dfee76  verilator.tar.bz2.partab
afc602c835532b7d350cbd6ce9fa2005b4fcd28e95de8dde252ad1375c751fae  verilator.tar.bz2.partac
HASHES
cat verilator.tar.bz2.part{aa,ab,ac} | tar -xjf -
verilator/bin/verilator --version
make -s -C "$build/sw/runtime/rtlsim" VERILATOR_PATH="$PWD/verilator" SIM_TOOL=verilator THREADS=4 PERF=1
sha256sum "$build/sw/runtime/librtlsim.so"
