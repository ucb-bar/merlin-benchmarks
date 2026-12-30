#!/usr/bin/env bash
# Build Vortex's timed SimX CLI. Optionally add Vortex LLVM and the host driver.
# The build directory retains absolute paths. Leave it in place.
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 || ${2:-"--cli"} != --cli && ${2:-} != --sdk ]]; then
    echo "Usage: $0 NEW_DIRECTORY [--sdk]" >&2
    exit 2
fi
mkdir "$1"
cd "$1"
export TMPDIR="$PWD"
unset CONFIGS PROFILE VORTEX_HOME XLEN TOOLDIR
vortex=8fe341a36ec1b58c81cd0f256fe91bde43282093
prebuilt=71ef312d76af61cfa0ef7a00851b2393a48c40a7
root=$PWD
mkdir build tools downloads

fetch() {
    local path="$root/downloads/${1##*/}"
    curl -fLsS --retry 2 "$1" -o "$path"
    printf '%s  %s\n' "$2" "$path" | sha256sum -c -
}

source_tree() {
    local url="https://codeload.github.com/$1/tar.gz/$2"
    fetch "$url" "$3"
    mkdir -p "$4"
    tar xzf "downloads/$2" --strip-components=1 -C "$4"
}

source_tree vortexgpgpu/vortex "$vortex" \
    a62a184806a7194b95acd7f15a81e748d1148d7a0832a9c19193464dcfed6def src
third="$root/src/third_party"
source_tree ucb-bar/berkeley-softfloat-3 b51ef8f3201669b2288104c28546fc72532a1ea4 \
    94f62d78ac68d8591a1f14f601224a9e011c1459211028030f3200f9e214d568 "$third/softfloat"
source_tree CMU-SAFARI/ramulator2 e62c84a6f0e06566ba6e182d308434b4532068a5 \
    b2389de9a7ad4d2e5bfa464a2e50a6191722cd6066ac40319654f6343045e2aa "$third/ramulator"
ext=$third/ramulator/ext
source_tree jbeder/yaml-cpp yaml-cpp-0.7.0 \
    43e6a9fcb146ad871515f0d0873947e5d497a1c9c60c58cb102a97b47208b7c3 "$ext/yaml-cpp"
source_tree gabime/spdlog v1.11.0 \
    ca5cae8d6cac15dae0ec63b21d6ad3530070650f68076f3a4a862ca293a858bb "$ext/spdlog"
source_tree p-ranav/argparse v2.9 \
    cd563293580b9dc592254df35b49cf8a19b4870ff5f611c7584cf967d9e6031e "$ext/argparse"

(cd build && ../src/configure --xlen=32 --tooldir="$root/tools")
cmake -S "$third/ramulator" -B "$third/ramulator/build" \
    -DFETCHCONTENT_SOURCE_DIR_YAML-CPP="$ext/yaml-cpp" \
    -DFETCHCONTENT_SOURCE_DIR_SPDLOG="$ext/spdlog" \
    -DFETCHCONTENT_SOURCE_DIR_ARGPARSE="$ext/argparse" \
    -DCMAKE_CXX_FLAGS_RELEASE="-O1 -DNDEBUG"
make -s -C "$third" -j4 softfloat
make -s -C "$third" ramulator
make -s -C build/sim/simx -j4 SIMX_OPT=-O1
if [[ ${2:-} == --sdk ]]; then
    # Prebuilt v3.0.13 for Linux x86_64. The caller supplies a GNU RISC-V
    # cross toolchain with newlib for the device runtime.
    base="https://raw.githubusercontent.com/vortexgpgpu/vortex-toolchain-prebuilt/$prebuilt"
    fetch "$base/libc32/libc32.tar.bz2" 7f1651785756f4591904dfec7b514b5b771453c5c0ff3aeed07236e22385cb73
    fetch "$base/libcrt32/libcrt32.tar.bz2" 8f29bdac4eb535437721c17beaac8f858f901da51ded5c27a6d9b654e69e5416
    llvm="$base/llvm-vortex/ubuntu/focal/llvm-vortex.tar.bz2"
    fetch "$llvm.partaa" bbeb4e2d595e114d216b6074f195dbd1d683967158761aa5f7ac9e79e638e6c3
    fetch "$llvm.partab" bbb067b9faead98fc00c28a2abbd0aeba5149866dc66194fc4b81c6905e39967
    fetch "$llvm.partac" 660cffaf8891093146c86e31e48d83397855a665d97d3a99642ddce119d07ca2
    for archive in downloads/lib*.tar.bz2; do tar xjf "$archive" -C tools; done
    cat downloads/llvm-vortex.tar.bz2.part{aa,ab,ac} | tar xjf - -C tools
    tools/llvm-vortex/bin/clang --version
    make -s -C build/sw/runtime/stub -j4
    make -s -C build/sw/runtime/simx -j4 SIMX_OPT=-O1
fi
printf 'Vortex build at %s/build\n' "$root"
