#!/usr/bin/env bash
# Compile EPFL's VTA network once, then supply a fresh trace for each launch.
set -euo pipefail
here=$(dirname "$(realpath "$0")")
root=$(realpath "${1:?pass the FSIM build directory}")
test -x "$root/venv/bin/python"
mkdir -p "$root/lpn"
cd "$root/lpn"
export TMPDIR=$PWD UV_CACHE_DIR="$root/uv-cache" PYTHONDONTWRITEBYTECODE=1
python3 "$here/../../../tools/source.py" export lpn src
uv venv --python python3.10 venv
uv pip install --python venv/bin/python numpy==1.26.4 sympy==1.14.0 z3-solver==4.13.4.0
(
    export PYTHONPATH="$PWD/src/language/src" PATH="$PWD/venv/bin:$PATH"
    cd src/lpn_examples/vta
    make copy_files
    python run_translate.py -b reference.insns
    cd LPNCPP
    # Convert cycles to eighths before the generated scheduler casts a delay to uint64_t.
    # Its store delay is 27*x*y/8. This keeps the Python model's fractional cycles.
    sed -i 's/ -> uint64_t {/ -> double {/; s/return delay;/return [delay]() { return 8 * delay(); };/' lpn_funcs.hh
    "${CXX:-g++}" -O3 -std=c++17 -I. "$here/lpn_main.cc" places.cc place_transition.cc -o "$TMPDIR/lpnsim"
    cd ..
    reference=$(python run_sim.py -b reference.insns | awk '/^latency =/{print $3*8}')
    read -r ticks loads computes stores deps < <("$TMPDIR/lpnsim" reference.insns)
    test "$ticks" = "$reference"
    test "$((loads + computes + stores))" = 142
    # A changed dependency must block the first store, not produce a partial latency.
    sed '1s/, 0, 0, 1, 0$/, 1, 0, 1, 0/' reference.insns > "$TMPDIR/blocked.insns"
    status=0
    "$TMPDIR/lpnsim" "$TMPDIR/blocked.insns" || status=$?
    test "$status" = 3
)
"$here/build_runtime.sh" "$root" lpn
sha256sum lpnsim lib/libvta_fsim.so
