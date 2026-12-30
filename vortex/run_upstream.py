#!/usr/bin/env python3
"""Run the RV32 compiler regressions and report both SimX cycle counters."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from feedback import counters, profile_data

CASES = {
    "vote": 4,
    "sort": 16,
    "shfl": 4,
    "diverge": 16,
    "vecadd_v1": 64,
    "sgemm2": 16,
    "dotproduct": 128,
}


def measure(build, app, n, cc):
    work = build / "tests/regression" / app
    flags = "-DTYPE=int -fwrapv" if app in {"vecadd_v1", "sgemm2", "dotproduct"} else ""
    subprocess.run(
        ["make", "-s", "-j4", f"CC={cc}", f"CONFIGS={flags}", "all"],
        cwd=work,
        stdout=sys.stderr,
        check=True,
    )
    image = hashlib.sha256((work / "kernel.vxbin").read_bytes()).hexdigest()
    profile = Path(tempfile.mkdtemp(prefix=app + ".", dir=os.environ["TMPDIR"])).resolve()
    print(f"{app} -n{n} in {profile}", file=sys.stderr)
    with (profile / "result.log").open("w") as log:
        subprocess.run(
            [f"./{app}", f"-n{n}"],
            cwd=work,
            check=True,
            timeout=20,
            env=dict(os.environ, SIMX_PCPROF=str(profile), VORTEX_PROFILING="all"),
            stdout=log,
            stderr=subprocess.STDOUT,
        )

    output = (profile / "result.log").read_text()
    if "PASSED!" not in output.splitlines():
        raise ValueError(f"Missing upstream verdict for {app}")
    # Both counters must refer to the same single launch.
    ((instructions, busy),) = re.findall(
        r"^PERF: instrs=(\d+), cycles=(\d+),", output, re.MULTILINE
    )
    return {
        "model": "simx-rv32",
        "model_sha256": hashlib.sha256((build / "sw/runtime/libsimx.so").read_bytes()).hexdigest(),
        "workload": app,
        "n": n,
        "flags": flags,
        "checked": True,
        "kernel_sha256": image,
        "instructions": int(instructions),
        "core_busy_cycles": int(busy),
        "counters": counters(output),
        **profile_data(profile, work / "kernel.dump", int(instructions), int(busy)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--case", choices=CASES)
    args = parser.parse_args()
    build = args.build.resolve()
    stamp = (build / "sw/runtime/simx_config.stamp").read_text()
    if "-DVX_CFG_XLEN=32" not in stamp.split() or "SIMX_FUNCTIONAL" in stamp:
        raise ValueError("Expected timed RV32 SimX")
    for var in ("CONFIGS", "PROFILE", "XLEN", "VORTEX_HOME", "TOOLDIR"):
        os.environ.pop(var, None)
    os.environ.update(
        SIMX_OPT="-O1",
        VORTEX_DRIVER="simx",
        LD_LIBRARY_PATH=os.pathsep.join(
            filter(None, [str(build / "sw/runtime"), os.getenv("LD_LIBRARY_PATH")])
        ),
    )
    prefix = os.environ.setdefault("RISCV_PREFIX", "riscv64-unknown-elf")
    cc = Path(os.environ["RISCV_TOOLCHAIN_PATH"]).resolve() / "bin" / (prefix + "-gcc")
    subprocess.run([cc, "-dumpfullversion"], stdout=sys.stderr, check=True)
    subprocess.run(
        [build.parent / "tools/llvm-vortex/bin/clang", "--version"],
        stdout=sys.stderr,
        check=True,
    )
    # The runtime expects the older CSR assembler flags and newlib init arrays.
    for app, n in CASES.items():
        if args.case and app != args.case:
            continue
        result = measure(build, app, n, f"{cc} -misa-spec=2.2 -DHAVE_INITFINI_ARRAY")
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
