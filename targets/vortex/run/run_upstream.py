#!/usr/bin/env python3
"""Run the RV32 compiler regressions on timed SimX or Verilator RTLsim."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from feedback import counters, profile_data, rtl_profile

CASES = {
    "vote": 4,
    "sort": 16,
    "shfl": 4,
    "diverge": 16,
    "vecadd_v1": 64,
    "sgemm2": 16,
    "dotproduct": 128,
}


def measure(build, app, n, cc, model):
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
    env = dict(os.environ, VORTEX_DRIVER=model, VORTEX_PROFILING="all")
    if model == "rtlsim":
        env["VORTEX_CMD_TRACE"] = "1"
    else:
        env["SIMX_PCPROF"] = str(profile)
    with (profile / "result.log").open("w") as log:
        subprocess.run(
            [f"./{app}", f"-n{n}"],
            cwd=work,
            check=True,
            timeout=90 if model == "rtlsim" else 20,
            env=env,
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
    model_lib = build / f"sw/runtime/lib{model}.so"
    instructions, busy = int(instructions), int(busy)
    launch = (
        rtl_profile(output, instructions, busy)
        if model == "rtlsim"
        else profile_data(profile, work / "kernel.dump", instructions, busy)
    )
    return {
        "model": f"{model}-rv32",
        "model_sha256": hashlib.sha256(model_lib.read_bytes()).hexdigest(),
        "workload": app,
        "n": n,
        "flags": flags,
        "checked": True,
        "kernel_sha256": image,
        "instructions": instructions,
        "core_busy_cycles": busy,
        "counters": counters(output),
        **launch,
    }


def main(model="simx"):
    parser = argparse.ArgumentParser(description=f"Run RV32 compiler regressions on {model}.")
    parser.add_argument("build", type=Path)
    parser.add_argument("--case", choices=CASES)
    args = parser.parse_args()
    build = args.build.resolve()
    runtime = build / "sw/runtime"
    stamp = (runtime / f"{model}_config.stamp").read_text()
    if "-DVX_CFG_XLEN=32" not in stamp.split() or "SIMX_FUNCTIONAL" in stamp:
        raise ValueError(f"Expected timed RV32 {model}")
    rtl_flags = {"SIM_TOOL=verilator", "rtlsim_shim", "-DPERF_ENABLE"}
    if model == "rtlsim" and not rtl_flags <= set(stamp.split()):
        raise ValueError("Expected the Verilator RTLsim build with performance counters")
    for library in (f"lib{model}.so", f"libvortex-{model}.so", "libvortex.so"):
        if not (runtime / library).is_file():
            raise FileNotFoundError(runtime / library)
    for var in ("CONFIGS", "PROFILE", "XLEN", "VORTEX_HOME", "TOOLDIR", "VORTEX_CMD_ALIGN"):
        os.environ.pop(var, None)
    os.environ.update(
        SIMX_OPT="-O1",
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
        result = measure(build, app, n, f"{cc} -misa-spec=2.2 -DHAVE_INITFINI_ARRAY", model)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
