"""Compile two upstream MXFP4 matmuls, check all BF16 bits, and validate the cycle window."""

import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path.cwd()
KERNEL = "mx_fp4_dramloop"
NPUDIR = ROOT / "npu/baremetal/mxgemmini"
ROCC = ROOT / "software/gemmini-rocc-tests"
LIB = ROOT / "software/libgemmini/libgemmini.so"
SPIKE = Path(os.environ["RISCV"]) / "bin/spike"


def build(m, k, n):
    # The upstream generator forks one worker per visible CPU.
    env = dict(os.environ, MXG_RTL_CONFIG=str(ROOT / "npu/rtl_exact/mxgemmini_rtl.json"))
    env.pop("LD_LIBRARY_PATH", None)
    subprocess.run(
        [sys.executable, f"gen/gen_{KERNEL}.py", "--m", str(m), "--k", str(k), "--n", str(n)],
        check=True,
        env=env,
        cwd=NPUDIR,
        stdout=sys.stderr,
    )
    elf = ROOT / "npu/out/baremetal/spike" / KERNEL
    subprocess.run(
        [
            "make",
            "-B",
            f"ROCC={ROCC}",
            # Keep temporary object names stable in the ELF symbol table.
            f"EXTRA_{KERNEL}=-save-temps=obj -iquote {ROOT}/params -iquote {ROCC}/mx",
            str(elf),
        ],
        check=True,
        cwd=NPUDIR,
        stdout=sys.stderr,
    )
    return elf


def read_trace(path):
    # Model callbacks can emit future events. Use the timestamps to calculate durations.
    ticks = []
    waits = {"command": 0, "fence": 0}
    with path.open() as stream:
        for row in csv.reader(stream):
            if row[:2] == ["ev", "rdcycle"]:
                ticks.append(int(row[2]))
            elif row[0].startswith("host_cmd"):
                waits["command"] += int(row[3]) - int(row[2])
            elif row[0] == "host_fence":
                waits["fence"] += int(row[4]) - int(row[2])
    return ticks, waits


def measure(m, k, n, elf):
    case = ROOT / f"{m}x{k}x{n}"
    case.mkdir()
    report = case / "perf.txt"
    trace = case / "trace.csv"
    config = {key: val for key, val in os.environ.items() if not key.startswith("GEMMINI_PERF_")}
    for mode in ("func", "both"):
        env = dict(
            config, GEMMINI_MODE=mode, GEMMINI_PERF_OUT=str(report), GEMMINI_PERF_TRACE=str(trace)
        )
        run = subprocess.run(
            [SPIKE, f"--extlib={LIB}", "--extension=gemmini", elf],
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=45,
            check=False,
        )
        (case / f"{mode}.log").write_text(run.stdout)
        check = rf"{KERNEL} M={m} K={k} N={n}: (\d+) cycles, .* 0/{m * n} wrong -> PASS"
        match = re.search(check, run.stdout)
        if run.returncode or not match or "MODEL DEADLOCK" in run.stdout:
            raise RuntimeError(f"{case.name} failed in {mode}: {run.stdout}")
    # Only 'both' replaces rdcycle with the MX model. The perf summary covers the whole process.
    perf = report.read_text()
    ticks, waits = read_trace(trace)
    stalled = int(re.search(r"host stalled (\d+) cycles", perf)[1])
    if sum(waits.values()) != stalled:
        raise RuntimeError(f"Incomplete host stalls for {case.name}")
    if (
        "not modelled:" in perf
        or len(ticks) != 2
        or ticks[1] - ticks[0] != int(match[1])
        or ticks[1] <= ticks[0]
    ):
        raise RuntimeError(f"Unverified timing for {case.name}")
    print(
        json.dumps(
            {
                "shape_mkn": [m, k, n],
                "bf16_elements_checked": m * n,
                "model": "libgemmini",
                "model_sha256": hashlib.sha256(LIB.read_bytes()).hexdigest(),
                "checked": True,
                "workload": KERNEL,
                "rdcycle": ticks,
                "estimated_cycles": ticks[1] - ticks[0],
                "elf_sha256": hashlib.sha256(elf.read_bytes()).hexdigest(),
                "process": {
                    "loops": int(re.search(r"(\d+) loops,", perf)[1]),
                    "host_stalled_cycles": stalled,
                    "host_wait_cycles": waits,
                    "mesh_busy_cycles": int(re.search(r"mesh: .*? (\d+) busy cycles", perf)[1]),
                },
            }
        ),
        flush=True,
    )
    elf.rename(case / KERNEL)


if __name__ == "__main__":
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
    for shape in [(32, 64, 32), (64, 96, 96)]:
        measure(*shape, build(*shape))
