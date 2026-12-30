#!/usr/bin/env python3
"""Time one complete TVM launch with the EPFL VTA model after checking it in FSIM."""

import os
import subprocess
import sys
from pathlib import Path

REVISION = "c55ef8de0b1dc1e86c2464f2ebc0780a51d86b88"
QUEUES = ("load_to_compute", "compute_to_load", "compute_to_store", "store_to_compute")


def simulate(binary, trace, dependencies):
    command = [binary, trace, " ".join(map(str, dependencies))]
    result = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)
    if result.returncode == 3:
        raise ValueError("LPN stopped with unfinished instructions")
    result.check_returncode()
    ticks, loads, compute, stores, *remaining = map(int, result.stdout.split())
    if ticks <= 0 or loads + compute + stores != len(trace.read_bytes().splitlines()):
        raise ValueError("incomplete LPN simulation")
    if len(remaining) != len(QUEUES) or max(remaining) > 255:
        raise ValueError("invalid Chisel semaphore state")
    return remaining, {
        "lpn": REVISION,
        "estimated_cycles": ticks / 8,
        "initial_dependencies": dict(zip(QUEUES, dependencies)),
        "completed": {"load": loads, "compute": compute, "store": stores},
    }


if __name__ == "__main__":
    runner = Path(__file__).resolve().with_name("profile")
    os.execv(runner, [runner, *sys.argv[1:], "--model", "lpn"])
