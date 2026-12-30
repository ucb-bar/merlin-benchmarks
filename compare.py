#!/usr/bin/env python3
"""Pair fast-model and RTL profiles by workload, then check what actually ran."""

import argparse
import json
import math
from pathlib import Path


def read(path):
    text = path.read_text()
    try:
        report = json.loads(text)
    except json.JSONDecodeError:
        rows = [json.loads(line) for line in text.splitlines()]
    else:
        rows = report.get("records", [report])
    if not rows or len({(row["model"], row["model_sha256"]) for row in rows}) != 1:
        raise ValueError(f"empty or mixed model in {path}")
    cases = {}
    for row in rows:
        size = row["shape"] if "shape" in row else row["n"]
        key = row["workload"], json.dumps(size, sort_keys=True)
        if row["checked"] is not True or key in cases:
            raise ValueError(f"unchecked or duplicate case {key}")
        cases[key] = row
    return cases


def compare(fast, rtl):
    pair = fast["model"], rtl["model"]
    if pair == ("simx-rv32", "rtlsim-rv32"):
        same = ("n", "flags", "instructions", "kernel_sha256")
        counters = [("core_busy_cycles", "core_busy_cycles"), ("launch_cycles", "launch_cycles")]
    elif pair == ("lpn", "tsim"):
        same = ("tvm", "tvm_vta", "shape", "seed", "instructions", "timing_trace_sha256")
        counters = [("estimated_cycles", "device_cycles")]
    else:
        raise ValueError(f"expected SimX and RTLsim or LPN and TSIM, got {pair}")
    for name in same:
        if fast[name] != rtl[name]:
            raise ValueError(f"{fast['workload']} differs in {name}")
    result = {name: fast[name] for name in ("workload", *same)}
    result["models"] = {row["model"]: row["model_sha256"] for row in (fast, rtl)}
    for estimate, measured in counters:
        x, y = fast[estimate], rtl[measured]
        if any(not math.isfinite(n) or n <= 0 for n in (x, y)):
            raise ValueError(f"expected positive finite {measured}")
        result[measured] = {pair[0]: x, pair[1]: y, "error_pct": 100 * (x - y) / y}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fast", type=Path)
    parser.add_argument("rtl", type=Path)
    args = parser.parse_args()
    fast, rtl = read(args.fast), read(args.rtl)
    if fast.keys() != rtl.keys():
        raise ValueError("reports cover different cases")
    results = [compare(row, rtl[key]) for key, row in fast.items()]
    for result in results:
        print(json.dumps(result))
