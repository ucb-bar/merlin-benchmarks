"""Compare published Saturn timings only for kernels with the same rounding.

The software and vtadd implementations round each scaled block into C.
The vtscale implementation rounds each product into C and has its own oracle.
"""

import csv
import hashlib
import io
import json
import sys
from pathlib import Path

BASE = "https://raw.githubusercontent.com/ucb-bar/saturn-vectors"
REV = "a49937a757b3c0c328e92a7f321689ab17752cf6"
RESULTS = "benchmarks/vme-mxfp8-gemm/results"
TABLES = {
    "V128D64": "b8f3b7f43bc77ba871f8124f95de4d2aaffaf0f5c1fe13159a74c411442bbaa6",
    "V256D64": "45f760f94890b56447dc59f880c83826d4e69842fbe9d602686d004895f05841",
    "V256D128": "283b70fd148e47fd293a341b93034db0af67071ab63505bd8b738978ecda9e73",
    "V512D128": "671e41061fb96e8afd0c6caa467a24b67e6f0fa2d629b80592176ca7d7b858e0",
    "V512D256": "f5d8046bbbdf2b36bdea3d1cac4e9b0a21da998ae4fc4d76bbf00c2d87bb2fbd",
}
BREAKDOWN = ("opacc", "vtscale", "vtadd", "wait_operand", "wait_fp8", "wait_other", "empty")


def compare(geometry, data):
    if hashlib.sha256(data).hexdigest() != TABLES[geometry]:
        raise ValueError(f"Unexpected source data for {geometry}")
    records = {}
    for row in csv.DictReader(io.StringIO(data.decode())):
        shape = tuple(int(row[k]) for k in ("M", "N", "K"))
        key = (row["variant"], shape)
        if int(row["cycles"]) != sum(int(row[k]) for k in BREAKDOWN):
            raise ValueError(f"Cycle accounting mismatch for {key}")
        records[key] = row

    for (variant, shape), software in records.items():
        if variant not in ("mxfp8sw", "ds8sw"):
            continue
        hardware = records[variant[:-2] + "ta", shape]
        if software["hash"] != hardware["hash"] or software["fmt"] != hardware["fmt"]:
            raise ValueError(f"Cannot pair {geometry} {variant} {shape}")
        yield {
            "source": REV,
            "geometry": geometry,
            "mnk": shape,
            "format": software["fmt"],
            "scaling": variant[:-2],
            "published_hash": software["hash"],
            "software_cycles": int(software["cycles"]),
            "vtadd_cycles": int(hardware["cycles"]),
        }


if __name__ == "__main__":
    from urllib.request import urlopen

    pairs = []
    for config in TABLES:
        path = f"{RESULTS}/{config}/mxfp8.csv"
        if len(sys.argv) > 1:
            data = (Path(sys.argv[1]) / path).read_bytes()
        else:
            with urlopen(f"{BASE}/{REV}/{path}", timeout=30) as response:
                data = response.read()
        pairs.extend(compare(config, data))
    for pair in pairs:
        print(json.dumps(pair))
