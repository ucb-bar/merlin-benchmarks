"""Count work in the FP32 kernels built by check.sh on functional Spike.

FMA capacity sums VLMAX over unmasked FMA instructions. Data bytes count
architectural accesses including repeat accesses and spills. Packing,
initialization, scalar verification and the rest of the harness are outside
the kernel calls. No cache or issue timing is inferred.
"""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

# The assembly kernel has local labels but no symbol size. Start at a real
# call and stop at its caller's return PC, including spills and any helpers.
ENTRY = re.compile(r"vec_sgemm_nn|xnn_f32_gemm_ukernel_7x4v__rvv|gemm_RVV_\dx\d_b1_col_fp32")
FP32 = re.compile(rb"e32 m([1248]) l(\d+) ")
WIDTH = {"b": 1, "h": 2, "w": 4, "d": 8}
MEMORY = re.compile(r"f?([ls])([bhwd])u?")


def disassemble(elf):
    text = subprocess.check_output(["riscv64-unknown-elf-objdump", "-d", elf], text=True)
    symbols, code = {}, {}
    for line in text.splitlines():
        if match := re.match(r"([\da-f]+) <(.+)>:", line):
            symbols[match[2]] = int(match[1], 16)
        elif match := re.match(r"\s*([\da-f]+):\s+([\da-f]+)\s+(.+)", line):
            code[int(match[1], 16)] = int(match[2], 16), " ".join(match[3].split())
    entries = {pc: name for name, pc in symbols.items() if ENTRY.fullmatch(name)}
    if not entries or "run" not in symbols:
        raise ValueError("Expected unstripped check.sh ELF with run and an FP32 kernel")
    return symbols["run"], entries, code


class Shape:
    def __init__(self, mnk):
        self.mnk = mnk
        self.ops, self.pcs, self.calls = Counter(), Counter(), Counter()
        self.vl, self.bytes, self.backedges = Counter(), Counter(), Counter()
        self.capacity = 0
        self.last = None

    def commit(self, pc, asm, fields, bits):
        op = asm.split()[0]
        self.ops[op] += 1
        self.pcs[pc] += 1
        if self.last is not None and pc < self.last:
            self.backedges[(self.last, pc)] += 1
        self.last = pc

        accesses = fields.count(b"mem ")
        if op in ("vfmacc.vf", "vfmacc.vv", "vle32.v", "vse32.v"):
            vector = FP32.search(fields)
            if vector is None or "v0.t" in asm:
                raise ValueError(f"Need unmasked e32 and a recorded VL at {pc:#x}")
            lmul, vl = map(int, vector.groups())
            if vl > bits * lmul // 32:
                raise ValueError("VL exceeds register group")
            if op.startswith("vfmacc"):
                self.vl[vl] += 1
                self.capacity += bits * lmul // 32
            else:
                if accesses != vl:
                    raise ValueError(f"Expected {vl} memory accesses at {pc:#x}, got {accesses}")
                self.bytes["load" if op == "vle32.v" else "store"] += vl * 4
        elif memory := MEMORY.fullmatch(op):
            if accesses != 1:
                raise ValueError(f"Missing scalar memory access at {pc:#x}")
            self.bytes["load" if memory[1] == "l" else "store"] += WIDTH[memory[2]]
        elif accesses or (op.startswith("v") and not op.startswith(("vset", "vmv"))):
            raise ValueError(f"Unsupported RVV or memory instruction at {pc:#x}: {asm}")

    def report(self, code):
        useful = math.prod(self.mnk)
        executed = sum(vl * count for vl, count in self.vl.items())
        if not self.calls or executed < useful or self.bytes["store"] < 4 * math.prod(self.mnk[:2]):
            raise ValueError(f"Insufficient FP32 work recorded for {self.mnk}")
        return {
            "mnk": self.mnk,
            "calls": self.calls,
            "instructions": self.ops.total(),
            "useful_macs": useful,
            "fma_lanes": executed,
            "fma_capacity": self.capacity,
            "fmas_by_vl": self.vl,
            "data_bytes": self.bytes,
            "mix": self.ops,
            "hot_pcs": [
                {"pc": hex(pc), "asm": code[pc][1], "hits": hits}
                for pc, hits in self.pcs.most_common(5)
            ],
            "backedges": [
                {"from": hex(end), "to": hex(start), "asm": code[end][1], "hits": hits}
                for (end, start), hits in self.backedges.most_common(3)
            ],
        }


def parse(lines, bits, run, entries, code):
    shapes, args = [], {}
    stop = None
    previous = b""
    for line in lines:
        if not line.startswith(b"core "):
            continue
        fields = line.split(None, 5)
        pc = int(fields[3], 16)
        if pc == stop:
            stop = None
        if pc == run:
            if stop is not None or {10, 11, 12} - args.keys():
                raise ValueError("Missing arguments or unfinished kernel call")
            # The bare-metal harness calls run(m,n,k) in the RV64 C ABI.
            shapes.append(Shape([args[i] for i in (10, 11, 12)]))
            args.clear()
        if stop is None and pc in entries:
            link = re.search(rb" x1 +0x([0-9a-f]+)", previous)
            if not shapes or not link:
                raise ValueError(f"No matching kernel call at {pc:#x}")
            stop = int(link[1], 16)
            shapes[-1].calls[entries[pc]] += 1
            shapes[-1].last = None
        if stop is not None:
            word, asm = code[pc]
            if int(fields[4][1:-1], 16) != word:
                raise ValueError(f"ELF and trace disagree at {pc:#x}")
            shapes[-1].commit(pc, asm, line, bits)
        elif b" x1" in line and (write := re.search(rb" x(1[012]) +0x([0-9a-f]+)", line)):
            args[int(write[1])] = int(write[2], 16)
        previous = line
    if stop is not None or len(shapes) != 5:
        raise ValueError("Incomplete check.sh kernel trace")
    return [shape.report(code) for shape in shapes]


def measure(elf, bits, spike):
    program = disassemble(elf)
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR", ".")) as directory:
        log = Path(directory) / "commits"
        subprocess.run(
            [spike, f"--isa=rv64gcv_zvl{bits}b", "--log-commits", f"--log={log}", elf],
            check=True,
            timeout=30,
        )
        with log.open("rb") as lines:
            shapes = parse(lines, bits, *program)
    return {
        "elf": str(elf),
        "sha256": hashlib.sha256(elf.read_bytes()).hexdigest(),
        "vlen": bits,
        "scope": "kernel calls only",
        "shapes": shapes,
    }


def table(records):
    metrics = ("instructions", "useful_macs", "fma_lanes", "fma_capacity")
    print("ELF", "M×N×K", *metrics, "load_B", "store_B", "hot_PC", sep="\t")
    for batch in zip(*(r["shapes"] for r in records), strict=True):
        for record, row in zip(records, batch, strict=True):
            shape = "×".join(map(str, row["mnk"]))
            counts = [row[name] for name in metrics]
            data = row["data_bytes"]
            pc = row["hot_pcs"][0]["pc"]
            print(record["elf"], shape, *counts, data["load"], data["store"], pc, sep="\t")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("vlen", type=int, choices=(128, 256, 512, 1024))
    cli.add_argument("elf", nargs="+", type=Path)
    cli.add_argument("--table", action="store_true", help="compact tab-separated comparison")
    options = cli.parse_args()
    spike = shutil.which("spike")
    if not spike:
        cli.error("put Spike with --log-commits support on PATH")
    try:
        records = [measure(elf, options.vlen, spike) for elf in options.elf]
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
        cli.error(str(error))
    if len({tuple(tuple(s["mnk"]) for s in r["shapes"]) for r in records}) != 1:
        cli.error("ELFs executed different shape sequences")
    if options.table:
        table(records)
    else:
        digest = hashlib.sha256(Path(spike).read_bytes()).hexdigest()
        print(json.dumps({"spike_sha256": digest, "kernels": records}, indent=2))
