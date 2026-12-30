#!/usr/bin/env python3
"""List pinned benchmark sources without importing their code or requiring a build."""

import argparse
import json
import re
from collections import Counter
from fnmatch import fnmatchcase
from pathlib import PurePosixPath as Path

from families import matrix_sources
from source import MODULES, TARGETS, git, module_name, required, resolve

MODELS = {
    "libgemmini",
    "lpn",
    "iris-spike",
    "spike",
    "spike-softfloat",
    "vortex-softfloat",
    "ramulator2",
}
SOURCES = tuple(sorted(MODULES.keys() - MODELS)) + (
    "executorch-xnnpack",
    "saturn-pin",
    "iris",
    "opu-fp8",
    "vme-mxfp8",
    "vme-systolic-iris",
    "simx",
    "fsim",
)
VECTOR_TREES = {"saturn", "saturn-pin", "iris", "opu-fp8", "vme-mxfp8", "vme-systolic-iris"}


def family(name, default):
    if name in {"vec-igemm", "vec-igemm-v2"}:
        return "matmul"
    for category, pattern in (
        ("attention", "attn|attention"),
        ("interpolation", "bilinear|trilinear|upsample|roi.align"),
        ("transform", "fft|dwt2d"),
        ("graph", "^bfs$|btree|pathfinder"),
        ("clustering", "kmeans|streamcluster"),
        ("stencil", "stencil|jacobi|blur|unsharp|hotspot|srad|sfilter"),
        ("convolution", "conv(?!ert|ersion)|igemm|filter1d"),
        (
            "matmul",
            "gemm|matmul|mmt4d|matrix_multiply|addmm|spmm|ppmm|dense|(?:^|_)linear$|bmm|op_mm|umma|syrk|syr2k|symm|trmm|trsm",
        ),
        ("matvec", "gemv|spmv|gbmv|symv|trmv|tbmv"),
        ("pooling", "pool"),
        (
            "reduction",
            "softmax|reduction|reduce|dot|sum|rminmax|rdminmax|argmax|argmin|mean|norm|raddstore|histogram",
        ),
        ("transfer", "transpose|copy(?!sign)|memcpy|load|store|ldst|gather|scatter|dma|permute"),
        ("conversion", "cvt|quantize|convert|cast"),
        ("sorting", "sort|topk"),
        (
            "vector",
            "add|mul|sqrt|exp(?!ort)|relu|cos|sin|log(?!ic|_)|tanh|clamp|binary|unary|div|axpy|scal|fma|fpmath",
        ),
    ):
        if re.search(pattern, name.lower()):
            return category
    return default


def vector_programs(name, paths):
    # The build unit is a benchmark directory, including its helpers and data.
    folders = {p.split("/")[1] for p in paths if p.startswith("benchmarks/") and p.count("/") >= 2}
    for folder in sorted(folders - {"env", "common", "common-data-gen", "utasks"}):
        if folder.startswith("vec-") and not folder.startswith(("vec-mx-", "vec-fp8")):
            target = "rvv"
        elif name in ("iris", "vme-systolic-iris"):
            target = "iris"
        else:
            target = "saturn"
        yield (
            target,
            family(folder, "vector" if target == "rvv" else "matrix"),
            "benchmarks/" + folder,
            "",
        )
    for path in paths:
        if path.startswith("benchmarks/") and path.count("/") == 1 and path.endswith("_test.c"):
            yield "saturn", "reference", path, ""


def gpu_family(suite, app):
    if suite in {"graphics", "vulkan", "raytracing"}:
        return suite
    for group, pattern in (
        ("graphics", "gfx_|tex_|image_|quad|unorm"),
        ("raytracing", "raycast|rt_"),
        ("synchronization", "amo|async_.*barrier|bar_|gbar_|fence|spin|wsync"),
        ("simt", "(mpi_)?diverge|vote|shfl|occupancy|single_cta|cta_cluster"),
        ("memory", "cache_|chase|flush_|lmem|lsu_|mstress|packld|sector_|vm_|wb_|uniform_ld"),
        ("transfer", "dxa_|wgather"),
        ("runtime", "module_|trap|io_addr"),
    ):
        if re.match(pattern, app):
            return group
    return family(app, suite)


def gpu_programs(paths):
    # Keep each suite's own Makefile targets, including ones excluded by default.
    for path in paths:
        parts = path.split("/")
        if len(parts) != 4 or parts[0] != "tests" or parts[-1] != "Makefile":
            continue
        _, suite, app, _ = parts
        if suite not in {
            "kernel",
            "regression",
            "opencl",
            "hip",
            "mpi",
            "graphics",
            "raytracing",
            "vulkan",
        }:
            continue
        yield "vortex", gpu_family(suite, app), path, ""


def entries(name, paths, read):
    if name in VECTOR_TREES:
        yield from vector_programs(name, paths)
        return
    if name in {"vortex", "simx"}:
        yield from gpu_programs(paths)
        return
    if name in {"npu-exploration", "gemmini-rocc-tests", "exo"}:
        yield from matrix_sources(name, paths, read)
        if name == "exo":
            for path in paths:
                if path.startswith(("apps/aarch64/", "apps/x86/")) and path.endswith(".py"):
                    yield "cpu", family(path, "example"), path, ""
        return
    for path in paths:
        p = Path(path)
        if name == "exo-rvv" and p.name.startswith("kernels_RVV_") and p.suffix == ".c":
            yield "rvv", "matmul", path, ""
        elif (
            name in {"xnnpack", "executorch-xnnpack"}
            and path.startswith("src/")
            and p.suffix in {".c", ".cc", ".S"}
        ):
            if len(p.parts) >= 3 and ("gen" in p.parts or "-" in p.parts[1]):
                target = "rvv" if "rvv" in p.name else "cpu"
                yield target, family(p.parts[1], "vector"), path, ""
        elif name == "executorch" and path.startswith("kernels/") and p.suffix == ".cpp":
            if not {"test", "third-party", "util"}.intersection(p.parts):
                yield "cpu", family(p.stem, "operator"), path, ""
        elif name == "exoblas" and path.startswith("src/level") and p.suffix == ".py":
            yield "cpu", family(p.stem, "blas"), path, ""
        elif name in {"tvm", "fsim"} and path.startswith("vta/") and p.suffix == ".py":
            if path.startswith(
                ("vta/tests/python/integration/", "vta/tutorials/", "vta/python/vta/top/vta_")
            ):
                yield "vta", family(p.stem, "tutorial"), path, ""
        elif (
            name == "tvm-vta"
            and path.startswith(("tests/hardware/", "apps/"))
            and p.suffix in {".cc", ".cpp", ".py"}
        ):
            if p.name in {
                "__init__.py",
                "driver.cc",
                "tsim.py",
                "bitstream.py",
                "img_data_help.py",
            }:
                continue
            kind = "deployment" if path.startswith("apps/deploy/") else family(path, "example")
            yield "vta", kind, path, ""


def simx_defaults(read, suite):
    # Only read explicitly enumerated build lists. Never evaluate make on discovery.
    text = read(f"tests/{suite}/Makefile").replace("\\\n", " ")

    def values(name):
        match = re.search(rf"^{name}\s*:=([^\n]*)", text, re.MULTILINE)
        if not match or "$" in match[1]:
            raise ValueError(f"Expected literal {suite}/{name}")
        return set(match[1].partition("#")[0].split())

    return values("TESTS") - values("EXCLUDE") - values("EXCLUDE_simx")


def records(source):
    repo, rev = resolve(source)
    paths = git(repo, "ls-tree", "-r", "--name-only", rev).splitlines()

    def read(path):
        return git(repo, "show", rev + ":" + path)

    defaults = {}
    if source in {"simx", "vortex"}:
        defaults = {
            suite: simx_defaults(read, suite) for suite in ("regression", "kernel", "opencl")
        }
    for target, group, path, variant in entries(source, paths, read):
        record = {
            "target": target,
            "family": group,
            "source": source,
            "revision": rev,
            "path": path,
            "variant": variant,
        }
        if defaults:
            _, suite, case, _ = path.split("/")
            if suite in defaults:
                record["simx_default"] = case in defaults[suite]
        yield record


def selected(args):
    available = required(args.target)
    for name in dict.fromkeys(args.source or SOURCES):
        if module_name(name) not in available:
            continue
        for row in records(name):
            if args.simx_default and not row.get("simx_default"):
                continue
            if args.target and row["target"].replace("_", "-") not in args.target:
                continue
            if args.family and row["family"] not in args.family:
                continue
            key = row["source"] + "/" + row["path"]
            if any(fnmatchcase(key, pat) for pat in args.exclude):
                continue
            yield row


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", action="append", choices=SOURCES)
    cli.add_argument(
        "--target", action="append", choices=TARGETS, type=lambda x: x.replace("_", "-")
    )
    cli.add_argument("--family", action="append")
    cli.add_argument("--exclude", action="append", default=[], metavar="SOURCE/PATH-GLOB")
    cli.add_argument("--hold-out", action="append", default=[], metavar="FAMILY")
    cli.add_argument("--held-out", action="store_true", help="show only the held-out families")
    cli.add_argument(
        "--simx-default", action="store_true", help="restrict to the upstream SimX default suites"
    )
    cli.add_argument(
        "--jsonl", action="store_true", help="one record per source unit or declared variant"
    )
    args = cli.parse_args()
    if args.held_out and not args.hold_out:
        cli.error("--held-out needs --hold-out FAMILY")
    rows = list(selected(args))
    if missing := set(args.hold_out) - {row["family"] for row in rows}:
        cli.error(f"no matching sources for held-out families {sorted(missing)}")
    counts = Counter()
    for row in rows:
        if (row["family"] in args.hold_out) != args.held_out:
            continue
        counts[row["target"], row["family"], row["source"]] += 1
        if args.jsonl:
            print(json.dumps(row))
    if not rows:
        cli.error("no matching sources")
    if not args.jsonl:
        print("target", "family", "source", "entries", sep="\t")
        for key, count in sorted(counts.items()):
            print(*key, count, sep="\t")


if __name__ == "__main__":
    main()
