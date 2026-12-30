"""Inventory declared sources and variants, independent of a selected mesh or simulator."""

import itertools
import re
import shlex
from pathlib import PurePosixPath


def _matrix_family(stem):
    if stem in {"tiled_matmul_cpu", "mxl9"}:
        return "reference"
    if stem.startswith(("conv", "alexnet", "mobilenet", "resnet")):
        return "convolution"
    if stem.startswith(("attn", "dual_attn", "llama_attention")) or stem == "attention":
        return "attention"
    if stem.startswith(("mlp", "dual_mlp", "llama_mlp")):
        return "mlp"
    if stem.startswith(("llama_layer", "llama_model", "moe_layer", "transformer")):
        return "transformer"
    if "requant" in stem:
        return "requantization"
    if stem.startswith(("mvin", "mvout", "dma", "transpose", "mx_mem")) or stem in {
        "aligned",
        "padded",
    }:
        return "transfer"
    if stem in {"global_average", "llama_mx_rms_dbg"} or stem.startswith("vpu_softmax"):
        return "reduction"
    if stem.startswith(("matrix_add", "resadd", "vpu_ops", "llama_e2e_elemwise")):
        return "vector"
    if stem in {"raw_hazard", "gemmini_counter", "template", "mx_ladder"} or stem.startswith("mxl"):
        return "micro"
    if stem.startswith(
        (
            "a8w4",
            "asym",
            "chain",
            "dramloop",
            "e4m3",
            "fp4",
            "fp6",
            "fp8",
            "linear",
            "lut",
            "matmul",
            "tiled_matmul",
            "mxk",
            "mx_bench",
            "mx_fp4",
            "llama_proj",
            "llama_mx_qproj",
            "llama_qkv",
            "llama_sep_qkv",
            "llama_two_mm",
        )
    ):
        return "matmul"
    raise ValueError(f"Unclassified matrix source {stem}")


def _mx_templates(paths, read):
    seen = set()
    # Mirror the explicit combinations in mx/tests.txt. mxtests.py filters them for each hardware.
    for line in read("mx/tests.txt").splitlines():
        words = shlex.split(line, comments=True)
        if not words or words[0] == "data":
            continue
        kind = words[0]
        args = dict(item.split("=", 1) for item in words[1:])
        for values in itertools.product(*(v.split(",") for v in args.values())):
            params = dict(zip(args, values, strict=True))
            template = "lutk_proj" if kind == "lutk" else kind
            if kind == "mxk_pwr":
                template = (
                    "mxk_micromix" if params["kernel"] in {"a4w4", "micromix"} else "mxk_kblock"
                )
            path = f"mx/templates/{template}.c"
            if path not in paths:
                raise ValueError(f"Missing MX template {path}")
            seen.add(path)
            target = (
                "gemmini" if kind in {"tiled_matmul_bf16", "mvout_spad_vpu_bf16"} else "mx_gemmini"
            )
            variant = " ".join(f"{k}={v}" for k, v in params.items())
            yield target, _matrix_family(template), path, variant
    missing = {p for p in paths if p.startswith("mx/templates/") and p.endswith(".c")} - seen
    if missing:
        raise ValueError(f"Unlisted MX templates {sorted(missing)}")


def matrix_sources(name, paths, read):
    if name == "gemmini-rocc-tests":
        yield from _mx_templates(set(paths), read)
    for path in paths:
        stem = PurePosixPath(path).stem
        if name == "npu-exploration":
            if path == "kernels/registry.py":
                for kernel in re.findall(r'^@register\("([^"]+)"', read(path), re.MULTILINE):
                    yield "mx_gemmini", _matrix_family(kernel), path, kernel
            elif path.startswith("baremetal/mxgemmini/src/") and path.endswith(".c"):
                yield "mx_gemmini", _matrix_family(stem), path, ""
        elif name == "gemmini-rocc-tests" and path.endswith(".c"):
            if path.startswith(
                (
                    "bareMetalC/",
                    "imagenet/",
                    "mlps/",
                    "transformers/",
                    "gemmini-data-collection/templates/",
                )
            ):
                family = "mlp" if path.startswith("mlps/") else _matrix_family(stem)
                yield "gemmini", family, path, ""
        elif name == "exo" and path.startswith("apps/gemmini/src/exo/") and path.endswith(".py"):
            for kernel in re.findall(r"^def schedule_(\w+)\(", read(path), re.MULTILINE):
                yield "gemmini", _matrix_family(kernel), path, kernel
