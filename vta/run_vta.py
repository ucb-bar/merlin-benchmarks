"""Run unmodified upstream VTA schedules locally and print JSON Lines."""

import argparse
import contextlib
import hashlib
import json
import os
import runpy
import sys
from pathlib import Path

ROOT = Path.cwd() / "tvm"
HARDWARE = ROOT / "3rdparty/vta-hw"
TVM_REF = "51bdaec6e35cddb8256f19a5cd2184b0bb7cb824"
VTA_REF = "d4a15f627d5cc9762a82270d1be60a136e6af9c2"
INTEGRATION = ROOT / "vta/tests/python/integration"
BLOCKED = ROOT / "vta/tutorials/optimize/matrix_multiply_opt.py"
DENSE = INTEGRATION / "test_benchmark_topi_dense.py"
CONV = INTEGRATION / "test_benchmark_topi_conv2d.py"
SOURCES = {
    HARDWARE
    / "config/vta_config.json": "8a99d1c4b68dd44cf4551cbdd599801c7079acdb3489bc4459507da3d14dbeb4",
    HARDWARE
    / "src/sim/sim_driver.cc": "fe006021e91e630d90863f9dad3aa7d86553fcaeb310ae6ebb1cc62220c5cdbd",
    BLOCKED: "7e081c3157377410a933e35d8e13c2cc7468e037e38ee2b09f7aaf3d71053c82",
    DENSE: "f38ea3471850546c9255307170305c8ac1400bfe68c2f561d89fa43bccd9e1e1",
    CONV: "8dc19a5c681b9b347744b2c744ec22ead577a65446ad9c8d14c8a05f23bc9693",
}
SAMPLES = 4


def run(case):
    for path, digest in SOURCES.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected VTA source or configuration: {path}")
    os.environ.update(
        TMPDIR=str(Path.cwd()),
        VTA_HW_PATH=str(HARDWARE),
        VTA_LOCAL_SIM_RPC="0",
        TVM_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    sys.path.insert(0, str(ROOT / "vta/python"))
    import numpy as np
    import tvm
    import vta.testing
    from vta.testing import simulator

    env = vta.get_env()
    if tvm.support.libinfo()["GIT_COMMIT_HASH"] != TVM_REF or env.TARGET != "sim":
        raise ValueError("Expected the pinned TVM compiler and FSIM")
    library = ROOT / "build/libvta_fsim.so"
    if not library.samefile(simulator.LIBS[0]._name):
        raise ValueError("FSIM was loaded from a different build")
    model_sha256 = hashlib.sha256(library.read_bytes()).hexdigest()
    remote = tvm.rpc.LocalSession()

    def report(name, shape, outputs, result):
        correct, cost, stats = result
        if not correct:
            raise ValueError(f"{name} failed the upstream integer comparison")
        # TVM's time_evaluator includes one warm-up in the profiler counters.
        calls = SAMPLES + 1
        if stats["out_store_nbytes"] != outputs * calls or any(v % calls for v in stats.values()):
            raise ValueError(f"Unexpected aggregate counters for {name}: {stats}")
        counters = {k: v // calls for k, v in stats.items()}
        if not counters["gemm_counter"]:
            raise ValueError(f"No GEMMs observed for {name}")
        print(
            json.dumps(
                {
                    "tvm": TVM_REF,
                    "tvm_vta": VTA_REF,
                    "model": "fsim",
                    "model_sha256": model_sha256,
                    "workload": name,
                    "shape": shape,
                    "seed": 0,
                    "checked": True,
                    "host_mean_seconds": cost.mean,
                    "timed_calls": SAMPLES,
                    "device_cycles": None,
                    "per_call": counters,
                }
            ),
            file=sys.__stdout__,
            flush=True,
        )

    # The upstream tutorial checks against NumPy before the timing loop.
    if case in (None, "blocked_dense"):
        np.random.seed(0)
        blocked = runpy.run_path(str(BLOCKED))
        timer = blocked["f"].time_evaluator("my_gemm", blocked["ctx"], number=SAMPLES)
        simulator.clear_stats()
        cost = timer(blocked["data_nd"], blocked["weight_nd"], blocked["res_nd"])
        stats = simulator.stats()
        np.testing.assert_array_equal(blocked["res_ref"], blocked["res_nd"].numpy())
        report("blocked_dense", {"m": 1, "k": 1024, "n": 1024}, 1024, (True, cost, stats))

    if case in (None, "topi_dense_untuned"):
        dense = runpy.run_path(str(DENSE))
        for m, k, n in [(1, 1024, 1024), (128, 128, 128), (16, 512, 1008), (16, 128, 64)]:
            np.random.seed(0)
            result = dense["run_gemm"](
                env, remote, env.target, m, k, n, print_ir=False, samples=SAMPLES
            )
            report("topi_dense_untuned", {"m": m, "k": k, "n": n}, m * n, result)

    if case and not case.startswith("topi_conv2d_untuned/"):
        return
    conv = runpy.run_path(str(CONV))
    workloads = dict(conv["resnet_wkls"])
    for name in ["resnet-18.C2", "resnet-18.C4"]:
        np.random.seed(0)
        if case and case != "topi_conv2d_untuned/" + name:
            continue
        w = workloads[name]
        h = 1 + (w.height + 2 * w.hpad - w.hkernel) // w.hstride
        width = 1 + (w.width + 2 * w.wpad - w.wkernel) // w.wstride
        result = conv["run_conv2d"](env, remote, w, env.target, samples=SAMPLES)
        report(
            "topi_conv2d_untuned/" + name, w._asdict(), w.batch * h * width * w.out_filter, result
        )


if __name__ == "__main__":
    # Send the upstream IR dumps and progress lines to stderr.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        choices=(
            "blocked_dense",
            "topi_dense_untuned",
            "topi_conv2d_untuned/resnet-18.C2",
            "topi_conv2d_untuned/resnet-18.C4",
        ),
    )
    with contextlib.redirect_stdout(sys.stderr):
        run(parser.parse_args().case)
