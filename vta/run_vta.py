"""Run unmodified upstream VTA schedules locally and print JSON Lines."""

import argparse
import atexit
import contextlib
import hashlib
import json
import os
import runpy
import sys
import tempfile
from pathlib import Path

import run_lpn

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


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def trace_result(directory, samples, keep, network, state, tutorial):
    # TVM's first launch may leave a token consumed by a sync on the next
    # launch. Replay the tutorial check and warmup before timing any sample.
    log = directory / "trace"
    launches = log.read_bytes().split(b"\n\n")
    log.unlink()
    warmups = 2 if tutorial else 1
    if launches.pop() or len(launches) != samples + warmups or not all(launches):
        raise ValueError("missing VTA launch")
    timed = launches[warmups:]
    if len(set(timed)) != 1:
        raise ValueError("VTA instruction stream changed during measurement")

    trace = directory / "launch.insns"
    metrics = {}
    for index, launch in enumerate(launches):
        data = launch + b"\n"
        sha = hashlib.sha256(data).hexdigest()
        if keep:
            destination = keep / (sha + ".insns")
            if not destination.exists():
                destination.write_bytes(data)
            if digest(destination) != sha:
                raise ValueError("saved trace differs")
        if network:
            trace.write_bytes(data)
            state, result = run_lpn.simulate(network, trace, state)
            if index >= warmups:
                if metrics and metrics != result:
                    raise ValueError("LPN state changed during measurement")
                metrics = result

    metrics.update(timing_trace_sha256=sha, instructions=launches[-1].count(b"\n") + 1)
    return state, metrics


def rtl_cycles(directory, stats, calls):
    log = directory / "cycles"
    cycles = list(map(int, log.read_text().splitlines()))
    if len(cycles) != calls or min(cycles) < 1 or sum(cycles) != stats["cycle_count"]:
        raise ValueError("TSIM launch counters disagree with the profiler")
    log.unlink()
    return {"device_cycles": cycles[-1], "warmup_cycles": cycles[0], "rtl": "TestDefaultPynqConfig"}


def run(case, model, directory, keep):
    rtl = model == "tsim"
    samples = 1 if rtl else 4
    hardware = Path.cwd() / "tsim/hw" if rtl else HARDWARE
    lib = ROOT / "build" if model == "fsim" else Path.cwd() / model / "lib"
    engine = {
        "fsim": lib / "libvta_fsim.so",
        "lpn": lib.parent / "lpnsim",
        "tsim": lib / "libvta_hw.so",
    }[model]
    runtime = lib / ("libvta_tsim.so" if rtl else "libvta_fsim.so")
    if (
        rtl
        and digest(hardware / "config/vta_config.json")
        != "2904ff22b87264b1b366806dd3d04bd22a0e3799ef8e278b1a0502e0e5488364"
    ):
        raise ValueError("unexpected Chisel configuration")
    os.environ.pop("VTA_CYCLE_LOG", None)
    os.environ.pop("VTA_TIMING_TRACE", None)
    if rtl:
        os.environ["VTA_CYCLE_LOG"] = str(directory / "cycles")
    if model != "fsim":
        os.environ["VTA_TIMING_TRACE"] = str(directory / "trace")
    for path, expected in SOURCES.items():
        if digest(path) != expected:
            raise ValueError(f"Unexpected VTA source or configuration: {path}")
    os.environ.update(
        TMPDIR=str(Path.cwd()),
        VTA_HW_PATH=str(hardware),
        TVM_LIBRARY_PATH=str(lib),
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
    if rtl:
        # Join Verilator's worker before Python starts unloading shared libraries.
        atexit.register(tvm.get_global_func("vta.tsim.shutdown"))
    if tvm.support.libinfo()["GIT_COMMIT_HASH"] != TVM_REF or env.TARGET != (
        "tsim" if rtl else "sim"
    ):
        raise ValueError("unexpected TVM compiler or VTA target")
    loaded = simulator.LIBS[0] if rtl else simulator.LIBS[0]._name
    if not (engine if rtl else runtime).samefile(loaded):
        raise ValueError("VTA simulator was loaded from a different build")
    model_sha256 = digest(engine)
    remote = tvm.rpc.LocalSession()

    dependencies = [0] * len(run_lpn.QUEUES)

    def report(name, shape, outputs, result):
        nonlocal dependencies
        correct, cost, stats = result
        if not correct:
            raise ValueError(f"{name} failed the upstream integer comparison")
        calls = samples + 1
        metrics = {"device_cycles": None}
        if not rtl:
            if stats["out_store_nbytes"] != outputs * calls or any(
                v % calls for v in stats.values()
            ):
                raise ValueError(f"Unexpected aggregate counters for {name}: {stats}")
            counters = {k: v // calls for k, v in stats.items()}
            if not counters["gemm_counter"]:
                raise ValueError(f"No GEMMs observed for {name}")
            metrics["per_call"] = counters
        if model != "fsim":
            dependencies, identity = trace_result(
                directory,
                samples,
                keep,
                None if rtl else engine,
                dependencies,
                name == "blocked_dense",
            )
            metrics.update(identity, runtime_sha256=digest(runtime))
            if rtl:
                metrics.update(rtl_cycles(directory, stats, calls))
        print(
            json.dumps(
                {
                    "tvm": TVM_REF,
                    "tvm_vta": VTA_REF,
                    "model": model,
                    "model_sha256": model_sha256,
                    "workload": name,
                    "shape": shape,
                    "seed": 0,
                    "checked": True,
                    "host_mean_seconds": cost.mean,
                    "timed_calls": samples,
                    **metrics,
                }
            ),
            file=sys.__stdout__,
            flush=True,
        )

    # The upstream tutorial checks against NumPy before the timing loop.
    if case in (None, "blocked_dense"):
        np.random.seed(0)
        blocked = runpy.run_path(str(BLOCKED))
        timer = blocked["f"].time_evaluator("my_gemm", blocked["ctx"], number=samples)
        # The tutorial invoked the kernel once for verification before this timer.
        (directory / "cycles").unlink(missing_ok=True)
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
                env, remote, env.target, m, k, n, print_ir=False, samples=samples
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
        result = conv["run_conv2d"](env, remote, w, env.target, samples=samples)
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
    parser.add_argument("--model", choices=("fsim", "lpn", "tsim"), default="fsim")
    parser.add_argument("--trace-dir", type=Path, help="keep each timing projection by digest")
    args = parser.parse_args()
    if args.trace_dir:
        if args.model == "fsim":
            parser.error("--trace-dir requires LPN or TSIM")
        args.trace_dir.mkdir(parents=True, exist_ok=True)
    with (
        contextlib.redirect_stdout(sys.stderr),
        tempfile.TemporaryDirectory(dir=Path.cwd()) as scratch,
    ):
        run(args.case, args.model, Path(scratch), args.trace_dir)
