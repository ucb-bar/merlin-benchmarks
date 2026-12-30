# MX-Gemmini

From the [repository root](../../README.md), set up the output directory and toolchain, then run `python3 tools/source.py init mx-gemmini`.

```sh
export CHIPYARD=/path/to/chipyard-1.14.0
targets/mx-gemmini/run/run.sh "$out/mx" > "$out/mx.jsonl"
```

Use Linux with Chipyard's RISC-V tools and a Python environment with
NumPy, PyYAML and CPU PyTorch. The script builds the DIM 16 FP4 profile
of [libgemmini](https://github.com/ucb-bar/libgemmini/tree/0b6b830027c71491e5b357c5fcf578801f75b9db)
and the [compiler-dev](https://github.com/ucb-bar/npu-exploration/tree/881a89fa724242de9cbc85d029a6ee0d04a16e7b/baremetal/mxgemmini)
`mx_fp4_dramloop` benchmark. The generator expects a VPU header at its old
location, so the build copies it inside the export.

Each shape runs twice on Spike, first for function and then with timing
enabled. Both must match every BF16 output bit from the upstream
`rtl_exact` reference. At M=64, K=96, N=96 the two guest `rdcycle` reads
span 2,402 modeled cycles. Check `trace.csv` for command and fence waits.
The process totals in `perf.txt` have a different scope and mesh work can
overlap those waits. These counts still need calibration against hardware.
