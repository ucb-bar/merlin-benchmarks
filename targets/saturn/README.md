# Saturn

From the [repository root](../../README.md), set up the output directory and toolchain, then run `python3 tools/source.py init saturn`.

```sh
targets/saturn/run/saturn.sh "$out/saturn"
python3 targets/saturn/run/scaling.py "$out/saturn/mx"
```

This build needs dtc and Boost. [The Saturn runner](run/saturn.sh) compares SGEMM source bytes across six
revisions and keeps the matrix extensions separate.

| Source | Scope |
|---|---|
| `master` | Run vector integer and FP32 GEMM |
| [Iris pin](https://github.com/ucb-bar/saturn-vectors/tree/536774bd4c5e3bcd7813a4a0dc72fc87e5818532/benchmarks) | Run mmt4d, directed VME, exact INT8 and tolerance-checked FP8 GEMM |
| `vme-systolic-iris` | Run fused FP8 GEMM and transpose |
| Saturn pin and `opu-fp8` | Compile legacy BME integer and FP8 programs |
| `vme-mxfp8` | Compile scale and MXFP8 programs needing additional extensions |

The [functional Spike revision](https://github.com/riscv-software-src/riscv-isa-sim/tree/f90d5af53f50b0feec7a7cbcb4411e1e0410c465)
uses four identical test harts. The VME sweep varies VLEN across 128, 256 and
512 bits. Iris compute harts use 256. Check the directed log for agreement
with serial FP32. Spike instruction counters cannot predict Iris cycles.

`scaling.py` reads the
[published RTL measurements](https://github.com/ucb-bar/saturn-vectors/tree/a49937a757b3c0c328e92a7f321689ab17752cf6/benchmarks/vme-mxfp8-gemm/results).
Omit the path to fetch only the five CSVs. The script checks the cycle breakdown
and pairs software scaling with `vtadd` when their recorded hashes match.
Both round each scaled block into C. Per-product scaling uses different arithmetic.
The archive lacks the listed Spike output files, so the hashes alone cannot establish correctness.
