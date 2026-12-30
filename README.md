# Merlin benchmarks

Run an upstream kernel and its reference before comparing generated code.
Keep the input layout, rounding, target configuration and counter the same on
both sides. The build scripts pin source revisions and check download hashes.
All builds go in fresh directories. The commands below start at this repository's root.

```sh
root=$PWD
out=$(mktemp -d "${TMPDIR:?set TMPDIR to a writable scratch directory}/bench.XXXXXXXX")
export RISCV_TOOLCHAIN_PATH=/path/to/riscv-tools
export PATH="$PATH:$RISCV_TOOLCHAIN_PATH/bin"
```

We used Linux x86-64, Bash, curl, GNU tar, Make, GCC, CMake, Python 3.10 and
RISC-V bare-metal GCC 13.2 with newlib. The VTA run needs no RISC-V tools.

## RVV and Saturn

```sh
rvv/saturn.sh "$out/saturn"                # also needs dtc and Boost
export PATH="$out/saturn/build:$PATH"     # reuse the functional Spike build
rvv/check.sh "$out/fp32"
```

[The FP32 check](rvv/check.c) computes `C = A × B + bias` on five shapes
with padded strides, tails and guards at VLEN 128, 256, 512 and 1024.
Small integral inputs make the independent integer sums exactly representable.
Each kernel must also reject a changed output at VLEN 256.

| Kernel | How it receives the same problem |
|---|---|
| [Saturn SGEMM](https://github.com/ucb-bar/saturn-vectors/blob/de04946ac1ce878c79a4d6e74e493c5f440908e2/benchmarks/vec-sgemm/vec-sgemm.S) | Accumulate into rows of C initialized with the bias |
| [XNNPACK 7×4v](https://github.com/google/XNNPACK/blob/cf40768b61443f27cd1eed5807e2f6c0b0c7c7df/src/f32-gemm/gen/f32-gemm-7x4v-rvv.c) at [ExecuTorch’s pin](https://github.com/pytorch/executorch/tree/0807afdd2d65999d565ed2a1e9fc50f548e15763/backends/xnnpack/third-party) | Pack the bias before each panel of weights |
| [Exo-generated 4×4 and edge kernels](https://github.com/adcastel/RVV_ukernels_Exo/tree/232e1e3543f2e23f8d12771cadc682cc77896adc/kernels/RVV_128_LDX/fp32/4x4/loadAB/macc) | Use the column-major kernels on the transposed product |

For a local implementation of the same `vec_sgemm_nn(n,m,k,...)` ABI, run
`rvv/check.sh "$out/candidate" path/to/kernel.S`. This needs no downloads.
The check measures correctness. Include packing explicitly in any end-to-end timing.

For static scheduling estimates, run
`rvv/mca.sh "$out/fp32/vec-sgemm.S" > "$out/mca.json"` with a RISC-V build
of [llvm-mca](https://github.com/llvm/llvm-project/tree/a47bddccec30255619bb8c37fa59700e661d4e66/llvm/tools/llvm-mca).
It repeats the four-row inner loop 100 times with e32,m4 on the **SiFive X280**
model. The estimate omits tails, packing and cache misses. Saturn has a different pipeline.

[The Saturn runner](rvv/saturn.sh) compares SGEMM source bytes across six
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

`python3 rvv/scaling.py "$out/saturn/mx"` reads the
[published RTL measurements](https://github.com/ucb-bar/saturn-vectors/tree/a49937a757b3c0c328e92a7f321689ab17752cf6/benchmarks/vme-mxfp8-gemm/results).
Omit the path to fetch only the five CSVs. The script checks the cycle breakdown
and pairs software scaling with `vtadd` when their recorded hashes match.
Both round each scaled block into C. Per-product scaling uses different arithmetic.
The archive lacks the listed Spike output files, so the hashes alone cannot establish correctness.

## Iris timing

```sh
iris/build.sh "$out/iris"                  # C++17
printf '8 16 24\n0 8 24\n' | "$out/iris/timing" vfadd.vv 32 1
printf '0\n0\n' | "$out/iris/timing" opu.fp8 16 16 1
printf '0\n1\n' | "$out/iris/timing" opu.fp8 16 16 1
```

The [Compute128 schedulers](https://github.com/copparihollmann/riscv-isa-sim-gemmini/tree/036a9d835dd4bdc0ac2063c8e43ff40692b1c372/iris/timing)
accept one stream at a time. Each input line offers a command at the next available cycle.

* `vadd.vv` and `vfadd.vv` take SEW and LMUL. Supply `vd vs2 vs1` register
  numbers, with aligned groups, full VL, no mask and vstart zero.
* `opu.i8` and `opu.fp8` take TM and TN from 1 to 32, then TK of 1, 2 or 4.
  Supply one initialized tile number from 0 to 3 per line.

Cycle zero is the first offer. The FP8 examples take 10 and 8 cycles through
the last write. Alternating tiles avoids waiting on the same entry.
These counts assume ready ports and omit CPU issue, competing units, memory
and fences. For three-hart programs the [board simulator](https://github.com/copparihollmann/riscv-isa-sim-gemmini/blob/036a9d835dd4bdc0ac2063c8e43ff40692b1c372/iris/BUILD.md)
requires twelve additional SDK archives. Its [source record](https://github.com/copparihollmann/riscv-isa-sim-gemmini/blob/036a9d835dd4bdc0ac2063c8e43ff40692b1c372/iris/source-identity.json)
includes local RTL changes.

## Vortex

```sh
vortex/build_simx.sh "$out/vortex" --sdk
vortex/run_warp.sh "$out/vortex/build"
python3 vortex/run_upstream.py "$out/vortex/build" > "$out/vortex.jsonl"
```

The standalone check adds four integers, tests vote masks and rejects a wrong
answer. Omit `--sdk` if running only this check. The SDK adds Vortex LLVM
and the runtime for [seven upstream regressions](https://github.com/vortexgpgpu/vortex/tree/8fe341a36ec1b58c81cd0f256fe91bde43282093/tests/regression).
Start with `sgemm2` for tiled integer products or `dotproduct` for reduction.
Timed RV32 SimX uses one core, four warps and four threads per warp.
Each record separates busy cycles on the core from the full simulator launch.
Keep the binary hash and the compiler versions printed on stderr.

## VTA

```sh
vta/build_vta.sh "$out/vta"                # requires uv and Ninja
(cd "$out/vta" && venv/bin/python "$root/vta/run_vta.py" > results.jsonl 2> run.log)
```

The [TVM compiler](https://github.com/apache/tvm/tree/51bdaec6e35cddb8256f19a5cd2184b0bb7cb824/vta)
runs five dense and two convolution cases through [FSIM](https://github.com/apache/tvm-vta/tree/d4a15f627d5cc9762a82270d1be60a136e6af9c2/src/sim).
Compare the first two records for a blocked schedule and untuned TOPI at
M=1, K=N=1024. They use the same right shift and clipping. The counters
give bytes and micro-ops per call. The timer measures host execution.
TVM warns about buffer alignment during lowering. FSIM differs from Xilinx
on accumulator reset readout, and Chisel TSIM targets another implementation.
Xilinx device cycles remain unknown.
