# Merlin benchmarks

Run an upstream kernel and its reference before comparing generated code.
Keep the input layout, rounding, target configuration and counter the same on
both sides. The build scripts pin source revisions and check download hashes.
All builds go in fresh directories. The commands below start at this repository's root.

```sh
export MERLIN_BENCHMARKS=$PWD
out=$(mktemp -d "${TMPDIR:?set TMPDIR to a writable scratch directory}/bench.XXXXXXXX")
python3 source.py init
export RISCV_TOOLCHAIN_PATH=/path/to/riscv-tools
export PATH="$PATH:$RISCV_TOOLCHAIN_PATH/bin"
```

We used Linux x86-64, Bash, curl, GNU tar, Make, GCC, CMake, Python 3.10 and
RISC-V bare-metal GCC 13.2 with newlib. The VTA run needs no RISC-V tools.

Use Git 2.36 or newer for filtered submodules. We tested 2.45. The initializer
checks out thirteen upstreams without their nested dependencies. It materializes
one Exo RVV tile and reads the rest from the Git tree. Avoid a recursive checkout.

## Pick a family

```sh
python3 catalog.py --target rvv
python3 catalog.py --source npu-exploration --family attention --jsonl
python3 catalog.py --source simx --simx-default --exclude 'simx/tests/opencl/*'
python3 catalog.py --hold-out matmul --jsonl > "$out/train.jsonl"
python3 catalog.py --hold-out matmul --held-out --jsonl > "$out/eval.jsonl"
```

Each row names a revision, a source path and, where the upstream lists
variants, one set of arguments. Repeat a filter to include more values.
A row can represent a file, a whole benchmark directory or a generated
schedule. Versions can overlap. Family labels use names and paths. For
example, attention can use a matrix product internally. Inspect composite
programs before treating a split as independent.

The catalog covers Saturn benchmark directories, XNNPACK microkernels,
ExecuTorch CPU operators, Exo schedules, ExoBLAS, generated RVV tiles,
Gemmini tests, MX templates and application kernels, Vortex test programs,
and VTA schedules and examples. The scripts below run a checked subset.
A listed program can require a different ISA, mesh, driver or compiler.
`--simx-default` follows the pinned suite Makefiles before build-time checks.

[The source reader](source.py) uses the committed submodule revisions.
It fetches other commits into those repositories for hardware-specific
variants, including the XNNPACK version selected by ExecuTorch. TVM stays
on v0.18.0 for its VTA sources and FSIM uses the older matching compiler.
Export one tree without altering the checkout with
`python3 source.py export opu-fp8 "$out/opu"`. When updating upstreams,
review the gitlinks, compatibility pins and input hashes together.

## RVV and Saturn

```sh
rvv/saturn.sh "$out/saturn"                # also needs dtc and Boost
export PATH="$out/saturn/build:$PATH"     # reuse the functional Spike build
rvv/check.sh "$out/fp32"
python3 rvv/feedback.py 256 "$out"/fp32/*.256.clean.elf --table
```

[The FP32 check](rvv/check.c) computes `C = A × B + bias` on five shapes
with padded strides, tails and guards at VLEN 128, 256, 512 and 1024.
Small integral inputs make the independent integer sums exactly representable.
Each kernel must also reject a changed output at VLEN 256.

| Kernel | How it receives the same problem |
|---|---|
| [Saturn SGEMM](https://github.com/ucb-bar/saturn-vectors/blob/de04946ac1ce878c79a4d6e74e493c5f440908e2/benchmarks/vec-sgemm/vec-sgemm.S) | Accumulate into rows of C initialized with the bias |
| [XNNPACK 7×4v](https://github.com/google/XNNPACK/blob/cf40768b61443f27cd1eed5807e2f6c0b0c7c7df/src/f32-gemm/gen/f32-gemm-7x4v-rvv.c) at [ExecuTorch’s pin](https://github.com/pytorch/executorch/tree/33295317436cbc1b356071ed73843b0c4775c051/backends/xnnpack/third-party) | Pack the bias before each panel of weights |
| [Exo-generated 4×4 and edge kernels](https://github.com/adcastel/RVV_ukernels_Exo/tree/232e1e3543f2e23f8d12771cadc682cc77896adc/kernels/RVV_128_LDX/fp32/4x4/loadAB/macc) | Use the column-major kernels on the transposed product |

For a local implementation of the same `vec_sgemm_nn(n,m,k,...)` ABI, run
`rvv/check.sh "$out/candidate" path/to/kernel.S`. This needs no downloads.
The check measures correctness. Include packing explicitly in any end-to-end timing.

Spike commit logs give instruction counts, dynamic vector lengths, active
FMA lanes, data bytes and hot PCs inside the kernel calls. Omit `--table` for
JSON. At M=11, N=137, K=25 all three implementations do 37,675 useful MACs.
At VLEN 256 the XNNPACK kernel executes 47,950 FMA lanes because its last
row group includes extra work. Use this to investigate tails. It gives no
memory latency or pipeline stalls.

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

## MX-Gemmini

```sh
export CHIPYARD=/path/to/chipyard-1.14.0
mx-gemmini/run.sh "$out/mx" > "$out/mx.jsonl"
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
vortex/run_upstream.py "$out/vortex/build" > "$out/simx.jsonl"

# Add RTL timing to the same SDK build.
vortex/build_rtlsim.sh "$out/vortex/build"
vortex/run_rtlsim.py "$out/vortex/build" > "$out/rtlsim.jsonl"
python3 compare.py "$out/simx.jsonl" "$out/rtlsim.jsonl"
```

The standalone check adds four integers, tests vote masks and rejects a wrong
answer. Omit `--sdk` if running only this check. The SDK adds Vortex LLVM
and the runtime for [seven upstream regressions](https://github.com/vortexgpgpu/vortex/tree/8fe341a36ec1b58c81cd0f256fe91bde43282093/tests/regression).
Start with `sgemm2` for tiled integer products or `dotproduct` for reduction.
Timed RV32 SimX uses one core, four warps and four threads per warp.
Each record separates busy cycles on the core from the full simulator launch.
Each record also identifies the kernel and simulator by digest. Look for
hot PCs, long-latency loads, divergence and scoreboard pressure. Multiple
warps can wait concurrently, so their residence times cannot be summed
into elapsed cycles. Compiler versions and log paths go to stderr.

RTLsim runs the same RV32 images on Verilated RTL with modeled memory
and DPI floating point. Both models report stalls, branches, bank conflicts
and cache misses. SimX also traces hot PCs. Compare the two cycle counters
separately. For example, one run of `sgemm2 -n16` took 29,437 core busy
cycles on SimX and 29,593 on RTLsim. Launch lengths were 29,439 and 29,594.

## VTA

```sh
vta/build_vta.sh "$out/vta"              # uv, Python 3.10, Ninja
vta/profile "$out/vta" > "$out/fsim.jsonl"

# Add either or both timing models to that build. Use CMake 3.19 or newer.
vta/build_lpn.sh "$out/vta"
vta/run_lpn.py "$out/vta" > "$out/lpn.jsonl"
vta/build_tsim.sh "$out/vta"             # tested with JDK 20 and Verilator 5.022
vta/tsim "$out/vta" > "$out/tsim.jsonl"
python3 compare.py "$out/lpn.jsonl" "$out/tsim.jsonl"
```

The [TVM compiler](https://github.com/apache/tvm/tree/51bdaec6e35cddb8256f19a5cd2184b0bb7cb824/vta)
runs five dense and two convolution cases through [FSIM](https://github.com/apache/tvm-vta/tree/d4a15f627d5cc9762a82270d1be60a136e6af9c2/src/sim).
Compare the first two records for a blocked schedule and untuned TOPI at
M=1, K=N=1024. They use the same right shift and clipping. The counters
give bytes and micro-ops per call. The timer measures host execution.
TVM warns about buffer alignment during lowering. FSIM differs from Xilinx
on accumulator reset readout, and Chisel TSIM targets another implementation.
Xilinx device cycles remain unknown.

[LPN](https://github.com/dslab-epfl/lpn/tree/c55ef8de0b1dc1e86c2464f2ebc0780a51d86b88/lpn_examples/vta)
estimates cycles from actual FSIM launches. It sees transfer sizes,
micro-op loops and queue dependencies. Add `--trace-dir "$out/traces"` to
either timing command to keep the projections. The hash identifies those
fields only. Addresses, padding and data values are outside the model.
FINISH uses the sync marker in EPFL's reference trace.

The build generates the C++ network from upstream, keeps fractional store
delays in eighths of a cycle and checks the result against the Python model.
The runner carries outstanding dependency tokens across warmups and calls.
An unfinished launch fails the run.

TSIM uses Chisel `TestDefaultPynqConfig` and simulated DPI memory.
The [host patch](vta/tsim-driver.patch) adapts TVM and Verilator, records
the device cycle register and joins the worker on exit. The RTL stays
unchanged. On blocked dense we observed 137,206 estimated cycles and
137,773 RTL cycles. On ResNet-18 C4 the estimate was 12.24% low.

## Profile from Merlin

With the builds above and Merlin's profiling command on PATH, run

```sh
merlin oot profile --target vortex --engine simx --build "$out/vortex/build" --case sgemm2
merlin oot profile --target vta --engine fsim --build "$out/vta" --case blocked_dense
rvv/mca.sh "$out/fp32/vec-sgemm.S" --assembly > "$out/inner.s"
merlin oot profile --target rvv --engine llvm-mca --input "$out/inner.s"
```

For the same cases on RTL use `--engine rtlsim` or `--engine tsim`.
Select `--engine lpn` for VTA estimates. Omit `--case` for all seven cases
on each design. LLVM MCA reads assembly directly. Profiles are advisory.

`compare.py` reads either standalone JSON Lines or Merlin profile reports.
It pairs cases by name and size, checks kernel hashes or timing trace hashes
and reports signed error as a percentage of RTL cycles. It rejects missing,
duplicate or unchecked cases and mixed simulator builds.
