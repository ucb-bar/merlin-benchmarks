# RVV

From the [repository root](../../README.md), set up the output directory and toolchain, then run `python3 tools/source.py init rvv saturn`.

```sh
targets/saturn/run/saturn.sh "$out/saturn"                # also needs dtc and Boost
export PATH="$out/saturn/build:$PATH"     # reuse the functional Spike build
targets/rvv/run/check.sh "$out/fp32"
python3 targets/rvv/run/feedback.py 256 "$out"/fp32/*.256.clean.elf --table
```

[The FP32 check](run/check.c) computes `C = A × B + bias` on five shapes
with padded strides, tails and guards at VLEN 128, 256, 512 and 1024.
Small integral inputs make the independent integer sums exactly representable.
Each kernel must also reject a changed output at VLEN 256.

| Kernel | How it receives the same problem |
|---|---|
| [Saturn SGEMM](https://github.com/ucb-bar/saturn-vectors/blob/de04946ac1ce878c79a4d6e74e493c5f440908e2/benchmarks/vec-sgemm/vec-sgemm.S) | Accumulate into rows of C initialized with the bias |
| [XNNPACK 7×4v](https://github.com/google/XNNPACK/blob/cf40768b61443f27cd1eed5807e2f6c0b0c7c7df/src/f32-gemm/gen/f32-gemm-7x4v-rvv.c) at [ExecuTorch’s pin](https://github.com/pytorch/executorch/tree/33295317436cbc1b356071ed73843b0c4775c051/backends/xnnpack/third-party) | Pack the bias before each panel of weights |
| [Exo-generated 4×4 and edge kernels](https://github.com/adcastel/RVV_ukernels_Exo/tree/232e1e3543f2e23f8d12771cadc682cc77896adc/kernels/RVV_128_LDX/fp32/4x4/loadAB/macc) | Use the column-major kernels on the transposed product |

For a local implementation of the same `vec_sgemm_nn(n,m,k,...)` ABI, run
`targets/rvv/run/check.sh "$out/candidate" path/to/kernel.S`. This needs no downloads.
The check measures correctness. Include packing explicitly in any end-to-end timing.

Spike commit logs give instruction counts, dynamic vector lengths, active
FMA lanes, data bytes and hot PCs inside the kernel calls. Omit `--table` for
JSON. At M=11, N=137, K=25 all three implementations do 37,675 useful MACs.
At VLEN 256 the XNNPACK kernel executes 47,950 FMA lanes because its last
row group includes extra work. Use this to investigate tails. It gives no
memory latency or pipeline stalls.

For static scheduling estimates, run
`targets/rvv/sims/mca.sh "$out/fp32/vec-sgemm.S" > "$out/mca.json"` with a RISC-V build
of [llvm-mca](https://github.com/llvm/llvm-project/tree/a47bddccec30255619bb8c37fa59700e661d4e66/llvm/tools/llvm-mca).
It repeats the four-row inner loop 100 times with e32,m4 on the **SiFive X280**
model. The estimate omits tails, packing and cache misses. Saturn has a different pipeline.
