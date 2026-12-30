# Merlin benchmarks

Choose a target and initialize its pinned sources. Run a reference kernel before comparing generated code.
Keep layout, rounding, hardware configuration and counter scope fixed when
you compare generated code.

| Target | Reference | Feedback |
| --- | --- | --- |
| [RVV](targets/rvv/) | Saturn SGEMM, ExecuTorch’s XNNPACK and Exo tiles | Spike instruction and lane counts, LLVM MCA estimates |
| [Saturn](targets/saturn/) | Vector, OPU and VME programs | Functional Spike runs and published RTL measurements |
| [Iris](targets/iris/) | Compute128 schedulers | Queue and overlap timing |
| [Gemmini](targets/gemmini/) | RoCC tests and Exo schedules | Source inventory |
| [MX-Gemmini](targets/mx-gemmini/) | MX FP4 matrix products | BF16 reference and annotated Spike |
| [Vortex](targets/vortex/) | Seven RV32 regressions | SimX and RTLsim |
| [VTA](targets/vta/) | Five dense and two convolution cases | FSIM, LPN and Chisel TSIM |
| [CPU](targets/cpu/) | ExecuTorch, XNNPACK, Exo and ExoBLAS | Source inventory |

Each target keeps its submodules in `upstream/`. Where available, `sims/`
builds or invokes a simulator and `run/` checks workloads. Shared commands
live in [tools](tools/).

## Start with one target

Run from the repository root. For example, to profile VTA on Linux x86-64,
install Python 3.10, uv, CMake, Ninja, GCC, Git and curl.

```sh
export MERLIN_BENCHMARKS=$PWD
out=$(mktemp -d "${TMPDIR:?set TMPDIR to a writable scratch directory}/bench.XXXXXXXX")
python3 tools/source.py init vta
python3 tools/catalog.py --target vta
targets/vta/sims/build_vta.sh "$out/vta"
targets/vta/run/profile "$out/vta" --case blocked_dense
```

For RISC-V builds set `RISCV_TOOLCHAIN_PATH` to a bare-metal toolchain
and add its `bin` directory to PATH. We used GCC 13.2 with newlib.

Pass several targets to `init` to include their shared dependencies. Omit
targets to initialize all 18 submodules. Use Git 2.36 or newer for RVV.
The initializer materializes one Exo tile and reads the full catalog from
Git. Avoid a recursive checkout.

For example, `python3 tools/source.py init vortex vta` fetches six
submodules. Each target guide lists the commands for its models. The
[Git configuration](.gitmodules) gives their paths and repositories.
The commit beside each submodule on GitHub is its pin.

## Pick a family

```sh
python3 tools/source.py init
python3 tools/catalog.py --target rvv
python3 tools/catalog.py --source npu-exploration --family attention --jsonl
python3 tools/catalog.py --source simx --simx-default --exclude 'simx/tests/opencl/*'
python3 tools/catalog.py --hold-out matmul --jsonl > "$out/train.jsonl"
python3 tools/catalog.py --hold-out matmul --held-out --jsonl > "$out/eval.jsonl"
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

[The source reader](tools/source.py) uses the committed submodule revisions.
It fetches other commits into those repositories for hardware-specific
variants, including the XNNPACK version selected by ExecuTorch. TVM stays
on v0.18.0 for its VTA sources and FSIM uses the older matching compiler.
Export one tree without altering the checkout with
`python3 tools/source.py export opu-fp8 "$out/opu"`. When updating upstreams,
review the gitlinks, compatibility pins and input hashes together.

## Profile from Merlin

With the builds in the target guides and Merlin's profiling command on PATH, run

```sh
merlin oot profile --target vortex --engine simx --build "$out/vortex/build" --case sgemm2
merlin oot profile --target vta --engine fsim --build "$out/vta" --case blocked_dense
targets/rvv/sims/mca.sh "$out/fp32/vec-sgemm.S" --assembly > "$out/inner.s"
merlin oot profile --target rvv --engine llvm-mca --input "$out/inner.s"
```

For the same cases on RTL use `--engine rtlsim` or `--engine tsim`.
Select `--engine lpn` for VTA estimates. Omit `--case` for all seven cases
on each design. LLVM MCA reads assembly directly. Profiles are advisory.

`tools/compare.py` reads either standalone JSON Lines or Merlin profile reports.
It pairs cases by name and size, checks kernel hashes or timing trace hashes
and reports signed error as a percentage of RTL cycles. It rejects missing,
duplicate or unchecked cases and mixed simulator builds.
