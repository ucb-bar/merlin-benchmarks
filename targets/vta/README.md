# VTA

From the [repository root](../../README.md), set up the output directory and toolchain, then run `python3 tools/source.py init vta`.

```sh
targets/vta/sims/build_vta.sh "$out/vta"              # uv, Python 3.10, Ninja
targets/vta/run/profile "$out/vta" > "$out/fsim.jsonl"

# Add either or both timing models to that build. Use CMake 3.19 or newer.
targets/vta/sims/build_lpn.sh "$out/vta"
targets/vta/run/run_lpn.py "$out/vta" > "$out/lpn.jsonl"
targets/vta/sims/build_tsim.sh "$out/vta"             # tested with JDK 20 and Verilator 5.022
targets/vta/run/tsim "$out/vta" > "$out/tsim.jsonl"
python3 tools/compare.py "$out/lpn.jsonl" "$out/tsim.jsonl"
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
The [host patch](sims/tsim-driver.patch) adapts TVM and Verilator, records
the device cycle register and joins the worker on exit. The RTL stays
unchanged. On blocked dense we observed 137,206 estimated cycles and
137,773 RTL cycles. On ResNet-18 C4 the estimate was 12.24% low.
