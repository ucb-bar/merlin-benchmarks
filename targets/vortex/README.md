# Vortex

From the [repository root](../../README.md), set up the output directory and toolchain, then run `python3 tools/source.py init vortex`.

```sh
targets/vortex/sims/build_simx.sh "$out/vortex" --sdk
targets/vortex/run/run_warp.sh "$out/vortex/build"
targets/vortex/run/run_upstream.py "$out/vortex/build" > "$out/simx.jsonl"

# Add RTL timing to the same SDK build.
targets/vortex/sims/build_rtlsim.sh "$out/vortex/build"
targets/vortex/run/run_rtlsim.py "$out/vortex/build" > "$out/rtlsim.jsonl"
python3 tools/compare.py "$out/simx.jsonl" "$out/rtlsim.jsonl"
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
