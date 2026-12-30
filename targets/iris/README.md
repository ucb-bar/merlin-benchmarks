# Iris timing

From the [repository root](../../README.md), set up the output directory and toolchain, then run `python3 tools/source.py init iris`.

```sh
targets/iris/sims/build.sh "$out/iris"                  # C++17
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
