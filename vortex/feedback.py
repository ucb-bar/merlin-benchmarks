"""Read diagnostics for one launch on the pinned single-core Vortex model."""

import re


def counters(output):
    # Only the global summary, plus the one core's shared-memory report.
    def fields(pattern):
        (values,) = re.findall("^PERF: " + pattern, output, re.MULTILINE)
        return tuple(float(v) if "." in v else int(v) for v in values)

    idle, active, lanes = fields(
        r"scheduler: idle=(\d+)%, occupancy=[\d.]+ \((\d+)%\), simt_util=[\d.]+ \((\d+)%\)"
    )
    fetch, ibuf, scoreboard, operands = fields(
        r"stalls: fetch=(\d+)%, ibuf=(\d+)%, scrb=(\d+)%, opds=(\d+)%"
    )
    branches, divergent = fields(r"branches: total=(\d+), divergent=(\d+)")
    latency, loads, stores = fields(
        r"memory: ifetches=.*load_lat=(\d+\.\d+), loads=(\d+), stores=(\d+)"
    )
    dcache, miss_r, miss_w = fields(r"core0: dcache: reqs=(\d+), miss_r=(\d+) .*miss_w=(\d+) ")
    local, conflicts = fields(r"core0: lmem: reqs=(\d+), bank_stalls=(\d+)")
    requests, reads, writes = fields(r"memory: reqs=(\d+) \(r=(\d+), w=(\d+)\)")
    if reads + writes != requests:
        raise ValueError("Inconsistent Vortex counters")
    return {
        "scheduler_idle_pct": idle,
        "warp_occupancy_pct": active,
        "issued_lane_utilization_pct": lanes,
        "stalls_pct": {
            "fetch": fetch,
            "ibuf": ibuf,
            "scoreboard": scoreboard,
            "operands": operands,
        },
        "alu_branches": branches,
        "divergent_splits": divergent,
        "mean_load_cycles": latency,
        "lane_loads": loads,
        "lane_stores": stores,
        "dcache_requests": dcache,
        "dcache_read_misses": miss_r,
        "dcache_write_misses": miss_w,
        "local_requests": local,
        "local_bank_stalls": conflicts,
        "memory_read_requests": reads,
        "memory_write_requests": writes,
    }


def profile_data(profile, dump, instructions, busy):
    (trace,) = profile.glob("pcprof.*.txt")
    header, *rows = trace.read_text().splitlines()
    tag, launch, cycles, entries, _timestamp = header.split()
    if (tag, launch) != ("L", "0") or int(entries) != len(rows) or not 0 < busy <= int(cycles):
        raise ValueError("Expected one complete SimX launch")

    # The linked address alone is ambiguous: every kernel uses the same base.
    assembly = {}
    symbol = None
    for line in dump.read_text().splitlines():
        if match := re.fullmatch(r"[\da-f]+ <(.+)>:", line):
            symbol = match[1]
        elif match := re.fullmatch(r"([\da-f]+):\s+([\da-f]+)\s+(.+)", line):
            assembly[int(match[1], 16)] = (
                int(match[2], 16),
                symbol,
                match[3].expandtabs(1),
            )

    sites = {}
    for row in rows:
        addr, word, count, threads, residence = row.split()
        pc = int(addr, 16)
        if pc in sites or pc not in assembly or assembly[pc][0] != int(word, 16):
            raise ValueError(f"Duplicate PC or mismatch against kernel.dump at 0x{addr}")
        if int(count) < 1 or min(int(threads), int(residence)) < 0:
            raise ValueError(f"Invalid commit counters at 0x{addr}")
        sites[pc] = {
            "pc": "0x" + addr,
            "word": "0x" + word,
            "symbol": assembly[pc][1],
            "assembly": assembly[pc][2],
            "commits": int(count),
            "thread_passes": int(threads),
            "warp_residence_cycles": int(residence),
        }
    if not sites or sum(site["commits"] for site in sites.values()) != instructions:
        raise ValueError("PC profile and retired instruction count disagree")
    # Overlapping warps can each charge the same cycle. These are commit
    # intervals, not the instruction's latency or a partition of busy cycles.
    ranked = sorted(sites, key=lambda pc: (-sites[pc]["warp_residence_cycles"], pc))
    return {
        "launch_cycles": int(cycles),
        "executed_pcs": len(sites),
        "hotspots": [sites[pc] for pc in ranked[:3]],
    }


def rtl_profile(output, instructions, busy):
    # sw/runtime/rtlsim/vortex.cpp samples the device clock around processor_.run()
    # and then reads core 0's cumulative MCYCLE and MINSTRET. One launch only.
    (line,) = [line for line in output.splitlines() if line.startswith("[VXCMD]")]
    match = re.fullmatch(
        r"\[VXCMD\] launch=0 start=(\d+) end=(\d+) dur=(\d+) gap=\d+ mcycle=(\d+) minstret=(\d+)",
        line,
    )
    if not match:
        raise ValueError("Expected one RTLsim launch starting at index zero")
    start, end, duration, mcycle, minstret = map(int, match.groups())
    if (
        end - start != duration
        or not 0 < busy <= duration
        or mcycle != busy
        or instructions <= 0
        or minstret != instructions
    ):
        raise ValueError("RTLsim launch and PERF counters disagree")
    return {"launch_cycles": duration}
