#!/usr/bin/env python3
"""Per-kernel table of an ncu report of the qwen4_moe engine (docs/qwen4_profile.md section 2 / 3). The GB10 has no dram__ counters: DRAM bytes are
the L2 fills from memory (lts__d_sectors_fill_sysmem x 32 B, caches flushed before every kernel, so these are the cold unique bytes of the kernel) and the
memory writes (lts__t_sectors_aperture_sysmem_op_write x 32 B). GB/s = (fill + write) bytes / gpu__time_duration; "% B" is against B = 238.4 GB/s.
Columns: duration, read MB, write MB, GB/s, % of B, L2 hit rate (lts__t_sector_hit_rate, within the kernel), achieved occupancy (sm__warps_active % of peak),
theoretical occupancy, grid x block, regs, top-3 warp stall reasons (smsp__average_warps_issue_stalled_*_per_issue_active).
usage: prof_ncu_report.py REP [REP ...] [--json OUT] [--ids a:b] [--bytes-ref NAME=MB ...]"""
import argparse
import csv
import io
import json
import re
import subprocess
import sys

NCU = "/usr/local/cuda-13.0/bin/ncu"
B = 238.4


def num(x):
    try:
        return float(x.replace(",", ""))
    except Exception:  # noqa: BLE001
        return None


def load(rep):
    out = subprocess.run([NCU, "--import", rep, "--page", "raw", "--csv"], capture_output=True, text=True).stdout
    rows = list(csv.reader(io.StringIO(out)))
    hdr, units, data = rows[0], rows[1], rows[2:]
    res = []
    for r in data:
        d = dict(zip(hdr, r))
        d["_units"] = dict(zip(hdr, units))
        res.append(d)
    return res


def short(n):
    n = re.sub(r"^void ", "", n).replace("unnamed>::", "").replace("q4m::<", "")
    m = re.match(r"([A-Za-z0-9_]+)(<[^(]*>)?\(", n)
    return (m.group(1) + (m.group(2) or "")) if m else n[:50]


def summarise(d):
    dur = num(d.get("gpu__time_duration.sum", "")) or 0.0
    u = d["_units"].get("gpu__time_duration.sum", "us")
    dur_us = dur * {"ms": 1e3, "us": 1.0, "usecond": 1.0, "ns": 1e-3, "nsecond": 1e-3, "msecond": 1e3}.get(u, 1.0)
    fill = (num(d.get("lts__d_sectors_fill_sysmem.sum", "")) or 0.0) * 32
    wr = (num(d.get("lts__t_sectors_aperture_sysmem_op_write.sum", "")) or 0.0) * 32
    texrd = (num(d.get("lts__t_sectors_srcunit_tex_op_read.sum", "")) or 0.0) * 32
    st = {}
    for k, v in d.items():
        m = re.match(r"smsp__average_warps_issue_stalled_(\w+)_per_issue_active\.ratio", k)
        if m and num(v) is not None:
            st[m.group(1)] = num(v)
    tot = sum(st.values()) or 1.0
    top = sorted(st.items(), key=lambda kv: -kv[1])[:3]
    return dict(name=short(d["Kernel Name"]), grid=d.get("launch__grid_size", ""), block=d.get("launch__block_size", ""), regs=d.get("launch__registers_per_thread", ""),
                dur_us=dur_us, rd_mb=fill / 1e6, wr_mb=wr / 1e6, tex_rd_mb=texrd / 1e6, gbs=(fill + wr) / 1e3 / dur_us if dur_us else 0.0, gbs_rd=fill / 1e3 / dur_us if dur_us else 0.0,
                hit=num(d.get("lts__t_sector_hit_rate.pct", "")), occ=num(d.get("sm__warps_active.avg.pct_of_peak_sustained_active", "")),
                occ_theo=num(d.get("sm__maximum_warps_per_active_cycle_pct", "")), waves=num(d.get("launch__waves_per_multiprocessor", "")),
                lts_thr=num(d.get("lts__throughput.avg.pct_of_peak_sustained_elapsed", "")),
                stalls=[(k, round(100 * v / tot)) for k, v in top])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reps", nargs="+")
    ap.add_argument("--json", default="")
    ap.add_argument("--min-us", type=float, default=0.0)
    a = ap.parse_args()
    allrows = []
    for rep in a.reps:
        rows = [summarise(d) for d in load(rep)]
        for i, r in enumerate(rows):
            r["i"], r["rep"] = i, rep.split("/")[-1]
        allrows += rows
        print(f"== {rep}: {len(rows)} kernels")
        print(f"{'#':>3s} {'kernel':34s} {'grid x blk':>12s} {'reg':>4s} {'us':>8s} {'rdMB':>7s} {'wrMB':>6s} {'GB/s':>6s} {'%B':>5s} {'L2hit':>5s} {'occ%':>5s}/{'max':<4s} {'waves':>5s}  stalls")
        for r in rows:
            if r["dur_us"] < a.min_us:
                continue
            print(f"{r['i']:3d} {r['name'][:34]:34s} {r['grid']+'x'+r['block']:>12s} {r['regs']:>4s} {r['dur_us']:8.1f} {r['rd_mb']:7.2f} {r['wr_mb']:6.2f} {r['gbs']:6.0f} {100 * r['gbs'] / B:5.0f} "
                  f"{(r['hit'] if r['hit'] is not None else -1):5.0f} {(r['occ'] if r['occ'] is not None else -1):5.1f}/{(r['occ_theo'] if r['occ_theo'] is not None else -1):<4.0f} "
                  f"{(r['waves'] if r['waves'] is not None else -1):5.2f}  " + " ".join(f"{k}:{v}" for k, v in r["stalls"]))
    if a.json:
        json.dump(allrows, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
