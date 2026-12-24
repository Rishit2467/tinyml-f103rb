#!/usr/bin/env python3
"""
sweep.py -- run the full accuracy/size/latency sweep across model widths.

For each width it:
    1. retrains and re-quantises      (train_export.py --hidden W --pio)
    2. builds, recording flash/RAM    (pio run)
    3. flashes the board              (pio run -t upload)
    4. evaluates on-device            (bench.py --port ... --json ...)

and writes sweep_results.csv plus a summary table.

    python sweep.py --port COM5
    python sweep.py --port COM5 --widths 8 32

The board must stay connected throughout. Takes a few minutes -- most of it
is PlatformIO rebuilding, not the measurement.

Note the sweep leaves the LAST width flashed and its headers generated. If you
want a specific width afterwards, rerun train_export.py and pio run -t upload
for it.
"""

import argparse
import csv
import json
import os
import re
import subprocess
import sys

RE_FLASH = re.compile(r"Flash:.*?used\s+(\d+)\s+bytes")
RE_RAM   = re.compile(r"RAM:.*?used\s+(\d+)\s+bytes")


def run(cmd, capture=True):
    """Run a command, echoing what it is. Raises on failure."""
    print(f"    $ {' '.join(cmd)}")
    r = subprocess.run(cmd, capture_output=capture, text=True)
    if r.returncode != 0:
        print(r.stdout or "", file=sys.stderr)
        print(r.stderr or "", file=sys.stderr)
        raise SystemExit(f"command failed with exit code {r.returncode}")
    return r.stdout or ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True, help="serial port, e.g. COM5")
    ap.add_argument("--widths", type=int, nargs="+", default=[8, 16, 32, 64])
    ap.add_argument("--out", default="sweep_results.csv")
    ap.add_argument("--python", default=sys.executable,
                    help="python interpreter to use for the sub-scripts")
    ap.add_argument("--pio", default="pio", help="path to the pio executable")
    args = ap.parse_args()

    rows = []

    for w in args.widths:
        print(f"\n=== width {w} " + "=" * 40)

        print("  [1/4] train + quantise")
        train = run([args.python, "train_export.py", "--hidden", str(w), "--pio"])
        # train_export prints e.g. "hidden=  32  float=97.33%  int8=95.33% ..."
        m = re.search(r"float=([\d.]+)%\s+int8=([\d.]+)%", train)
        float_pct = float(m.group(1)) if m else None
        int8_pct  = float(m.group(2)) if m else None

        print("  [2/4] build")
        build = run([args.pio, "run"])
        mf = RE_FLASH.search(build)
        mr = RE_RAM.search(build)
        flash_b = int(mf.group(1)) if mf else None
        ram_b   = int(mr.group(1)) if mr else None

        print("  [3/4] upload")
        run([args.pio, "run", "-t", "upload"])

        print("  [4/4] evaluate on device")
        jpath = f".sweep_{w}.json"
        run([args.python, "bench.py", "--port", args.port, "--json", jpath])
        with open(jpath) as f:
            b = json.load(f)
        os.remove(jpath)

        if b.get("timing_exact") != 1:
            print("    WARNING: board reported coarse timing (exact=0); "
                  "latency for this row is unreliable")

        rows.append({
            "hidden":        w,
            "macs":          b.get("macs"),
            "float_acc_pct": float_pct,
            "device_acc_pct": round(b["accuracy_pct"], 2),
            "cyc_median":    b["cyc_median"],
            "us_median":     round(b["us_median"], 1),
            "cyc_per_mac":   round(b["cyc_median"] / b["macs"], 2) if b.get("macs") else None,
            "inferences_s":  round(b["clock_hz"] / b["cyc_median"]),
            "flash_b":       flash_b,
            "ram_b":         ram_b,
            "clock_hz":      b["clock_hz"],
            "weights_in_ram": b.get("weights_in_ram"),
        })
        print(f"    -> {rows[-1]['device_acc_pct']}%  "
              f"{rows[-1]['cyc_median']} cyc  {rows[-1]['us_median']} us")

    with open(args.out, "w", newline="") as f:
        wri = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wri.writeheader()
        wri.writerows(rows)

    print("\n" + "=" * 78)
    print(f"{'width':>6} {'float%':>7} {'device%':>8} {'cycles':>8} "
          f"{'us':>8} {'c/MAC':>7} {'inf/s':>7} {'flashB':>8} {'ramB':>6}")
    print("-" * 78)
    for r in rows:
        print(f"{r['hidden']:>6} {r['float_acc_pct']:>7} {r['device_acc_pct']:>8} "
              f"{r['cyc_median']:>8} {r['us_median']:>8} {r['cyc_per_mac']:>7} "
              f"{r['inferences_s']:>7} {r['flash_b']:>8} {r['ram_b']:>6}")
    print("=" * 78)
    print(f"\nwrote {args.out}")
    print(f"clock: {rows[0]['clock_hz']/1e6:.0f} MHz   "
          f"weights in RAM: {'yes' if rows[0]['weights_in_ram'] else 'no'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
