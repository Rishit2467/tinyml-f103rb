#!/usr/bin/env python3
"""
bench.py -- stream the held-out set to the board and collect per-inference
cycle counts, then report accuracy and latency.

    pip install pyserial
    python3 bench.py --port /dev/ttyACM0

On Linux the Nucleo's ST-LINK virtual COM port is usually /dev/ttyACM0. If you
get a permission error, add yourself to the dialout group:
    sudo usermod -aG dialout $USER     (then log out and back in)

You can also point this at the host build, to debug the tooling without the
board attached:
    python3 bench.py --exec ./bench_host
"""

import argparse
import statistics
import subprocess
import sys


def load_eval(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            vals = [int(v) for v in line.split(",")]
            rows.append((vals[:-1], vals[-1]))
    return rows


class SerialLink:
    def __init__(self, port, baud, timeout):
        import serial                      # imported late so --exec works without it
        self.s = serial.Serial(port, baud, timeout=timeout)

    def write(self, b):
        self.s.write(b)
        self.s.flush()

    def readline(self):
        return self.s.readline().decode("ascii", "replace").strip()

    def drain(self):
        self.s.reset_input_buffer()

    def close(self):
        self.s.close()


class ExecLink:
    """Drive the host build over a pipe, for testing bench.py itself."""

    def __init__(self, cmd):
        self.p = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, shell=False
        )

    def write(self, b):
        self.p.stdin.write(b)
        self.p.stdin.flush()

    def readline(self):
        line = self.p.stdout.readline()
        return line.decode("ascii", "replace").strip()

    def drain(self):
        pass

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=2)
        except Exception:
            self.p.kill()


def parse_kv(line):
    out = {}
    for tok in line.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            try:
                out[k] = int(v)
            except ValueError:
                out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", help="serial device, e.g. /dev/ttyACM0")
    ap.add_argument("--exec", dest="execcmd",
                    help="run a local binary instead of a serial port")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--eval", default="eval_set.csv")
    ap.add_argument("--limit", type=int, default=0,
                    help="only send the first N samples (0 = all)")
    ap.add_argument("--timeout", type=float, default=3.0)
    ap.add_argument("--json", dest="jsonpath",
                    help="also write the results to this file as JSON, for "
                         "sweep.py or your own plotting")
    args = ap.parse_args()

    if not args.port and not args.execcmd:
        ap.error("give either --port or --exec")

    rows = load_eval(args.eval)
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        print(f"no samples in {args.eval}", file=sys.stderr)
        return 1

    link = (ExecLink([args.execcmd]) if args.execcmd
            else SerialLink(args.port, args.baud, args.timeout))

    # The board prints a banner and a self-test line on boot, so whatever we
    # read first is not necessarily the answer to what we just asked. Every
    # reply is matched by its prefix and unrelated lines are skipped.
    def ask(cmd, prefix, max_lines=12, echo=True):
        link.write(cmd)
        for _ in range(max_lines):
            line = link.readline()
            if not line:
                return None
            if echo:
                print(" ", line)
            if line.startswith(prefix):
                return line
        return None

    info = {}
    try:
        link.drain()

        line = ask(b"B", "BANNER")
        if line:
            info = parse_kv(line)
            if info.get("exact") == 0 and not args.execcmd:
                print("\n  NOTE: the board fell back to a coarse timer -- the "
                      "cycle counter did not\n  start. Accuracy below is still "
                      "valid; latency is ~72x coarser.\n", file=sys.stderr)

        line = ask(b"T", "SELFTEST")
        if line:
            st = parse_kv(line)
            if st.get("ok") != st.get("total"):
                print("\n  SELF-TEST FAILED -- the board's arithmetic does not "
                      "match the host.\n  Fix that before trusting any accuracy "
                      "number below.\n", file=sys.stderr)

        clk = info.get("clk", 72_000_000)

        print(f"\nstreaming {len(rows)} samples ...")
        correct, cycles, bad = 0, [], 0

        for n, (x, y) in enumerate(rows, 1):
            line = ask(b"I" + bytes(v & 0x7F for v in x), "P ", echo=False)
            parts = line.split() if line else []
            if len(parts) != 4 or parts[2] != "C":
                bad += 1
                if bad <= 3:
                    print(f"  malformed reply at sample {n}: {line!r}",
                          file=sys.stderr)
                continue
            pred, cyc = int(parts[1]), int(parts[3])
            if pred == y:
                correct += 1
            cycles.append(cyc)
            if n % 50 == 0:
                print(f"  {n}/{len(rows)}")
    finally:
        link.close()

    if not cycles:
        print("no valid replies -- check the port and baud rate",
              file=sys.stderr)
        return 1

    n = len(cycles)
    acc = 100.0 * correct / n
    us = lambda c: c * 1e6 / clk

    print("\n" + "=" * 52)
    print(f"samples evaluated : {n}" + (f"  ({bad} malformed)" if bad else ""))
    print(f"accuracy          : {acc:.2f}%  ({correct}/{n})")
    print(f"core clock        : {clk/1e6:.0f} MHz")
    print(f"latency  min      : {min(cycles):7d} cyc  {us(min(cycles)):8.1f} us")
    print(f"         median   : {int(statistics.median(cycles)):7d} cyc  "
          f"{us(statistics.median(cycles)):8.1f} us")
    print(f"         max      : {max(cycles):7d} cyc  {us(max(cycles)):8.1f} us")
    if info.get("macs"):
        print(f"cycles per MAC    : {statistics.median(cycles)/info['macs']:.2f}")
    print(f"throughput        : {clk/statistics.median(cycles):.0f} inferences/s")
    print("=" * 52)

    if args.jsonpath:
        import json
        with open(args.jsonpath, "w") as f:
            json.dump({
                "samples":      n,
                "correct":      correct,
                "accuracy_pct": acc,
                "clock_hz":     clk,
                "cyc_min":      min(cycles),
                "cyc_median":   int(statistics.median(cycles)),
                "cyc_max":      max(cycles),
                "us_median":    us(statistics.median(cycles)),
                "macs":         info.get("macs"),
                "hidden":       info.get("hid"),
                "model_ram_b":  info.get("ram"),
                "weights_in_ram": info.get("wram"),
                "timing_exact": info.get("exact"),
                "malformed":    bad,
            }, f, indent=2)
        print(f"wrote {args.jsonpath}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
