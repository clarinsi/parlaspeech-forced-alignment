#!/usr/bin/env python3
"""Aggregate stats over `tools/scan_v3v4.py` output (v3v4_map.jsonl).

Reports:
- match_status counts
- per-utterance: with/without r1 comparison, with/without r2 comparison
- MAE distribution (p50, p90, p95, p99, mean, max) for r1 and r2
- r1 vs r2 head-to-head: wins, ties, losses, mean Δ
- MAE by text-length bucket (n_v3_words)
- gap diagnosis: for utterances with no r2_vs_v3, why?

One-off, stdlib-only, runs in seconds on ~1M-line maps.
"""
import argparse
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path


def pct(sorted_data, p):
    if not sorted_data:
        return float("nan")
    n = len(sorted_data)
    idx = (p / 100) * (n - 1)
    lo, hi = int(idx), min(int(idx) + 1, n - 1)
    return sorted_data[lo] + (sorted_data[hi] - sorted_data[lo]) * (idx - lo)


def summarize(label, values):
    if not values:
        print(f"  {label:20s}  n=0")
        return
    s = sorted(values)
    print(f"  {label:20s}  n={len(s):,}  "
          f"mean={statistics.mean(s)*1000:6.1f}ms  "
          f"p50={pct(s,50)*1000:6.1f}ms  "
          f"p90={pct(s,90)*1000:6.1f}ms  "
          f"p95={pct(s,95)*1000:6.1f}ms  "
          f"p99={pct(s,99)*1000:6.1f}ms  "
          f"max={s[-1]*1000:7.1f}ms")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", required=True, type=Path,
                    help="path to v3v4_map.jsonl")
    ap.add_argument("--out", type=Path, default=None,
                    help="also write a plain-text summary here (default: stdout only)")
    a = ap.parse_args()
    t0 = time.monotonic()
    print(f"[start] {time.strftime('%Y-%m-%d %H:%M:%S')}")

    status_ctr = Counter()
    r1_s, r1_e = [], []
    r2_s, r2_e = [], []
    r1_only, r2_only, both_cmp = 0, 0, 0
    by_len = defaultdict(lambda: {"r1": [], "r2": []})
    n_total = 0
    n_v4_no_v3 = 0
    n_no_r2_tg = 0          # matched but no r2 comparison block
    r2_wins = r1_wins = ties = 0
    deltas = []             # r1_mae - r2_mae (positive = r2 wins)

    with a.map.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            n_total += 1
            status_ctr[r.get("match_status", "unknown")] += 1
            if not r.get("v3_id"):
                n_v4_no_v3 += 1
                continue
            r1 = r.get("r1_vs_v3")
            r2 = r.get("r2_vs_v3")
            if not r2:
                n_no_r2_tg += 1
            if r1:
                r1_s.append(r1["mae_start_s"])
                r1_e.append(r1["mae_end_s"])
            if r2:
                r2_s.append(r2["mae_start_s"])
                r2_e.append(r2["mae_end_s"])
            if r1 and r2:
                both_cmp += 1
                d = r1["mae_start_s"] - r2["mae_start_s"]
                deltas.append(d)
                if d > 1e-6:
                    r2_wins += 1
                elif d < -1e-6:
                    r1_wins += 1
                else:
                    ties += 1
                # length bucket (by v3 word count)
                n = r2.get("n_v3_words", 0)
                if n <= 5:
                    bucket = "1-5"
                elif n <= 15:
                    bucket = "6-15"
                elif n <= 40:
                    bucket = "16-40"
                elif n <= 100:
                    bucket = "41-100"
                else:
                    bucket = "100+"
                by_len[bucket]["r1"].append(r1["mae_start_s"])
                by_len[bucket]["r2"].append(r2["mae_start_s"])
            elif r1:
                r1_only += 1
            elif r2:
                r2_only += 1

    lines = []

    def out(s=""):
        print(s)
        lines.append(s)

    out()
    out(f"== scan_v3v4_stats · {a.map}")
    out(f"total v4 entries              : {n_total:,}")
    out()
    out("match_status breakdown:")
    for k, v in status_ctr.most_common():
        out(f"  {k:25s}  {v:>10,}  ({100*v/n_total:.2f}%)")
    out()
    out(f"v4 with no v3 counterpart     : {n_v4_no_v3:,}")
    out(f"v4 matched but no r2 compare  : {n_no_r2_tg:,}")
    out(f"  (reasons: v3 words_align missing, or all words mismatched post-prefix-strip)")
    out()
    out("boundary MAE distribution (ms) — start-time error:")
    summarize("r1 vs v3 start", r1_s)
    summarize("r2 vs v3 start", r2_s)
    out()
    out("boundary MAE distribution (ms) — end-time error:")
    summarize("r1 vs v3 end", r1_e)
    summarize("r2 vs v3 end", r2_e)
    out()
    out(f"head-to-head r1 vs r2 (both comparable, n={both_cmp:,}):")
    if both_cmp:
        out(f"  r2 wins  (r2 closer to v3) : {r2_wins:>10,}  ({100*r2_wins/both_cmp:.1f}%)")
        out(f"  r1 wins                    : {r1_wins:>10,}  ({100*r1_wins/both_cmp:.1f}%)")
        out(f"  ties                       : {ties:>10,}  ({100*ties/both_cmp:.1f}%)")
        out(f"  mean Δ (r1 - r2)           : {statistics.mean(deltas)*1000:+.2f}ms  "
            f"(positive = r2 closer to v3)")
        out(f"  median Δ                   : {statistics.median(deltas)*1000:+.2f}ms")
    out()
    out("MAE by utterance length (r1_start / r2_start, ms):")
    out(f"  {'bucket':10s}  {'n':>10s}   {'r1 p50':>7s}  {'r2 p50':>7s}   "
        f"{'r1 p90':>7s}  {'r2 p90':>7s}")
    for bucket in ("1-5", "6-15", "16-40", "41-100", "100+"):
        d = by_len.get(bucket)
        if not d or not d["r2"]:
            continue
        r1s = sorted(d["r1"])
        r2s = sorted(d["r2"])
        out(f"  {bucket:10s}  {len(r2s):>10,}   "
            f"{pct(r1s,50)*1000:>6.1f}   {pct(r2s,50)*1000:>6.1f}    "
            f"{pct(r1s,90)*1000:>6.1f}   {pct(r2s,90)*1000:>6.1f}")
    out()
    out(f"[done] elapsed={time.monotonic()-t0:.0f}s")

    if a.out:
        a.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[wrote] {a.out}")


if __name__ == "__main__":
    main()
