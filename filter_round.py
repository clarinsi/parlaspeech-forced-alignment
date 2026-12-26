#!/usr/bin/env python3
"""Drop the worst-aligned training segments after round 1 and build corpus_train2.

Usage:
  python3 filter_round.py --work work/HR --analysis work/HR/aligned_r1/alignment_analysis.csv \
      [--drop-ll 0.05] [--drop-dev 0.05] [--workers 16]

Reads MFA's alignment_analysis.csv (written by `mfa align`), drops the lowest
`drop-ll` share by speech log-likelihood and the highest `drop-dev` share by
phone-duration deviation, then symlinks the kept segments into corpus_train2/.
Column names are detected loosely, since they differ slightly between MFA versions.

Perf note: previous version did one `glob.glob` per kept utterance (~1 M filesystem
scans on SI, 5.6 h wall-time, single-core). This version builds a single
`os.scandir` index of corpus_train once then threads the symlink creation.
"""
import argparse
import csv
import os
import time
from concurrent.futures import ThreadPoolExecutor


def pick(cols, *cands):
    for c in cands:
        for col in cols:
            if col.lower() == c:
                return col
    for c in cands:
        for col in cols:
            if c in col.lower():
                return col
    raise SystemExit(f"none of {cands} in columns {cols}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--analysis", required=True)
    ap.add_argument("--drop-ll", type=float, default=0.05)
    ap.add_argument("--drop-dev", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=16,
                    help="symlink worker threads (I/O bound; default 16)")
    a = ap.parse_args()
    t0 = time.monotonic()
    print(f"[start] {time.strftime('%Y-%m-%d %H:%M:%S')}")

    print(f"[1/4] read alignment_analysis.csv: {a.analysis}")
    rows = list(csv.DictReader(open(a.analysis, encoding="utf-8")))
    cols = list(rows[0].keys())
    cfile = pick(cols, "file", "utterance", "name")
    cll = pick(cols, "speech_log_likelihood", "log_likelihood")
    cdev = pick(cols, "phone_duration_deviation", "duration_deviation")
    print(f"       {len(rows):,} rows  elapsed={time.monotonic()-t0:.0f}s")

    def num(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return float("nan")

    print("[2/4] rank by LL + duration-deviation, mark drops")
    recs = [(os.path.splitext(os.path.basename(r[cfile]))[0],
             num(r[cll]), num(r[cdev])) for r in rows]
    ok = [r for r in recs if r[1] == r[1] and r[2] == r[2]]
    bad = {r[0] for r in recs if not (r[1] == r[1] and r[2] == r[2])}
    by_ll = sorted(ok, key=lambda r: r[1])
    by_dev = sorted(ok, key=lambda r: -r[2])
    bad |= {r[0] for r in by_ll[:int(len(ok) * a.drop_ll)]}
    bad |= {r[0] for r in by_dev[:int(len(ok) * a.drop_dev)]}

    train = [l.strip() for l in open(f"{a.work}/meta/train.list")]
    aligned = {r[0] for r in recs}
    bad |= set(train) - aligned              # segments MFA failed to align
    keep = [k for k in train if k not in bad]
    print(f"       train={len(train):,}  aligned={len(aligned & set(train)):,}  "
          f"dropped={len(bad):,}  keep={len(keep):,}  "
          f"elapsed={time.monotonic()-t0:.0f}s")

    print("[3/4] index corpus_train files (single scandir pass)")
    src_root = f"{a.work}/corpus_train"
    file_index = {}
    for spk_entry in os.scandir(src_root):
        if not spk_entry.is_dir():
            continue
        spk = spk_entry.name
        for f_entry in os.scandir(spk_entry.path):
            stem, _ = os.path.splitext(f_entry.name)
            file_index.setdefault(stem, []).append((f_entry.path, spk))
    total_files = sum(len(v) for v in file_index.values())
    print(f"       indexed {total_files:,} files across {len(file_index):,} utts  "
          f"elapsed={time.monotonic()-t0:.0f}s")

    # Pre-create destination speaker dirs so the threaded symlink loop
    # doesn't race on makedirs.
    dst_root = f"{a.work}/corpus_train2"
    speakers_needed = set()
    for k in keep:
        for _, spk in file_index.get(k, ()):
            speakers_needed.add(spk)
    for spk in speakers_needed:
        os.makedirs(f"{dst_root}/{spk}", exist_ok=True)

    print(f"[4/4] symlink {len(keep):,} segments → corpus_train2/  "
          f"(workers={a.workers}, {len(speakers_needed):,} speaker dirs)")

    def _symlink_one(k):
        paths = file_index.get(k)
        if not paths:
            return 0
        for p, spk in paths:
            dst = f"{dst_root}/{spk}/{os.path.basename(p)}"
            if not os.path.lexists(dst):
                os.symlink(os.path.realpath(p), dst)
        return 1

    n = 0
    report_every = max(1, len(keep) // 20)
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for i, res in enumerate(ex.map(_symlink_one, keep), start=1):
            n += res
            if i % report_every == 0:
                pct = 100 * i / len(keep)
                print(f"       ... {i:,}/{len(keep):,} ({pct:.0f}%)  "
                      f"elapsed={time.monotonic()-t0:.0f}s", flush=True)

    open(f"{a.work}/meta/train_round2.list", "w").write("\n".join(keep) + "\n")
    open(f"{a.work}/meta/dropped_round1.list", "w").write("\n".join(sorted(bad)) + "\n")
    print(f"[done] train {len(train)}  aligned {len(aligned & set(train))}  "
          f"dropped {len(bad)}  kept {n}  elapsed={time.monotonic()-t0:.0f}s")


if __name__ == "__main__":
    main()
