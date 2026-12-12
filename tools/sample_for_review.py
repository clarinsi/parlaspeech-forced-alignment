#!/usr/bin/env python3
"""Sample aligned TGs for Praat review across quality + content buckets.

Buckets (one copy per bucket a key lands in):
  best       — top log-likelihood (easy wins; sanity-check that good looks good)
  worst      — bottom log-likelihood (where we expect mis-alignments)
  numeral    — any segment containing a numeral token
  acronym    — any acronym
  abbrev     — any abbreviation
  symbol     — any symbol (%, &, ...)
  fp         — any filled pause
  annotation — any [[annotation span]]

Output layout (flat, so Praat's "Read from file..." → Ctrl-A opens them all):
  <out>/<bucket>__<key>.TextGrid
  <out>/<bucket>__<key>.wav
  <out>/manifest.csv
  <out>.tar.gz   (if --tarball)

Usage:
  python3 ivan_dev/scripts/sample_for_review.py \\
      --work     ivan_dev/scratch/HR_full \\
      --out      ivan_dev/scratch/review_sample_r1 \\
      --per-bucket 20 \\
      --tarball
"""
import argparse, csv, json, os, random, shutil, subprocess, sys
from pathlib import Path

KIND_BUCKETS = ["numeral", "acronym", "abbrev", "symbol", "fp", "annotation"]
# Columns to probe for the log-likelihood ranking (MFA 3.x analysis CSV
# column names have shifted across versions; try a few).
LL_COL_CANDIDATES = [
    "mean_log_likelihood", "log_likelihood", "log-likelihood",
    "speech_log_likelihood", "mean_speech_log_likelihood",
]


def parse_args():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter,
                                 description=__doc__)
    ap.add_argument("--work", required=True,
                    help="e.g. ivan_dev/scratch/HR_full")
    ap.add_argument("--aligned", default="aligned_r1_all",
                    help="aligned dir name under --work (default: aligned_r1_all)")
    ap.add_argument("--corpus", default="corpus_all",
                    help="corpus dir name under --work (default: corpus_all)")
    ap.add_argument("--out", required=True,
                    help="output dir for the flat sample tree")
    ap.add_argument("--per-bucket", type=int, default=20,
                    help="how many samples per bucket (default: 20)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tarball", action="store_true",
                    help="also create <out>.tar.gz")
    return ap.parse_args()


def load_analysis(aligned_dir):
    """Return dict: key -> row dict (with '_year' added)."""
    metrics = {}
    for csv_path in sorted(Path(aligned_dir).glob("*/alignment_analysis.csv")):
        year = csv_path.parent.name
        with csv_path.open() as f:
            reader = csv.DictReader(f)
            for row in reader:
                raw = None
                for c in ("file", "utterance", "name", "utt_name", "utterance_name"):
                    if c in row and row[c]:
                        raw = row[c]
                        break
                if not raw:
                    continue
                key = os.path.splitext(os.path.basename(raw))[0]
                row["_year"] = year
                metrics[key] = row
    return metrics


def pick_ll_col(metrics):
    if not metrics:
        return None
    sample = next(iter(metrics.values()))
    for c in LL_COL_CANDIDATES:
        if c in sample:
            return c
    for c in sample:
        cl = c.lower()
        if "log" in cl and ("like" in cl or "prob" in cl):
            return c
    return None


def load_tokens(work):
    """Return dict: key -> {speaker, shard, kinds}."""
    path = Path(work) / "meta" / "tokens.jsonl"
    out = {}
    with path.open() as f:
        for line in f:
            e = json.loads(line)
            kinds = {t["kind"] for t in e.get("tokens", [])}
            out[e["key"]] = {
                "speaker": e["speaker"],
                "shard": e["shard"],
                "kinds": kinds,
            }
    return out


def tg_path(aligned_dir, year, speaker, key):
    p = Path(aligned_dir) / year / speaker / f"{key}.TextGrid"
    return p if p.exists() else None


def wav_path(corpus_dir, year, speaker, key):
    p = Path(corpus_dir) / year / speaker / f"{key}.wav"
    # p.exists() follows symlinks; shutil.copy2 also follows by default.
    return p if p.exists() else None


def to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def main():
    a = parse_args()
    random.seed(a.seed)

    work = Path(a.work)
    aligned_dir = work / a.aligned
    corpus_dir = work / a.corpus
    out_dir = Path(a.out)

    print(f"[1/5] loading tokens from {work/'meta/tokens.jsonl'}", file=sys.stderr)
    tokens = load_tokens(work)
    print(f"      {len(tokens):,} entries", file=sys.stderr)

    print(f"[2/5] loading alignment_analysis.csv files from {aligned_dir}", file=sys.stderr)
    metrics = load_analysis(aligned_dir)
    ll_col = pick_ll_col(metrics)
    print(f"      {len(metrics):,} rows across shards; ll column: {ll_col!r}", file=sys.stderr)

    print(f"[3/5] filtering to keys with a TG on disk", file=sys.stderr)
    aligned = {}
    for key, info in tokens.items():
        p = tg_path(aligned_dir, info["shard"], info["speaker"], key)
        if p is not None:
            aligned[key] = info
    print(f"      {len(aligned):,} aligned keys", file=sys.stderr)

    print(f"[4/5] building bucket pools", file=sys.stderr)
    pools = {b: [] for b in ("best", "worst", *KIND_BUCKETS)}
    for key, info in aligned.items():
        for b in KIND_BUCKETS:
            if b in info["kinds"]:
                pools[b].append(key)
    if ll_col:
        scored = []
        for key in aligned:
            row = metrics.get(key)
            if row is None:
                continue
            v = to_float(row.get(ll_col))
            if v is None:
                continue
            scored.append((v, key))
        scored.sort()
        pools["worst"] = [k for _, k in scored[:a.per_bucket]]
        pools["best"] = [k for _, k in scored[-a.per_bucket:]][::-1]
    for b, pool in pools.items():
        print(f"      {b:10s} pool={len(pool):,}", file=sys.stderr)

    picked = []  # list of (bucket, key); same key can appear in multiple buckets
    for b, pool in pools.items():
        if not pool:
            continue
        if b in ("best", "worst"):
            picks = pool[:a.per_bucket]
        else:
            picks = random.sample(pool, min(a.per_bucket, len(pool)))
        for key in picks:
            picked.append((b, key))

    print(f"[5/5] copying {len(picked)} (bucket, key) pairs to {out_dir}", file=sys.stderr)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    copied = skipped = 0
    for bucket, key in picked:
        info = aligned[key]
        year, spk = info["shard"], info["speaker"]
        tg = tg_path(aligned_dir, year, spk, key)
        wav = wav_path(corpus_dir, year, spk, key)
        if not (tg and wav):
            skipped += 1
            continue
        base = f"{bucket}__{key}"
        shutil.copy2(tg, out_dir / f"{base}.TextGrid")
        shutil.copy2(wav, out_dir / f"{base}.wav")
        row = {
            "bucket": bucket,
            "key": key,
            "year": year,
            "speaker": spk,
            "kinds": ",".join(sorted(info["kinds"])),
            "log_likelihood": "",
        }
        if ll_col and key in metrics:
            row["log_likelihood"] = metrics[key].get(ll_col, "")
        manifest.append(row)
        copied += 1

    if manifest:
        with (out_dir / "manifest.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
            w.writeheader()
            w.writerows(manifest)
    print(f"      copied={copied} skipped_missing={skipped}", file=sys.stderr)

    if a.tarball:
        tar_path = Path(str(out_dir) + ".tar.gz")
        print(f"      tarballing to {tar_path}", file=sys.stderr)
        subprocess.run(
            ["tar", "-czf", str(tar_path), "-C", str(out_dir.parent), out_dir.name],
            check=True,
        )
        size_mb = os.path.getsize(tar_path) / 1e6
        print(f"      tar size: {size_mb:.1f} MB", file=sys.stderr)


if __name__ == "__main__":
    main()
