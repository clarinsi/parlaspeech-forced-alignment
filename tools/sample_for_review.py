#!/usr/bin/env python3
"""Sample aligned TGs for Praat review — one physical copy per key.

Buckets (priority-ordered, higher wins; default order below):
  worst      — lowest utterance-level LL
  annotation — any [[annotation span]]
  symbol     — any symbol token (%, &, ...)
  abbrev     — any abbreviation
  acronym    — any acronym
  numeral    — any numeral
  best       — highest utterance-level LL
  fp         — any filled pause (last because nearly everything has one)

Each bucket has a target (`--per-bucket`, default 20) or an explicit
quota via `--quotas bucket:N,bucket:N`. A key chosen for an earlier bucket
only gets the later bucket's tag appended — it does NOT consume a new slot.

Output:
  <out>/<key>.{wav,TextGrid}      one copy per key
  <out>/manifest.csv              key, year, speaker, tags (csv), ll, dur_dev
  <out>.tar.gz                    if --tarball

Fallback: `--dedup off` restores the old one-file-per-(bucket,key) layout.

Metrics: if `--metrics <path>` is given, the per-utterance log-likelihood and
phone_duration_deviation come from that JSONL. Otherwise the script falls
back to MFA's `alignment_analysis.csv` under <aligned>/<shard>/.

Usage:
  python3 tools/sample_for_review.py \\
      --work ivan_dev/scratch/HR_full --out <out> --per-bucket 20 \\
      --metrics ivan_dev/scratch/HR_full/meta/metrics.jsonl --tarball
"""
import argparse
import csv
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

KIND_BUCKETS = ["numeral", "acronym", "abbrev", "symbol", "fp", "annotation"]
DEFAULT_PRIORITY = ["worst", "annotation", "symbol", "abbrev",
                    "acronym", "numeral", "best", "fp"]
LL_COL_CANDIDATES = [
    "mean_log_likelihood", "log_likelihood", "log-likelihood",
    "speech_log_likelihood", "mean_speech_log_likelihood",
]


def parse_args():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter,
                                 description=__doc__)
    ap.add_argument("--work", required=True)
    ap.add_argument("--aligned", default="aligned_r1_all")
    ap.add_argument("--corpus", default="corpus_all")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-bucket", type=int, default=20)
    ap.add_argument("--priority", default=",".join(DEFAULT_PRIORITY),
                    help="comma-sep bucket order, highest priority first")
    ap.add_argument("--quotas", default="",
                    help="bucket:N,bucket:N,... overrides --per-bucket per bucket")
    ap.add_argument("--metrics", default="",
                    help="path to meta/metrics.jsonl (preferred over CSV fallback)")
    ap.add_argument("--dedup", choices=("on", "off"), default="on",
                    help="off = old one-file-per-(bucket,key) layout")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tarball", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args()


def load_tokens(work):
    out = {}
    with (Path(work) / "meta" / "tokens.jsonl").open() as f:
        for line in f:
            e = json.loads(line)
            kinds = {t["kind"] for t in e.get("tokens", [])}
            out[e["key"]] = {"speaker": e["speaker"], "shard": e["shard"], "kinds": kinds}
    return out


def load_metrics_jsonl(path):
    """key -> {ll, dur_dev}."""
    out = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            u = r.get("utterance", {}) or {}
            ll = u.get("speech_log_likelihood")
            if ll is None:
                ll = u.get("alignment_log_likelihood")
            out[r["key"]] = {"ll": ll, "dur_dev": u.get("phone_duration_deviation")}
    return out


def load_analysis_csv(aligned_dir):
    """key -> csv row dict (as str), plus guessed ll column name.

    Handles both <aligned>/alignment_analysis.csv (single-shot layout) and
    <aligned>/<shard>/alignment_analysis.csv (legacy per-shard).
    """
    metrics = {}
    paths = []
    top = Path(aligned_dir) / "alignment_analysis.csv"
    if top.is_file():
        paths.append(top)
    paths.extend(sorted(Path(aligned_dir).glob("*/alignment_analysis.csv")))
    for csv_path in paths:
        with csv_path.open() as f:
            reader = csv.DictReader(f)
            for row in reader:
                raw = next((row[c] for c in ("file", "utterance", "name", "utt_name")
                            if c in row and row[c]), None)
                if not raw:
                    continue
                key = os.path.splitext(os.path.basename(raw))[0]
                metrics[key] = row
    ll_col = None
    if metrics:
        sample = next(iter(metrics.values()))
        for c in LL_COL_CANDIDATES:
            if c in sample:
                ll_col = c
                break
        if not ll_col:
            for c in sample:
                cl = c.lower()
                if "log" in cl and ("like" in cl or "prob" in cl):
                    ll_col = c
                    break
    return metrics, ll_col


def to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def build_file_index(root, suffix):
    """key (basename w/o suffix) -> absolute Path. Walks root recursively."""
    out = {}
    root = Path(root)
    if not root.is_dir():
        return out
    for p in root.rglob(f"*{suffix}"):
        out[p.stem] = p
    return out


def tg_path(index, shard, speaker, key):
    return index.get(key)


def wav_path(index, shard, speaker, key):
    return index.get(key)


def parse_quotas(spec, default, buckets):
    out = {b: default for b in buckets}
    if not spec:
        return out
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            sys.exit(f"--quotas: expected bucket:N, got {item!r}")
        b, n = item.split(":", 1)
        b = b.strip()
        if b not in buckets:
            sys.exit(f"--quotas: unknown bucket {b!r}; known: {buckets}")
        out[b] = int(n)
    return out


def main():
    a = parse_args()
    t0 = time.monotonic()
    print(f"[start] {time.strftime('%Y-%m-%d %H:%M:%S')}", file=sys.stderr)
    random.seed(a.seed)
    work = Path(a.work)
    aligned_dir = work / a.aligned
    corpus_dir = work / a.corpus
    out_dir = Path(a.out)

    priority = [b.strip() for b in a.priority.split(",") if b.strip()]
    for b in priority:
        if b not in DEFAULT_PRIORITY:
            sys.exit(f"--priority: unknown bucket {b!r}")
    quotas = parse_quotas(a.quotas, a.per_bucket, priority)

    print(f"[1/5] load tokens", file=sys.stderr)
    tokens = load_tokens(work)

    print(f"[2/5] load metrics", file=sys.stderr)
    utt_metrics = {}  # key -> {ll, dur_dev}
    if a.metrics and Path(a.metrics).is_file():
        src = load_metrics_jsonl(a.metrics)
        utt_metrics = src
        print(f"      from JSONL: {len(utt_metrics):,} rows", file=sys.stderr)
    else:
        if a.metrics:
            print(f"[warn] --metrics {a.metrics} not found; falling back to CSV", file=sys.stderr)
        rows, ll_col = load_analysis_csv(aligned_dir)
        for k, row in rows.items():
            utt_metrics[k] = {
                "ll": to_float(row.get(ll_col)) if ll_col else None,
                "dur_dev": to_float(row.get("phone_duration_deviation")),
            }
        print(f"      from CSV: {len(utt_metrics):,} rows; ll col={ll_col!r}", file=sys.stderr)

    print(f"[3/5] index TGs and wavs", file=sys.stderr)
    tg_index = build_file_index(aligned_dir, ".TextGrid")
    wav_index = build_file_index(corpus_dir, ".wav")
    print(f"      tgs={len(tg_index):,} wavs={len(wav_index):,}", file=sys.stderr)

    aligned = {k: info for k, info in tokens.items() if k in tg_index}
    print(f"      {len(aligned):,} aligned", file=sys.stderr)

    print(f"[4/5] build pools", file=sys.stderr)
    pools = {b: [] for b in priority}
    for key, info in aligned.items():
        for b in KIND_BUCKETS:
            if b in priority and b in info["kinds"]:
                pools[b].append(key)
    if "worst" in priority or "best" in priority:
        scored = [(utt_metrics[k]["ll"], k) for k in aligned
                  if utt_metrics.get(k, {}).get("ll") is not None]
        scored.sort()
        if "worst" in priority:
            pools["worst"] = [k for _, k in scored]
        if "best" in priority:
            pools["best"] = [k for _, k in scored[::-1]]
    for b in priority:
        if b in KIND_BUCKETS:
            random.shuffle(pools[b])
    for b in priority:
        print(f"      {b:10s} pool={len(pools[b]):,} quota={quotas[b]}", file=sys.stderr)

    # priority fill: tags accumulate per key, slots consumed only on first pick.
    tags_by_key = {}      # key -> ordered list of buckets
    pick_order = []       # keys in order first picked
    report = {}           # bucket -> (filled, pool, overlap)
    for b in priority:
        quota = quotas[b]
        pool = pools[b]
        filled = 0
        overlap = 0
        for key in pool:
            if filled >= quota:
                break
            if key in tags_by_key:
                tags_by_key[key].append(b)
                overlap += 1
                continue
            tags_by_key[key] = [b]
            pick_order.append(key)
            filled += 1
        report[b] = (filled, len(pool), overlap)

    print(f"[5/5] copying", file=sys.stderr)
    if a.dry_run:
        print(f"[dry-run] would write {out_dir} with {len(pick_order)} keys", file=sys.stderr)
    else:
        out_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    copied = skipped = 0
    if a.dedup == "on":
        for key in pick_order:
            info = aligned[key]
            tg = tg_path(tg_index, info["shard"], info["speaker"], key)
            wav = wav_path(wav_index, info["shard"], info["speaker"], key)
            if not (tg and wav):
                skipped += 1
                continue
            if not a.dry_run:
                shutil.copy2(tg, out_dir / f"{key}.TextGrid")
                shutil.copy2(wav, out_dir / f"{key}.wav")
            m = utt_metrics.get(key, {})
            manifest.append({
                "key": key,
                "year": info["shard"],
                "speaker": info["speaker"],
                "tags": ",".join(tags_by_key[key]),
                "log_likelihood": "" if m.get("ll") is None else f"{m['ll']:.3f}",
                "duration_deviation": "" if m.get("dur_dev") is None else f"{m['dur_dev']:.3f}",
                "kinds": ",".join(sorted(info["kinds"])),
            })
            copied += 1
    else:
        for b in priority:
            if b not in pools:
                continue
            take = pools[b][:quotas[b]]
            for key in take:
                info = aligned[key]
                tg = tg_path(aligned_dir, info["shard"], info["speaker"], key)
                wav = wav_path(corpus_dir, info["shard"], info["speaker"], key)
                if not (tg and wav):
                    skipped += 1
                    continue
                base = f"{b}__{key}"
                if not a.dry_run:
                    shutil.copy2(tg, out_dir / f"{base}.TextGrid")
                    shutil.copy2(wav, out_dir / f"{base}.wav")
                m = utt_metrics.get(key, {})
                manifest.append({
                    "bucket": b, "key": key,
                    "year": info["shard"], "speaker": info["speaker"],
                    "tags": b,
                    "log_likelihood": "" if m.get("ll") is None else f"{m['ll']:.3f}",
                    "duration_deviation": "" if m.get("dur_dev") is None else f"{m['dur_dev']:.3f}",
                    "kinds": ",".join(sorted(info["kinds"])),
                })
                copied += 1

    if manifest and not a.dry_run:
        with (out_dir / "manifest.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
            w.writeheader()
            w.writerows(manifest)
    print(f"      copied={copied} skipped_missing={skipped}", file=sys.stderr)

    for b in priority:
        filled, pool, overlap = report.get(b, (0, 0, 0))
        print(f"  {b:10s}: filled {filled}/{quotas[b]} (pool={pool}, overlap_with_higher={overlap})",
              file=sys.stderr)

    if a.tarball and not a.dry_run:
        tar_path = Path(str(out_dir) + ".tar.gz")
        subprocess.run(["tar", "-czf", str(tar_path), "-C",
                        str(out_dir.parent), out_dir.name], check=True)
        size_mb = os.path.getsize(tar_path) / 1e6
        print(f"      tar -> {tar_path} ({size_mb:.1f} MB)", file=sys.stderr)
    print(f"[done] elapsed={time.monotonic()-t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
