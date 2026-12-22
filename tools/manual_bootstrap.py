#!/usr/bin/env python3
"""Seed a manual-overrides variant file from the top-N most-frequent keys.

Reads `needs_variants.tsv` from a prepare.py workdir, picks the top N by count,
and writes `tools/variants_in/<lang>/30_manual.jsonl` with each key pre-populated
from whatever the lower-priority sources (10_rule, 20_llm, ...) already produce.

JSONL line schema (one line per key):
  {"key": "acr_rh",
   "add":      ["republika hrvatska", "republike hrvatske"],
   "suppress": ["replublika hrvatska"]}

Add OR remove inline; no need to repeat the key per variant. The merger
(tools/merge_variants.py) reads this JSONL natively alongside TSV files.

Re-running on an already-populated file refuses to clobber — pass `--force`
only if you intend to regenerate from scratch (prior manual edits are lost).
"""
import argparse
import csv
import json
import os
import re
import sys
import time
from collections import defaultdict

KEY_RE = re.compile(r"^[a-z]+_[A-Za-z0-9_.-]+$")


def iter_lower_priority_sources(src_dir, max_prio=30):
    """Yield (prio, path) for TSV/JSONL files with NN_ prefix < max_prio."""
    out = []
    if not os.path.isdir(src_dir):
        return out
    for name in sorted(os.listdir(src_dir)):
        if not (name.endswith(".tsv") or name.endswith(".jsonl")):
            continue
        m = re.match(r"^(\d+)_", name)
        if not m:
            continue
        p = int(m.group(1))
        if p < max_prio:
            out.append((p, os.path.join(src_dir, name)))
    return out


def load_current_variants(src_dir, max_prio=30):
    """Return key -> sorted list of spoken forms contributed by sources below max_prio."""
    acc = defaultdict(set)
    for _prio, path in iter_lower_priority_sources(src_dir, max_prio):
        if path.endswith(".jsonl"):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    k = obj.get("key")
                    if not k:
                        continue
                    for s in obj.get("add", []) or []:
                        s = (s or "").strip()
                        if s:
                            acc[k].add(s)
        else:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.rstrip("\n").rstrip("\r")
                    if not line or line.startswith("#") or "\t" not in line:
                        continue
                    key, spoken = line.split("\t", 1)
                    spoken = spoken.strip()
                    if key.startswith("-") or not spoken:
                        continue
                    acc[key].add(spoken)
    return {k: sorted(v) for k, v in acc.items()}


HEADER_LINES = [
    "# Manual-override variants for <LANG>. Priority 30 (highest).",
    "#",
    "# JSONL: one line per key.",
    '#   {"key": "acr_rh", "add": ["republika hrvatska"], "suppress": ["replublika hrvatska"]}',
    "# Either `add` or `suppress` (or both) may be present. Edit values freely;",
    "# do not change the `key` field. Comments allowed on their own line (leading #).",
    "#",
    "# Suppress-lines only remove adds from strictly-lower-priority files (10_, 20_).",
    "# The merger (tools/merge_variants.py) is the single funnel; re-run it after edits.",
    "#",
    "# To refresh the top-N bootstrap (append new keys only, keep manual edits):",
    "# re-run tools/manual_bootstrap.py without --force.",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--work", required=True,
                    help="prepare.py workdir (expects meta/needs_variants.tsv)")
    ap.add_argument("--top-n", type=int, default=100)
    ap.add_argument("--out", default=None,
                    help="default: tools/variants_in/<lang>/30_manual.jsonl")
    ap.add_argument("--src-dir", default=None,
                    help="default: tools/variants_in/<lang>/")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="overwrite existing output (destroys prior manual edits)")
    a = ap.parse_args()
    t0 = time.monotonic()
    print(f"[start] {time.strftime('%Y-%m-%d %H:%M:%S')}")

    here = os.path.dirname(os.path.abspath(__file__))
    src_dir = a.src_dir or os.path.join(here, "variants_in", a.lang)
    out_path = a.out or os.path.join(src_dir, "30_manual.jsonl")
    needs_path = os.path.join(a.work, "meta", "needs_variants.tsv")
    if not os.path.isfile(needs_path):
        # also allow passing the file directly via --work
        if os.path.isfile(a.work):
            needs_path = a.work
        else:
            sys.exit(f"needs_variants.tsv not found at {needs_path}")

    out_exists = os.path.exists(out_path)
    if out_exists and not a.force and not a.dry_run:
        sys.exit(f"refuse to overwrite {out_path}; pass --force "
                 "(this destroys prior manual edits)")

    rows = list(csv.DictReader(open(needs_path, encoding="utf-8"),
                                delimiter="\t", quoting=csv.QUOTE_NONE))
    # Guard against malformed rows and non-numeric counts.
    def _count(r):
        try:
            return int(r.get("count") or 0)
        except ValueError:
            return 0
    rows = [r for r in rows if r.get("key") and KEY_RE.match(r["key"])]
    rows.sort(key=lambda r: _count(r), reverse=True)
    top = rows[:a.top_n]

    current = load_current_variants(src_dir, max_prio=30)

    out_lines = [ln.replace("<LANG>", a.lang) for ln in HEADER_LINES]
    out_lines.append("")
    for r in top:
        k = r["key"]
        cnt = _count(r)
        ex = (r.get("example") or "").replace("\n", " ").replace("\t", " ")
        out_lines.append(f"# key={k} count={cnt} example='{ex}'")
        obj = {"key": k, "add": current.get(k, []), "suppress": []}
        out_lines.append(json.dumps(obj, ensure_ascii=False))

    print(f"needs_variants: {len(rows)} keys; top-{a.top_n} selected")
    with_variants = sum(1 for r in top if current.get(r["key"]))
    print(f"pre-fill coverage: {with_variants}/{len(top)} keys had existing variants")

    if a.dry_run:
        print(f"DRY RUN -- no file written  elapsed={time.monotonic()-t0:.0f}s")
        return

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out_lines) + "\n")
    print(f"wrote: {out_path}  elapsed={time.monotonic()-t0:.0f}s")


if __name__ == "__main__":
    main()
