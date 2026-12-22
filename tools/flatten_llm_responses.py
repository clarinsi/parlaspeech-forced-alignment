#!/usr/bin/env python3
"""Flatten an LLM responses JSONL (one entry per key, variants as a list)
into the variant-source TSV format consumed by merge_variants.py.

Each input line is a JSON object with at least {"key": str, "variants": [str, ...]}.
Each variant yields one `key<TAB>spoken` line, lowercased and whitespace-normalized.
Duplicates within a key are dropped; output is deterministic (sorted by key then spoken).
"""
import argparse
import json
import os
import re
import sys
import time

WORD_RE = re.compile(r"^[a-zščćžđ]+$")


def normalize_spoken(s):
    """Lowercase, collapse whitespace. Returns None if any token fails WORD_RE."""
    if not isinstance(s, str):
        return None
    s = s.lower().strip()
    toks = s.split()
    if not toks:
        return None
    for t in toks:
        if not WORD_RE.match(t):
            return None
    return " ".join(toks)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="inp", required=True, help="LLM responses JSONL")
    ap.add_argument("--out", required=True, help="output TSV")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    t0 = time.monotonic()
    print(f"[start] {time.strftime('%Y-%m-%d %H:%M:%S')}")

    if not a.dry_run and os.path.exists(a.out) and not a.force:
        sys.exit(f"refuse to overwrite {a.out}; pass --force")

    pairs = set()
    n_entries = 0
    n_skipped_variants = 0
    with open(a.inp, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                e = json.loads(line)
            except json.JSONDecodeError as ex:
                print(f"warn: {a.inp}:{lineno} bad JSON ({ex}), skipped",
                      file=sys.stderr)
                continue
            key = e.get("key")
            variants = e.get("variants") or []
            if not key or not isinstance(variants, list):
                continue
            n_entries += 1
            for v in variants:
                spoken = normalize_spoken(v)
                if spoken is None:
                    n_skipped_variants += 1
                    continue
                pairs.add((key, spoken))

    print(f"entries: {n_entries}, variants kept: {len(pairs)}, "
          f"skipped (non-alpha or empty): {n_skipped_variants}")

    if a.dry_run:
        print(f"DRY RUN -- no file written  elapsed={time.monotonic()-t0:.0f}s")
        return

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# Flattened from {os.path.abspath(a.inp)}\n")
        for k, s in sorted(pairs):
            f.write(f"{k}\t{s}\n")
    print(f"wrote: {a.out}  elapsed={time.monotonic()-t0:.0f}s")


if __name__ == "__main__":
    main()
