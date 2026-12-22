#!/usr/bin/env python3
"""Merge all variant-source files for a language into the canonical variants/<lang>.tsv.

Consumes every `tools/variants_in/<lang>/NN_*.{tsv,jsonl}` file, in filename-prefix
order (10_ before 20_ before 30_...), and emits a sorted, de-duplicated variants file.

Semantics (see ivan_dev/plan_docs/pipeline_design.md, 2026-12-14 entry):
  - TSV lines:
      `key<TAB>spoken`      adds a variant
      `-key<TAB>spoken`     removes any matching add from a strictly-lower-priority source
  - JSONL lines:
      {"key": "acr_rh", "add": ["republika hrvatska", ...], "suppress": ["..."]}
      Either `add` or `suppress` (or both) may be present; both are lists of strings.
  - Duplicate adds across files: silently de-duped
  - Remove with no matching add: warn to stderr, continue
  - Output: sorted by key then spoken, UTF-8, LF
"""
import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict

KEY_RE = re.compile(r"^-?[a-z]+_[A-Za-z0-9_.-]+$")


def iter_source_files(src_dir):
    """Return list of (priority_int, path), sorted by priority then name."""
    out = []
    for name in os.listdir(src_dir):
        if not (name.endswith(".tsv") or name.endswith(".jsonl")):
            continue
        m = re.match(r"^(\d+)_", name)
        if not m:
            print(f"warn: skipping {name} (no NN_ prefix)", file=sys.stderr)
            continue
        out.append((int(m.group(1)), os.path.join(src_dir, name)))
    out.sort(key=lambda x: (x[0], x[1]))
    return out


def _check_key(key, path, lineno):
    if not KEY_RE.match(key):
        print(f"warn: {path}:{lineno} malformed key {key!r}, skipped",
              file=sys.stderr)
        return False
    return True


def parse_tsv_file(path):
    with open(path, encoding="utf-8") as f:
        for lineno, raw in enumerate(f, 1):
            line = raw.rstrip("\n").rstrip("\r")
            if not line or line.startswith("#"):
                continue
            if "\t" not in line:
                print(f"warn: {path}:{lineno} no TAB, skipped: {line!r}",
                      file=sys.stderr)
                continue
            key, spoken = line.split("\t", 1)
            spoken = spoken.strip()
            if not spoken:
                print(f"warn: {path}:{lineno} empty spoken, skipped",
                      file=sys.stderr)
                continue
            if not _check_key(key, path, lineno):
                continue
            if key.startswith("-"):
                yield ("remove", key[1:], spoken, lineno)
            else:
                yield ("add", key, spoken, lineno)


def parse_jsonl_file(path):
    with open(path, encoding="utf-8") as f:
        for lineno, raw in enumerate(f, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"warn: {path}:{lineno} JSON parse error: {e}; skipped",
                      file=sys.stderr)
                continue
            key = obj.get("key")
            if not key or not _check_key(key, path, lineno):
                continue
            for spoken in obj.get("add", []) or []:
                spoken = (spoken or "").strip()
                if spoken:
                    yield ("add", key, spoken, lineno)
            for spoken in obj.get("suppress", []) or []:
                spoken = (spoken or "").strip()
                if spoken:
                    yield ("remove", key, spoken, lineno)


def parse_file(path):
    """Yield (op, key, spoken, lineno) tuples. op is 'add' or 'remove'."""
    if path.endswith(".jsonl"):
        yield from parse_jsonl_file(path)
    else:
        yield from parse_tsv_file(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--out", default=None,
                    help="default: variants/<lang>.tsv at repo root")
    ap.add_argument("--src-dir", default=None,
                    help="default: tools/variants_in/<lang>/")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    t0 = time.monotonic()
    print(f"[start] {time.strftime('%Y-%m-%d %H:%M:%S')}")

    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(here)
    src_dir = a.src_dir or os.path.join(here, "variants_in", a.lang)
    out_path = a.out or os.path.join(repo, "variants", f"{a.lang}.tsv")

    if not os.path.isdir(src_dir):
        sys.exit(f"source dir missing: {src_dir}")
    if not a.dry_run and os.path.exists(out_path) and not a.force:
        sys.exit(f"refuse to overwrite {out_path}; pass --force")

    sources = iter_source_files(src_dir)
    if not sources:
        sys.exit(f"no NN_*.tsv files in {src_dir}")

    # key -> list of (priority, spoken) adds, in insertion order; remove set
    # accumulates (key, spoken) that higher-priority sources want suppressed.
    adds_by_key = defaultdict(list)  # key -> list[(prio, spoken)]
    add_seen = set()                 # (key, spoken) dedup across all files
    removes = defaultdict(list)      # prio -> list[(key, spoken, path, lineno)]
    per_src_adds = defaultdict(int)
    per_src_removes = defaultdict(int)

    for prio, path in sources:
        for op, key, spoken, lineno in parse_file(path):
            if op == "add":
                per_src_adds[path] += 1
                if (key, spoken) in add_seen:
                    continue
                add_seen.add((key, spoken))
                adds_by_key[key].append((prio, spoken))
            else:
                per_src_removes[path] += 1
                removes[prio].append((key, spoken, path, lineno))

    # Apply removes: a remove at priority P suppresses adds with priority < P.
    suppressed = set()
    unmatched_removes = []
    for prio, items in removes.items():
        for key, spoken, path, lineno in items:
            matched = False
            for add_prio, add_spoken in adds_by_key.get(key, []):
                if add_prio < prio and add_spoken == spoken:
                    suppressed.add((key, spoken))
                    matched = True
            if not matched:
                unmatched_removes.append((key, spoken, path, lineno))

    for key, spoken, path, lineno in unmatched_removes:
        print(f"warn: {path}:{lineno} remove '{key}\\t{spoken}' matched nothing",
              file=sys.stderr)

    # Final variant set.
    final = []
    for key in sorted(adds_by_key):
        spoken_set = sorted({s for _, s in adds_by_key[key]
                             if (key, s) not in suppressed})
        for s in spoken_set:
            final.append((key, s))

    # Summary.
    for prio, path in sources:
        a_cnt = per_src_adds.get(path, 0)
        r_cnt = per_src_removes.get(path, 0)
        print(f"source {os.path.basename(path)}: {a_cnt} adds, {r_cnt} removes")
    n_keys = len({k for k, _ in final})
    print(f"final: {n_keys} keys, {len(final)} variants")

    if a.dry_run:
        print(f"DRY RUN -- no file written  elapsed={time.monotonic()-t0:.0f}s")
        return

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        for k, s in final:
            f.write(f"{k}\t{s}\n")
    print(f"wrote: {out_path}  elapsed={time.monotonic()-t0:.0f}s")


if __name__ == "__main__":
    main()
