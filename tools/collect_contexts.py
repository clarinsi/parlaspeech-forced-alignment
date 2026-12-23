#!/usr/bin/env python3
"""Collect per-key utterance contexts from a ParlaSpeech JSONL, for feeding
into tools/llm_variants.py as extra signal.

For each acr/abr/sym key (and num_* key whose example contains letters), pulls
up to --max-per-key context snippets from the JSONL text. Each snippet is up
to --window whitespace tokens before the target + target + up to --window
after, preserving original punctuation and casing.

Output: JSONL, one object per in-scope key:
  {"key": "acr_HDZ", "orig": "HDZ", "kind": "acr", "count": 1234,
   "contexts": [{"before": "...", "token": "HDZ-a", "after": "..."}, ...]}

Pitfall: source text can contain typos (e.g. "mr" where "dr" was meant).
Downstream LLM may be nudged by them; not load-bearing, just worth noting
when reviewing generated variants.

One-off helper; language-agnostic via prepare.tokens_of + langs.ABBREV.
"""
import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prepare import tokens_of, ANN_RE  # noqa: E402
from langs import safe_key  # noqa: E402

HAS_LETTERS = re.compile(r"[A-Za-zčćžšđČĆŽŠĐ]")
_WS_RE = re.compile(r"\S+")

_KIND_PREFIXES = ("acr", "num", "abr", "sym")


def _canonicalize_scope_key(k):
    """Re-derive the canonical safe_key form of a needs_variants key.

    Guards against hand-authored or legacy scope files whose key column kept
    original casing / hyphens (e.g. `acr_HDZ-a` instead of `acr_hdz_a`),
    which would silently never match what `tokens_of` emits downstream.

    Returns (canonical_key, prefix) or (None, None) if the prefix is unknown.
    Idempotent on already-canonical keys.
    """
    for p in _KIND_PREFIXES:
        if not k.startswith(p + "_"):
            continue
        core = k[len(p) + 1:]
        ordinal = (p == "num" and core.endswith("_o"))
        if ordinal:
            core = core[:-2]
        canonical = safe_key(p + "_", core)
        if ordinal:
            canonical += "_o"
        return canonical, p
    return None, None


def load_scope(needs_path, unmatched_path, kinds):
    """Return (scope_keys, meta) with meta[key] = {orig, count, kind}."""
    scope, meta = set(), {}
    renames = []  # (raw_key, canonical_key)

    def _register(raw_k, prefix, example, count):
        canon, p = _canonicalize_scope_key(raw_k)
        if canon is None or p != prefix:
            return
        if canon != raw_k:
            renames.append((raw_k, canon))
        scope.add(canon)
        meta[canon] = {"orig": example, "count": count, "kind": prefix}

    with open(needs_path, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            raw_k = r["key"]
            _, p = _canonicalize_scope_key(raw_k)
            if p not in kinds or p == "num":
                # num-kind entries come from unmatched.tsv, not here
                continue
            _register(raw_k, p, r["example"], int(r["count"]))

    if unmatched_path and "num" in kinds and os.path.isfile(unmatched_path):
        with open(unmatched_path, encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                if not HAS_LETTERS.search(r.get("example", "")):
                    continue
                _register(r["key"], "num", r["example"],
                          int(r.get("count", 0)))

    if renames:
        sys.stderr.write(
            f"[warn] canonicalized {len(renames)} scope key(s) via safe_key. "
            f"Examples: " +
            ", ".join(f"{a!r}->{b!r}" for a, b in renames[:5]) + "\n")
    return scope, meta


def extract_context(text, char_s, char_e, window):
    """Pick the whitespace token covering char_s..char_e and return a window
    of `window` tokens on each side as a before/token/after triple.
    """
    toks = [(m.group(), m.start(), m.end()) for m in _WS_RE.finditer(text)]
    idx = next((i for i, (_, s, e) in enumerate(toks)
                if s < char_e and char_s < e), None)
    if idx is None:
        return None
    lo, hi = max(0, idx - window), min(len(toks), idx + window + 1)
    return {
        "before": " ".join(t[0] for t in toks[lo:idx]),
        "token": toks[idx][0],
        "after": " ".join(t[0] for t in toks[idx + 1:hi]),
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jsonl", required=True, type=Path)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--needs", required=True, type=Path,
                    help="$WORK/meta/needs_variants.tsv")
    ap.add_argument("--unmatched", type=Path, default=None,
                    help="$WORK/meta/unmatched.tsv (adds num-with-letters)")
    ap.add_argument("--out", required=True, type=Path,
                    help="output JSONL ($WORK/meta/contexts.jsonl)")
    ap.add_argument("--kinds", default="acr,abr,sym,num",
                    help="comma-separated subset of acr,abr,sym,num")
    ap.add_argument("--window", type=int, default=20,
                    help="whitespace tokens of context each side (default: 20)")
    ap.add_argument("--max-per-key", type=int, default=20,
                    help="cap contexts per key (default: 20)")
    a = ap.parse_args()
    t0 = time.monotonic()
    print(f"[start] {time.strftime('%Y-%m-%d %H:%M:%S')}")

    kinds = set(a.kinds.split(","))
    scope, meta = load_scope(a.needs, a.unmatched, kinds)
    by_kind = {k: sum(1 for v in meta.values() if v["kind"] == k) for k in kinds}
    print(f"keys in scope: {len(scope):,}  ({by_kind})")
    if not scope:
        print("[done] no in-scope keys; nothing to collect "
              f"elapsed={time.monotonic()-t0:.0f}s")
        return

    contexts = {k: [] for k in scope}
    full = set()
    n_lines = n_hits = 0
    report_every = 50_000

    with open(a.jsonl, encoding="utf-8") as f:
        for line in f:
            n_lines += 1
            if len(full) == len(scope):
                break
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = e.get("text") or ""
            if not text:
                continue
            ann = [(m.start(), m.end()) for m in ANN_RE.finditer(text)]
            try:
                toks = tokens_of(e, a.lang, ann)
            except Exception:
                continue
            for t in toks:
                k = t.get("key")
                if k not in scope or k in full:
                    continue
                if "char_s" not in t:
                    continue
                ctx = extract_context(text, t["char_s"], t["char_e"], a.window)
                if ctx is None:
                    continue
                contexts[k].append(ctx)
                n_hits += 1
                if len(contexts[k]) >= a.max_per_key:
                    full.add(k)
            if n_lines % report_every == 0:
                print(f"  ... {n_lines:,} lines  hits={n_hits:,}  "
                      f"full_keys={len(full):,}/{len(scope):,}  "
                      f"elapsed={time.monotonic()-t0:.0f}s", flush=True)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    n_with_ctx = 0
    with a.out.open("w", encoding="utf-8") as fp:
        for k in sorted(scope, key=lambda x: -meta[x]["count"]):
            rec = {"key": k, "orig": meta[k]["orig"], "kind": meta[k]["kind"],
                   "count": meta[k]["count"], "contexts": contexts[k]}
            fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if contexts[k]:
                n_with_ctx += 1

    print(f"[done] keys={len(scope):,} with_contexts={n_with_ctx:,} "
          f"hits={n_hits:,} lines={n_lines:,} "
          f"elapsed={time.monotonic()-t0:.0f}s")
    print(f"  -> {a.out}")


if __name__ == "__main__":
    main()
