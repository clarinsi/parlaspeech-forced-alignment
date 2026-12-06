#!/usr/bin/env python3
"""Rewrite MFA TextGrids into a 3-tier comparison shape.

MFA writes word-tier labels using the dict keys from the `.lab` file, so a
numeral like `6` shows up as `num_6`. This tool rewrites those TextGrids into
three tiers:

    1. `words`      — original transcript token (e.g. "6", "SDP-a,")
    2. `words_corr` — what MFA actually aligned (phones joined, no separator),
                      so `num_6` → `šest`; acronyms MFA couldn't dict-map show
                      as `spn` (fell back to the OOV model) — a useful signal.
    3. `phones`     — MFA phones tier with Kaldi position suffixes stripped.

Inputs are the MFA aligned directory (recursed) and the `tokens.jsonl`
produced by `prepare.py` (maps each MFA key back to its original tokens).

Safety: refuses to overwrite files in `--out` unless `--force`.
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import textgrid  # noqa: E402  (textgrid.py lives at the repo root)


SIL = {"", "sil", "sp", "<eps>", "silence"}
POS = re.compile(r"_[BIES]$")


def strip_pos(label):
    return POS.sub("", label)


def rewrite_one(tokens_entry, src_path, dst_path):
    tiers = textgrid.read(src_path)
    try:
        words = textgrid.tier(tiers, "words")
        phones = textgrid.tier(tiers, "phones")
    except KeyError as e:
        return f"missing tier: {e}"

    word_ivs = [(s, e, lab) for s, e, lab in words
                if lab.strip().lower() not in SIL]
    phones_clean = [(s, e, strip_pos(lab)) for s, e, lab in phones]

    spoken = [t for t in tokens_entry["tokens"]
              if t["kind"] != "punct" and not t.get("merged")]

    if len(word_ivs) != len(spoken):
        return f"token-count mismatch: {len(word_ivs)} MFA words vs {len(spoken)} tokens"

    tier_words = []
    tier_corr = []
    eps = 1e-4
    for (ws, we, _), tok in zip(word_ivs, spoken):
        orig = tok.get("orig") or tok.get("key") or ""
        tier_words.append((ws, we, orig))
        phs_in = [p[2] for p in phones_clean
                  if p[0] >= ws - eps and p[1] <= we + eps
                  and p[2].strip().lower() not in SIL]
        tier_corr.append((ws, we, "".join(phs_in)))

    xmax = max([we for _, we, _ in words]
               + [pe for _, pe, _ in phones]
               + [0.0])
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    textgrid.write(dst_path, xmax, [
        ("words", tier_words),
        ("words_corr", tier_corr),
        ("phones", phones_clean),
    ])
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokens", required=True, help="tokens.jsonl from prepare.py")
    ap.add_argument("--aligned-in", required=True,
                    help="MFA-aligned directory (recursed)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--force", action="store_true",
                    help="overwrite existing rewritten TextGrids")
    a = ap.parse_args()

    if not os.path.isdir(a.aligned_in):
        sys.exit(f"--aligned-in not a directory: {a.aligned_in}")
    if not os.path.isfile(a.tokens):
        sys.exit(f"--tokens not found: {a.tokens}")

    tokens_by_key = {}
    for line in open(a.tokens, encoding="utf-8"):
        e = json.loads(line)
        tokens_by_key[e["key"]] = e

    done, skipped, failures = 0, 0, []
    for root, _, files in os.walk(a.aligned_in):
        for fn in files:
            if not fn.endswith(".TextGrid"):
                continue
            key = fn[:-len(".TextGrid")]
            src = os.path.join(root, fn)
            rel = os.path.relpath(src, a.aligned_in)
            dst = os.path.join(a.out, rel)
            if os.path.exists(dst) and not a.force:
                skipped += 1
                continue
            tok = tokens_by_key.get(key)
            if not tok:
                failures.append((key, "key not in tokens.jsonl"))
                continue
            err = rewrite_one(tok, src, dst)
            if err:
                failures.append((key, err))
            else:
                done += 1

    print(f"wrote {done}, skipped-exists {skipped}, failed {len(failures)}")
    if failures:
        print("first 10 failures:")
        for k, reason in failures[:10]:
            print(f"  {k}: {reason}")


if __name__ == "__main__":
    main()
