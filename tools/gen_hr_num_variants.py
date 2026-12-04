#!/usr/bin/env python3
"""Generate HR numeral dictionary variants for the MFA alignment pipeline.

Reads a `needs_variants.tsv` (produced by `prepare.py`) and emits one or more
`key<TAB>spoken-form` lines per handled numeral key. MFA treats each line as
an alternate pronunciation; the aligner picks acoustically per occurrence.

Safe-by-default:
- Never writes to the input files (`--needs`, `--existing-variants`).
- Refuses to overwrite `--out-gen` / `--out-merged` / `--out-unmatched` unless
  `--force` is passed.
- `--dry-run` prints a summary without touching the filesystem.

MVP coverage (this file):
- Bare cardinals 0-9999 (nominative), with gender variants for 1 and 2.
- Ordinals 1-99 in M/F/N nominative + M/N genitive-locative + F genitive-locative
  (the shapes that cover ~all common date and numbered-article contexts).
- Compound ordinals in the 1-99 range (e.g. 21st = `dvadeset prvi/prva/...`).
- Year bare cardinals 1900-2099.
- Year ordinals 1900-2099 in M/F nominative + F genitive-locative (+ the
  `_g_o` fusion key, which emits `<year ord> godine`).
- Everything else goes to `--out-unmatched` for a later LLM pass.

Expansion path to comprehensive (next iterations):
- Full 7-case paradigms for cardinals 1-4 and all ordinals.
- Hundreds/thousands ordinals (100th, 200th, 1000th, ...).
- Years outside 1900-2099 (century context: `tisuću devetsto...` / earlier).
- Decimal patterns (`num_X_Y` from "88,8" etc.) with `zarez` / `cijela`.
- Percent / per-mille compounds (`num_20_posto` from "20%").
- Range notation (`num_X_Y` meaning "X to Y").
- RS/SR variant with Cyrillic-fold-aware spelling.
- Soft-stem alternates (both `trećeg` and `trećog` are heard in speech).

Dependency: `num2words >= 0.5.13`. num2words has no Croatian (`hr`) language
module; we call it with `lang='sr'` (Serbian Latin Ekavian) and post-process
the output through a small SR→HR substitution table (`_SR_TO_HR`) to produce
Ijekavian Croatian forms. This is cheaper than forking num2words and covers
every diverging word in the 0–9999 cardinal range.
"""
import argparse
import csv
import os
import re
import sys

from num2words import num2words


# SR (Serbian Latin Ekavian, what num2words `sr` emits) → HR (Ijekavian).
# Only the words that actually differ in the 0–9999 cardinal range.
# `dve` is deliberately NOT substituted — both `dve` and `dvije` are heard in
# HR parliamentary speech, so we keep `dve` from num2words and add `dvije`
# (and `dvoje`) as alternate variants via LAST_TWO below.
_SR_TO_HR = {
    "hiljada": "tisuća",
    "hiljade": "tisuće",
    "hiljadu": "tisuću",
    "hiljadi": "tisući",
    "hiljadama": "tisućama",
    "dvesta": "dvjesto",
    "trista": "tristo",
}
_SR_WORD = re.compile(r"\b(" + "|".join(sorted(_SR_TO_HR, key=len, reverse=True)) + r")\b")


def _hr_num(n: int) -> str:
    """num2words(n, lang='sr') post-processed into Ijekavian HR."""
    return _SR_WORD.sub(lambda m: _SR_TO_HR[m.group(0)], num2words(n, lang="sr"))


# ─────────────────────── HR ordinal data ───────────────────────
# Each entry: n -> (stem, soft_stem_flag).
# Soft-stem adjectives (palatalized final consonant) take `e`-coloured endings
# in several cases instead of the hard-stem `o`-coloured ones.
ORDINAL_STEMS = {
    1: ("prv", False),
    2: ("drug", False),
    3: ("treć", True),
    4: ("četvrt", False),
    5: ("pet", False),
    6: ("šest", False),
    7: ("sedm", False),
    8: ("osm", False),
    9: ("devet", False),
    10: ("deset", False),
    11: ("jedanaest", False),
    12: ("dvanaest", False),
    13: ("trinaest", False),
    14: ("četrnaest", False),
    15: ("petnaest", False),
    16: ("šesnaest", False),
    17: ("sedamnaest", False),
    18: ("osamnaest", False),
    19: ("devetnaest", False),
    20: ("dvadeset", False),
    30: ("trideset", False),
    40: ("četrdeset", False),
    50: ("pedeset", False),
    60: ("šezdeset", False),
    70: ("sedamdeset", False),
    80: ("osamdeset", False),
    90: ("devedeset", False),
}

ENDINGS_HARD = ["i", "a", "o", "og", "om", "e", "oj"]
ENDINGS_SOFT = ["i", "a", "e", "eg", "em", "oj"]


def _stem_forms(stem: str, soft: bool) -> set:
    return {stem + e for e in (ENDINGS_SOFT if soft else ENDINGS_HARD)}


def ordinal_forms_1_99(n: int) -> list:
    """MVP ordinal forms for n in 1..99. Returns a sorted list of strings."""
    if n <= 0 or n > 99:
        return []
    if n in ORDINAL_STEMS:
        stem, soft = ORDINAL_STEMS[n]
        return sorted(_stem_forms(stem, soft))
    tens = (n // 10) * 10
    ones = n % 10
    if tens not in ORDINAL_STEMS or ones not in ORDINAL_STEMS:
        return []
    tens_cardinal = _hr_num(tens)
    ones_stem, ones_soft = ORDINAL_STEMS[ones]
    return sorted({f"{tens_cardinal} {w}"
                   for w in _stem_forms(ones_stem, ones_soft)})


# ─────────────────────── HR cardinal data ───────────────────────
# Gender swaps on the last word for compounds ending in 1 or 2.
LAST_ONE = ["jedan", "jedna", "jedno", "jedni"]
LAST_TWO = ["dva", "dvije", "dvoje"]


def cardinal_forms(n: int) -> list:
    """Nominative cardinal variants for 0 <= n <= 9999."""
    if n < 0 or n > 9999:
        return []
    base = _hr_num(n)
    out = {base}
    last = n % 10
    if last == 1 and n not in (11,):
        head = " ".join(base.split()[:-1])
        for g in LAST_ONE:
            out.add((head + " " + g).strip())
    elif last == 2 and n not in (12,):
        head = " ".join(base.split()[:-1])
        for g in LAST_TWO:
            out.add((head + " " + g).strip())
    return sorted(out)


# ─────────────────────── year patterns ───────────────────────
def _year_head_and_rest(year: int):
    """Return (head_phrase, rest_two_digits) for 1900-2099, else (None, None)."""
    if 1900 <= year < 2000:
        return "tisuću devetsto", year - 1900
    if 2000 <= year < 2100:
        return "dvije tisuće", year - 2000
    return None, None


def year_cardinal_forms(year: int) -> list:
    head, rest = _year_head_and_rest(year)
    if head is None:
        return []
    if rest == 0:
        return [head]
    return [f"{head} {c}" for c in cardinal_forms(rest)]


def year_ordinal_forms(year: int) -> list:
    """Year 1900-2099 as ordinal, in the MVP shapes."""
    head, rest = _year_head_and_rest(year)
    if head is None:
        return []
    if rest == 0:
        # 1900/2000 ordinals are special and rarely spoken; skip for MVP.
        return []
    return [f"{head} {o}" for o in ordinal_forms_1_99(rest)]


# Feminine-genitive-like endings most used with "godine":
# ends in 'e' (fem gen) / 'a' (fem nom; sometimes used with 'godina') / 'oj' (fem loc).
_GODINA_ENDINGS = ("e", "a", "oj")


def year_godina_forms(year: int) -> list:
    """`num_<YEAR>_g_o` → `<year ordinal> godine` in common fem shapes."""
    out = []
    for ord_form in year_ordinal_forms(year):
        tail = ord_form.split()[-1]
        if tail.endswith(_GODINA_ENDINGS):
            out.append(f"{ord_form} godine")
    return sorted(set(out))


# ─────────────────────── key parsing + dispatch ───────────────────────
_NUM_KEY = re.compile(r"^num_(.+)$")


def parse_num_key(key: str):
    """Return dict describing key, or None if we can't handle this shape."""
    m = _NUM_KEY.match(key)
    if not m:
        return None
    rest = m.group(1)
    is_ordinal = False
    is_godina = False
    if rest.endswith("_o"):
        is_ordinal = True
        rest = rest[:-2]
    if rest.endswith("_g"):
        is_godina = True
        rest = rest[:-2]
    if rest.isdigit():
        return {"n": int(rest), "is_ordinal": is_ordinal, "is_godina": is_godina}
    return None


def variants_for(key: str):
    """Return a list of spoken-form strings for a handleable key, else None."""
    info = parse_num_key(key)
    if info is None:
        return None
    n = info["n"]
    if 1900 <= n <= 2099:
        if info["is_godina"] and info["is_ordinal"]:
            return year_godina_forms(n) or None
        if info["is_ordinal"]:
            return year_ordinal_forms(n) or None
        if not info["is_godina"]:
            return year_cardinal_forms(n) or None
        return None
    if info["is_godina"]:
        return None
    if info["is_ordinal"]:
        return ordinal_forms_1_99(n) or None
    return cardinal_forms(n) or None


# ─────────────────────── IO + safety ───────────────────────
def load_existing(path):
    if not path or not os.path.isfile(path):
        return []
    rows = []
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line or line.startswith("#"):
            continue
        if "\t" not in line:
            continue
        k, s = line.split("\t", 1)
        rows.append((k, s))
    return rows


def refuse_overwrite(path, force):
    if path and os.path.exists(path) and not force:
        sys.exit(f"refuse to overwrite existing {path}; use --force to allow")


def write_pairs(path, pairs):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for k, s in pairs:
            f.write(f"{k}\t{s}\n")


def main():
    ap = argparse.ArgumentParser(
        description="Generate HR numeral dictionary variants from needs_variants.tsv.")
    ap.add_argument("--needs", required=True, help="needs_variants.tsv from prepare.py")
    ap.add_argument("--existing-variants", default=None,
                    help="optional existing variants/<lang>.tsv (read-only)")
    ap.add_argument("--out-gen", required=True,
                    help="output: generated numeral lines only")
    ap.add_argument("--out-merged", required=True,
                    help="output: existing + generated (ready for prepare.py --variants)")
    ap.add_argument("--out-unmatched", required=True,
                    help="output: num keys we couldn't handle (for LLM batch later)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print summary; do not write any files")
    ap.add_argument("--force", action="store_true",
                    help="allow overwriting existing output files")
    a = ap.parse_args()

    if not a.dry_run:
        refuse_overwrite(a.out_gen, a.force)
        refuse_overwrite(a.out_merged, a.force)
        refuse_overwrite(a.out_unmatched, a.force)

    rows = list(csv.DictReader(open(a.needs, encoding="utf-8"), delimiter="\t"))
    num_rows = [r for r in rows if r["key"].startswith("num_")]
    print(f"needs_variants: {len(rows)} keys total, {len(num_rows)} num_ keys")

    gen = []
    unmatched = []
    hit_keys = 0
    for r in num_rows:
        k = r["key"]
        vs = variants_for(k)
        if not vs:
            unmatched.append((k, r.get("count", ""), r.get("example", "")))
            continue
        hit_keys += 1
        for v in vs:
            gen.append((k, v))

    existing = load_existing(a.existing_variants)
    seen = set(existing)
    merged = list(existing)
    added = 0
    for pair in gen:
        if pair not in seen:
            merged.append(pair)
            seen.add(pair)
            added += 1

    cov_occ = sum(int(r["count"]) for r in num_rows
                  if variants_for(r["key"])) if num_rows else 0
    tot_occ = sum(int(r["count"]) for r in num_rows) if num_rows else 0
    pct = (100.0 * cov_occ / tot_occ) if tot_occ else 0.0
    print(f"generated: {len(gen)} lines across {hit_keys}/{len(num_rows)} keys  "
          f"({pct:.1f}% of {tot_occ} occurrences covered)")
    print(f"unmatched: {len(unmatched)} keys  "
          f"(sample: {[u[0] for u in unmatched[:10]]})")
    if a.existing_variants:
        print(f"existing variants: {len(existing)} lines (read-only)")
    print(f"merged: {len(merged)} lines ({added} new on top of existing)")

    if a.dry_run:
        print("DRY RUN -- no files written")
        return

    write_pairs(a.out_gen, gen)
    write_pairs(a.out_merged, merged)
    os.makedirs(os.path.dirname(os.path.abspath(a.out_unmatched)), exist_ok=True)
    with open(a.out_unmatched, "w", encoding="utf-8") as f:
        f.write("key\tcount\texample\n")
        for k, c, ex in unmatched:
            f.write(f"{k}\t{c}\t{ex}\n")
    print(f"wrote: {a.out_gen}, {a.out_merged}, {a.out_unmatched}")


if __name__ == "__main__":
    main()
