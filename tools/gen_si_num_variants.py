#!/usr/bin/env python3
"""Generate SI numeral dictionary variants for the MFA alignment pipeline.

Starter port of `gen_hr_num_variants.py` for Slovenian. num2words has native
`sl` support, so there's no SR→HR substitution table — the generator calls
num2words directly for cardinals and ordinal base forms, then applies SI
case/gender endings on the ordinal last word.

Slovenian differences vs HR that shape this file:
- Compound cardinals are written as one word in SI (`enaindvajset` for 21 =
  "one-and-twenty"). The HR `i`-conjunction trick (`pedeset i dva`) does not
  apply — SI already encodes the joiner inside the compound. We therefore do
  NOT emit a `_with_i_conjunction` expansion.
- Numeral 1/2 still have gender variants when standalone or at the compound's
  end: `ena / eden / en / eno` and `dva / dve`. We only expand standalone forms
  because the embedded compound forms are morphologically fixed.
- Ordinal endings: hard stems take `-i / -a / -o / -ega / -emu / -im / -em`,
  soft stems (stem ends in `j` or `č`) take `-i / -a / -e / -ega / -emu / -im
  / -em`. Plural `-i / -e / -a / -ih / -im / -imi`.
- Year patterns: 1900-1999 → `tisoč devetsto <rest>`; 2000-2099 → `dva tisoč
  <rest>`.
- `_g_o` keys (year ordinal + `godine` in HR) → `leta <year-ord-loc>` in SI
  (the Slovenian equivalent is the inverted "leta 1998" construction).

Safe-by-default (mirrors HR): refuses to overwrite outputs without `--force`;
`--dry-run` prints a summary without touching the filesystem.

This is a starter draft. Expect to iterate on:
- SI dual-number agreement for pairs (2, 22, ..., 92 and 1000s containing them).
- Hundreds/thousands ordinals (`stoti`, `dvestoti`, ...).
- Soft-stem detection beyond the simple `j`/`č` heuristic.
- Years outside 1900-2099.
- Decimal / percent / range notation (`num_X_Y`).
"""
import argparse
import csv
import os
import re
import sys
import time

from num2words import num2words


_VOWELS = frozenset("aeiou")
_CONSONANTS = frozenset("bcčdfghjklmnprsštvzž")


def _dedup_boundary(form: str, chars: frozenset) -> str | None:
    """Return variant with one boundary-duplicate character removed, or None.

    Fires when two adjacent words share the same boundary character and that
    character is in `chars` (vowel elision or consonant degemination at word
    boundaries — speakers often drop one in fast speech).
    """
    words = form.split()
    for i in range(len(words) - 1):
        w1, w2 = words[i], words[i + 1]
        if w1 and w2 and w1[-1] == w2[0] and w1[-1] in chars:
            new_w2 = w2[1:]
            if not new_w2:
                continue
            return " ".join(words[:i + 1] + [new_w2] + words[i + 2:])
    return None


def _si(n: int) -> str:
    return num2words(n, lang="sl")


def _si_ord(n: int) -> str:
    """Masc nom sg ordinal from num2words (e.g. 3 -> 'tretji')."""
    return num2words(n, lang="sl", to="ordinal")


# ─────────────────────── SI ordinal endings ───────────────────────
# Hard-stem (most ordinals: prv-, drug-, četrt-, pet-, ...).
# Singular: nom m/f/n, gen m/n, dat m/n, instr m/n, loc m/n, acc f, acc n (==nom n).
# Plural: nom m, nom f/n, gen, dat, instr.
ENDINGS_HARD = [
    "i",  "a",  "o",           # sg nom m/f/n
    "ega", "emu", "im", "em",  # sg gen/dat/instr/loc m/n
    "e",                        # sg gen f, pl nom f/n
    "o",                        # sg acc f (duplicate of n-nom, dedup via set)
    "ih", "imi",                # pl gen/loc, pl instr
]
# Soft-stem (tretj-, ...): neuter nom sg is -e not -o; otherwise same shape.
ENDINGS_SOFT = [
    "i",  "a",  "e",
    "ega", "emu", "im", "em",
    "ih", "imi",
]


def _is_soft(stem: str) -> bool:
    """Crude soft-stem detector: Slovenian soft stems end in a palatal/sibilant."""
    return stem.endswith(("j", "č", "š", "ž"))


def _stem_forms(stem: str) -> set:
    endings = ENDINGS_SOFT if _is_soft(stem) else ENDINGS_HARD
    return {stem + e for e in endings}


def ordinal_forms(n: int) -> list:
    """All plausible SI ordinal case/gender variants for n.

    Strategy: take num2words's masc-nom-sg form (always ends in `i`), strip the
    final `i` to get the stem, expand with hard/soft endings.
    """
    if n <= 0:
        return []
    base = _si_ord(n)
    # Compound ordinals in SI are single words (`enaindvajseti`), so just drop
    # the trailing `i` from the single form or from the last word of the phrase.
    parts = base.split()
    stem_tail = parts[-1]
    if not stem_tail.endswith("i"):
        return [base]
    stem = stem_tail[:-1]
    head = parts[:-1]
    forms = {" ".join(head + [w]).strip() for w in _stem_forms(stem)}
    return sorted(forms)


# ─────────────────────── SI cardinal data ───────────────────────
# Standalone ones and twos (non-compound contexts).
# `eden` is the masc nominative standalone; `en` the attributive before a masc noun;
# `ena` fem; `eno` neuter. All four are heard for "1".
STANDALONE_ONE = ["ena", "eden", "en", "eno"]
# `dva` masc; `dve` fem/neut (also dual nominative for pairs). Both are heard.
STANDALONE_TWO = ["dva", "dve"]

# Digit names for digit-sequence readings.
DIGIT_WORDS = {
    "0": ["nič", "nula"],
    "1": STANDALONE_ONE,
    "2": STANDALONE_TWO,
    "3": ["tri"],
    "4": ["štiri"],
    "5": ["pet"],
    "6": ["šest"],
    "7": ["sedem"],
    "8": ["osem"],
    "9": ["devet"],
}


def cardinal_forms(n: int) -> list:
    """Cardinal variants for 0 <= n <= 9999.

    For standalone 1 and 2 we emit all gender forms. For larger numbers we take
    num2words's output as-is; SI compounds (`enaindvajset`) already encode the
    joiner and are morphologically fixed, so no second variant is emitted at
    the compound level.
    """
    if n < 0 or n > 9999:
        return []
    if n == 0:
        return ["nič", "nula"]
    if n == 1:
        return sorted(set(STANDALONE_ONE) | {_si(1)})
    if n == 2:
        return sorted(set(STANDALONE_TWO) | {_si(2)})
    return [_si(n)]


def digit_sequence_forms(digits: str) -> list:
    """Spell each digit individually.

    Permutes 1/2 gender variants only in the last two positions to keep output
    bounded (earlier 1/2 default to masculine `eden`/`dva`).
    """
    if len(digits) < 2 or not digits.isdigit():
        return []
    head = [DIGIT_WORDS[d][0] for d in digits[:-2]]
    tail_choices = [DIGIT_WORDS[d] for d in digits[-2:]]
    out = set()
    for a in tail_choices[0]:
        for b in tail_choices[1]:
            out.add(" ".join(head + [a, b]))
    return sorted(out)


def _pair_cardinal(d1: str, d2: str) -> list:
    """Cardinal reading for a two-digit group + digit-sequence alternates."""
    n = int(d1 + d2)
    out = set()
    if n > 0:
        for f in cardinal_forms(n):
            out.add(f)
    else:
        out.update(DIGIT_WORDS["0"])
    for a in DIGIT_WORDS[d1]:
        for b in DIGIT_WORDS[d2]:
            out.add(f"{a} {b}")
    return sorted(out)


def digit_pair_forms(digits: str) -> list:
    """Pair-grouped readings for 3-4 digit numbers (year-like + phone-like)."""
    if not digits.isdigit() or len(digits) not in (3, 4):
        return []

    def _spell_1(d):
        return DIGIT_WORDS[d]

    def _spell_n(group):
        if len(group) == 1:
            return _spell_1(group)
        if len(group) == 2:
            return _pair_cardinal(group[0], group[1])
        return cardinal_forms(int(group)) or []

    def _combine(groups):
        acc = [""]
        for g in groups:
            acc = [(a + " " + b).strip() for a in acc for b in g]
        return acc

    out = set()
    if len(digits) == 3:
        a, bc = digits[0], digits[1:3]
        ab, c = digits[0:2], digits[2]
        for form in _combine([_spell_1(a), _spell_n(bc)]):
            out.add(form)
        for form in _combine([_spell_n(ab), _spell_1(c)]):
            out.add(form)
    else:  # 4 digits
        a, b, c, d = digits[0], digits[1], digits[2], digits[3]
        ab, bc, cd = digits[0:2], digits[1:3], digits[2:4]
        bcd, abc = digits[1:4], digits[0:3]
        for groups in (
            [_spell_n(ab), _spell_n(cd)],
            [_spell_1(a), _spell_n(bcd)],
            [_spell_n(abc), _spell_1(d)],
            [_spell_1(a), _spell_1(b), _spell_n(cd)],
            [_spell_1(a), _spell_n(bc), _spell_1(d)],
        ):
            for form in _combine(groups):
                out.add(form)
    return sorted(out)


# ─────────────────────── year patterns ───────────────────────
def _year_head_and_rest(year: int):
    """Return (head_phrase, rest_two_digits) for 1900-2099, else (None, None).

    SI reads 1998 as `tisoč devetsto osemindevetdeset` and 2024 as
    `dva tisoč štiriindvajset`.
    """
    if 1900 <= year < 2000:
        return "tisoč devetsto", year - 1900
    if 2000 <= year < 2100:
        return "dva tisoč", year - 2000
    return None, None


def year_cardinal_forms(year: int) -> list:
    head, rest = _year_head_and_rest(year)
    if head is None:
        return []
    if rest == 0:
        return [head]
    return sorted({f"{head} {c}" for c in cardinal_forms(rest)})


def year_ordinal_forms(year: int) -> list:
    """Year 1900-2099 as ordinal."""
    head, rest = _year_head_and_rest(year)
    if head is None:
        return []
    if rest == 0:
        return []
    return sorted({f"{head} {o}" for o in ordinal_forms(rest)})


# Loc/instr endings used in the `leta <year>` construction (SI equivalent of
# the HR `<year> godine` tail — the year itself inflects, not a trailing noun).
_LETA_ENDINGS = ("ega", "em", "a", "e")


def year_leta_forms(year: int) -> list:
    """`num_<YEAR>_g_o` → `leta <year ordinal>` in loc/gen shapes.

    Slovenian uses `leta` (year, gen sg) as a preceding marker, with the year
    ordinal taking matching case endings: `leta devetnajstega stoletja` style.
    Emits `leta <ord>` where <ord> ends in a case appropriate for that frame.
    """
    out = []
    for ord_form in year_ordinal_forms(year):
        tail = ord_form.split()[-1]
        if tail.endswith(_LETA_ENDINGS):
            out.append(f"leta {ord_form}")
    return sorted(set(out))


# ─────────────────────── key parsing + dispatch ───────────────────────
_NUM_KEY = re.compile(r"^num_(.+)$")


def parse_num_key(key: str):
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


def variants_for(key: str, dedup_vowels: bool = True, dedup_consonants: bool = True):
    info = parse_num_key(key)
    if info is None:
        return None
    n = info["n"]
    digits = str(n)
    out = set()

    if 1900 <= n <= 2099:
        if info["is_godina"] and info["is_ordinal"]:
            out.update(year_leta_forms(n))
        elif info["is_ordinal"]:
            out.update(year_ordinal_forms(n))
        elif not info["is_godina"]:
            out.update(year_cardinal_forms(n))
            out.update(digit_pair_forms(digits))
            out.update(digit_sequence_forms(digits))
    elif info["is_godina"]:
        return None
    elif info["is_ordinal"]:
        out.update(ordinal_forms(n))
    else:
        out.update(cardinal_forms(n))
        if len(digits) >= 2:
            out.update(digit_sequence_forms(digits))
        if len(digits) in (3, 4):
            out.update(digit_pair_forms(digits))

    out.discard("")
    orig = list(out)
    if dedup_vowels:
        out.update(d for f in orig if (d := _dedup_boundary(f, _VOWELS)) is not None)
    if dedup_consonants:
        out.update(d for f in orig if (d := _dedup_boundary(f, _CONSONANTS)) is not None)
    return sorted(out) if out else None


# ─────────────────────── IO + safety (identical shape to HR) ───────────────────────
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
        description="Generate SI numeral dictionary variants from needs_variants.tsv.")
    ap.add_argument("--needs", required=True, help="needs_variants.tsv from prepare.py")
    ap.add_argument("--existing-variants", default=None,
                    help="optional existing variants/<lang>.tsv (read-only)")
    ap.add_argument("--out-gen", required=True,
                    help="output: generated numeral lines only (scratch path)")
    ap.add_argument("--out-merged", required=True,
                    help="output: existing + generated (ready for prepare.py --variants)")
    ap.add_argument("--out-unmatched", required=True,
                    help="output: num keys we couldn't handle (for LLM batch later)")
    ap.add_argument("--out-variants-in", default=None,
                    help="also write to tools/variants_in/<lang>/10_rule.tsv shape "
                         "(public tracked, feeds merge_variants.py). "
                         "If unset, this file is not written.")
    ap.add_argument("--dry-run", action="store_true",
                    help="print summary; do not write any files")
    ap.add_argument("--force", action="store_true",
                    help="allow overwriting existing output files")
    a = ap.parse_args()
    t0 = time.monotonic()
    print(f"[start] {time.strftime('%Y-%m-%d %H:%M:%S')}")

    if not a.dry_run:
        refuse_overwrite(a.out_gen, a.force)
        refuse_overwrite(a.out_merged, a.force)
        refuse_overwrite(a.out_unmatched, a.force)
        if a.out_variants_in:
            refuse_overwrite(a.out_variants_in, a.force)

    rows = list(csv.DictReader(open(a.needs, encoding="utf-8"),
                                delimiter="\t", quoting=csv.QUOTE_NONE))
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
        print(f"DRY RUN -- no files written  elapsed={time.monotonic()-t0:.0f}s")
        return

    write_pairs(a.out_gen, gen)
    write_pairs(a.out_merged, merged)
    os.makedirs(os.path.dirname(os.path.abspath(a.out_unmatched)), exist_ok=True)
    with open(a.out_unmatched, "w", encoding="utf-8") as f:
        f.write("key\tcount\texample\n")
        for k, c, ex in unmatched:
            f.write(f"{k}\t{c}\t{ex}\n")
    msg = f"wrote: {a.out_gen}, {a.out_merged}, {a.out_unmatched}"
    if a.out_variants_in:
        os.makedirs(os.path.dirname(os.path.abspath(a.out_variants_in)),
                    exist_ok=True)
        with open(a.out_variants_in, "w", encoding="utf-8", newline="\n") as f:
            f.write("# Generated by tools/gen_si_num_variants.py — rule-based "
                    "numeric variants.\n# Priority 10 (lowest). Fed to "
                    "tools/merge_variants.py.\n")
            for k, s in sorted(set(gen)):
                f.write(f"{k}\t{s}\n")
        msg += f", {a.out_variants_in}"
    print(f"{msg}  elapsed={time.monotonic()-t0:.0f}s")


if __name__ == "__main__":
    main()
