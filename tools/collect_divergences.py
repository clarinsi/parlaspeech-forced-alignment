#!/usr/bin/env python3
"""Collect per-word alignment disagreements across v3 Kaldi, r1 MFA, r2 MFA.

Reads `v3v4_map.jsonl` from scan_v3v4.py + the v3 ParlaSpeech JSONL
(for `words_align`) + the v4 JSONL (for utt text + duration) + the r1/r2
MFA TextGrids under `$WORK/aligned_r{1,2}_all/`.

For each v4 utterance where r2 was compared and the utt-level max delta
already crosses the threshold, we **globally align** (Needleman-Wunsch)
the v3 words_align text sequence against the r2 TextGrid text sequence
(normalized: prefix-stripped + lowercased) and emit one row per MATCHED
pair where max(start, end) delta over the three systems >= --min-delta-ms.

Why alignment instead of position? Both v3 Kaldi and r2 MFA can drop or
insert words independently of each other (v3 skips tokens it couldn't
score; r2 emits filled-pause / annotation tokens; prefix-stripped forms
that don't match v3's text). Position pairing drifts the moment either
side inserts or deletes anything, producing cascading false-positive
divergences — most visible on utterances with repeated words
("...tiče...tiče..." where the two aligners latch onto different
occurrences). Sequence alignment handles repeats naturally: the DP anchors
each occurrence against its neighbors.

Output feeds `tools/align_qc.py` (curator loop).

Run inside the `mfa` mamba env so textgrid / numpy / soundfile are available.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)                    # for sibling: scan_v3v4
sys.path.insert(0, os.path.dirname(_HERE))   # for repo-root: textgrid
import textgrid  # noqa: E402,F401  (used indirectly via scan_v3v4.read_tg_words)
from scan_v3v4 import (  # noqa: E402
    build_file_index,
    clean_key,
    read_tg_phones,
    read_tg_words,
    strip_prefix,
)


VOWELS = set("aeiou")


def count_syll(word):
    """Syllable count for a (prefix-stripped, lowercase) word.
    Nuclei: a/e/i/o/u always; syllabic r counts only when NEITHER neighbour
    is a vowel (South-Slavic "prst", "vrh", "trg"). ASCII-only — upstream
    already lowercases + strips diacritics via strip_prefix / normalise.
    """
    if not word:
        return 0
    n = 0
    L = len(word)
    for i, ch in enumerate(word):
        if ch in VOWELS:
            n += 1
        elif ch == "r":
            prev_v = i > 0 and word[i - 1] in VOWELS
            next_v = i < L - 1 and word[i + 1] in VOWELS
            if not prev_v and not next_v:
                n += 1
    return n


SYLL_BUCKETS = [("syll1", 1, 1), ("syll23", 2, 3), ("syll4p", 4, 10**9)]


def syll_bucket_of(syll_n):
    for name, lo, hi in SYLL_BUCKETS:
        if lo <= syll_n <= hi:
            return name
    return SYLL_BUCKETS[0][0]


TIER_BOUNDS = [
    ("fine",         50.0,   200.0),
    ("coarse",      200.0,   500.0),
    ("catastrophic", 500.0, float("inf")),
]


def tier_of(max_abs_ms):
    for name, lo, hi in TIER_BOUNDS:
        if lo <= max_abs_ms < hi:
            return name
    return TIER_BOUNDS[-1][0]


def nw_align(a_tokens, b_tokens, match=2, mismatch=-1, gap=-1):
    """Needleman-Wunsch global alignment on two token sequences.

    Returns a list of (a_idx or None, b_idx or None, is_match) triples, in
    sequence order. is_match is True only when both indices are set AND their
    tokens are equal.

    O(n·m) time + memory — fine for the <~200-word utterances we see here.
    """
    n, m = len(a_tokens), len(b_tokens)
    if n == 0 or m == 0:
        return []
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = dp[i - 1][0] + gap
    for j in range(1, m + 1):
        dp[0][j] = dp[0][j - 1] + gap
    for i in range(1, n + 1):
        ai = a_tokens[i - 1]
        row_prev = dp[i - 1]
        row_cur = dp[i]
        for j in range(1, m + 1):
            sc = match if ai == b_tokens[j - 1] else mismatch
            row_cur[j] = max(row_prev[j - 1] + sc,
                             row_prev[j] + gap,
                             row_cur[j - 1] + gap)
    pairs = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            sc = match if a_tokens[i - 1] == b_tokens[j - 1] else mismatch
            if dp[i][j] == dp[i - 1][j - 1] + sc:
                pairs.append((i - 1, j - 1, sc == match))
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + gap:
            pairs.append((i - 1, None, False))
            i -= 1
            continue
        pairs.append((None, j - 1, False))
        j -= 1
    pairs.reverse()
    return pairs


def collect_needed_ids(map_path, min_delta_ms, require_exact):
    """Pass 1: stream the map, keep rows worth inspecting per-word.

    A row is kept if r2_vs_v3 exists and the recorded utt-level max delta
    (across r1_vs_v3 and r2_vs_v3) is >= min_delta_ms. This prunes >90% of
    utterances before we touch any TG on disk.
    """
    kept, v3_ids, v4_ids = [], set(), set()
    thr_s = min_delta_ms / 1000.0
    n_scanned = n_no_r2 = n_below_thr = 0
    with map_path.open(encoding="utf-8") as f:
        for line in f:
            n_scanned += 1
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if require_exact and rec.get("match_status") != "exact":
                continue
            r2c = rec.get("r2_vs_v3")
            if not r2c:
                n_no_r2 += 1
                continue
            r1c = rec.get("r1_vs_v3") or {}
            max_utt = max(
                r2c.get("max_start_s") or 0.0,
                r2c.get("max_end_s") or 0.0,
                r1c.get("max_start_s") or 0.0,
                r1c.get("max_end_s") or 0.0,
            )
            if max_utt < thr_s:
                n_below_thr += 1
                continue
            v4_id = rec["v4_id"]
            v3_id = rec.get("v3_id")
            if not v3_id:
                continue
            kept.append(rec)
            v3_ids.add(v3_id)
            v4_ids.add(v4_id)
    print(f"       map rows scanned: {n_scanned:,}  "
          f"skipped no-r2: {n_no_r2:,}  "
          f"skipped below-thr: {n_below_thr:,}  "
          f"kept: {len(kept):,}")
    return kept, v3_ids, v4_ids


def load_v3_words_align(v3_path, needed_ids):
    """Return {id: (words_align, chars_align)}. chars_align is the v3
    phone-level timing source (list-of-lists; one inner list per word)."""
    out = {}
    with v3_path.open(encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            rid = r.get("id")
            if rid in needed_ids:
                out[rid] = (r.get("words_align"), r.get("chars_align"))
    return out


def v3_phones_from_chars(chars_align):
    """Flatten v3 chars_align → [[text, start, end], ...]. One entry per
    character (= phone-equivalent). Preserves time order."""
    if not chars_align:
        return []
    out = []
    for word_chars in chars_align:
        if not word_chars:
            continue
        for c in word_chars:
            t = (c.get("text") or "").strip()
            s = c.get("time_s")
            e = c.get("time_e")
            if not t or s is None or e is None:
                continue
            out.append([t, round(float(s), 4), round(float(e), 4)])
    return out


def load_v4_meta(v4_path, needed_ids):
    out = {}
    with v4_path.open(encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            rid = r.get("id")
            if rid in needed_ids:
                out[rid] = (r.get("text"), r.get("audio_length"), r.get("audio"))
    return out


def per_word_deltas(v3_wa, r1_words, r2_words, min_delta_ms):
    """Pair v3/r1/r2 words via Needleman-Wunsch global alignment on normalized
    text (prefix-stripped + lowercased). Emit divergences only for *matched*
    v3↔r2 pairs. r1 is paired independently against v3 and joined where both
    aligned to the same v3 index.

    word_idx in the emitted row is the position in r2_words (so the consumer
    can index back into utt_r2_words for local context display).
    """
    if not v3_wa or not r2_words:
        return []

    v3_text = [(w.get("text") or "").lower() for w in v3_wa]
    r2_norm = [(float(s), float(e), strip_prefix(l).lower()) for s, e, l in r2_words]
    r2_text = [t[2] for t in r2_norm]

    r1_norm = None
    v3_to_r1 = {}
    if r1_words:
        r1_norm = [(float(s), float(e), strip_prefix(l).lower()) for s, e, l in r1_words]
        r1_pairs = nw_align(v3_text, [t[2] for t in r1_norm])
        for (vi, ri, is_match) in r1_pairs:
            if is_match and vi is not None and ri is not None:
                v3_to_r1[vi] = ri

    pairs = nw_align(v3_text, r2_text)
    out = []
    for (vi, ri2, is_match) in pairs:
        if not is_match or vi is None or ri2 is None:
            continue
        v = v3_wa[vi]
        vs, ve = v.get("time_s"), v.get("time_e")
        if vs is None or ve is None:
            continue
        vs, ve = float(vs), float(ve)
        rs2, re2, vt = r2_norm[ri2]

        r1_blk = None
        r1_vals = None
        if r1_norm and vi in v3_to_r1:
            rs1, re1, _ = r1_norm[v3_to_r1[vi]]
            r1_blk = {"start": round(rs1, 4), "end": round(re1, 4)}
            r1_vals = (rs1, re1)

        d_v3_r2_s = abs(vs - rs2) * 1000
        d_v3_r2_e = abs(ve - re2) * 1000
        deltas = {
            "v3_r2_start": round(d_v3_r2_s, 1),
            "v3_r2_end": round(d_v3_r2_e, 1),
        }
        max_abs = max(d_v3_r2_s, d_v3_r2_e)

        if r1_vals is not None:
            rs1, re1 = r1_vals
            d_v3_r1_s = abs(vs - rs1) * 1000
            d_v3_r1_e = abs(ve - re1) * 1000
            d_r1_r2_s = abs(rs1 - rs2) * 1000
            d_r1_r2_e = abs(re1 - re2) * 1000
            deltas.update({
                "v3_r1_start": round(d_v3_r1_s, 1),
                "v3_r1_end": round(d_v3_r1_e, 1),
                "r1_r2_start": round(d_r1_r2_s, 1),
                "r1_r2_end": round(d_r1_r2_e, 1),
            })
            max_abs = max(max_abs, d_v3_r1_s, d_v3_r1_e, d_r1_r2_s, d_r1_r2_e)

        if max_abs < min_delta_ms:
            continue

        deltas["max_abs"] = round(max_abs, 1)
        out.append({
            "word_idx": ri2,  # position in r2_words → matches utt_r2_words
            "word": vt,
            "v3": {"start": round(vs, 4), "end": round(ve, 4)},
            "r1": r1_blk,
            "r2": {"start": round(rs2, 4), "end": round(re2, 4)},
            "deltas_ms": deltas,
        })
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", required=True, type=Path,
                    help="v3v4_map.jsonl from scan_v3v4.py")
    ap.add_argument("--v3-jsonl", required=True, type=Path)
    ap.add_argument("--v4-jsonl", required=True, type=Path,
                    help="v4 ParlaSpeech JSONL (used for utt text + duration)")
    ap.add_argument("--work", required=True, type=Path,
                    help="v4 $WORK dir containing aligned_r{1,2}_all/, corpus_all/")
    ap.add_argument("--out", type=Path, default=None,
                    help="default: <work>/meta/divergences.jsonl")
    ap.add_argument("--min-delta-ms", type=float, default=50.0,
                    help="skip word rows with max abs delta below this (ms). "
                         "Also used to pre-filter whole utterances via "
                         "r2_vs_v3.max_start_s / max_end_s. Default 50.")
    ap.add_argument("--limit", type=int, default=500,
                    help="global cap on output rows (0 = no cap). "
                         "Ignored when --per-tier is set. Default 500.")
    ap.add_argument("--per-tier", type=int, default=None,
                    help="cap per tier (fine 50-200ms, coarse 200-500ms, "
                         "catastrophic 500ms+). When set, output is a "
                         "balanced mix across tiers; --limit is ignored. "
                         "Typical: 500 (-> 1500 total).")
    ap.add_argument("--sort-by", choices=("max_delta", "utterance_sum"),
                    default="max_delta",
                    help="within each tier (or globally if --per-tier off): "
                         "max_delta ranks word rows by max_abs; "
                         "utterance_sum ranks utterances by cumulative "
                         "max_abs then flattens in-utt by max_abs desc.")
    ap.add_argument("--require-exact", action="store_true",
                    help="restrict to map entries with match_status=exact")
    ap.add_argument("--audio-ext", default="",
                    help="only index audio with this extension (.wav or .flac) "
                         "to speed indexing. Default: both.")
    a = ap.parse_args()

    t0 = time.monotonic()
    print(f"[start] {time.strftime('%Y-%m-%d %H:%M:%S')}")

    work = a.work
    out_path = a.out or (work / "meta" / "divergences.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    r1_root = work / "aligned_r1_all"
    r2_root = work / "aligned_r2_all"
    corpus_root = work / "corpus_all"

    print(f"[1/5] pre-filter map (min-delta-ms={a.min_delta_ms}"
          f"{', exact-only' if a.require_exact else ''})")
    kept_map, v3_ids, v4_ids = collect_needed_ids(
        a.map, a.min_delta_ms, a.require_exact)
    if not kept_map:
        print("       nothing survived pre-filter — exiting.")
        out_path.write_text("")
        print(f"[done] divergences_written=0 elapsed={time.monotonic()-t0:.0f}s")
        return

    print(f"[2/5] slurp v3 words_align for {len(v3_ids):,} ids: {a.v3_jsonl}")
    v3_wa_by_id = load_v3_words_align(a.v3_jsonl, v3_ids)
    print(f"       got words_align for {sum(1 for v in v3_wa_by_id.values() if v):,}")

    print(f"[3/5] slurp v4 meta for {len(v4_ids):,} ids: {a.v4_jsonl}")
    v4_meta_by_id = load_v4_meta(a.v4_jsonl, v4_ids)
    print(f"       got meta for {len(v4_meta_by_id):,}")

    print(f"[4/5] index TGs + audio under {work}")
    r1_idx = build_file_index(r1_root, (".TextGrid",))
    r2_idx = build_file_index(r2_root, (".TextGrid",))
    audio_suffixes = (a.audio_ext,) if a.audio_ext else (".wav", ".flac")
    wav_idx = build_file_index(corpus_root, audio_suffixes)
    print(f"       r1 TGs: {len(r1_idx):,}   r2 TGs: {len(r2_idx):,}   "
          f"audio: {len(wav_idx):,}")

    print(f"[5/5] per-word pairing on {len(kept_map):,} utterances")
    all_divs = []
    n_utts_with_divs = n_words = n_no_tg = 0
    report_every = max(1, len(kept_map) // 20)
    for i, rec in enumerate(kept_map):
        v4_id = rec["v4_id"]
        v3_id = rec["v3_id"]
        v3_entry = v3_wa_by_id.get(v3_id)
        if not v3_entry:
            continue
        v3_wa, v3_chars = v3_entry
        if not v3_wa:
            continue
        key = clean_key(v4_id)
        r2_tg = r2_idx.get(key)
        if not r2_tg:
            n_no_tg += 1
            continue
        r2_words = read_tg_words(r2_tg)
        if not r2_words:
            continue
        r2_phones = read_tg_phones(r2_tg) or []
        r1_tg = r1_idx.get(key)
        r1_words = read_tg_words(r1_tg) if r1_tg else None
        r1_phones = read_tg_phones(r1_tg) if r1_tg else []

        per_words = per_word_deltas(v3_wa, r1_words, r2_words, a.min_delta_ms)
        if not per_words:
            continue
        n_utts_with_divs += 1
        n_words += len(per_words)

        wav = wav_idx.get(key)
        audio_path = str(wav) if wav else None
        text, dur, _ = v4_meta_by_id.get(v4_id, (None, None, None))
        full_r2_words = [[strip_prefix(l), round(float(s), 4), round(float(e), 4)]
                         for s, e, l in r2_words]
        full_r1_words = (
            [[strip_prefix(l), round(float(s), 4), round(float(e), 4)]
             for s, e, l in r1_words] if r1_words else []
        )
        full_v3_words = [
            [(w.get("text") or ""),
             round(float(w.get("time_s") or 0.0), 4),
             round(float(w.get("time_e") or 0.0), 4)]
            for w in v3_wa
            if w.get("time_s") is not None and w.get("time_e") is not None
        ]
        full_r2_phones = [[strip_prefix(l), round(float(s), 4), round(float(e), 4)]
                          for s, e, l in r2_phones]
        full_r1_phones = [[strip_prefix(l), round(float(s), 4), round(float(e), 4)]
                          for s, e, l in r1_phones]
        full_v3_phones = v3_phones_from_chars(v3_chars)

        for w in per_words:
            syll_n = count_syll(w["word"])
            all_divs.append({
                "div_id": f"{v4_id}__w{w['word_idx']:03d}",
                "utterance_id": v4_id,
                "v3_id": v3_id,
                "parent": rec.get("parent", ""),
                "word": w["word"],
                "word_idx": w["word_idx"],
                "syll_n": syll_n,
                "syll_bucket": syll_bucket_of(syll_n),
                "tier": tier_of(w["deltas_ms"]["max_abs"]),
                "v3": w["v3"],
                "r1": w["r1"],
                "r2": w["r2"],
                "deltas_ms": w["deltas_ms"],
                "audio_path": audio_path,
                "audio_dur_s": round(float(dur), 3) if dur else None,
                "utt_text": text,
                "utt_v3_words": full_v3_words,
                "utt_r1_words": full_r1_words,
                "utt_r2_words": full_r2_words,
                "utt_v3_phones": full_v3_phones,
                "utt_r1_phones": full_r1_phones,
                "utt_r2_phones": full_r2_phones,
            })

        if (i + 1) % report_every == 0:
            pct = 100 * (i + 1) / len(kept_map)
            print(f"       ... {i+1:,}/{len(kept_map):,} ({pct:.0f}%)  "
                  f"utts_with_divs={n_utts_with_divs:,} words={n_words:,}  "
                  f"elapsed={time.monotonic()-t0:.0f}s", flush=True)

    print(f"       pairing done: utts={n_utts_with_divs:,}  "
          f"divergent words={n_words:,}  missing r2 TG={n_no_tg:,}")

    def _rank_within(group):
        if a.sort_by == "max_delta":
            return sorted(group,
                          key=lambda d: d["deltas_ms"]["max_abs"], reverse=True)
        by_utt = {}
        for d in group:
            by_utt.setdefault(d["utterance_id"], []).append(d)
        ranked_utts = sorted(
            by_utt.items(),
            key=lambda kv: sum(w["deltas_ms"]["max_abs"] for w in kv[1]),
            reverse=True,
        )
        out = []
        for _, words in ranked_utts:
            words.sort(key=lambda d: d["deltas_ms"]["max_abs"], reverse=True)
            out.extend(words)
        return out

    # Always write the full ranked set unconditionally.
    full_ranked = _rank_within(all_divs)

    with out_path.open("w", encoding="utf-8") as f:
        for d in full_ranked:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    utts_touched_full = len({d["utterance_id"] for d in full_ranked})
    print(f"       -> {out_path}  ({len(full_ranked):,} rows, {utts_touched_full:,} utts)  [full]")

    # Optional stratified / capped subset written alongside the main file.
    subset_rows = None
    subset_path = None
    if a.per_tier:
        n_syll = len(SYLL_BUCKETS)
        base = a.per_tier // n_syll
        extra = a.per_tier - base * n_syll   # give any remainder to syll1
        per_cell = {name: (base + (1 if i == 0 and extra else 0))
                    for i, (name, _, _) in enumerate(SYLL_BUCKETS)}
        out_rows = []
        tier_stats = {}
        print("       per-tier slice (--per-tier={}, syll buckets {}):".format(
            a.per_tier, "/".join(n for n, _, _ in SYLL_BUCKETS)))
        for tname, _, _ in TIER_BOUNDS:
            tier_group = [d for d in all_divs if d["tier"] == tname]
            kept_total = 0
            cells = []
            for sname, _, _ in SYLL_BUCKETS:
                cell = [d for d in tier_group if d["syll_bucket"] == sname]
                ranked_cell = _rank_within(cell)
                kept = ranked_cell[:per_cell[sname]]
                out_rows.extend(kept)
                kept_total += len(kept)
                cells.append((sname, len(cell), len(kept)))
            tier_stats[tname] = (len(tier_group), kept_total, cells)
        for tname, (pool, kept, cells) in tier_stats.items():
            print(f"         {tname:<13} pool={pool:,}  kept={kept:,}")
            for sname, p, k in cells:
                print(f"           {sname:<7} pool={p:,}  kept={k:,}")
        subset_rows = out_rows
        subset_path = (out_path.parent /
                       (out_path.stem + f"_pt{a.per_tier}" + out_path.suffix))
    elif a.limit:
        subset_rows = full_ranked[:a.limit]
        subset_path = (out_path.parent /
                       (out_path.stem + f"_lim{a.limit}" + out_path.suffix))

    if subset_rows is not None:
        with subset_path.open("w", encoding="utf-8") as f:
            for d in subset_rows:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        utts_touched_sub = len({d["utterance_id"] for d in subset_rows})
        print(f"       -> {subset_path}  ({len(subset_rows):,} rows, "
              f"{utts_touched_sub:,} utts)  [subset]")

    subset_n = len(subset_rows) if subset_rows is not None else None
    subset_label = f"  subset={subset_n:,}" if subset_n is not None else ""
    print(f"[done] full={len(full_ranked):,}{subset_label}  "
          f"elapsed={time.monotonic()-t0:.0f}s")


if __name__ == "__main__":
    main()
