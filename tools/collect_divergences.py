#!/usr/bin/env python3
"""Collect per-word alignment disagreements across v3 Kaldi, r1 MFA, r2 MFA.

Reads `v3v4_map.jsonl` from scan_v3v4.py + the v3 ParlaSpeech JSONL
(for `words_align`) + the v4 JSONL (for utt text + duration) + the r1/r2
MFA TextGrids under `$WORK/aligned_r{1,2}_all/`. For each v4 utterance
where r2 was compared and the utt-level max delta already crosses the
threshold, we pair words by position (same rule as scan_v3v4.compare_words)
and emit one row per word where max(start, end) delta over the three systems
exceeds --min-delta-ms.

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
    read_tg_words,
    strip_prefix,
)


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


def has_repeated_tokens(v3_wa):
    """True if any (lowercased) word text appears >1 times in v3_wa.
    Position-pairing collisions ride on this signal."""
    seen = set()
    for w in v3_wa or []:
        t = (w.get("text") or "").lower()
        if not t:
            continue
        if t in seen:
            return True
        seen.add(t)
    return False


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
    out = {}
    with v3_path.open(encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            rid = r.get("id")
            if rid in needed_ids:
                out[rid] = r.get("words_align")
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
    """Pair v3/r1/r2 words by position. Keep positions where v3 text ==
    r2 normalized text (prefix stripped + lower) AND max abs delta (ms)
    across any pair in {v3,r1,r2} is >= min_delta_ms.

    r1 is optional per-position: included when its normalized text matches
    v3's; otherwise None (we still keep the row if v3-vs-r2 clears the bar).
    """
    if not v3_wa or not r2_words:
        return []
    r2_norm = [(float(s), float(e), strip_prefix(l).lower()) for s, e, l in r2_words]
    r1_norm = None
    if r1_words:
        r1_norm = [(float(s), float(e), strip_prefix(l).lower()) for s, e, l in r1_words]
    n = min(len(v3_wa), len(r2_norm))
    out = []
    for i in range(n):
        v = v3_wa[i]
        vs, ve, vt = v.get("time_s"), v.get("time_e"), (v.get("text") or "").lower()
        if vs is None or ve is None or not vt:
            continue
        rs2, re2, rt2 = r2_norm[i]
        if vt != rt2:
            continue
        vs = float(vs)
        ve = float(ve)

        r1_blk = None
        r1_vals = None
        if r1_norm and i < len(r1_norm):
            rs1, re1, rt1 = r1_norm[i]
            if rt1 == vt:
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
            "word_idx": i,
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
    ap.add_argument("--sidecar-repeated", type=Path, default=None,
                    help="also write rows where the v3 text has repeated "
                         "word tokens (position-pairing is unreliable there). "
                         "Default: <out stem>.repeated.jsonl")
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
        v3_wa = v3_wa_by_id.get(v3_id)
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
        r1_tg = r1_idx.get(key)
        r1_words = read_tg_words(r1_tg) if r1_tg else None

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
        utt_repeated = has_repeated_tokens(v3_wa)

        for w in per_words:
            all_divs.append({
                "div_id": f"{v4_id}__w{w['word_idx']:03d}",
                "utterance_id": v4_id,
                "v3_id": v3_id,
                "parent": rec.get("parent", ""),
                "word": w["word"],
                "word_idx": w["word_idx"],
                "tier": tier_of(w["deltas_ms"]["max_abs"]),
                "utt_has_repeated_tokens": utt_repeated,
                "v3": w["v3"],
                "r1": w["r1"],
                "r2": w["r2"],
                "deltas_ms": w["deltas_ms"],
                "audio_path": audio_path,
                "audio_dur_s": round(float(dur), 3) if dur else None,
                "utt_text": text,
                "utt_r2_words": full_r2_words,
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

    if a.per_tier:
        out_rows = []
        tier_stats = {}
        for name, _, _ in TIER_BOUNDS:
            group = [d for d in all_divs if d["tier"] == name]
            ranked = _rank_within(group)
            kept = ranked[:a.per_tier]
            out_rows.extend(kept)
            tier_stats[name] = (len(group), len(kept))
        print("       per-tier slice (--per-tier={}):".format(a.per_tier))
        for name, (pool, kept) in tier_stats.items():
            print(f"         {name:<13} pool={pool:,}  kept={kept:,}")
    else:
        ranked = _rank_within(all_divs)
        out_rows = ranked[:a.limit] if a.limit else ranked

    with out_path.open("w", encoding="utf-8") as f:
        for d in out_rows:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    sidecar_path = a.sidecar_repeated or out_path.with_suffix(
        ".repeated" + out_path.suffix)
    rep_rows = [d for d in out_rows if d.get("utt_has_repeated_tokens")]
    with sidecar_path.open("w", encoding="utf-8") as f:
        for d in rep_rows:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    utts_touched = len({d["utterance_id"] for d in out_rows})
    print(f"       -> {out_path}")
    print(f"       -> {sidecar_path}  (repeated-token rows: {len(rep_rows):,})")
    print(f"[done] divergences_written={len(out_rows):,}/{len(all_divs):,}  "
          f"utts_touched={utts_touched:,}  "
          f"repeated_tokens={len(rep_rows):,}  "
          f"elapsed={time.monotonic()-t0:.0f}s")


if __name__ == "__main__":
    main()
