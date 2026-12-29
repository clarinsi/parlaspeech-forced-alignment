#!/usr/bin/env python3
"""Scan v3 ↔ v4 ParlaSpeech JSONL for equivalent segments and compare alignments.

v3 and v4 share the same source recordings but may be cut into different segments.
We match by parent-audio ID + overlapping `(audio_start, audio_end)` window inside
the same session, confirmed by same `Speaker_ID` and a word-Jaccard text-similarity
check. For each matched v4 utterance we then compare v3's Kaldi `words_align` field
against v4's MFA alignments from `aligned_r{1,2}_all/*.TextGrid`, pairing words by
position after stripping the `acr_/num_/abr_/sym_` dict prefix.

Writes:
  <out-map>              JSONL, one line per v4 utterance:
                           v4_id, v3_id, match_status, audio_overlap, text_similarity,
                           r1_vs_v3 { mae_start_s, mae_end_s, ... },
                           r2_vs_v3 { mae_start_s, mae_end_s, ... }
  <out-samples>.tar.gz   per word-threshold: N best + N worst by r2 mae_start_s,
                         filtered to MFA word count >= threshold. Flat layout:
                           {bucket}_{key}.TextGrid  (original-text / asr-gold
                                                      / filled-pauses / kaldi-v3
                                                      / mfa-r1-v4 / mfa-r2-v4 / review)
                           {bucket}_{key}.wav
                           manifest.csv
                         Bucket names: ge{T}_best / ge{T}_worst per threshold T.

One-off QA script. HR-focused but language-agnostic.
"""
import argparse
import csv
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import textgrid  # noqa: E402

PREFIX_RE = re.compile(r"^(acr|num|abr|sym|annotationspan|filledpause)_")
SIL = {"", "sil", "sp", "spn", "<eps>", "silence"}
_WORD_RE = re.compile(r"\w+", re.UNICODE)


def parent_of(audio_rel):
    """'Pm2I_V_CTSQ/Pm2I_V_CTSQ_2428.94-2446.62.flac' -> 'Pm2I_V_CTSQ'."""
    return audio_rel.split("/", 1)[0] if audio_rel else ""


def clean_key(e_id):
    """Mirror prepare.py key_of()."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", e_id)


def strip_prefix(w):
    m = PREFIX_RE.match(w)
    return w[len(m.group(0)):] if m else w


def tokenize(text):
    return _WORD_RE.findall((text or "").lower())


def text_sim(a, b):
    at, bt = set(tokenize(a)), set(tokenize(b))
    if not at or not bt:
        return 0.0
    return len(at & bt) / len(at | bt)


def overlap_frac(a, b):
    ov = max(0.0, min(a["a1"], b["a1"]) - max(a["a0"], b["a0"]))
    union = max(a["a1"], b["a1"]) - min(a["a0"], b["a0"])
    return ov / max(union, 1e-9)


def load_jsonl(path, limit=0):
    out = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def index_by_parent(rows):
    idx = defaultdict(list)
    for r in rows:
        parent = parent_of(r.get("audio") or "")
        if not parent:
            continue
        a0, a1 = r.get("audio_start"), r.get("audio_end")
        if a0 is None or a1 is None:
            continue
        si = r.get("speaker_info") or {}
        idx[parent].append({
            "id": r["id"],
            "a0": float(a0),
            "a1": float(a1),
            "text": r.get("text") or "",
            "speaker_id": si.get("Speaker_ID"),
            "text_id": si.get("Text_ID"),
            "date": si.get("Date"),
        })
    return idx


def find_matches(v4_idx, v3_idx, min_overlap=0.3):
    out = []
    for parent, v4_entries in v4_idx.items():
        v3_entries = v3_idx.get(parent, [])
        for v4e in v4_entries:
            rec = {
                "v4_id": v4e["id"],
                "parent": parent,
                "v4_times": [round(v4e["a0"], 2), round(v4e["a1"], 2)],
                "text_id": v4e.get("text_id"),
                "speaker_id": v4e.get("speaker_id"),
            }
            if not v3_entries:
                rec["v3_id"] = None
                rec["match_status"] = "no_v3_for_parent"
                out.append(rec)
                continue
            best, best_score = None, 0.0
            for v3e in v3_entries:
                sid_v4 = v4e.get("speaker_id")
                sid_v3 = v3e.get("speaker_id")
                if sid_v4 and sid_v3 and sid_v4 != sid_v3:
                    continue
                ov = overlap_frac(v4e, v3e)
                if ov < min_overlap:
                    continue
                ts = text_sim(v4e["text"], v3e["text"])
                score = 0.6 * ov + 0.4 * ts
                if score > best_score:
                    best_score = score
                    best = (v3e, ov, ts)
            if best is None:
                rec["v3_id"] = None
                rec["match_status"] = "no_overlap_candidate"
            else:
                v3e, ov, ts = best
                rec["v3_id"] = v3e["id"]
                rec["v3_times"] = [round(v3e["a0"], 2), round(v3e["a1"], 2)]
                rec["audio_overlap"] = round(ov, 3)
                rec["text_similarity"] = round(ts, 3)
                rec["match_score"] = round(best_score, 3)
                rec["match_status"] = ("exact" if (ov > 0.99 and ts > 0.95)
                                       else "partial")
            out.append(rec)
    return out


def read_tg_words(tg_path):
    try:
        tiers = textgrid.read(str(tg_path))
        words = textgrid.tier(tiers, "words")
    except Exception:
        return None
    return [(s, e, lab) for s, e, lab in words
            if (lab or "").strip() and (lab or "").strip().lower() not in SIL]


def read_tg_phones(tg_path):
    try:
        tiers = textgrid.read(str(tg_path))
        phones = textgrid.tier(tiers, "phones")
    except Exception:
        return None
    return [(s, e, lab) for s, e, lab in phones
            if (lab or "").strip() and (lab or "").strip().lower() not in SIL]


def build_file_index(root, suffixes):
    """Recursively index files under root by stem. First-wins per stem."""
    idx = {}
    if not root.is_dir():
        return idx
    for suf in suffixes:
        for p in root.rglob(f"*{suf}"):
            idx.setdefault(p.stem, p)
    return idx


def compare_words(v3_wa, mfa_words):
    """v3_wa list of {text, time_s, time_e}; mfa_words list of (s, e, lab).
    Pair by position after prefix-strip + lowercase; skip mismatches.
    """
    if not v3_wa or not mfa_words:
        return None
    mfa_norm = [(s, e, strip_prefix(l).lower()) for s, e, l in mfa_words]
    n = min(len(v3_wa), len(mfa_norm))
    ds, de, nm = [], [], 0
    for i in range(n):
        v = v3_wa[i]
        m = mfa_norm[i]
        v_text = (v.get("text") or "").lower()
        if not v_text or v_text != m[2]:
            continue
        v_s, v_e = v.get("time_s"), v.get("time_e")
        if v_s is None or v_e is None:
            continue
        ds.append(abs(m[0] - float(v_s)))
        de.append(abs(m[1] - float(v_e)))
        nm += 1
    if not ds:
        return None
    return {
        "n_v3_words": len(v3_wa),
        "n_mfa_words": len(mfa_norm),
        "n_matched": nm,
        "mae_start_s": round(sum(ds) / len(ds), 4),
        "mae_end_s": round(sum(de) / len(de), 4),
        "max_start_s": round(max(ds), 4),
        "max_end_s": round(max(de), 4),
    }


def pack_sample(stage, bucket, rec, v4_lookup, v3_wa_by_id, r1_idx, r2_idx, wav_idx):
    """Build 7-tier TG + copy wav into stage. Return manifest row or None.

    Tiers always present (missing source → single 'n/a' interval + warning):
      original-text, asr-gold, filled-pauses, kaldi-v3, mfa-r1-v4, mfa-r2-v4, review
    """
    v4_id = rec["v4_id"]
    key = clean_key(v4_id)
    v4rec = v4_lookup.get(v4_id) or {}
    orig_text = v4rec.get("text") or ""
    dur = float(v4rec.get("audio_length") or 0.0)

    # --- collect intervals; None = source absent (triggers n/a tier) ---

    orig_iv = [(0.0, dur, orig_text)] if dur > 0 else None

    asr_ivs = None
    for w in (v4rec.get("words") or []):
        t_s, t_e = w.get("time_s"), w.get("time_e")
        if t_s is None or t_e is None:
            continue
        c_s, c_e = w.get("char_s"), w.get("char_e")
        label = orig_text[c_s:c_e] if (c_s is not None and c_e is not None) else ""
        if asr_ivs is None:
            asr_ivs = []
        asr_ivs.append((float(t_s), float(t_e), label))

    v3_wa = v3_wa_by_id.get(rec["v3_id"])
    v3_ivs = None
    if v3_wa:
        ivs = [(float(w["time_s"]), float(w["time_e"]), w.get("text", ""))
               for w in v3_wa
               if w.get("time_s") is not None and w.get("time_e") is not None]
        if ivs:
            v3_ivs = ivs

    # None = TG path absent; [] = TG present but no aligned words
    r1_tg = r1_idx.get(key)
    r2_tg = r2_idx.get(key)
    r1_all = read_tg_words(r1_tg) or [] if r1_tg else None
    r2_all = read_tg_words(r2_tg) or [] if r2_tg else None

    # filled-pauses: dedicated JSONL key; empty list if absent/empty
    fp_ivs = []
    for w in (v4rec.get("filled_pause") or []):
        t_s, t_e = w.get("time_s"), w.get("time_e")
        if t_s is None or t_e is None:
            continue
        fp_ivs.append((float(t_s), float(t_e), w.get("text", "")))

    # --- xmax across all available sources ---
    xmax = dur
    for ivs_set in (asr_ivs, v3_ivs, r1_all, r2_all, fp_ivs):
        if ivs_set:
            xmax = max(xmax, max(e for _, e, _ in ivs_set))

    if xmax <= 0:
        return None

    def na():
        return [(0.0, xmax, "n/a")]

    # --- build 7 fixed tiers ---
    missing = []
    tiers = []

    if orig_iv:
        tiers.append(("original-text", orig_iv))
    else:
        missing.append("original-text")
        tiers.append(("original-text", na()))

    if asr_ivs is not None:
        tiers.append(("asr-gold", asr_ivs))
    else:
        missing.append("asr-gold")
        tiers.append(("asr-gold", na()))

    tiers.append(("filled-pauses", fp_ivs))  # empty = no FPs, not an error

    if v3_ivs is not None:
        tiers.append(("kaldi-v3", v3_ivs))
    else:
        missing.append("kaldi-v3")
        tiers.append(("kaldi-v3", na()))

    if r1_all is not None:
        tiers.append(("mfa-r1-v4", r1_all))
    else:
        missing.append("mfa-r1-v4")
        tiers.append(("mfa-r1-v4", na()))

    if r2_all is not None:
        tiers.append(("mfa-r2-v4", r2_all))
    else:
        missing.append("mfa-r2-v4")
        tiers.append(("mfa-r2-v4", na()))

    tiers.append(("review", []))

    if missing:
        print(f"  [warn] {v4_id}: missing tiers: {', '.join(missing)}", flush=True)

    stem = f"{bucket}_{key}"
    textgrid.write(str(stage / f"{stem}.TextGrid"), xmax, tiers)

    wav = wav_idx.get(key)
    if wav and wav.exists():
        shutil.copy(str(wav), str(stage / f"{stem}{wav.suffix}"))

    return {
        "bucket": bucket, "v4_id": v4_id, "v3_id": rec["v3_id"],
        "parent": rec.get("parent", ""),
        "audio_overlap": rec.get("audio_overlap", ""),
        "text_similarity": rec.get("text_similarity", ""),
        "r1_mae_start": rec.get("r1_vs_v3", {}).get("mae_start_s", ""),
        "r2_mae_start": rec.get("r2_vs_v3", {}).get("mae_start_s", ""),
        "n_matched_r2": rec.get("r2_vs_v3", {}).get("n_matched", ""),
        "n_mfa_words_r2": rec.get("r2_vs_v3", {}).get("n_mfa_words", ""),
        "wav": wav.name if wav else "",
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v3-jsonl", required=True, type=Path)
    ap.add_argument("--v4-jsonl", required=True, type=Path)
    ap.add_argument("--work", required=True, type=Path,
                    help="v4 $WORK dir (aligned_r{1,2}_all/, corpus_all/)")
    ap.add_argument("--out-map", type=Path, default=None,
                    help="default: <work>/meta/v3v4_map.jsonl")
    ap.add_argument("--out-samples", type=Path, default=None,
                    help="default: <work>/meta/v3v4_samples.tar.gz")
    ap.add_argument("--n-samples", type=int, default=5,
                    help="best + worst per word-threshold bucket (default: 5)")
    ap.add_argument("--word-thresholds", type=int, nargs="+", default=[5, 10],
                    help="min MFA word counts; one best+worst pack per "
                         "threshold (default: 5 10)")
    ap.add_argument("--limit-v3", type=int, default=0)
    ap.add_argument("--limit-v4", type=int, default=0)
    ap.add_argument("--min-overlap", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-samples", action="store_true",
                    help="skip tar.gz packaging (map JSONL only)")
    a = ap.parse_args()
    t0 = time.monotonic()
    print(f"[start] {time.strftime('%Y-%m-%d %H:%M:%S')}")
    random.seed(a.seed)

    work = a.work
    out_map = a.out_map or (work / "meta" / "v3v4_map.jsonl")
    out_tar = a.out_samples or (work / "meta" / "v3v4_samples.tar.gz")
    out_map.parent.mkdir(parents=True, exist_ok=True)

    r1_root = work / "aligned_r1_all"
    r2_root = work / "aligned_r2_all"
    corpus_root = work / "corpus_all"

    print(f"[1/6] load v3 jsonl: {a.v3_jsonl}")
    v3_rows = load_jsonl(a.v3_jsonl, limit=a.limit_v3)
    print(f"       {len(v3_rows):,} entries")

    print(f"[2/6] load v4 jsonl: {a.v4_jsonl}")
    v4_rows = load_jsonl(a.v4_jsonl, limit=a.limit_v4)
    print(f"       {len(v4_rows):,} entries")

    print(f"[3/6] index by parent audio")
    v3_idx = index_by_parent(v3_rows)
    v4_idx = index_by_parent(v4_rows)
    print(f"       v3 parents: {len(v3_idx):,}   v4 parents: {len(v4_idx):,}   "
          f"parents in both: {len(v3_idx.keys() & v4_idx.keys()):,}")

    print(f"[4/6] match v4 → v3 (min-overlap={a.min_overlap})")
    matches = find_matches(v4_idx, v3_idx, min_overlap=a.min_overlap)
    n_matched = sum(1 for m in matches if m.get("v3_id"))
    n_exact = sum(1 for m in matches if m.get("match_status") == "exact")
    print(f"       matched: {n_matched:,} / {len(matches):,}  "
          f"(exact: {n_exact:,}, partial: {n_matched - n_exact:,})")

    # Free the full row lists for indexing; keep minimal lookups.
    v4_lookup = {r["id"]: {"text": r.get("text"),
                            "audio_length": r.get("audio_length"),
                            "words": r.get("words"),
                            "filled_pause": r.get("filled_pause")}
                  for r in v4_rows}
    v3_wa_by_id = {r["id"]: r.get("words_align") for r in v3_rows}
    del v4_rows, v3_rows, v3_idx, v4_idx

    print(f"[5/6] index TGs and compare alignments")
    r1_idx = build_file_index(r1_root, (".TextGrid",))
    r2_idx = build_file_index(r2_root, (".TextGrid",))
    print(f"       r1 TGs: {len(r1_idx):,}   r2 TGs: {len(r2_idx):,}")

    n_cmp_r1 = n_cmp_r2 = 0
    report_every = max(1, len(matches) // 20)
    for i, rec in enumerate(matches):
        if not rec.get("v3_id"):
            continue
        v3_wa = v3_wa_by_id.get(rec["v3_id"])
        if not v3_wa:
            continue
        key = clean_key(rec["v4_id"])
        if key in r1_idx:
            r1_w = read_tg_words(r1_idx[key])
            cmp1 = compare_words(v3_wa, r1_w) if r1_w else None
            if cmp1:
                rec["r1_vs_v3"] = cmp1
                n_cmp_r1 += 1
        if key in r2_idx:
            r2_w = read_tg_words(r2_idx[key])
            cmp2 = compare_words(v3_wa, r2_w) if r2_w else None
            if cmp2:
                rec["r2_vs_v3"] = cmp2
                n_cmp_r2 += 1
        if (i + 1) % report_every == 0:
            pct = 100 * (i + 1) / len(matches)
            print(f"       ... {i+1:,}/{len(matches):,} ({pct:.0f}%)  "
                  f"r1={n_cmp_r1:,} r2={n_cmp_r2:,}  "
                  f"elapsed={time.monotonic()-t0:.0f}s", flush=True)

    with out_map.open("w", encoding="utf-8") as f:
        for rec in matches:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"       r1 compared: {n_cmp_r1:,}   r2 compared: {n_cmp_r2:,}")
    print(f"       -> {out_map}")

    if a.no_samples:
        print(f"[done] matched={n_matched:,} r1={n_cmp_r1:,} r2={n_cmp_r2:,} "
              f"elapsed={time.monotonic()-t0:.0f}s")
        return

    thresholds = sorted(set(a.word_thresholds))
    print(f"[6/6] package {a.n_samples} best + {a.n_samples} worst by r2 "
          f"mae_start_s per word-threshold {thresholds}")
    scored = [r for r in matches
              if r.get("r2_vs_v3", {}).get("mae_start_s") is not None
              and r.get("r2_vs_v3", {}).get("n_mfa_words") is not None]
    scored.sort(key=lambda r: r["r2_vs_v3"]["mae_start_s"])
    print(f"       scored pool: {len(scored):,}")

    buckets = []
    for t in thresholds:
        tier = [r for r in scored if r["r2_vs_v3"]["n_mfa_words"] >= t]
        best = tier[:a.n_samples]
        worst_candidates = tier[-a.n_samples:]
        best_ids = {r["v4_id"] for r in best}
        worst = [r for r in worst_candidates if r["v4_id"] not in best_ids]
        print(f"       >={t} words: pool={len(tier):,}  best={len(best)}  "
              f"worst={len(worst)}")
        buckets.append((f"ge{t}_best", best))
        buckets.append((f"ge{t}_worst", worst))

    stage = work / "meta" / "_v3v4_samples_stage"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)

    print(f"       indexing corpus_all audio ...")
    wav_idx = build_file_index(corpus_root, (".wav", ".flac"))
    print(f"       audio files: {len(wav_idx):,}")

    manifest_rows = []
    for bucket, items in buckets:
        for rec in items:
            row = pack_sample(stage, bucket, rec, v4_lookup, v3_wa_by_id,
                              r1_idx, r2_idx, wav_idx)
            if row:
                manifest_rows.append(row)

    if manifest_rows:
        mpath = stage / "manifest.csv"
        with mpath.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
            w.writeheader()
            w.writerows(manifest_rows)

    subprocess.run(["tar", "-czf", str(out_tar), "-C", str(stage), "."],
                   check=True)
    size_mb = os.path.getsize(out_tar) / 1e6
    print(f"       -> {out_tar} ({size_mb:.1f} MB)")
    shutil.rmtree(stage)

    print(f"[done] matched={n_matched:,} r1={n_cmp_r1:,} r2={n_cmp_r2:,} "
          f"samples={len(manifest_rows)} elapsed={time.monotonic()-t0:.0f}s")


if __name__ == "__main__":
    main()
