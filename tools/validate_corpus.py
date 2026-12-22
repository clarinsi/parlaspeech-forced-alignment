#!/usr/bin/env python3
"""
validate_corpus.py — ParlaSpeech JSONL sanity check + descriptive statistics.

Usage:
    python tools/validate_corpus.py ParlaSpeech-HR.v4.0.jsonl [--lang hr]
                                    [--phonemes tools/phonemes/hr.json]
                                    [--out ivan_dev/logs/]

Outputs to <out>/validate_<lang>_<YYYYMMDD>/:
    report.md        — full human-readable report
    anomalies.jsonl  — one line per schema issue (machine-readable)
    word_dist.json   — {word: count} sorted by frequency
    char_dist.json   — {char: count} sorted by frequency

No external dependencies — stdlib only.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Schema constants
# ---------------------------------------------------------------------------

REQUIRED_FIELDS = [
    "id", "text", "audio", "audio_length",
    "audio_start", "audio_end", "speaker_info", "words",
]

GENDER_OK      = {"M", "F", "-"}
MP_OK          = {"MP", "notMP", "-"}
MINISTER_OK    = {"Minister", "notMinister", "-"}
ROLE_OK        = {"Regular", "Guest", "-"}
YEAR_RE        = re.compile(r"^\d{4}$")
SENTIMENT_3_OK = {"Positive", "Neutral", "Negative"}
SENTIMENT_6_OK = {
    "Strongly Positive", "Positive", "Neutral Positive",
    "Neutral Negative", "Negative", "Strongly Negative", "Neutral",
}

# ---------------------------------------------------------------------------
# Per-record schema check
# ---------------------------------------------------------------------------

def _check(rec: dict) -> list[dict]:
    issues: list[dict] = []

    def flag(field, cat, reason, value=None):
        issues.append({"field": field, "category": cat,
                        "reason": reason, "value": value})

    for f in REQUIRED_FIELDS:
        if f not in rec:
            flag(f, "missing_field", "required field absent")

    # audio interval consistency
    a0 = rec.get("audio_start")
    a1 = rec.get("audio_end")
    al = rec.get("audio_length")
    if isinstance(a0, (int, float)) and isinstance(a1, (int, float)):
        if a1 <= a0:
            flag("audio_interval", "range_error",
                 f"audio_end ({a1}) <= audio_start ({a0})", [a0, a1])
        if isinstance(al, (int, float)):
            expected = round(a1 - a0, 6)
            if abs(al - expected) > 0.05:
                flag("audio_length", "length_mismatch",
                     f"audio_length={al:.4f} but end-start={expected:.4f}", al)
    if isinstance(al, (int, float)) and al <= 0:
        flag("audio_length", "range_error", f"audio_length={al} <= 0", al)

    # words[] char offsets
    text = rec.get("text", "")
    tlen = len(text) if isinstance(text, str) else 0
    words = rec.get("words")
    if isinstance(words, list):
        for n, w in enumerate(words):
            if not isinstance(w, dict):
                flag(f"words[{n}]", "type_error", "word entry is not a dict")
                continue
            cs, ce = w.get("char_s"), w.get("char_e")
            if isinstance(cs, int) and isinstance(ce, int):
                if cs < 0 or ce > tlen or cs >= ce:
                    flag(f"words[{n}].char_offset", "range_error",
                         f"char_s={cs} char_e={ce} text_len={tlen}")

    # alignment arrays length vs words
    n_words = len(words) if isinstance(words, list) else None
    for arr_name in ("words_align", "chars_align"):
        arr = rec.get(arr_name)
        if arr is not None and isinstance(arr, list) and n_words is not None:
            if len(arr) != n_words:
                flag(arr_name, "length_mismatch",
                     f"len({arr_name})={len(arr)} != len(words)={n_words}")

    # speaker_info enums
    si = rec.get("speaker_info")
    if isinstance(si, dict):
        for key, allowed in [
            ("Speaker_gender",   GENDER_OK),
            ("Speaker_MP",       MP_OK),
            ("Speaker_minister", MINISTER_OK),
            ("Speaker_role",     ROLE_OK),
        ]:
            v = si.get(key)
            if v is not None and v not in allowed:
                flag(f"speaker_info.{key}", "enum_error",
                     f"got {v!r}", v)
        birth = si.get("Speaker_birth")
        if (birth is not None and birth != "-"
                and not (isinstance(birth, str) and YEAR_RE.match(birth))):
            flag("speaker_info.Speaker_birth", "format_error",
                 f"expected 4-digit year or '-', got {birth!r}", birth)

    # sentiment block
    sent = rec.get("sentiment")
    if isinstance(sent, dict):
        logit = sent.get("ParlaSent_logit")
        if logit is not None:
            if isinstance(logit, bool) or not isinstance(logit, (int, float)):
                flag("sentiment.ParlaSent_logit", "type_error",
                     f"expected float, got {type(logit).__name__}", logit)
        s3 = sent.get("ParlaSent_3")
        if s3 is not None and isinstance(s3, str) and s3 not in SENTIMENT_3_OK:
            flag("sentiment.ParlaSent_3", "enum_error", f"got {s3!r}", s3)
        s6 = sent.get("ParlaSent_6")
        if s6 is not None and isinstance(s6, str) and s6 not in SENTIMENT_6_OK:
            flag("sentiment.ParlaSent_6", "enum_error", f"got {s6!r}", s6)

    return issues


# ---------------------------------------------------------------------------
# Descriptive statistics helpers
# ---------------------------------------------------------------------------

def _pct_stats(data: list) -> dict:
    if not data:
        return {}
    s = sorted(data)
    n = len(s)

    def pct(p: float) -> float:
        idx = (p / 100) * (n - 1)
        lo, hi = int(idx), min(int(idx) + 1, n - 1)
        return s[lo] + (s[hi] - s[lo]) * (idx - lo)

    return {
        "n":    n,
        "mean": statistics.mean(data),
        "std":  statistics.stdev(data) if n > 1 else 0.0,
        "min":  s[0],
        "p5":   pct(5),
        "p25":  pct(25),
        "p50":  pct(50),
        "p75":  pct(75),
        "p95":  pct(95),
        "max":  s[-1],
    }


def _stat_md(lines: list, st: dict, fmt: str = ".2f") -> None:
    if not st:
        lines.append("No data.")
        return
    rows = [
        ("n",            st["n"],   ","),
        ("mean",         st["mean"], fmt),
        ("std",          st["std"],  fmt),
        ("min",          st["min"],  fmt),
        ("p5",           st["p5"],   fmt),
        ("p25",          st["p25"],  fmt),
        ("median (p50)", st["p50"],  fmt),
        ("p75",          st["p75"],  fmt),
        ("p95",          st["p95"],  fmt),
        ("max",          st["max"],  fmt),
    ]
    lines.append("| stat | value |")
    lines.append("|---|---|")
    for label, val, f in rows:
        lines.append(f"| {label} | {format(val, f)} |")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _infer_lang(name: str) -> str:
    m = re.search(r"ParlaSpeech[-_]([A-Za-z]{2,3})", name, re.IGNORECASE)
    return m.group(1).lower() if m else "xx"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jsonl", type=Path, help="ParlaSpeech JSONL file")
    ap.add_argument("--lang", default=None,
                    help="language code (default: inferred from filename)")
    ap.add_argument("--phonemes", type=Path, default=None,
                    help="phoneme JSON for normalisation audit "
                         "(default: tools/phonemes/<lang>.json)")
    ap.add_argument("--out", type=Path, default=Path("ivan_dev/logs"),
                    help="output root directory (default: ivan_dev/logs)")
    args = ap.parse_args()
    t0 = time.monotonic()
    print(f"[start] {time.strftime('%Y-%m-%d %H:%M:%S')}")

    if not args.jsonl.exists():
        print(f"[error] file not found: {args.jsonl}", file=sys.stderr)
        return 1

    lang    = args.lang or _infer_lang(args.jsonl.name)
    today   = date.today().strftime("%Y%m%d")
    out_dir = args.out / f"validate_{lang}_{today}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # phoneme map for normalisation audit
    phoneme_path = args.phonemes or Path(f"tools/phonemes/{lang}.json")
    char_map: dict[str, str] = {}
    if phoneme_path.exists():
        char_map = json.loads(phoneme_path.read_text(encoding="utf-8")).get("map", {})
        print(f"[phonemes] loaded {len(char_map)} char mappings from {phoneme_path}")
    else:
        print(f"[phonemes] not found at {phoneme_path} — normalisation audit skipped")

    # -----------------------------------------------------------------------
    # Accumulators
    # -----------------------------------------------------------------------
    n_records        = 0
    n_anomaly_recs   = 0
    total_seconds    = 0.0
    dates_seen: list[str] = []

    # gender / party / topic / sentiment
    gender_utt: Counter    = Counter()
    gender_sec: Counter    = Counter()
    party_counts: Counter  = Counter()
    topic_counts: Counter  = Counter()
    topic_prob:   Counter  = Counter()   # sum of probs per topic
    sent3: Counter         = Counter()
    sent6: Counter         = Counter()
    sent_logit_sum         = 0.0
    sent_logit_n           = 0

    # utterance-level distributions
    words_per_utt: list[int]   = []
    audio_lens:    list[float] = []

    # filled pauses
    fp_total     = 0
    fp_utt_count = 0

    # frequency distributions
    word_ctr: Counter = Counter()
    char_ctr: Counter = Counter()

    # phoneme hits — cap word set at 2000 per char to bound RAM
    phon_hits: dict[str, dict] = {c: {"count": 0, "words": set()}
                                   for c in char_map}

    # speaker accumulators (for within-speaker invariant check)
    speaker_ids: set[str]                      = set()
    spk_gender: dict[str, Counter]             = defaultdict(Counter)
    spk_birth:  dict[str, Counter]             = defaultdict(Counter)
    # birth year histogram (one entry per speaker based on their modal year)
    # — built after the loop from spk_birth modals

    # all schema anomalies collected here
    all_anomalies: list[dict] = []

    # -----------------------------------------------------------------------
    # Single streaming pass
    # -----------------------------------------------------------------------
    print(f"[scan] {args.jsonl}  ({args.jsonl.stat().st_size / 1e9:.2f} GB)")
    with args.jsonl.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                all_anomalies.append({
                    "lineno": lineno, "id": None,
                    "field": "__json__", "category": "parse_error",
                    "reason": str(e), "value": None,
                })
                continue

            n_records += 1
            rid = rec.get("id", f"line:{lineno}")

            # --- schema check
            issues = _check(rec)
            if issues:
                n_anomaly_recs += 1
                for iss in issues:
                    all_anomalies.append({"lineno": lineno, "id": rid, **iss})

            # --- audio length
            al = rec.get("audio_length")
            if isinstance(al, (int, float)) and al > 0:
                total_seconds += al
                audio_lens.append(float(al))

            # --- speaker_info
            si = rec.get("speaker_info") or {}
            gender = si.get("Speaker_gender") or "unknown"
            if gender == "-":
                gender = "unknown"
            gender_utt[gender] += 1
            if isinstance(al, (int, float)) and al > 0:
                gender_sec[gender] += al

            party = si.get("Speaker_party") or "-"
            party_counts[party] += 1

            sid = si.get("Speaker_ID")
            if sid and sid != "-":
                speaker_ids.add(sid)
                g = si.get("Speaker_gender")
                if g and g not in ("-", None):
                    spk_gender[sid][g] += 1
                b = si.get("Speaker_birth")
                if b and b != "-" and isinstance(b, str) and YEAR_RE.match(b):
                    spk_birth[sid][b] += 1

            d = si.get("Date")
            if isinstance(d, str) and len(d) == 10:
                dates_seen.append(d)

            # --- CAP topic
            cap = rec.get("cap") or {}
            topic = cap.get("topic")
            if topic:
                topic_counts[topic] += 1
                prob = cap.get("prob")
                if isinstance(prob, (int, float)):
                    topic_prob[topic] += prob

            # --- sentiment
            sent = rec.get("sentiment") or {}
            s3 = sent.get("ParlaSent_3")
            if s3:
                sent3[s3] += 1
            s6 = sent.get("ParlaSent_6")
            if s6:
                sent6[s6] += 1
            logit = sent.get("ParlaSent_logit")
            if isinstance(logit, (int, float)) and not isinstance(logit, bool):
                sent_logit_sum += logit
                sent_logit_n   += 1

            # --- words per utterance
            words = rec.get("words")
            if isinstance(words, list):
                words_per_utt.append(len(words))

            # --- filled pauses
            fps = rec.get("filled_pauses")
            if isinstance(fps, list) and fps:
                fp_total     += len(fps)
                fp_utt_count += 1

            # --- text frequencies + phoneme audit
            text = rec.get("text") or ""
            if isinstance(text, str) and text:
                tl = text.lower()
                for w in tl.split():
                    word_ctr[w] += 1
                for c in tl:
                    if c.isalpha():
                        char_ctr[c] += 1
                # phoneme hits: check only chars that actually appear in this text
                for c in set(tl) & phon_hits.keys():
                    cnt = tl.count(c)
                    phon_hits[c]["count"] += cnt
                    ws = phon_hits[c]["words"]
                    if len(ws) < 2000:
                        for w in tl.split():
                            if c in w:
                                ws.add(w)

            if n_records % 100_000 == 0:
                print(f"  ... {n_records:,} records · "
                      f"{total_seconds/3600:.1f} h · "
                      f"{len(all_anomalies):,} anomalies", flush=True)

    # -----------------------------------------------------------------------
    # Within-speaker invariant check (folded — resolved from accumulators)
    # -----------------------------------------------------------------------
    ws_conflicts: list[dict] = []
    for field_key, acc in (("Speaker_gender", spk_gender),
                            ("Speaker_birth",  spk_birth)):
        for sid, cnt in acc.items():
            if len(cnt) <= 1:
                continue
            modal = cnt.most_common(1)[0][0]
            n_conflict = sum(v for k, v in cnt.items() if k != modal)
            ws_conflicts.append({
                "speaker_id": sid, "field": field_key,
                "modal": modal, "values": dict(cnt),
                "n_non_modal_records": n_conflict,
            })
            all_anomalies.append({
                "lineno": None, "id": None,
                "field": f"speaker_info.{field_key}",
                "category": "within_speaker_conflict",
                "reason": (f"Speaker_ID {sid!r} has multiple values {dict(cnt)}; "
                           f"modal={modal!r}"),
                "value": dict(cnt),
            })

    # birth year histogram — one per unique speaker using their modal year
    birth_hist: Counter = Counter()
    for sid, cnt in spk_birth.items():
        birth_hist[cnt.most_common(1)[0][0]] += 1

    # -----------------------------------------------------------------------
    # Write machine-readable outputs
    # -----------------------------------------------------------------------
    anom_path = out_dir / "anomalies.jsonl"
    with anom_path.open("w", encoding="utf-8") as fh:
        for a in all_anomalies:
            fh.write(json.dumps(a, ensure_ascii=False) + "\n")

    word_dist_path = out_dir / "word_dist.json"
    char_dist_path = out_dir / "char_dist.json"
    with word_dist_path.open("w", encoding="utf-8") as fh:
        json.dump(dict(word_ctr.most_common()), fh, ensure_ascii=False, indent=1)
    with char_dist_path.open("w", encoding="utf-8") as fh:
        json.dump(dict(char_ctr.most_common()), fh, ensure_ascii=False, indent=1)

    # -----------------------------------------------------------------------
    # Compute summary stats
    # -----------------------------------------------------------------------
    wpu_st  = _pct_stats(words_per_utt)
    al_st   = _pct_stats(audio_lens)
    total_h = total_seconds / 3600
    date_lo = min(dates_seen) if dates_seen else "?"
    date_hi = max(dates_seen) if dates_seen else "?"
    mean_logit = sent_logit_sum / sent_logit_n if sent_logit_n else None

    anom_cat_ctr: Counter   = Counter(a["category"] for a in all_anomalies)
    anom_field_ctr: Counter = Counter(a["field"]    for a in all_anomalies)

    # -----------------------------------------------------------------------
    # Build report.md
    # -----------------------------------------------------------------------
    L: list[str] = []
    A = L.append

    A(f"# ParlaSpeech {lang.upper()} — corpus validation report")
    A(f"")
    A(f"| | |")
    A(f"|---|---|")
    A(f"| File | `{args.jsonl}` |")
    A(f"| Lang | {lang.upper()} |")
    A(f"| Run date | {date.today().isoformat()} |")
    A(f"| Total records | {n_records:,} |")
    A(f"| Records with anomalies | {n_anomaly_recs:,} "
      f"({100*n_anomaly_recs/max(n_records,1):.2f}%) |")
    A(f"| Total anomaly entries | {len(all_anomalies):,} |")
    A(f"")
    A(f"---")
    A(f"")

    # 1. Schema anomalies
    A(f"## 1. Schema anomalies")
    A(f"")
    if not all_anomalies:
        A(f"No anomalies found.")
    else:
        A(f"### By category")
        A(f"")
        A(f"| category | count |")
        A(f"|---|---:|")
        for cat, n in anom_cat_ctr.most_common():
            A(f"| {cat} | {n:,} |")
        A(f"")
        A(f"### By field (top 20)")
        A(f"")
        A(f"| field | count |")
        A(f"|---|---:|")
        for field, n in anom_field_ctr.most_common(20):
            A(f"| `{field}` | {n:,} |")
    A(f"")
    A(f"Full anomaly list: `{anom_path.name}`")
    A(f"")
    A(f"---")
    A(f"")

    # 2. Corpus overview
    A(f"## 2. Corpus overview")
    A(f"")
    A(f"| | |")
    A(f"|---|---|")
    A(f"| Total utterances | {n_records:,} |")
    A(f"| Total audio | **{total_h:.2f} h** ({total_seconds/60:.0f} min) |")
    A(f"| Date range | {date_lo} → {date_hi} |")
    A(f"| Unique speakers | {len(speaker_ids):,} |")
    A(f"| Unique parties | {len(party_counts):,} |")
    A(f"| Unique CAP topics | {len(topic_counts):,} |")
    A(f"")
    A(f"---")
    A(f"")

    # 3. Gender split
    A(f"## 3. Gender split")
    A(f"")
    A(f"| gender | utterances | % utt | hours | % hours |")
    A(f"|---|---:|---:|---:|---:|")
    for g in sorted(gender_utt):
        u = gender_utt[g]
        h = gender_sec[g] / 3600
        A(f"| {g} | {u:,} | {100*u/max(n_records,1):.1f} "
          f"| {h:.2f} | {100*gender_sec[g]/max(total_seconds,1):.1f} |")
    A(f"")
    A(f"---")
    A(f"")

    # 4. Party distribution
    A(f"## 4. Party distribution (top 30)")
    A(f"")
    A(f"| party | utterances | % |")
    A(f"|---|---:|---:|")
    for party, n in party_counts.most_common(30):
        A(f"| {party} | {n:,} | {100*n/max(n_records,1):.1f} |")
    A(f"")
    A(f"---")
    A(f"")

    # 5. CAP topics
    A(f"## 5. CAP topics")
    A(f"")
    A(f"| topic | utterances | % | mean prob |")
    A(f"|---|---:|---:|---:|")
    for topic, n in sorted(topic_counts.items(), key=lambda x: -x[1]):
        mp = topic_prob[topic] / n if n else 0.0
        A(f"| {topic} | {n:,} | {100*n/max(n_records,1):.1f} | {mp:.3f} |")
    A(f"")
    A(f"---")
    A(f"")

    # 6. Sentiment
    A(f"## 6. Sentiment")
    A(f"")
    if mean_logit is not None:
        A(f"Mean ParlaSent logit: **{mean_logit:.4f}** (n={sent_logit_n:,})")
        A(f"")
    A(f"### ParlaSent_3")
    A(f"")
    A(f"| label | count | % |")
    A(f"|---|---:|---:|")
    for label, n in sent3.most_common():
        A(f"| {label} | {n:,} | {100*n/max(n_records,1):.1f} |")
    A(f"")
    A(f"### ParlaSent_6")
    A(f"")
    A(f"| label | count | % |")
    A(f"|---|---:|---:|")
    for label, n in sent6.most_common():
        A(f"| {label} | {n:,} | {100*n/max(n_records,1):.1f} |")
    A(f"")
    A(f"---")
    A(f"")

    # 7. Utterance statistics
    A(f"## 7. Utterance statistics")
    A(f"")
    A(f"### Words per utterance")
    A(f"")
    _stat_md(L, wpu_st, fmt=".2f")
    A(f"")
    A(f"### Audio length (seconds)")
    A(f"")
    _stat_md(L, al_st, fmt=".3f")
    A(f"")
    A(f"---")
    A(f"")

    # 8. Filled pauses
    A(f"## 8. Filled pauses")
    A(f"")
    A(f"| | |")
    A(f"|---|---|")
    A(f"| Total filled pauses | {fp_total:,} |")
    A(f"| Utterances with ≥1 FP | {fp_utt_count:,} "
      f"({100*fp_utt_count/max(n_records,1):.1f}%) |")
    A(f"| Mean FP per utterance (all) | "
      f"{fp_total/max(n_records,1):.4f} |")
    A(f"| Mean FP per FP-utterance | "
      f"{fp_total/max(fp_utt_count,1):.4f} |")
    A(f"")
    A(f"---")
    A(f"")

    # 9. Speaker demographics
    A(f"## 9. Speaker demographics")
    A(f"")
    A(f"Unique speakers: **{len(speaker_ids):,}**")
    A(f"")
    n_ws_gender = sum(1 for d in ws_conflicts if d["field"] == "Speaker_gender")
    n_ws_birth  = sum(1 for d in ws_conflicts if d["field"] == "Speaker_birth")
    if ws_conflicts:
        A(f"Within-speaker invariant conflicts (same Speaker_ID, different value):")
        A(f"")
        A(f"| field | conflicting speakers |")
        A(f"|---|---:|")
        A(f"| Speaker_gender | {n_ws_gender:,} |")
        A(f"| Speaker_birth  | {n_ws_birth:,} |")
        A(f"")
        A(f"Details in `{anom_path.name}` (category: `within_speaker_conflict`).")
        A(f"")
    A(f"### Birth year distribution (unique speakers, modal year)")
    A(f"")
    A(f"| birth year | speakers |")
    A(f"|---|---:|")
    for year in sorted(birth_hist):
        A(f"| {year} | {birth_hist[year]:,} |")
    A(f"")
    A(f"---")
    A(f"")

    # 10. Phoneme normalisation audit
    A(f"## 10. Phoneme normalisation audit")
    A(f"")
    if not char_map:
        A(f"No phoneme map loaded (looked for `{phoneme_path}`).")
    else:
        hits = {c: v for c, v in phon_hits.items() if v["count"] > 0}
        if not hits:
            A(f"No out-of-set characters found. CHAR_MAP has nothing to substitute on this corpus.")
        else:
            A(f"Characters present in `text` that CHAR_MAP will substitute during dict build:")
            A(f"")
            A(f"| char | → | occurrences in text | distinct word types | sample word types |")
            A(f"|---|---|---:|---:|---|")
            total_hits = 0
            total_words = 0
            for c, v in sorted(hits.items(), key=lambda x: -x[1]["count"]):
                target  = char_map[c]
                sample  = ", ".join(sorted(v["words"])[:5])
                total_hits  += v["count"]
                total_words += len(v["words"])
                A(f"| `{c}` | `{target}` | {v['count']:,} "
                  f"| {len(v['words']):,} | {sample} |")
            A(f"")
            A(f"Total substitutions expected: **{total_hits:,}** "
              f"across **{total_words:,}** word-type occurrences.")
    A(f"")
    A(f"---")
    A(f"")

    # 11. Output files
    A(f"## 11. Output files")
    A(f"")
    A(f"| file | description |")
    A(f"|---|---|")
    A(f"| `report.md` | this file |")
    A(f"| `{anom_path.name}` | per-issue anomaly records (JSONL) |")
    A(f"| `word_dist.json` | word frequency distribution |")
    A(f"| `char_dist.json` | character frequency distribution |")
    A(f"")

    report_path = out_dir / "report.md"
    report_path.write_text("\n".join(L) + "\n", encoding="utf-8")

    # -----------------------------------------------------------------------
    # Terminal summary
    # -----------------------------------------------------------------------
    print(f"\n[done]  {n_records:,} records · {total_h:.2f} h · "
          f"{len(all_anomalies):,} anomaly entries "
          f"({n_anomaly_recs:,} records affected)  elapsed={time.monotonic()-t0:.0f}s")
    print(f"        {out_dir}/")
    for f in ("report.md", "anomalies.jsonl", "word_dist.json", "char_dist.json"):
        print(f"          {f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
