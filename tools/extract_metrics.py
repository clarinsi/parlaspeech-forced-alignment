#!/usr/bin/env python3
"""Pull MFA per-utterance and per-word metrics out of the alignment DB and CSV.

Writes `<work>/meta/metrics.jsonl` (one JSON line per utterance) and, when
`--tg-metrics` is non-empty, post-processes each aligned TextGrid under
`<work>/<aligned>/<shard>/` to add one interval tier per requested metric,
sharing interval boundaries with the existing `words` tier. Tier names are
CamelCase (`LogLikelihood`, `DurationDeviation`) — Praat renders anything
after an underscore as subscript in tier labels, so we avoid `_`. Metric
tiers are appended at the end of the file, keeping them below the content
tiers in Praat regardless of name.

The original TG is archived once as `<tg>.orig`; on later runs that archive
is trusted as the source so metric tiers don't stack.

Stdlib-only (sqlite3 for DB reads); MFA env does not need to be active.

Usage:
  python3 tools/extract_metrics.py --work ivan_dev/scratch/HR_full
  python3 tools/extract_metrics.py --work <w> --aligned aligned_r2_all \\
      --tg-metrics log_likelihood,duration_deviation \\
      --keep speech_log_likelihood,phone_duration_deviation
"""
import argparse
import csv
import hashlib
import json
import math
import os
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import textgrid  # noqa: E402

UTT_METRICS = (
    "speech_log_likelihood",
    "alignment_log_likelihood",
    "phone_duration_deviation",
    "snr",
    "intensity_deviation",
)
WORD_METRICS = ("log_likelihood", "duration_deviation", "n_phones")
SIL = {"", "sil", "sp", "<eps>", "silence", "spn"}


def tier_name(metric: str) -> str:
    """Praat-friendly tier name for a WORD_METRICS entry.

    Praat subscripts anything after `_` in tier labels, so we turn
    `log_likelihood` into `LogLikelihood` etc. Keep the metric keys in
    snake_case everywhere else (JSONL fields, CLI args)."""
    return "".join(w.capitalize() for w in metric.split("_"))


def parse_args():
    ap = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("--work", required=True)
    ap.add_argument("--aligned", default="aligned_r1_all",
                    help="aligned dir name under --work (default: aligned_r1_all)")
    ap.add_argument("--mfa-db", default="",
                    help="explicit path to the MFA SQLite DB (highest priority)")
    ap.add_argument("--corpus-name", default="corpus_all",
                    help="corpus name for DB auto-discovery (default: corpus_all)")
    ap.add_argument("--tg-metrics", default="log_likelihood,duration_deviation",
                    help="comma-sep per-word metric names to add as TG tiers (empty = no TG edits)")
    ap.add_argument("--keep", default="",
                    help="comma-sep utterance metric names to keep in JSONL (default: all)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="re-run even if sentinel matches")
    ap.add_argument("--workers", type=int, default=16,
                    help="worker threads for per-TG metric rewrite (I/O bound; default 16)")
    return ap.parse_args()


def find_db_in_dir(db_dir):
    """Return the first SQLite DB in db_dir, or None."""
    if not db_dir.is_dir():
        return None
    for p in db_dir.iterdir():
        if p.is_file() and p.suffix in (".db", ".sqlite", ".sqlite3"):
            return p
    for p in db_dir.iterdir():
        if not p.is_file():
            continue
        try:
            with p.open("rb") as f:
                if f.read(16).startswith(b"SQLite format 3"):
                    return p
        except OSError:
            continue
    return None


def find_db(shard_dir):
    """Legacy per-shard discovery: <shard>/db/*.db."""
    return find_db_in_dir(shard_dir / "db")


def discover_single_db(work, aligned_root, corpus_name, explicit):
    """Resolve to a single MFA DB path. Priority:
      1. --mfa-db <path>
      2. <work>/_mfa_tmp/<corpus>/<corpus>.db
      3. ~/Documents/MFA/<corpus>/<corpus>.db
    Returns Path or None.
    """
    if explicit:
        p = Path(explicit)
        return p if p.is_file() else None
    cand1 = work / "_mfa_tmp" / corpus_name / f"{corpus_name}.db"
    if cand1.is_file():
        return cand1
    sub = find_db_in_dir(work / "_mfa_tmp" / corpus_name)
    if sub is not None:
        return sub
    cand2 = Path.home() / "Documents" / "MFA" / corpus_name / f"{corpus_name}.db"
    if cand2.is_file():
        return cand2
    sub2 = find_db_in_dir(Path.home() / "Documents" / "MFA" / corpus_name)
    if sub2 is not None:
        return sub2
    return None


def table_cols(con, table):
    try:
        return {r[1] for r in con.execute(f"PRAGMA table_info({table})")}
    except sqlite3.OperationalError:
        return set()


def load_phone_stats(con):
    """id -> (mean_log_duration, sd_log_duration). Needed for per-word duration z-scores."""
    stats = {}
    cols = table_cols(con, "phone")
    if not {"id", "mean_duration", "sd_duration"}.issubset(cols):
        return stats
    for pid, m, sd in con.execute("SELECT id, mean_duration, sd_duration FROM phone"):
        if m is None or sd is None or sd <= 0:
            continue
        stats[pid] = (m, sd)
    return stats


def load_utterance_rows(con):
    wanted = ["id", "alignment_log_likelihood", "speech_log_likelihood",
              "duration_deviation", "snr", "intensity_deviation"]
    present = {r[1] for r in con.execute("PRAGMA table_info(utterance)")}
    cols = [c for c in wanted if c in present]
    rows = {}
    for r in con.execute(f"SELECT {','.join(cols)} FROM utterance"):
        rows[r[0]] = dict(zip(cols, r))
    return rows


def load_file_names(con):
    """utterance_id -> file.name (which equals the TG stem / tokens.jsonl key)."""
    fcols = table_cols(con, "file")
    name_col = "name" if "name" in fcols else ("relative_path" if "relative_path" in fcols else None)
    if name_col is None:
        return {}
    q = (f"SELECT u.id, f.{name_col} FROM utterance u "
         "JOIN file f ON f.id = u.file_id")
    out = {}
    for uid, name in con.execute(q):
        if name is None:
            continue
        # strip any directory / extension components if present
        stem = os.path.splitext(os.path.basename(str(name)))[0]
        out[uid] = stem
    return out


def load_word_intervals(con):
    """utterance_id -> list of (word_interval_id, begin, end, word_label), sorted by begin."""
    wcols = table_cols(con, "word")
    lab_col = "word" if "word" in wcols else ("label" if "label" in wcols else None)
    if lab_col is None:
        q = ("SELECT wi.utterance_id, wi.id, wi.begin, wi.end, '' "
             "FROM word_interval wi ORDER BY wi.utterance_id, wi.begin")
    else:
        q = ("SELECT wi.utterance_id, wi.id, wi.begin, wi.end, w." + lab_col +
             " FROM word_interval wi JOIN word w ON w.id = wi.word_id "
             "ORDER BY wi.utterance_id, wi.begin")
    out = {}
    for uid, wid, b, e, lab in con.execute(q):
        out.setdefault(uid, []).append((wid, b, e, lab))
    return out


def load_phone_intervals_by_word(con):
    """word_interval_id -> list of (phone_id, begin, end, phone_goodness).

    Falls back gracefully if phone_goodness column is missing (MFA minor-version drift).
    """
    pcols = table_cols(con, "phone_interval")
    has_g = "phone_goodness" in pcols
    sel = "word_interval_id, phone_id, begin, end" + (", phone_goodness" if has_g else "")
    q = f"SELECT {sel} FROM phone_interval WHERE word_interval_id IS NOT NULL"
    out = {}
    for row in con.execute(q):
        if has_g:
            wid, pid, b, e, g = row
        else:
            wid, pid, b, e = row
            g = None
        out.setdefault(wid, []).append((pid, b, e, g))
    return out


def per_word_metrics(phones, phone_stats, silence_phone_ids):
    """Return (log_likelihood, duration_deviation, n_phones) or (None, None, 0)."""
    goods, zmax = [], 0.0
    n = 0
    for pid, b, e, g in phones:
        if pid in silence_phone_ids:
            continue
        n += 1
        if g is not None:
            goods.append(g)
        if pid in phone_stats and e > b:
            m, sd = phone_stats[pid]
            try:
                z = abs((math.log(e - b) - m) / sd)
            except ValueError:
                continue
            if z > zmax:
                zmax = z
    ll = (sum(goods) / len(goods)) if goods else None
    dd = zmax if n else None
    return ll, dd, n


def load_silence_phone_ids(con):
    # MFA PhoneType enum: 0=silence,1=oov,2=non_silence,3=extra,4=disambiguation
    ids = set()
    cols = table_cols(con, "phone")
    name_col = "phone" if "phone" in cols else ("label" if "label" in cols else None)
    if name_col is None:
        return ids
    try:
        for (pid,) in con.execute(
                f"SELECT id FROM phone WHERE {name_col} IN ('sil','sp','spn')"):
            ids.add(pid)
    except sqlite3.OperationalError:
        pass
    return ids


def analysis_csv_rows(aligned_root):
    """Fallback source of utterance-level metrics.

    Returns {shard_name_or_'*' -> {key -> row}}. Handles both a single
    top-level alignment_analysis.csv (new single-shot layout) and per-shard
    <shard>/alignment_analysis.csv (legacy).
    """
    out = {}
    paths = []
    top = aligned_root / "alignment_analysis.csv"
    if top.is_file():
        paths.append((top, "*"))
    for csv_path in sorted(aligned_root.glob("*/alignment_analysis.csv")):
        paths.append((csv_path, csv_path.parent.name))
    for csv_path, shard in paths:
        with csv_path.open() as f:
            reader = csv.DictReader(f)
            for row in reader:
                raw = next((row[c] for c in ("file", "utterance", "name", "utt_name")
                            if c in row and row[c]), None)
                if not raw:
                    continue
                key = os.path.splitext(os.path.basename(raw))[0]
                out.setdefault(shard, {})[key] = row
    return out


def tg_tier_from_words(words_tier, values):
    """values is list parallel to the non-silence intervals of words_tier.

    Returns a new interval tier matching words_tier boundaries, with the label
    set to the formatted value for content intervals and empty for silences.
    """
    out = []
    vi = 0
    for s, e, lab in words_tier:
        if lab.strip().lower() in SIL:
            out.append((s, e, ""))
            continue
        v = values[vi] if vi < len(values) else None
        vi += 1
        if v is None:
            out.append((s, e, ""))
        else:
            out.append((s, e, f"{v:.1f}"))
    return out


def rewrite_tg_with_metrics(tg_path, word_metrics, metric_names):
    """Add one tier per metric_name using word_metrics (list of dicts per word).

    On first run, archive original to <tg>.orig. If <tg>.orig already exists,
    use it as the source (so repeated runs are idempotent).
    """
    orig = tg_path.with_suffix(tg_path.suffix + ".orig")
    if orig.exists():
        src = orig
    else:
        src = tg_path
    tiers = textgrid.read(str(src))
    try:
        words_tier = textgrid.tier(tiers, "words")
    except KeyError:
        return "no words tier"
    non_sil = [(s, e, lab) for s, e, lab in words_tier
               if lab.strip().lower() not in SIL]
    if len(non_sil) != len(word_metrics):
        return f"word-count mismatch: tg={len(non_sil)} db={len(word_metrics)}"

    # Preserve existing tier order (keep original content tiers as-is), then append metric tiers.
    # Drop any pre-existing metric tiers (legacy `_`-prefixed or current CamelCase)
    # so re-runs against a TG without a `.orig` sidecar don't stack tiers.
    drop = {tier_name(m) for m in metric_names}
    all_tiers = []
    for name, ivs in tiers.items():
        if name.startswith("_") or name in drop:
            continue
        all_tiers.append((name, ivs))
    xmax = 0.0
    for _, ivs in tiers.items():
        for _, e, _ in ivs:
            if e > xmax:
                xmax = e

    for metric in metric_names:
        vals = [wm.get(metric) for wm in word_metrics]
        tier = tg_tier_from_words(words_tier, vals)
        all_tiers.append((tier_name(metric), tier))

    if not orig.exists():
        os.replace(tg_path, orig)
    textgrid.write(str(tg_path), xmax, all_tiers)
    return None

# TODO: zero-crossing nudge tier — after writing metric tiers, optionally produce
# copies of the words (and phones) tiers with each interval boundary snapped to the
# nearest zero crossing in the audio (±5 ms window, never more than 5 ms shift).
# Eliminates the click artifact at hard-cut interval boundaries in Praat playback.
# Requires a new --audio-root arg; reads the wav via soundfile per utterance, finds
# the nearest zero crossing within ±5 ms for each boundary, writes WordsZC / PhonesZC
# tiers below the metric tiers. Gate with --enable-zc flag (off by default).


def sha_of_inputs(aligned_root, dbs):
    h = hashlib.sha256()
    for db in sorted(dbs):
        st = db.stat()
        h.update(str(db).encode())
        h.update(f":{st.st_size}:{int(st.st_mtime)}".encode())
    top = aligned_root / "alignment_analysis.csv"
    if top.is_file():
        st = top.stat()
        h.update(str(top).encode())
        h.update(f":{st.st_size}:{int(st.st_mtime)}".encode())
    for csv_path in sorted(aligned_root.glob("*/alignment_analysis.csv")):
        st = csv_path.stat()
        h.update(str(csv_path).encode())
        h.update(f":{st.st_size}:{int(st.st_mtime)}".encode())
    return h.hexdigest()


def build_tg_index(aligned_root):
    """key -> (tg_path, shard_name). Walks aligned_root recursively.

    Shard = top-level dir name under aligned_root. If a TG is directly under
    aligned_root (no shard subdir), shard is '*'.
    """
    idx = {}
    for tg in aligned_root.rglob("*.TextGrid"):
        try:
            rel = tg.relative_to(aligned_root)
        except ValueError:
            continue
        parts = rel.parts
        shard = parts[0] if len(parts) >= 2 else "*"
        idx[tg.stem] = (tg, shard)
    return idx


def main():
    a = parse_args()
    t0 = time.monotonic()
    print(f"[start] {time.strftime('%Y-%m-%d %H:%M:%S')}")
    work = Path(a.work)
    aligned_root = work / a.aligned
    meta_dir = work / "meta"
    if not aligned_root.is_dir():
        sys.exit(f"--work/--aligned not a directory: {aligned_root}")
    meta_dir.mkdir(parents=True, exist_ok=True)

    # DB discovery order: --mfa-db, then <work>/_mfa_tmp/<corpus>/..., then
    # ~/Documents/MFA/<corpus>/..., then legacy per-shard <aligned>/<shard>/db/*.
    sources = []  # list of (label, db_path)
    single_db = discover_single_db(work, aligned_root, a.corpus_name, a.mfa_db)
    if single_db is not None:
        sources.append(("*", single_db))
    else:
        for s in sorted(p for p in aligned_root.iterdir() if p.is_dir()):
            db = find_db(s)
            if db is not None:
                sources.append((s.name, db))
        if not sources:
            sys.exit(
                f"no MFA DB found. Tried --mfa-db, "
                f"{work}/_mfa_tmp/{a.corpus_name}/{a.corpus_name}.db, "
                f"~/Documents/MFA/{a.corpus_name}/{a.corpus_name}.db, and "
                f"legacy {aligned_root}/<shard>/db/*.db")

    sentinel = meta_dir / ".done_extract_metrics"
    cur_sha = sha_of_inputs(aligned_root, [db for _, db in sources])
    if sentinel.exists() and not a.force:
        prev = sentinel.read_text().strip()
        if prev == cur_sha:
            print(f"[skip] sentinel matches ({sentinel.name}); use --force to rerun "
                  f"elapsed={time.monotonic()-t0:.0f}s")
            return

    tg_metrics = [m.strip() for m in a.tg_metrics.split(",") if m.strip()]
    for m in tg_metrics:
        if m not in WORD_METRICS:
            sys.exit(f"--tg-metrics: unknown metric {m!r} (known: {WORD_METRICS})")
    keep = {k.strip() for k in a.keep.split(",") if k.strip()} or None
    if keep:
        unknown = keep - set(UTT_METRICS)
        if unknown:
            sys.exit(f"--keep: unknown utterance metric(s): {sorted(unknown)}")

    jsonl_path = meta_dir / "metrics.jsonl"
    print(f"[info] sources={len(sources)} tg_metrics={tg_metrics} "
          f"keep={sorted(keep) if keep else 'ALL'}")
    for label, db in sources:
        print(f"[info]   {label}: {db}")
    tg_index = build_tg_index(aligned_root)
    print(f"[info] tg_index size={len(tg_index)}")
    if a.dry_run:
        print(f"[dry-run] would write {jsonl_path}")
        print(f"[dry-run] would write sentinel {sentinel} = {cur_sha[:12]}...")
        return

    csv_fallback = analysis_csv_rows(aligned_root)
    total_utt = total_tg_written = total_tg_errors = 0

    # TG rewrite is pure-I/O and the only slow part of the per-utt loop; thread
    # it with a bounded pending dict so workers stay hot without holding 1 M
    # words_out lists in RAM.
    pending = {}
    MAX_INFLIGHT = max(16, a.workers * 2)

    def _drain(limit):
        nonlocal total_tg_written, total_tg_errors
        while len(pending) > limit:
            done, _ = wait(list(pending.keys()), return_when=FIRST_COMPLETED)
            for fut in done:
                k_done = pending.pop(fut)
                err = fut.result()
                if err:
                    total_tg_errors += 1
                    if total_tg_errors <= 5:
                        print(f"[tg-err] {k_done}: {err}", file=sys.stderr)
                else:
                    total_tg_written += 1

    with jsonl_path.open("w", encoding="utf-8") as fout, \
            ThreadPoolExecutor(max_workers=a.workers) as ex:
        for label, db in sources:
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            con.text_factory = str
            try:
                phone_stats = load_phone_stats(con)
                sil_ids = load_silence_phone_ids(con)
                utt_rows = load_utterance_rows(con)
                utt_names = load_file_names(con)
                word_ivs = load_word_intervals(con)
                phones_by_wid = load_phone_intervals_by_word(con)
            finally:
                con.close()

            for uid, urow in utt_rows.items():
                key = utt_names.get(uid)
                if not key:
                    continue
                words_out = []
                for idx, (wid, wb, we, wlab) in enumerate(word_ivs.get(uid, [])):
                    if wlab and wlab.lower() in SIL:
                        continue
                    phones = phones_by_wid.get(wid, [])
                    ll, dd, n = per_word_metrics(phones, phone_stats, sil_ids)
                    words_out.append({
                        "idx": len(words_out),
                        "orig": wlab,
                        "log_likelihood": None if ll is None else round(ll, 4),
                        "duration_deviation": None if dd is None else round(dd, 4),
                        "n_phones": n,
                    })

                utt_metrics = {
                    "speech_log_likelihood": urow.get("speech_log_likelihood"),
                    "alignment_log_likelihood": urow.get("alignment_log_likelihood"),
                    "phone_duration_deviation": urow.get("duration_deviation"),
                    "snr": urow.get("snr"),
                    "intensity_deviation": urow.get("intensity_deviation"),
                }
                # CSV fallback: try the source's shard bucket first, else '*'.
                csv_row = (csv_fallback.get(label, {}).get(key)
                           or csv_fallback.get("*", {}).get(key))
                if csv_row:
                    for k_csv, k_out in (("speech_log_likelihood", "speech_log_likelihood"),
                                         ("log_likelihood", "alignment_log_likelihood"),
                                         ("phone_duration_deviation", "phone_duration_deviation"),
                                         ("snr", "snr"),
                                         ("intensity_deviation", "intensity_deviation")):
                        if utt_metrics.get(k_out) is None and csv_row.get(k_csv):
                            try:
                                utt_metrics[k_out] = float(csv_row[k_csv])
                            except (TypeError, ValueError):
                                pass
                if keep:
                    utt_metrics = {k: v for k, v in utt_metrics.items() if k in keep}

                tg_hit = tg_index.get(key)
                shard_for_rec = tg_hit[1] if tg_hit else label
                rec = {"key": key, "shard": shard_for_rec,
                       "utterance": utt_metrics, "words": words_out}
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                total_utt += 1

                if tg_metrics and tg_hit is not None:
                    fut = ex.submit(rewrite_tg_with_metrics,
                                    tg_hit[0], words_out, tg_metrics)
                    pending[fut] = key
                    if len(pending) >= MAX_INFLIGHT:
                        _drain(a.workers)
        _drain(0)

    sentinel.write_text(cur_sha + "\n")
    print(f"[done] utterances={total_utt} tgs_written={total_tg_written} "
          f"tg_errors={total_tg_errors} elapsed={time.monotonic()-t0:.0f}s -> {jsonl_path}")


if __name__ == "__main__":
    main()
