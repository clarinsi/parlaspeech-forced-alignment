#!/usr/bin/env python3
"""Pull MFA per-utterance and per-word metrics out of the alignment DB and CSV.

Writes `<work>/meta/metrics.jsonl` (one JSON line per utterance) and, when
`--tg-metrics` is non-empty, post-processes each aligned TextGrid under
`<work>/<aligned>/<shard>/` to add one interval tier per requested metric,
sharing interval boundaries with the existing `words` tier. Tier names are
prefixed with `_` so Praat sorts them under the content tiers.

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


def parse_args():
    ap = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("--work", required=True)
    ap.add_argument("--aligned", default="aligned_r1_all",
                    help="aligned dir name under --work (default: aligned_r1_all)")
    ap.add_argument("--tg-metrics", default="log_likelihood,duration_deviation",
                    help="comma-sep per-word metric names to add as TG tiers (empty = no TG edits)")
    ap.add_argument("--keep", default="",
                    help="comma-sep utterance metric names to keep in JSONL (default: all)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="re-run even if sentinel matches")
    return ap.parse_args()


def find_db(shard_dir):
    """Return path to the SQLite DB file under <shard>/db/, or None."""
    db_dir = shard_dir / "db"
    if not db_dir.is_dir():
        return None
    for p in db_dir.iterdir():
        if p.is_file() and p.suffix in (".db", ".sqlite", ".sqlite3"):
            return p
    # fallback: any file whose first bytes are the sqlite magic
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


def load_phone_stats(con):
    """id -> (mean_log_duration, sd_log_duration). Needed for per-word duration z-scores."""
    stats = {}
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
    q = ("SELECT u.id, f.name FROM utterance u "
         "JOIN file f ON f.id = u.file_id")
    return {uid: name for uid, name in con.execute(q)}


def load_word_intervals(con):
    """utterance_id -> list of (word_interval_id, begin, end, word_label), sorted by begin."""
    q = ("SELECT wi.utterance_id, wi.id, wi.begin, wi.end, w.word "
         "FROM word_interval wi JOIN word w ON w.id = wi.word_id "
         "ORDER BY wi.utterance_id, wi.begin")
    out = {}
    for uid, wid, b, e, lab in con.execute(q):
        out.setdefault(uid, []).append((wid, b, e, lab))
    return out


def load_phone_intervals_by_word(con):
    """word_interval_id -> list of (phone_id, begin, end, phone_goodness)."""
    q = ("SELECT word_interval_id, phone_id, begin, end, phone_goodness "
         "FROM phone_interval WHERE word_interval_id IS NOT NULL")
    out = {}
    for wid, pid, b, e, g in con.execute(q):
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
    try:
        for (pid,) in con.execute("SELECT id FROM phone WHERE phone IN ('sil','sp','spn')"):
            ids.add(pid)
    except sqlite3.OperationalError:
        pass
    return ids


def analysis_csv_rows(aligned_root):
    """Fallback source of utterance-level metrics; shard dir name -> key -> row."""
    out = {}
    for csv_path in sorted(aligned_root.glob("*/alignment_analysis.csv")):
        shard = csv_path.parent.name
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
    all_tiers = []
    for name, ivs in tiers.items():
        if name.startswith("_"):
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
        all_tiers.append((f"_{metric}", tier))

    if not orig.exists():
        os.replace(tg_path, orig)
    textgrid.write(str(tg_path), xmax, all_tiers)
    return None


def sha_of_inputs(aligned_root, dbs):
    h = hashlib.sha256()
    for db in sorted(dbs):
        st = db.stat()
        h.update(str(db).encode())
        h.update(f":{st.st_size}:{int(st.st_mtime)}".encode())
    for csv_path in sorted(aligned_root.glob("*/alignment_analysis.csv")):
        st = csv_path.stat()
        h.update(str(csv_path).encode())
        h.update(f":{st.st_size}:{int(st.st_mtime)}".encode())
    return h.hexdigest()


def main():
    a = parse_args()
    work = Path(a.work)
    aligned_root = work / a.aligned
    meta_dir = work / "meta"
    if not aligned_root.is_dir():
        sys.exit(f"--work/--aligned not a directory: {aligned_root}")
    meta_dir.mkdir(parents=True, exist_ok=True)

    shards = [p for p in sorted(aligned_root.iterdir()) if p.is_dir()]
    shard_dbs = [(s, find_db(s)) for s in shards]
    missing = [s.name for s, db in shard_dbs if db is None]
    if missing:
        print(f"[warn] no DB under db/ for shards: {missing}", file=sys.stderr)
    shard_dbs = [(s, db) for s, db in shard_dbs if db is not None]
    if not shard_dbs:
        sys.exit("no shard DBs found; nothing to do")

    sentinel = meta_dir / ".done_extract_metrics"
    cur_sha = sha_of_inputs(aligned_root, [db for _, db in shard_dbs])
    if sentinel.exists() and not a.force:
        prev = sentinel.read_text().strip()
        if prev == cur_sha:
            print(f"[skip] sentinel matches ({sentinel.name}); use --force to rerun")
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
    print(f"[info] shards={len(shard_dbs)} tg_metrics={tg_metrics} keep={sorted(keep) if keep else 'ALL'}")
    if a.dry_run:
        print(f"[dry-run] would write {jsonl_path}")
        for shard, db in shard_dbs:
            tg_count = sum(1 for _ in shard.rglob("*.TextGrid"))
            print(f"[dry-run]   shard={shard.name} db={db} tgs={tg_count}")
        print(f"[dry-run] would write sentinel {sentinel} = {cur_sha[:12]}...")
        return

    csv_fallback = analysis_csv_rows(aligned_root)
    total_utt = total_tg_written = total_tg_errors = 0
    with jsonl_path.open("w", encoding="utf-8") as fout:
        for shard, db in shard_dbs:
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
                csv_row = csv_fallback.get(shard.name, {}).get(key)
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

                rec = {"key": key, "shard": shard.name,
                       "utterance": utt_metrics, "words": words_out}
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                total_utt += 1

                if tg_metrics:
                    tg_path = None
                    for cand in shard.rglob(f"{key}.TextGrid"):
                        tg_path = cand
                        break
                    if tg_path is None:
                        continue
                    err = rewrite_tg_with_metrics(tg_path, words_out, tg_metrics)
                    if err:
                        total_tg_errors += 1
                        if total_tg_errors <= 5:
                            print(f"[tg-err] {key}: {err}", file=sys.stderr)
                    else:
                        total_tg_written += 1

    sentinel.write_text(cur_sha + "\n")
    print(f"[done] utterances={total_utt} tgs_written={total_tg_written} "
          f"tg_errors={total_tg_errors} -> {jsonl_path}")


if __name__ == "__main__":
    main()
