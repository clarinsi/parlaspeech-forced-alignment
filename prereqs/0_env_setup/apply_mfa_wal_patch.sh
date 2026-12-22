#!/usr/bin/env bash
# Apply all local MFA patches to one Python env's installed MFA package.
# Idempotent: each patch is applied only if its sentinel is absent.
#
# Patches applied (in order):
#   1. IJS-MFA-WAL-PATCH         (<env>/.../montreal_forced_aligner/db.py)
#      Enables WAL + synchronous=NORMAL + busy_timeout=120000 on every
#      SQLite connect. Fixes "database is locked" crashes in
#      analyze_alignments / collect_phone_and_word_alignments at -j > ~16.
#
#   2. IJS-MFA-HAS-WORDS-GUARD   (<env>/.../montreal_forced_aligner/alignment/base.py)
#      Guards the word_interval INSERT and DROP with `if has_words:`,
#      mirroring the guard that upstream already uses on the preceding
#      `.import` subprocess. Fixes "no such table: word_interval_temp"
#      crashes at the end of SAT training when kalpy's extract_ctm
#      silently returns zero CTM intervals from valid SAT first-pass ark
#      files (observed Dec 2026 on kt-gpu2). With patch #3 below also
#      applied, the empty-extraction scenario should not arise, but the
#      guard is defensive — keep it.
#
#   3. IJS-MFA-SAT-META-PATCH    (<env>/.../montreal_forced_aligner/acoustic_modeling/sat.py)
#      Mirrors the trainer-side `self.uses_speaker_adaptation = True` in
#      SatTrainer.finalize_training onto the worker so the exported SAT
#      meta.json gets `features.uses_speaker_adaptation: true`. Upstream
#      forgets to set the worker flag; the meta is read from the worker in
#      base.py:572-583 at export time, so an unmirrored assignment produces
#      a meta that falsely claims the SAT model doesn't use speaker
#      adaptation. Downstream, both `acoustic_modeling/trainer.py:779` and
#      `alignment/base.py:_align` gate the second fMLLR align pass on that
#      meta flag — so the whole sat_ali and sat_2 flow silently runs without
#      speaker adaptation, producing empty CTMs and crashing sat_2's
#      `automatically_obtain_questions` with `All stats are NULL`.
#      Novel bug (not covered by MFA PR #977 / issue #978). See the
#      "Root cause chain" section of ivan_dev/MFA_WAL_PATCH.md.
#
# Must be re-applied per Python env (one for local dev, one for the
# cluster, one for any CI). Re-apply after `mamba update` or env rebuild
# — site-packages gets clobbered silently.
#
# Usage:
#   bash apply_mfa_wal_patch.sh                     # autodetect env on $PATH
#   bash apply_mfa_wal_patch.sh /path/to/env/bin/python
#   MFA_PY=/path/to/python bash apply_mfa_wal_patch.sh
#
# Revert both patches (restores from backups; falls back to in-place strip
# for the WAL patch if backup is missing):
#   bash apply_mfa_wal_patch.sh --revert
#
# See ivan_dev/MFA_WAL_PATCH.md for background on both patches.
set -euo pipefail

# --- resolve python interpreter for the MFA env ---
PY="${1:-${MFA_PY:-}}"
MODE=apply
if [[ "${PY:-}" == "--revert" ]]; then MODE=revert; PY=""; fi
[[ "${2:-}" == "--revert" ]] && MODE=revert
if [[ -z "${PY:-}" ]]; then
    if command -v mfa >/dev/null 2>&1; then
        # shellcheck disable=SC2155
        PY="$(dirname "$(command -v mfa)")/python"
    else
        PY="$(command -v python3 || command -v python)"
    fi
fi
[[ -x "$PY" ]] || { echo "ERROR: no usable python at '$PY'"; exit 1; }

# --- find the three module files in that env ---
DB_PY="$("$PY" -c 'import montreal_forced_aligner.db as m; print(m.__file__)')"
BASE_PY="$("$PY" -c 'import montreal_forced_aligner.alignment.base as m; print(m.__file__)')"
SAT_PY="$("$PY" -c 'import montreal_forced_aligner.acoustic_modeling.sat as m; print(m.__file__)')"
[[ -f "$DB_PY"   ]] || { echo "ERROR: db.py not found at '$DB_PY'";     exit 1; }
[[ -f "$BASE_PY" ]] || { echo "ERROR: base.py not found at '$BASE_PY'"; exit 1; }
[[ -f "$SAT_PY"  ]] || { echo "ERROR: sat.py not found at '$SAT_PY'";   exit 1; }
DB_BAK="${DB_PY}.ijs_bak"
BASE_BAK="${BASE_PY}.ijs_bak_has_words"
SAT_BAK="${SAT_PY}.ijs_bak_sat_meta"

echo "env python     : $PY"
echo "db.py          : $DB_PY"
echo "base.py        : $BASE_PY"
echo "sat.py         : $SAT_PY"
echo

# ─────────────────────────── revert mode ────────────────────────────
if [[ "$MODE" == "revert" ]]; then
    if [[ -f "$DB_BAK" ]]; then
        cp -p "$DB_BAK" "$DB_PY"
        echo "db.py:   reverted from $DB_BAK"
    elif grep -q "IJS-MFA-WAL-PATCH" "$DB_PY"; then
        sed -i '/# <IJS-MFA-WAL-PATCH>/,/# <\/IJS-MFA-WAL-PATCH>/d' "$DB_PY"
        echo "db.py:   no backup; stripped sentinel block in-place"
    else
        echo "db.py:   nothing to revert"
    fi
    if [[ -f "$BASE_BAK" ]]; then
        cp -p "$BASE_BAK" "$BASE_PY"
        echo "base.py: reverted from $BASE_BAK"
    elif grep -q "IJS-MFA-HAS-WORDS-GUARD" "$BASE_PY"; then
        echo "base.py: WARN no backup and sentinel present — revert by hand (patch is a block-replace, not an insert)"
    else
        echo "base.py: nothing to revert"
    fi
    if [[ -f "$SAT_BAK" ]]; then
        cp -p "$SAT_BAK" "$SAT_PY"
        echo "sat.py:  reverted from $SAT_BAK"
    elif grep -q "IJS-MFA-SAT-META-PATCH" "$SAT_PY"; then
        sed -i '/# <IJS-MFA-SAT-META-PATCH>/,/# <\/IJS-MFA-SAT-META-PATCH>/d' "$SAT_PY"
        echo "sat.py:  no backup; stripped sentinel block in-place"
    else
        echo "sat.py:  nothing to revert"
    fi
    exit 0
fi

# ─────────────────── apply WAL patch (db.py) ───────────────────
WAL_SENTINEL_OPEN="# <IJS-MFA-WAL-PATCH>"

if grep -qF "$WAL_SENTINEL_OPEN" "$DB_PY"; then
    echo "WAL patch:       already present (skipping)"
else
    echo "WAL patch:       applying..."
    [[ -f "$DB_BAK" ]] || cp -p "$DB_PY" "$DB_BAK"
    WAL_ANCHOR='logger = logging.getLogger("mfa")'
    grep -qF "$WAL_ANCHOR" "$DB_PY" || {
        echo "ERROR: WAL anchor '$WAL_ANCHOR' not found in $DB_PY — upstream drifted; patch by hand"
        exit 1
    }
    WAL_PATCH=$(cat <<'PY'

# <IJS-MFA-WAL-PATCH> -- local tweak, not upstream. See ivan_dev/MFA_WAL_PATCH.md.
# Fixes "database is locked" crashes in analyze_alignments at high -j.
from sqlalchemy import event as _ijs_event
from sqlalchemy.engine import Engine as _ijs_Engine

@_ijs_event.listens_for(_ijs_Engine, "connect")
def _ijs_sqlite_pragmas(dbapi_conn, _):
    if type(dbapi_conn).__module__.startswith("sqlite3"):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA synchronous=NORMAL")
        cur.execute("PRAGMA busy_timeout=120000")
        cur.close()
# </IJS-MFA-WAL-PATCH>
PY
)
    TMP="$(mktemp)"
    awk -v anchor="$WAL_ANCHOR" -v block="$WAL_PATCH" '
        { print }
        !done && index($0, anchor) { print block; done = 1 }
        END { if (!done) { print "ERROR: WAL anchor not matched inside awk" > "/dev/stderr"; exit 1 } }
    ' "$DB_PY" > "$TMP"
    mv "$TMP" "$DB_PY"
    echo "WAL patch:       applied"
fi

# ─────────────────── apply has_words guard (base.py) ───────────────────
HAS_WORDS_SENTINEL="# <IJS-MFA-HAS-WORDS-GUARD>"

if grep -qF "$HAS_WORDS_SENTINEL" "$BASE_PY"; then
    echo "has_words guard: already present (skipping)"
else
    echo "has_words guard: applying..."
    [[ -f "$BASE_BAK" ]] || cp -p "$BASE_PY" "$BASE_BAK"
    "$PY" - "$BASE_PY" <<'PY'
import sys
p = sys.argv[1]
src = open(p).read()
old = '''            if not config.USE_POSTGRES:
                bulk_insert_begin = time.time()
                session.execute(
                    sqlalchemy.text("INSERT INTO word_interval SELECT * from word_interval_temp")
                )
                session.execute(
                    sqlalchemy.text("INSERT INTO phone_interval SELECT * from phone_interval_temp")
                )
                session.commit()
                logger.debug(f"Bulk insert took {time.time() - bulk_insert_begin:.3f} seconds")
                drop_begin = time.time()
                session.execute(sqlalchemy.text("DROP TABLE word_interval_temp"))
                session.execute(sqlalchemy.text("DROP TABLE phone_interval_temp"))
                session.commit()
                logger.debug(f"Dropping temp tables took {time.time() - drop_begin:.3f} seconds")'''
new = '''            if not config.USE_POSTGRES:
                # <IJS-MFA-HAS-WORDS-GUARD> -- local tweak, not upstream. See ivan_dev/MFA_WAL_PATCH.md.
                # Upstream guards the preceding `.import word_interval_temp` subprocess with
                # `if has_words:` but leaves the INSERT/DROP below unguarded, so an empty-CTM
                # extraction (kalpy returning zero intervals from valid SAT first-pass ark files,
                # observed Dec 2026) crashes with "no such table: word_interval_temp". Mirror
                # the guard here so an empty extraction yields an empty DB bookkeeping row set
                # instead of a crash — the trained acoustic model (final.mdl) is already on
                # disk and gets packaged into the output zip either way.
                bulk_insert_begin = time.time()
                if has_words:
                    session.execute(
                        sqlalchemy.text("INSERT INTO word_interval SELECT * from word_interval_temp")
                    )
                session.execute(
                    sqlalchemy.text("INSERT INTO phone_interval SELECT * from phone_interval_temp")
                )
                session.commit()
                logger.debug(f"Bulk insert took {time.time() - bulk_insert_begin:.3f} seconds")
                drop_begin = time.time()
                if has_words:
                    session.execute(sqlalchemy.text("DROP TABLE word_interval_temp"))
                session.execute(sqlalchemy.text("DROP TABLE phone_interval_temp"))
                session.commit()
                logger.debug(f"Dropping temp tables took {time.time() - drop_begin:.3f} seconds")
                # </IJS-MFA-HAS-WORDS-GUARD>'''
if old not in src:
    sys.exit("ERROR: has_words anchor block not found in base.py — upstream drifted; patch by hand")
open(p, "w").write(src.replace(old, new, 1))
PY
    echo "has_words guard: applied"
fi

# ─────────────────── apply SAT meta patch (sat.py) ───────────────────
SAT_META_SENTINEL="# <IJS-MFA-SAT-META-PATCH>"

if grep -qF "$SAT_META_SENTINEL" "$SAT_PY"; then
    echo "SAT meta patch:  already present (skipping)"
else
    echo "SAT meta patch:  applying..."
    [[ -f "$SAT_BAK" ]] || cp -p "$SAT_PY" "$SAT_BAK"
    "$PY" - "$SAT_PY" <<'PY'
import sys
p = sys.argv[1]
src = open(p).read()
old = '''            self.create_align_model()
            self.uses_speaker_adaptation = True
            super().finalize_training()'''
new = '''            self.create_align_model()
            self.uses_speaker_adaptation = True
            # <IJS-MFA-SAT-META-PATCH> -- local tweak, not upstream. See ivan_dev/MFA_WAL_PATCH.md.
            # SatTrainer.finalize_training sets its own flag but not the worker's. super()
            # .finalize_training() then calls export_model -> add_meta_file(self.worker),
            # so the exported SAT meta.json reads the worker's flag — which is stale False
            # from the preceding lda_ali `trainer.align()` call (trainer.py:769). Downstream,
            # both `trainer.py:779` and `alignment/base.py:_align` gate the 2nd fMLLR pass
            # on that meta flag, so a stale-False exported meta disables SAT across the
            # entire pipeline, producing empty CTMs and eventually crashing sat_2's
            # automatically_obtain_questions with KaldiFatalError: All stats are NULL.
            # Mirror the assignment onto the worker so the exported meta is accurate.
            self.worker.uses_speaker_adaptation = True
            # Dec 18 2026 extension: worker.meta reads from
            # training_configs[final_identifier].meta. training_configs holds every
            # registered stage trainer (monophone, triphone, lda, sat, sat_2, ...),
            # each with its own uses_speaker_adaptation default-initialized to False
            # by FeatureConfigMixin.__init__. Setting the flag only on self or
            # self.worker leaves sibling configs at False, and the sat_ali align
            # pass reads current_acoustic_model.meta which routes back through that
            # dict. Set the flag on EVERY registered training config so no
            # downstream lookup lands on a stale-False one.
            if hasattr(self.worker, "training_configs"):
                for _cfg in self.worker.training_configs.values():
                    _cfg.uses_speaker_adaptation = True
            # </IJS-MFA-SAT-META-PATCH>
            super().finalize_training()'''
if old not in src:
    sys.exit("ERROR: SAT meta anchor block not found in sat.py — upstream drifted; patch by hand")
open(p, "w").write(src.replace(old, new, 1))
PY
    echo "SAT meta patch:  applied"
fi

# ─────────────────────────── verify ─────────────────────────────
echo
"$PY" - <<'PY'
import montreal_forced_aligner.db  # triggers WAL event-listener registration
import montreal_forced_aligner.alignment.base as _base
import montreal_forced_aligner.acoustic_modeling.sat as _sat
import sqlalchemy as sa, tempfile, os

# WAL verify
tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False).name
with sa.create_engine(f"sqlite:///{tmp}").connect() as c:
    jm = c.exec_driver_sql("PRAGMA journal_mode").scalar()
    bt = c.exec_driver_sql("PRAGMA busy_timeout").scalar()
os.unlink(tmp)
print(f"WAL:         journal_mode={jm}  busy_timeout={bt}")
assert jm == "wal" and bt == 120000, "WAL verify FAILED -- patch did not take effect"

# has_words verify
src = open(_base.__file__).read()
assert "IJS-MFA-HAS-WORDS-GUARD" in src, "has_words sentinel missing from base.py"
assert (
    'if has_words:\n                    session.execute(\n'
    '                        sqlalchemy.text("INSERT INTO word_interval'
) in src, "has_words INSERT guard structure not found — check patch body"
print("has_words:   sentinel present, INSERT guarded by `if has_words:`")

# SAT meta verify
sat_src = open(_sat.__file__).read()
assert "IJS-MFA-SAT-META-PATCH" in sat_src, "SAT meta sentinel missing from sat.py"
assert (
    'self.uses_speaker_adaptation = True\n'
    '            # <IJS-MFA-SAT-META-PATCH>'
) in sat_src and 'self.worker.uses_speaker_adaptation = True' in sat_src, \
    "SAT meta patch body structurally missing — check patch body"
print("SAT meta:    sentinel present, worker.uses_speaker_adaptation mirrored in finalize_training")

print("verify OK")
PY
echo
echo "all patches present and verified."
