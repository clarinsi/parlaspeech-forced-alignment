#!/usr/bin/env bash
# Apply the SQLite WAL + busy_timeout patch to a local MFA install.
# Idempotent: re-running after a successful apply is a no-op.
#
# Usage:
#   bash apply_mfa_wal_patch.sh                     # autodetect env on $PATH
#   bash apply_mfa_wal_patch.sh /path/to/env/bin/python
#   MFA_PY=/path/to/python bash apply_mfa_wal_patch.sh
#
# Revert:
#   bash apply_mfa_wal_patch.sh --revert
#
set -euo pipefail

SENTINEL_OPEN="# <IJS-MFA-WAL-PATCH>"
SENTINEL_CLOSE="# </IJS-MFA-WAL-PATCH>"

# --- resolve python interpreter for the MFA env ---
PY="${1:-${MFA_PY:-}}"
if [[ "${PY:-}" == "--revert" ]]; then MODE=revert; PY=""; else MODE=apply; fi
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

# --- find montreal_forced_aligner/db.py in that env ---
DB_PY="$("$PY" -c 'import montreal_forced_aligner.db as m; print(m.__file__)')"
[[ -f "$DB_PY" ]] || { echo "ERROR: db.py not found at '$DB_PY'"; exit 1; }
BAK="${DB_PY}.ijs_bak"

echo "env python : $PY"
echo "patch file : $DB_PY"
echo "backup file: $BAK"

if [[ "$MODE" == "revert" ]]; then
    if [[ -f "$BAK" ]]; then
        cp -p "$BAK" "$DB_PY"
        echo "reverted from backup."
    else
        # no backup -> strip the sentinel block in-place
        sed -i "/${SENTINEL_OPEN}/,/${SENTINEL_CLOSE}/d" "$DB_PY"
        echo "no backup found; stripped sentinel block in-place."
    fi
    exit 0
fi

# --- apply ---
if grep -qF "$SENTINEL_OPEN" "$DB_PY"; then
    echo "already patched (sentinel present) -- nothing to do."
    exit 0
fi

[[ -f "$BAK" ]] || cp -p "$DB_PY" "$BAK"

# Insert the block right after the `logger = logging.getLogger("mfa")` line.
ANCHOR='logger = logging.getLogger("mfa")'
grep -qF "$ANCHOR" "$DB_PY" || { echo "ERROR: anchor line not found in $DB_PY"; exit 1; }

PATCH_BLOCK=$(cat <<'PY'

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

# atomically rewrite db.py with the block inserted after the anchor
TMP="$(mktemp)"
awk -v anchor="$ANCHOR" -v block="$PATCH_BLOCK" '
    { print }
    !done && index($0, anchor) { print block; done = 1 }
    END { if (!done) { print "ERROR: anchor not matched inside awk" > "/dev/stderr"; exit 1 } }
' "$DB_PY" > "$TMP"
mv "$TMP" "$DB_PY"

# --- verify ---
"$PY" - <<'PY'
import montreal_forced_aligner.db  # triggers listener registration
import sqlalchemy as sa, tempfile, os, sys
tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False).name
with sa.create_engine(f"sqlite:///{tmp}").connect() as c:
    jm = c.exec_driver_sql("PRAGMA journal_mode").scalar()
    bt = c.exec_driver_sql("PRAGMA busy_timeout").scalar()
os.unlink(tmp)
print(f"journal_mode={jm}  busy_timeout={bt}")
assert jm == "wal" and bt == 120000, "verify FAILED -- patch did not take effect"
print("verify OK")
PY

echo "patch applied."
