#!/usr/bin/env bash
# One-shot cleanup + re-align for HR corpus_all after the Dec 2026 partial Phase 9 run.
#
# What it does:
#   1. Nukes stray non-year dirs under corpus_all/ (orphans from a pre-`--audio-ext .wav`
#      prepare run; all symlinks dead against the old unpacked-flac audio root).
#   2. Removes the 3 broken .wav symlinks + their .lab pairs in 2018/ and 2021/
#      (upstream SSP never produced those 0.08s clips).
#   3. Re-runs `mfa align` on 2018 and 2021 only.
#
# Safe to re-run: step 1 only acts if stray dirs are present; step 2 only acts on
# currently-broken links; step 3 reruns align from scratch for the two shards.
#
# Run from the repo root (/cache/ivanp/projects/parlaspeech-forced-alignment),
# with the mfa env active.

set -euo pipefail

LANG_CODE=hr
WORK=ivan_dev/scratch/HR_full
JALIGN=64

CORPUS_ALL="$WORK/corpus_all"
MODEL="$WORK/models/${LANG_CODE}_r1.zip"
DICT="$WORK/dict/${LANG_CODE}.dict"
OUT="$WORK/aligned_r1_all"
META="$WORK/meta"

[[ -d "$CORPUS_ALL" ]] || { echo "FATAL: $CORPUS_ALL missing"; exit 1; }
[[ -f "$MODEL"      ]] || { echo "FATAL: $MODEL missing";      exit 1; }
[[ -f "$DICT"       ]] || { echo "FATAL: $DICT missing";       exit 1; }

echo "=== Step 1 — nuke stray non-year dirs under corpus_all/ ==="
mapfile -t STRAY < <(ls "$CORPUS_ALL" | grep -vE '^[0-9]{4}$' || true)
echo "  found ${#STRAY[@]} stray entries"
for d in "${STRAY[@]}"; do
    rm -rf -- "$CORPUS_ALL/$d"
done
echo "  done. remaining top-level entries:"
ls "$CORPUS_ALL" | sort | sed 's/^/    /'
echo

echo "=== Step 2 — remove broken .wav symlinks + matching .lab files ==="
REMOVED=0
while IFS= read -r f; do
    [[ -z "$f" ]] && continue
    lab="${f%.wav}.lab"
    echo "  rm $f"
    rm -f -- "$f"
    [[ -e "$lab" ]] && { echo "  rm $lab"; rm -f -- "$lab"; }
    REMOVED=$((REMOVED + 1))
done < <(find "$CORPUS_ALL/2018" "$CORPUS_ALL/2021" -xtype l 2>/dev/null)
echo "  removed $REMOVED broken symlinks"
echo

echo "=== Step 3 — re-run mfa align on 2018 and 2021 ==="
mkdir -p "$META"
for Y in 2018 2021; do
    SHARD="$CORPUS_ALL/$Y"
    [[ -d "$SHARD" ]] || { echo "  skip $Y (no shard dir)"; continue; }
    # If a prior aligned_r1_all/$Y exists, blow it away so --clean start is uncontaminated.
    if [[ -d "$OUT/$Y" ]]; then
        echo "  wiping stale $OUT/$Y"
        rm -rf -- "$OUT/$Y"
    fi
    echo "  align $Y ..."
    mfa align "$SHARD" "$DICT" "$MODEL" "$OUT/$Y" \
        -j "$JALIGN" --clean 2>&1 | tee "$META/align_r1_all_${Y}.log"
done
echo
echo "=== done ==="
