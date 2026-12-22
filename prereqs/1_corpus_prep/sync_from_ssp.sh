#!/usr/bin/env bash
# sync_from_ssp.sh — refresh corpus-prep scripts from the upstream SSP repo.
#
# Usage:
#   bash prereqs/1_corpus_prep/sync_from_ssp.sh [/path/to/slavic-speech-pipeline]
#
# Default SSP root assumes a sibling layout: ../slavic-speech-pipeline next to
# this repo's root. Override with an absolute path as the first argument.
#
# TODO: when SSP ships a CLI/API for corpus download+prep, the source paths below
# may need updating (1_data_prep/ could be reorganised or replaced).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

SSP_ROOT="${1:-$REPO_ROOT/../slavic-speech-pipeline}"
SSP_SRC="$SSP_ROOT/1_data_prep"
DEST="$SCRIPT_DIR"

if [[ ! -d "$SSP_SRC" ]]; then
    echo "ERROR: SSP 1_data_prep not found at: $SSP_SRC" >&2
    echo "  Pass the SSP root as the first argument:" >&2
    echo "  bash prereqs/1_corpus_prep/sync_from_ssp.sh /path/to/slavic-speech-pipeline" >&2
    exit 1
fi

FILES=(
    10_download_data_clarin.py
    10a_dataset_registry.json
    11c_prep_parlaspeech.py
    11c_prep_subset_parlaspeech.py
    utils_download.py
    utils_dataprep.py
    utils_audio_splitter.py
)

echo "Syncing from: $SSP_SRC"
for f in "${FILES[@]}"; do
    cp "$SSP_SRC/$f" "$DEST/$f"
    echo "  copied $f"
done
echo "Done. Review with: git diff prereqs/1_corpus_prep/"
