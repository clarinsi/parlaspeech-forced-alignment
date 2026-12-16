# Recipes — full pipeline, phase by phase

Reproducible blocks. Set the variables at the top once for the target language,
then run blocks top to bottom. Each block is bounded by its own fence so you can
paste a single phase without the trailing ones firing.

Known-sensitive knobs are called out in each block; defaults are the current
HR v4 numbers. Logs are kept per phase; every long-running command pipes through
`tee`.

---

## Setup — edit these for the target language

```bash
# Language + I/O
#
# ParlaSpeech v4 inputs are produced by the slavic-speech-pipeline (SSP) repo.
# Re-create them with the SSP pipeline (see that repo's README) if missing.
# Two audio roots coexist per language — pick the right one for AUDIO + AUDIO_EXT:
#   processed_audio/ParlaSpeech-HR-v4/        .wav   (default — faster to decode, MFA-friendly)
#   unpacked/ParlaSpeech-HR-v4-audio/         .flac  (smaller, older runs used this)
# Keep AUDIO + AUDIO_EXT consistent with each other and with the corpus tree
# that already exists under $WORK/corpus_all/ (check with `readlink` on one entry).
export LANG_CODE=hr
export JSONL=/cache/ivanp/projects/slavic-speech-pipeline/data/unpacked/ParlaSpeech-HR-v4/ParlaSpeech-HR.v4.0/ParlaSpeech-HR.v4.0.jsonl
export AUDIO=/cache/ivanp/projects/slavic-speech-pipeline/data/processed_audio/ParlaSpeech-HR-v4
export AUDIO_EXT=.wav

# Working directories
export WORK=ivan_dev/scratch/HR_full
export SCRATCH=ivan_dev/scratch
export LLM_OUT=$SCRATCH/llm_out

# MFA scratch dir — keeps the DB + temp artifacts inside the project tree
# instead of in ~/Documents/MFA/. Pass this to every `mfa align/train/validate`
# via `--temporary_directory "$MFA_TMP"` so extract_metrics.py can find the DB.
export MFA_TMP=$WORK/_mfa_tmp

# MFA concurrency
export JTRAIN=24     # keep low — MFA 3.x SQLite lock-contends above ~32
export JALIGN=64     # align scales cleanly

# LLM
export LLM_MODEL=anthropic/claude-sonnet-4.6
export KEY_FILE=ivan_dev/secret/key.txt
```

---

## Phase 1 — Prepare pass 1 (no variants) — minutes

Generates `needs_variants.tsv`, dictionary without numeral/acronym fills, and
the full symlink tree under `corpus_train/` and `corpus_all/<year>/`.

```bash
mkdir -p "$WORK/logs"
python3 prepare.py \
    --jsonl       "$JSONL" \
    --lang        "$LANG_CODE" \
    --audio-root  "$AUDIO" \
    --audio-ext   "$AUDIO_EXT" \
    --out         "$WORK" \
    --shard-by-year 2>&1 | tee "$WORK/logs/prepare_pass1_${LANG_CODE}.log"
```

---

## Phase 2 — Rule-based numeral variants — seconds

Also emits the contract-shaped file `tools/variants_in/$LANG_CODE/10_rule.tsv`
that the Phase 4 merger consumes directly.

```bash
mkdir -p "$WORK/logs" "tools/variants_in/$LANG_CODE"
python3 tools/gen_${LANG_CODE}_num_variants.py \
    --needs            "$WORK/meta/needs_variants.tsv" \
    --out-gen          "$SCRATCH/${LANG_CODE}_num_generated.tsv" \
    --out-merged       "$SCRATCH/${LANG_CODE}_num_merged.tsv" \
    --out-unmatched    "$SCRATCH/${LANG_CODE}_num_unmatched.tsv" \
    --out-variants-in  "tools/variants_in/${LANG_CODE}/10_rule.tsv" \
    --force 2>&1 | tee "$WORK/logs/gen_num_${LANG_CODE}.log"
```

---

## Phase 3 — LLM fill-in (acronyms, abbrs, symbols, letter-bearing numerals)

### 3a — dry-run on 100 keys (no API calls)

```bash
python3 tools/llm_variants.py \
    --needs      "$WORK/meta/needs_variants.tsv" \
    --unmatched  "$SCRATCH/${LANG_CODE}_num_unmatched.tsv" \
    --letter-map "tools/letters/${LANG_CODE}.json" \
    --lang       "$LANG_CODE" \
    --model      "$LLM_MODEL" \
    --out-dir    "$LLM_OUT" \
    --limit      100 \
    --dry-run
```

### 3b — real run on 100 keys, then eyeball

```bash
python3 tools/llm_variants.py \
    --needs      "$WORK/meta/needs_variants.tsv" \
    --unmatched  "$SCRATCH/${LANG_CODE}_num_unmatched.tsv" \
    --letter-map "tools/letters/${LANG_CODE}.json" \
    --lang       "$LANG_CODE" \
    --model      "$LLM_MODEL" \
    --out-dir    "$LLM_OUT" \
    --limit      100 \
    --force 2>&1 | tee "$LLM_OUT/llm_${LANG_CODE}_100.log"

head -20 "$LLM_OUT/${LANG_CODE}_acr_llm.tsv"
head -20 "$LLM_OUT/${LANG_CODE}_num_llm.tsv"
```

### 3c — full run (~$10–20 on Sonnet 4.6)

```bash
mkdir -p "$WORK/logs"
python3 tools/llm_variants.py \
    --needs      "$WORK/meta/needs_variants.tsv" \
    --unmatched  "$SCRATCH/${LANG_CODE}_num_unmatched.tsv" \
    --letter-map "tools/letters/${LANG_CODE}.json" \
    --lang       "$LANG_CODE" \
    --model      "$LLM_MODEL" \
    --out-dir    "$LLM_OUT" \
    --force 2>&1 | tee "$WORK/logs/llm_${LANG_CODE}_full.log"
```

### 3d — flatten LLM responses → `20_llm.tsv`

Converts the raw `llm_responses.jsonl` into a contract-shaped variant file that
the Phase 4 merger consumes directly.

```bash
python3 tools/flatten_llm_responses.py \
    --in  "$LLM_OUT/${LANG_CODE}_llm_responses.jsonl" \
    --out "tools/variants_in/${LANG_CODE}/20_llm.tsv" \
    --force
```

---

## Phase 4 — Merge all variant sources → `variants/$LANG_CODE.tsv`

Supersedes the old ad-hoc `cat … | sort -u`. The merger unions every
`tools/variants_in/$LANG_CODE/*.tsv` with priority by filename prefix
(`10_rule` < `20_llm` < `30_manual`) and honours `-key` remove-lines per
the variant-input contract (see `ivan_dev/plan_docs/pipeline_design.md`).

```bash
# Inspect what would change first.
python3 tools/merge_variants.py --lang "$LANG_CODE" --dry-run

# Commit — writes variants/$LANG_CODE.tsv.
python3 tools/merge_variants.py --lang "$LANG_CODE" --force
```

### Optional — manual-override bootstrap (between Phase 4 and Phase 5)

Seeds `tools/variants_in/$LANG_CODE/30_manual.jsonl` from the top-100 keys in
`needs_variants.tsv`, each pre-populated with the current rule+LLM merge so you
review against a concrete baseline. Edit by hand, then re-run Phase 4.

```bash
python3 tools/manual_bootstrap.py --lang "$LANG_CODE" --work "$WORK" --dry-run
# Then edit tools/variants_in/$LANG_CODE/30_manual.jsonl if desired,
# and re-run Phase 4 (`merge_variants.py --force`).
```

---

## Phase 5 — Prepare pass 2 (with variants) — minutes

```bash
mkdir -p "$WORK/logs"
python3 prepare.py \
    --jsonl       "$JSONL" \
    --lang        "$LANG_CODE" \
    --audio-root  "$AUDIO" \
    --audio-ext   "$AUDIO_EXT" \
    --out         "$WORK" \
    --variants    "variants/${LANG_CODE}.tsv" \
    --shard-by-year 2>&1 | tee "$WORK/logs/prepare_pass2_${LANG_CODE}.log"
```

---

## Phase 6 — Validate — minutes

```bash
mkdir -p "$WORK/logs"
mfa validate "$WORK/corpus_train" "$WORK/dict/${LANG_CODE}.dict" \
    --temporary_directory "$MFA_TMP" \
    -j "$JTRAIN" --clean 2>&1 | tee "$WORK/logs/validate.log"
```

---

## Phase 7 — Train r1 — multi-hour, overnight

`-j 24` avoids the known MFA 3.x SQLite lock at the post-training alignment
pass. If it still lock-dies, drop to `-j 16`.

```bash
mkdir -p "$WORK/logs"
mfa train "$WORK/corpus_train" "$WORK/dict/${LANG_CODE}.dict" \
    "$WORK/models/${LANG_CODE}_r1.zip" \
    --temporary_directory "$MFA_TMP" \
    -j "$JTRAIN" --clean 2>&1 | tee "$WORK/logs/train_r1.log"

# Verify before continuing!
ls -la "$WORK/models/${LANG_CODE}_r1.zip"
```

---

## Phase 8 — Align `corpus_train` — hours

```bash
mkdir -p "$WORK/logs"
mfa align "$WORK/corpus_train" "$WORK/dict/${LANG_CODE}.dict" \
    "$WORK/models/${LANG_CODE}_r1.zip" \
    "$WORK/aligned_r1" \
    --temporary_directory "$MFA_TMP" \
    -j "$JALIGN" --clean --output_format long_textgrid \
    2>&1 | tee "$WORK/logs/align_r1.log"
```

---

## Phase 9 — Align `corpus_all` single-shot — hours (the big one)

MFA walks `corpus_all/<year>/<speaker>/*.wav` recursively and preserves that
structure under the output dir, so year-sharded TGs still come out year-sharded.
A single run yields a single DB — makes `extract_metrics.py` trivial downstream.
The old per-year loop (one `mfa align` per `<year>/`) still works but produced a
DB per shard and gave no end-to-end wall-time win; Ivan's single-shot run
finished HR-full in ~21.8 h.

```bash
mkdir -p "$WORK/logs"
mfa align "$WORK/corpus_all" "$WORK/dict/${LANG_CODE}.dict" \
    "$WORK/models/${LANG_CODE}_r1.zip" \
    "$WORK/aligned_r1_all" \
    --temporary_directory "$MFA_TMP" \
    -j "$JALIGN" --clean --output_format long_textgrid \
    2>&1 | tee "$WORK/logs/align_r1_all.log"
```

---

## Phase 9.5 — Extract per-utterance and per-word metrics — minutes

Pulls MFA's per-word log-likelihoods and duration deviations out of the DB
and the per-utterance metrics from `alignment_analysis.csv`, writes
`meta/metrics.jsonl`, and (by default) appends `_log_likelihood` +
`_duration_deviation` tiers to every aligned TG for in-Praat triage.
Auto-discovers the DB at `$MFA_TMP/corpus_all/corpus_all.db`; override with
`--mfa-db <path>` or `--corpus-name <name>` if needed.

```bash
mkdir -p "$WORK/logs"
python3 tools/extract_metrics.py \
    --work         "$WORK" \
    --aligned      aligned_r1_all \
    --corpus-name  corpus_all \
    --force 2>&1 | tee "$WORK/logs/extract_metrics.log"
```

---

## Phase 10 — Rewrite TGs to the 3-tier Praat-review shape (legacy / optional)

Superseded by Phase 9.5: `extract_metrics.py` already appends metric tiers to
the aligned TGs in-place (archiving each original to `<tg>.orig`). Keep this
block as a fallback in case the 3-tier flat layout is wanted elsewhere.

```bash
mkdir -p "$WORK/logs"
python3 tools/rewrite_tgs.py \
    --tokens     "$WORK/meta/tokens.jsonl" \
    --aligned-in "$WORK/aligned_r1_all" \
    --out        "$WORK/aligned_r1_all_rewritten" \
    --force 2>&1 | tee "$WORK/logs/rewrite_tgs.log"
```

---

## Phase 10.5 — Smart sample for Praat review — minutes

Priority-fills buckets (worst, numeral, acronym, abbrev, symbol, annotation,
best, fp) with one physical file per key and all applicable bucket tags in
`manifest.csv`. Prefers `meta/metrics.jsonl` over `alignment_analysis.csv` for
the per-utterance LL used to rank `worst`/`best`.

```bash
python3 tools/sample_for_review.py \
    --work        "$WORK" \
    --aligned     aligned_r1_all \
    --out         "$SCRATCH/review_sample_r1_v2" \
    --per-bucket  20 \
    --metrics     "$WORK/meta/metrics.jsonl" \
    --tarball
```

---

## Phase 11 — (optional) Merge back into enriched JSONL

```bash
python3 merge.py \
    --jsonl    "$JSONL" \
    --work     "$WORK" \
    --aligned  "$WORK/aligned_r1_all" \
    --analysis "$WORK/aligned_r1_all/alignment_analysis.csv" \
    --out      "$WORK/out/${LANG_CODE^^}.mfa.jsonl" \
    --model    "${LANG_CODE}_r1" 2>&1 | tee "$WORK/logs/merge.log"
```
