# COMMANDS · parlaspeech-forced-alignment

Reproducible runbook. Set the variables in the setup block once per language,
then run commands top to bottom. Each `### N.M` heading is one copy-paste block.

Address format: `phase.command` — "run 2.6" means `### 2.6` below.

Phases map to the ten pipeline stages in `README.md`.
Overnight stages are marked ⏱.

---

## Setup

Two parts:

1. **Common** — set once per shell, same for every language.
2. **Per-language** — one small block per language; pick one and source it.

Derived paths (`JSONL`, `AUDIO`, `WORK`, `MFA_TMP`) are computed from the two
blocks and don't need to be edited.

### Common vars — run once

```bash
# ── Data root ────────────────────────────────────────────────────────────────
# Where ParlaSpeech v4 data lives.
#   non-empty → $SSP_DIR/data/...   (e.g. an existing slavic-speech-pipeline checkout)
#   empty/"" → ./data/              (populated when prereqs/1_corpus_prep/ has been
#                                    run inside this repo — same layout)
# ParlaSpeech v4 inputs are produced by the slavic-speech-pipeline (SSP) repo.
# Re-create them with the SSP pipeline (see that repo's README) if missing.
export SSP_DIR=/cache/ivanp/projects/slavic-speech-pipeline
export DATA_ROOT="${SSP_DIR:+$SSP_DIR/}data"

# Audio format inside $DATA_ROOT/processed_audio/ParlaSpeech-<LANG>-v4/.
# Two audio roots coexist per language:
#   processed_audio/ParlaSpeech-<LANG>-v4/   .wav   (default — faster, MFA-friendly)
#   unpacked/ParlaSpeech-<LANG>-v4-audio/    .flac  (smaller, older runs used this)
# Keep AUDIO_EXT consistent with the corpus tree already under $WORK/corpus_all/
# (check with `readlink` on one entry).
export AUDIO_EXT=.wav

# ── Working directories (common parts) ──────────────────────────────────────
export SCRATCH=ivan_dev/scratch
export LLM_OUT=$SCRATCH/llm_out

# ── MFA concurrency ─────────────────────────────────────────────────────────
export JTRAIN=24     # keep low — MFA 3.x SQLite lock-contends above ~32
export JALIGN=64     # align scales cleanly

# ── LLM ─────────────────────────────────────────────────────────────────────
export LLM_MODEL=anthropic/claude-sonnet-5.6
export KEY_FILE=ivan_dev/secret/key.txt
```

### Per-language — pick ONE block and run it

Only `LANG_CODE` differs between blocks; everything else is derived.

```bash
## HR
export LANG_CODE=hr
```

```bash
## RS
export LANG_CODE=rs
```

```bash
## SI
export LANG_CODE=si
```

### Derived — automatic, no edits needed

```bash
export LANG_UPPER=${LANG_CODE^^}
export JSONL="$DATA_ROOT/unpacked/ParlaSpeech-$LANG_UPPER-v4/ParlaSpeech-$LANG_UPPER.v4.0/ParlaSpeech-$LANG_UPPER.v4.0.jsonl"
export AUDIO="$DATA_ROOT/processed_audio/ParlaSpeech-$LANG_UPPER-v4"
export WORK=ivan_dev/scratch/${LANG_UPPER}_full

# MFA scratch dir — keeps the DB + temp artifacts inside the project tree
# instead of in ~/Documents/MFA/. Pass this to every `mfa align/train/validate`
# via `--temporary_directory "$MFA_TMP"` so extract_metrics.py can find the DB.
export MFA_TMP=$WORK/_mfa_tmp

# Logs dir — every `tee` below writes here, so create it once.
mkdir -p "$WORK/logs"
```

---

## Phase 0 — Corpus validation (JSONL sanity + descriptives)

Run once per language, before anything else. `validate_corpus.py` streams the
raw JSONL, flags schema/field anomalies, reports descriptive stats (duration,
speakers, parties, CAP topics, sentiment, utterance/word distributions, filled
pauses), and audits every character in `text` against the phoneme CHAR_MAP so
you can see what the dict build will fold before you commit to it. Writes
`report.md` + `anomalies.jsonl` + `word_dist.json` + `char_dist.json` into
`ivan_dev/logs/validate_<lang>_<YYYYMMDD>/`.

Requires `tools/phonemes/$LANG_CODE.json` (the normalisation audit skips
gracefully if missing). Pure stdlib — no env activation needed beyond `python3`.

### 0.1 — Validate corpus — minutes

```bash
python3 tools/validate_corpus.py "$JSONL" \
    --lang     "$LANG_CODE" \
    --phonemes "tools/phonemes/${LANG_CODE}.json" \
    --out      "ivan_dev/logs"
```

Review `ivan_dev/logs/validate_${LANG_CODE}_*/report.md` before moving on. Zero
`parse_error` / `missing_field` / `range_error` entries is the bar; anything
else is a judgement call documented in `LOG.md`.

---

## Phase 1 — Data preparation

Builds the symlink-based corpus trees, the raw dictionary, and
`needs_variants.tsv` listing every token the base dict doesn't cover.

### 1.1 — Prepare pass 1 (no variants) — minutes

Generates `needs_variants.tsv`, dictionary without numeral/acronym fills, and
the full symlink tree under `corpus_train/` and `corpus_all/<year>/`.

```bash
python3 prepare.py \
    --jsonl       "$JSONL" \
    --lang        "$LANG_CODE" \
    --audio-root  "$AUDIO" \
    --audio-ext   "$AUDIO_EXT" \
    --out         "$WORK" \
    --shard-by-year 2>&1 | tee "$WORK/logs/prepare_pass1_${LANG_CODE}.log"
```

---

## Phase 2 — Variant generation

Fills every numeral / acronym / abbreviation / symbol in `needs_variants.tsv`
with pronunciation variants from three sources: rule generator, LLM batch,
manual review. Each source drops a file in `tools/variants_in/$LANG_CODE/`
with a priority prefix (`10_rule` < `20_llm` < `30_manual`); Phase 3 merges them.

### 2.1 — Rule-based numeral variants — seconds

Emits `tools/variants_in/$LANG_CODE/10_rule.tsv` (contract-shaped, consumed
directly by the Phase 3 merger).

```bash
mkdir -p "tools/variants_in/$LANG_CODE"
python3 tools/gen_${LANG_CODE}_num_variants.py \
    --needs            "$WORK/meta/needs_variants.tsv" \
    --out-gen          "$SCRATCH/${LANG_CODE}_num_generated.tsv" \
    --out-merged       "$SCRATCH/${LANG_CODE}_num_merged.tsv" \
    --out-unmatched    "$SCRATCH/${LANG_CODE}_num_unmatched.tsv" \
    --out-variants-in  "tools/variants_in/${LANG_CODE}/10_rule.tsv" \
    --force 2>&1 | tee "$WORK/logs/gen_num_${LANG_CODE}.log"
```

### 2.2 — LLM dry-run on 100 keys (no API calls)

Sanity-check prompts and cost estimate before spending money.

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

### 2.3 — LLM real run on 100 keys + eyeball

Spot-check quality before committing to the full run.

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

### 2.4 — LLM full run (~$5–10 on Sonnet 5.6)

```bash
python3 tools/llm_variants.py \
    --needs      "$WORK/meta/needs_variants.tsv" \
    --unmatched  "$SCRATCH/${LANG_CODE}_num_unmatched.tsv" \
    --letter-map "tools/letters/${LANG_CODE}.json" \
    --lang       "$LANG_CODE" \
    --model      "$LLM_MODEL" \
    --out-dir    "$LLM_OUT" \
    --force 2>&1 | tee "$WORK/logs/llm_${LANG_CODE}_full.log"
```

### 2.5 — Flatten LLM responses → `20_llm.tsv`

Converts `llm_responses.jsonl` into a contract-shaped file the Phase 3 merger
consumes directly.

```bash
python3 tools/flatten_llm_responses.py \
    --in  "$LLM_OUT/${LANG_CODE}_llm_responses.jsonl" \
    --out "tools/variants_in/${LANG_CODE}/20_llm.tsv" \
    --force
```

### 2.6 — Manual bootstrap (optional, between 2.5 and Phase 3)

Seeds `tools/variants_in/$LANG_CODE/30_manual.jsonl` from the top-100 keys in
`needs_variants.tsv`, each pre-populated with the current rule+LLM merge so you
review against a concrete baseline. Edit by hand, then proceed to Phase 3.

Available flags: `--dry-run` (preview what would be seeded, no write);
`--force` (re-seed an existing file — **clobbers prior manual edits**).

```bash
python3 tools/manual_bootstrap.py --lang "$LANG_CODE" --work "$WORK"
# Then edit tools/variants_in/$LANG_CODE/30_manual.jsonl if desired.
```

---

## Phase 3 — Variant merge + dict rewrite

Unions all `tools/variants_in/$LANG_CODE/*.{tsv,jsonl}` with priority by
filename prefix and honours `-key` suppress-lines. Then rewrites the dictionary.

### 3.1 — Merge variants → `variants/$LANG_CODE.tsv`

Same command, two flags:
- `--dry-run` previews adds/removes per source, writes nothing.
- bare command writes on first run; `--force` is only needed to overwrite an
  existing `variants/$LANG_CODE.tsv`.

```bash
# Preview (no write)
python3 tools/merge_variants.py --lang "$LANG_CODE" --dry-run

# Commit
python3 tools/merge_variants.py --lang "$LANG_CODE" --force
```

### 3.2 — Prepare pass 2 (with variants) — minutes

Rewrites the dictionary to include all merged variants.

```bash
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

## Phase 4 — Validation

### 4.1 — Symlink preflight

Every printed count must be 0 before continuing. A non-zero count means dead
symlinks — fix the audio root before training. The loop skips dirs that don't
exist yet: first pass (before filter) reports `corpus_train` + `corpus_all`;
`corpus_train2` only appears after Phase 7 and gets its own preflight at 7.2.

```bash
for C in corpus_train corpus_train2 corpus_all; do
    [[ -d $WORK/$C ]] || continue
    echo -n "$C broken audio symlinks: "
    find "$WORK/$C" -xtype l \( -name '*.wav' -o -name '*.flac' \) | wc -l
done
```

### 4.2 — Validate — 40–90 min (MFA runs a monophone sanity-train; scales with corpus size: SI 1.1 M segs → ~70 min)

A `Sound file read errors` line in the log means dead symlinks — see 4.1.

```bash
mfa validate "$WORK/corpus_train" "$WORK/dict/${LANG_CODE}.dict" \
    --temporary_directory "$MFA_TMP" \
    -j "$JTRAIN" --clean 2>&1 | tee "$WORK/logs/validate.log"
```

---

## Phase 5 — Round 1 training ⏱

Trains the r1 acoustic model on `corpus_train`. Not the published model — that
is r2 — but r1's per-utterance alignment scores are what Phase 7 uses to filter
outliers before retraining.

The patch bundle (`WAL + has_words + SAT meta`, applied by
`prereqs/0_env_setup/apply_mfa_wal_patch.sh`) must be in place before this phase and
Phase 8.

### 5.1 — Train r1 — multi-hour, overnight ⏱

`-j 24` avoids the known MFA 3.x SQLite lock at the post-training alignment
pass. If it still lock-dies, drop to `-j 16`.

```bash
mfa train "$WORK/corpus_train" "$WORK/dict/${LANG_CODE}.dict" \
    "$WORK/models/${LANG_CODE}_r1.zip" \
    --temporary_directory "$MFA_TMP" \
    -j "$JTRAIN" --clean 2>&1 | tee "$WORK/logs/train_r1.log"
```

### 5.2 — Verify r1 model

```bash
ls -la "$WORK/models/${LANG_CODE}_r1.zip"
```

---

## Phase 6 — Round 1 alignment ⏱

Aligns `corpus_train` with the r1 model. The resulting
`alignment_analysis.csv` is the input to Phase 7's filter.

### 6.1 — Align `corpus_train` with r1 — hours ⏱

```bash
mfa align "$WORK/corpus_train" "$WORK/dict/${LANG_CODE}.dict" \
    "$WORK/models/${LANG_CODE}_r1.zip" \
    "$WORK/aligned_r1" \
    --temporary_directory "$MFA_TMP" \
    -j "$JALIGN" --clean --output_format long_textgrid \
    2>&1 | tee "$WORK/logs/align_r1.log"
```

---

## Phase 7 — Filter

Drops the bottom 5 % by log-likelihood and the top 5 % by phone-duration
deviation (plus anything MFA failed to align at all), then symlinks the
kept segments into `corpus_train2/` for retraining.

### 7.1 — Filter r1 alignments → `corpus_train2` — hours (single-core; scales with corpus)

```bash
python3 filter_round.py \
    --work     "$WORK" \
    --analysis "$WORK/aligned_r1/alignment_analysis.csv" \
    2>&1 | tee "$WORK/logs/filter_r1.log"
```

### 7.2 — Symlink preflight on `corpus_train2`

Must be 0. Dead symlinks here re-propagate from dead entries in `corpus_train` —
fix before 8.1.

```bash
find "$WORK/corpus_train2" -xtype l \( -name '*.wav' -o -name '*.flac' \) | wc -l
```

---

## Phase 8 — Round 2 training ⏱

Retrains on the filtered `corpus_train2`. The r2 model is the published
acoustic model.

### 8.1 — Train r2 on `corpus_train2` — multi-hour, overnight ⏱

Same knobs as 5.1. Adds `--output_format long_textgrid` because `mfa train`
emits intermediate alignments too.

```bash
mfa train "$WORK/corpus_train2" "$WORK/dict/${LANG_CODE}.dict" \
    "$WORK/models/${LANG_CODE}_r2.zip" \
    --temporary_directory "$MFA_TMP" \
    -j "$JTRAIN" --clean --output_format long_textgrid \
    2>&1 | tee "$WORK/logs/train_r2.log"
```

### 8.2 — Verify r2 model

```bash
ls -la "$WORK/models/${LANG_CODE}_r2.zip"
```

---

## Phase 9 — Full-corpus alignment ⏱

The publishable output — one TextGrid per utterance across all of `corpus_all/`.
MFA walks the year-sharded tree and preserves the structure under the output dir,
so a single run yields a single DB (makes 10.1 trivial downstream).

HR-full r1 finished in ~21.8 h; r2 is similar.

### 9.1 — Align `corpus_all` with r2 — hours, the big one ⏱

```bash
mfa align "$WORK/corpus_all" "$WORK/dict/${LANG_CODE}.dict" \
    "$WORK/models/${LANG_CODE}_r2.zip" \
    "$WORK/aligned_r2_all" \
    --temporary_directory "$MFA_TMP" \
    -j "$JALIGN" --clean --output_format long_textgrid \
    2>&1 | tee "$WORK/logs/align_r2_all.log"
```

If you only have r1, swap `_r2` → `_r1` and `aligned_r2_all` → `aligned_r1_all`
throughout — 10.1–10.3 also key off those names, so swap consistently.

---

## Phase 10 — Postprocess & QA

### 10.1 — Extract per-utterance and per-word metrics — 10–30 min (scales with corpus size)

Pulls MFA's per-word log-likelihoods and duration deviations from the DB,
writes `meta/metrics.jsonl`, and appends `LogLikelihood` +
`DurationDeviation` tiers to every aligned TG for in-Praat triage.
Tier names are CamelCase — Praat renders anything after `_` as a subscript.
Auto-discovers the DB at `$MFA_TMP/corpus_all/corpus_all.db`; override with
`--mfa-db <path>` or `--corpus-name <name>` if needed.

```bash
python3 tools/extract_metrics.py \
    --work         "$WORK" \
    --aligned      aligned_r2_all \
    --corpus-name  corpus_all \
    --force 2>&1 | tee "$WORK/logs/extract_metrics.log"
```

### 10.2 — Smart sample for Praat review — minutes

Priority-fills buckets (worst, numeral, acronym, abbrev, symbol, annotation,
best, fp) with one physical file per key and all applicable bucket tags in
`manifest.csv`. Prefers `meta/metrics.jsonl` over `alignment_analysis.csv` for
per-utterance LL.

```bash
python3 tools/sample_for_review.py \
    --work        "$WORK" \
    --aligned     aligned_r2_all \
    --out         "$WORK/review_sample_r2" \
    --per-bucket  20 \
    --metrics     "$WORK/meta/metrics.jsonl" \
    --tarball
```

### 10.3 — Merge back into enriched JSONL (optional)

```bash
python3 merge.py \
    --jsonl    "$JSONL" \
    --work     "$WORK" \
    --aligned  "$WORK/aligned_r2_all" \
    --analysis "$WORK/aligned_r2_all/alignment_analysis.csv" \
    --out      "$WORK/out/${LANG_CODE^^}.mfa.jsonl" \
    --model    "${LANG_CODE}_r2" 2>&1 | tee "$WORK/logs/merge.log"
```

### 10.4 — Trim `_mfa_tmp` fat — do after Phase 10.1 (default)

MFA never purges `_mfa_tmp` after a run — `--clean` only wipes it at the
**start** of the next one. After Phase 10.1 has written `meta/metrics.jsonl`,
the MFCCs + alignment arks are no longer needed. Keep the SQLite DB in case
extract_metrics has to re-run (e.g. the zero-crossing nudge tier — see
`tools/extract_metrics.py` TODO).

```bash
find "$MFA_TMP" -mindepth 1 ! -name "*.db" -delete 2>/dev/null
find "$MFA_TMP" -type d -empty -delete 2>/dev/null
du -sh "$MFA_TMP"
```

### 10.5 — Full wipe `_mfa_tmp` — do at the very end, once all outputs are rescued

Final cleanup for a language. Only after every published artifact is safely on
disk (or uploaded elsewhere) and all training + alignment work is done:

- `$WORK/models/${LANG_CODE}_r2.zip` — published acoustic model
- `$WORK/aligned_r2_all/` — published TextGrids (incl. metric tiers)
- `$WORK/out/${LANG_UPPER}.mfa.jsonl` — enriched JSONL (Phase 10.3)
- `$WORK/meta/metrics.jsonl` — per-utterance metrics
- `$WORK/dict/${LANG_CODE}.dict` — published dictionary

```bash
rm -rf "$MFA_TMP"
```

---

Ivan Porupski · CLASSLA Lab, Jožef Stefan Institute · 2026
