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
export LANG_CODE=hr
export JSONL=/cache/ivanp/projects/slavic-speech-pipeline/data/unpacked/ParlaSpeech-HR-v4/ParlaSpeech-HR.v4.0/ParlaSpeech-HR.v4.0.jsonl
export AUDIO=/cache/ivanp/projects/slavic-speech-pipeline/data/processed_audio/ParlaSpeech-HR-v4
export AUDIO_EXT=.wav

# Working directories
export WORK=ivan_dev/scratch/HR_full
export SCRATCH=ivan_dev/scratch
export LLM_OUT=$SCRATCH/llm_out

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
python3 prepare.py \
    --jsonl       "$JSONL" \
    --lang        "$LANG_CODE" \
    --audio-root  "$AUDIO" \
    --audio-ext   "$AUDIO_EXT" \
    --out         "$WORK" \
    --shard-by-year 2>&1 | tee "$WORK/../prepare_pass1_${LANG_CODE}.log"
```

---

## Phase 2 — Rule-based numeral variants — seconds

```bash
python3 tools/gen_${LANG_CODE}_num_variants.py \
    --needs         "$WORK/meta/needs_variants.tsv" \
    --out-gen       "$SCRATCH/${LANG_CODE}_num_generated.tsv" \
    --out-merged    "$SCRATCH/${LANG_CODE}_num_merged.tsv" \
    --out-unmatched "$SCRATCH/${LANG_CODE}_num_unmatched.tsv" \
    --force 2>&1 | tee "$SCRATCH/gen_num_${LANG_CODE}.log"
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
python3 tools/llm_variants.py \
    --needs      "$WORK/meta/needs_variants.tsv" \
    --unmatched  "$SCRATCH/${LANG_CODE}_num_unmatched.tsv" \
    --letter-map "tools/letters/${LANG_CODE}.json" \
    --lang       "$LANG_CODE" \
    --model      "$LLM_MODEL" \
    --out-dir    "$LLM_OUT" \
    --force 2>&1 | tee "$LLM_OUT/llm_${LANG_CODE}_full.log"
```

---

## Phase 4 — Merge variants into one file

```bash
cat "$SCRATCH/${LANG_CODE}_num_generated.tsv" \
    "$LLM_OUT/${LANG_CODE}_acr_llm.tsv" \
    "$LLM_OUT/${LANG_CODE}_abr_llm.tsv" \
    "$LLM_OUT/${LANG_CODE}_sym_llm.tsv" \
    "$LLM_OUT/${LANG_CODE}_num_llm.tsv" \
    | sort -u > "$SCRATCH/${LANG_CODE}_variants_final.tsv"
wc -l "$SCRATCH/${LANG_CODE}_variants_final.tsv"
```

---

## Phase 5 — Prepare pass 2 (with variants) — minutes

```bash
python3 prepare.py \
    --jsonl       "$JSONL" \
    --lang        "$LANG_CODE" \
    --audio-root  "$AUDIO" \
    --audio-ext   "$AUDIO_EXT" \
    --out         "$WORK" \
    --variants    "$SCRATCH/${LANG_CODE}_variants_final.tsv" \
    --shard-by-year 2>&1 | tee "$WORK/../prepare_pass2_${LANG_CODE}.log"
```

---

## Phase 6 — Validate — minutes

```bash
mfa validate "$WORK/corpus_train" "$WORK/dict/${LANG_CODE}.dict" \
    -j "$JTRAIN" --clean 2>&1 | tee "$WORK/meta/validate.log"
```

---

## Phase 7 — Train r1 — multi-hour, overnight

`-j 24` avoids the known MFA 3.x SQLite lock at the post-training alignment
pass. If it still lock-dies, drop to `-j 16`.

```bash
mfa train "$WORK/corpus_train" "$WORK/dict/${LANG_CODE}.dict" \
    "$WORK/models/${LANG_CODE}_r1.zip" \
    -j "$JTRAIN" --clean 2>&1 | tee "$WORK/meta/train_r1.log"

# Verify before continuing!
ls -la "$WORK/models/${LANG_CODE}_r1.zip"
```

---

## Phase 8 — Align `corpus_train` — hours

```bash
mfa align "$WORK/corpus_train" "$WORK/dict/${LANG_CODE}.dict" \
    "$WORK/models/${LANG_CODE}_r1.zip" \
    "$WORK/aligned_r1" \
    -j "$JALIGN" --clean 2>&1 | tee "$WORK/meta/align_r1.log"
```

---

## Phase 9 — Align `corpus_all` per year shard — hours (the big one)

Each shard is independent; if one crashes, rerun just that year.

```bash
for S in "$WORK"/corpus_all/*/; do
    Y=$(basename "$S")
    [[ "$Y" =~ ^[0-9]{4}$ ]] || continue
    mfa align "$S" "$WORK/dict/${LANG_CODE}.dict" \
        "$WORK/models/${LANG_CODE}_r1.zip" \
        "$WORK/aligned_r1_all/$Y" \
        -j "$JALIGN" --clean 2>&1 | tee "$WORK/meta/align_r1_all_${Y}.log"
done
```

---

## Phase 10 — Rewrite TGs to the 3-tier Praat-review shape

```bash
python3 tools/rewrite_tgs.py \
    --tokens     "$WORK/meta/tokens.jsonl" \
    --aligned-in "$WORK/aligned_r1_all" \
    --out        "$WORK/aligned_r1_all_rewritten" \
    --force 2>&1 | tee "$WORK/meta/rewrite_tgs.log"
```

---

## Phase 11 — (optional) Merge back into enriched JSONL

```bash
python3 merge.py \
    --jsonl    "$JSONL" \
    --work     "$WORK" \
    --aligned  "$WORK/aligned_r1_all" \
    --analysis "$WORK/aligned_r1_all/*/alignment_analysis.csv" \
    --out      "$WORK/out/${LANG_CODE^^}.mfa.jsonl" \
    --model    "${LANG_CODE}_r1" 2>&1 | tee "$WORK/meta/merge.log"
```
