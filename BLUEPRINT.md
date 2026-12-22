# BLUEPRINT · parlaspeech-forced-alignment

Stable architecture reference. Rules here don't change per session; when they
must, bump `Last-updated` and log the change in `LOG.md`.

Last-updated: 2026-12-21

## Purpose

Produce word- and grapheme-level forced alignments (TextGrid-first) for
ParlaSpeech v4, one trained MFA acoustic model per language, for publication
alongside the data on CLARIN.SI (and likely HuggingFace). HR, RS, SI first;
CZ, PL later.

## Scope

- In scope: HR, RS, SI acoustic models + full-corpus alignment; dictionary
  variant pipeline for numerals, acronyms, abbreviations, symbols; quality
  filtering (log-likelihood + phone-duration deviation); metrics extraction;
  Praat review sampling; enriched JSONL output.
- Out of scope: CZ, PL (until HR/RS/SI are green); DNN/end-to-end models;
  ASR (this is alignment only); audio preprocessing (handled by SSP repo).

## Hard rules

- One acoustic model per language. Cross-language comparability is the goal;
  the same MFA curriculum (monophone → triphone → LDA → SAT) runs for every
  language unchanged.
- Dictionary changes (add words, fix pronunciations, add variants) are safe
  without retraining. Adding a phoneme the model has not seen requires a full
  retrain.
- Variant files land in `tools/variants_in/<lang>/` with a `NN_<source>` prefix.
  The merger (`tools/merge_variants.py`) is the only funnel; never cat-merge
  variant files by hand.
- The MFA patch bundle (`prereqs/0_env_setup/apply_mfa_wal_patch.sh`) must be applied
  before every `mfa train` run. Re-apply after any env rebuild.
- `ivan_dev/` is gitignored. All scratch, logs, models, and corpora live there.
  Never symlink or reference `ivan_dev/` paths from tracked scripts.

## Schema

**Dictionary** — one line per pronunciation: `word<TAB>phoneme phoneme …`
Variants are extra lines for the same word key.

**Variant-input contract** — TSV: `key<TAB>spoken` or `-key<TAB>spoken`
(suppress). JSONL: `{"key": "...", "add": [...], "suppress": [...]}`.
Priority by filename prefix: `10_rule` < `20_llm` < `30_manual`.

**TextGrid output** — `long_textgrid` format, one file per utterance, sharded
`<year>/<speaker>/`. Metric tiers (`_log_likelihood`, `_duration_deviation`)
appended in-place by `tools/extract_metrics.py`.

**Corpus symlink trees** — `corpus_train/`, `corpus_train2/`, `corpus_all/`
under `$WORK`. Each speaker dir contains `<utt>.lab` + `<utt>.<ext>` symlinks
into the SSP audio tree.

**Metrics** — `meta/metrics.jsonl`: one line per utterance with
`alignment_log_likelihood`, `phone_duration_deviation`, `snr`,
`intensity_deviation`, plus per-word derived fields.

**Enriched JSONL** — `out/<LANG>.mfa.jsonl`: upstream ParlaSpeech JSONL with
alignment boundaries and quality tiers merged back in.

## Pipeline

1. **Data prep** — `prepare.py` pass 1: JSONL → corpus trees + raw dict +
   `needs_variants.tsv`.
2. **Variant generation** — rule generator (`gen_<lang>_num_variants.py`) +
   LLM batch (`llm_variants.py` + `flatten_llm_responses.py`) + optional manual
   review (`manual_bootstrap.py`).
3. **Variant merge + dict rewrite** — `merge_variants.py` → `variants/<lang>.tsv`;
   `prepare.py --variants` → final dict.
4. **Validation** — symlink preflight + `mfa validate`.
5. **Round 1 training** — `mfa train` on `corpus_train` → `models/<lang>_r1.zip`.
6. **Round 1 alignment** — `mfa align corpus_train` with r1.
7. **Filter** — `filter_round.py`: drop bottom 5 % LL + top 5 % duration
   deviation → `corpus_train2/`.
8. **Round 2 training** — `mfa train` on `corpus_train2` → `models/<lang>_r2.zip`.
   This is the published model.
9. **Full-corpus alignment** — `mfa align corpus_all` with r2 → published TGs.
10. **Postprocess & QA** — metrics extraction, Praat sampling, JSONL merge.

## Adding a language

1. Add `langs.py` entry: `ABBREV` list, `normalize_word`, `split_units`, `safe_key`.
2. Add `tools/letters/<lang>.json` for LLM acronym hinting.
3. Write `tools/gen_<lang>_num_variants.py` (port from HR generator).
4. Run the full Phase 1–10 pipeline.
5. Update `README.md` Status section.

## Links

- Pack: `/home/ivan/Posao_me/speech_tech/github/ref_files/icm-architect-main`
- Family profile: `…/profiles/project-code/SKILL.md`
- ParlaSpeech dataset: https://www.clarin.si/repository/xmlui/handle/11356/1864
- Upstream audio/transcripts: slavic-speech-pipeline (SSP) repo
