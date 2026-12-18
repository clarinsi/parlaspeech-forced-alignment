# parlaspeech-forced-alignment

Per-language forced aligner for [ParlaSpeech](https://clarinsi.github.io/parlaspeech/) v4 ([CLARIN.SI dataset page](https://www.clarin.si/repository/xmlui/handle/11356/1864)) — word + grapheme boundaries, TextGrid-first output, trained acoustic model per language for publication alongside the data.

Built on **Montreal Forced Aligner 3.x** with a dictionary-variants pipeline for numerals, acronyms, abbreviations, and symbols (the things MFA chokes on when they're in the lab transcript but not in the dict). Scope: HR, RS, SI first; CZ, PL later.

> **MFA vs Kaldi, briefly.** [Kaldi](https://kaldi-asr.org/) is the underlying C++ ASR toolkit — HMM/GMM + DNN acoustic modeling, FST decoding, the works. [MFA](https://montreal-forced-aligner.readthedocs.io/) is a Python package that *wraps Kaldi's binaries* (`gmm-align-compiled`, `acc-tree-stats`, etc.) with alignment-specific defaults, a pronunciation-dict abstraction, and a CLI tuned for the "train an acoustic model then force-align my corpus" workflow. Same engine; MFA skips the bespoke-recipe ceremony Kaldi otherwise demands for every new dataset.

---

## Quick start

1. Read `RECIPES.md` — the authoritative, phase-by-phase runbook. Set the variables at the top once per language, then run each `bash` block top-to-bottom.
2. Install the MFA env with `0_env_setup/setup_env_cpu.sh`. Re-apply the patch bundle after any env rebuild (`0_env_setup/apply_mfa_wal_patch.sh` — adds a SQLite WAL tweak to avoid the `-j > 16` lock, a `has_words` guard around the end-of-SAT word_interval INSERT, and mirrors the SAT trainer's `uses_speaker_adaptation` flag onto the worker so the exported meta is correct).
3. Phase 1 → Phase 5 is minutes-scale. Phase 7 (train r1), Phase 8.6 (train r2 on filtered corpus), and Phase 9 (full-corpus align) are the hour/overnight stages.

Outputs land in `$WORK/aligned_{r1,r2}_all/<year>/<speaker>/*.TextGrid` plus per-utterance and per-word metrics in `$WORK/meta/metrics.jsonl`.

---

## Pipeline in one glance

```
  ParlaSpeech v4 JSONL
          │
          ▼
  prepare.py  ──►  corpus_{train,all}/,  dict/<lang>.dict,
                   needs_variants.tsv,  tokens.jsonl
          │
          ├─► tools/gen_<lang>_num_variants.py ──► variants_in/<lang>/10_rule.tsv
          ├─► tools/llm_variants.py + flatten_llm_responses.py ──► 20_llm.tsv
          └─► tools/manual_bootstrap.py (edited by hand)       ──► 30_manual.jsonl
                                     │
                                     ▼
                     tools/merge_variants.py ──► variants/<lang>.tsv
                                     │
                                     ▼
            prepare.py --variants (dict rewrite) → mfa validate → mfa train (r1)
                                     │
                                     ▼
                            mfa align (corpus_train, r1)
                                     │
                                     ▼
                       filter_round.py (drop worst 5%+5%)
                                     │
                                     ▼
                           mfa train (r2, on corpus_train2)
                                     │
                                     ▼
                           mfa align (corpus_all, r2)
                                     │
                                     ▼
          tools/extract_metrics.py  ──► meta/metrics.jsonl + metric tiers in TGs
                                     │
                                     ▼
          tools/sample_for_review.py  ──► Praat review tarball
                                     │
                                     ▼
          merge.py  ──► out/<LANG>.mfa.jsonl   (enriched upstream JSONL)
          evaluate.py  ──► gold-vs-aligner boundary deltas
```

---

## Repo layout

### Root — the public pipeline

| File | Role |
|---|---|
| `prepare.py` | JSONL → corpus trees, dict, tokens, `needs_variants.tsv`. Two-pass: without variants (discover needs) then with variants (final dict). |
| `langs.py` | Per-language primitives: `ABBREV` list, `normalize_word`, `split_units` (phoneme split), `safe_key`. |
| `merge.py` | Fold aligned TGs + metrics back into the upstream JSONL, producing `out/<LANG>.mfa.jsonl`. |
| `evaluate.py` | Boundary-delta scoring vs a gold TG set. |
| `filter_round.py` | Filter aligned output into a cleaner train-set for the next round. |
| `textgrid.py` | Minimal TG read/write utilities used by the above. |
| `run_lang.sh` | One-shot language runner (legacy convenience; `RECIPES.md` is the current source of truth). |
| `RECIPES.md` | **Phase-by-phase runbook.** Start here for usage. |
| `parlaspeech_forced_alignment_plan.md` | Original scoping doc. |

### `0_env_setup/`
Conda env spec (`mfa_cpu.yaml`), installer (`setup_env_cpu.sh`), and the MFA WAL patch that unlocks `-j 24+` without SQLite contention.

### `tools/` — stage scripts the recipes call

| Tool | Stage |
|---|---|
| `gen_hr_num_variants.py` | Rule-based HR cardinal/ordinal/digit-sequence/year variants (SR hiljade + HR tisuće both emitted; language-agnostic port needed per new language). |
| `llm_variants.py` | OpenRouter LLM batch for acronyms / abbreviations / symbols / letter-bearing numerals. Language-agnostic via `--letter-map tools/letters/<lang>.json`. |
| `flatten_llm_responses.py` | JSONL LLM responses → contract-shaped TSV. |
| `manual_bootstrap.py` | Seeds `variants_in/<lang>/30_manual.jsonl` with top-N needed keys pre-filled for human review. |
| `merge_variants.py` | **The single funnel.** Union + suppress across `variants_in/<lang>/*.{tsv,jsonl}` with priority by filename prefix (`10_` < `20_` < `30_`). |
| `extract_metrics.py` | Pulls per-utterance (`alignment_log_likelihood`, `phone_duration_deviation`, `snr`, `intensity_deviation`) and per-word (derived from `phone_interval`) metrics from the MFA DB; writes `meta/metrics.jsonl` and appends metric tiers to each TG for Praat inspection. |
| `sample_for_review.py` | Priority-fill sampling of aligned TGs + wavs into a review tarball, one physical file per key, all bucket tags in `manifest.csv`. |
| `rewrite_tgs.py` | Legacy 3-tier TG rewriter — superseded by `extract_metrics.py`'s tier append, kept for reference. |
| `letters/<lang>.json` | Letter-spell map for a language (used by `llm_variants.py` to hint acronyms). |
| `variants_in/<lang>/` | Per-source variant TSV/JSONL inputs the merger consumes. |
| `patch_scripts/` | One-off fixers (audio-tree shim, orphan-dir cleanup). Not part of the standard flow. |

Development notes, session log, and scratch artifacts live under `ivan_dev/` (gitignored).

---

## The variant-input contract

Any new source — rule generator, LLM, Whisper-lattice harvester, human — drops a file in `tools/variants_in/<lang>/<NN>_<source>.{tsv,jsonl}`. `NN` is a 2-digit priority (higher overrides lower on `suppress`). The merger handles both formats.

**TSV** — `key<TAB>spoken`; `-key<TAB>spoken` suppresses a lower-priority variant.

**JSONL** — one line per key, inline arrays, no key repetition:

```json
{"key": "acr_rh", "add": ["republika hrvatska", "republike hrvatske"], "suppress": ["replublika hrvatska"]}
```

Full grammar in `ivan_dev/plan_docs/pipeline_design.md`.

---

## MFA training stages — what `mfa train` actually does

`mfa train` runs a staged HMM-GMM recipe: each stage trains on a fixed-size
subset of the corpus, aligns that subset with the resulting model, then hands
off to the next (richer) stage on a larger subset. The subset sizes are MFA
3.x defaults — language-independent by construction, which is what makes
cross-language results comparable at maximum precision quality: every
language sees the same curriculum regardless of corpus size.

| # | Stage | Subset (MFA default) | Model / features | What it adds |
|---|---|---|---|---|
| 1 | `monophone` | 2,000 utts, 40 iters | HMM-GMM monophone, MFCC + Δ + ΔΔ | Flat-start context-independent phones |
| 2 | `mono_ali` | 2,000 utts | — | Realign subset with the monophone model |
| 3 | `triphone` | 10,000 utts, 35 iters | HMM-GMM triphone + decision tree | Context-dependent state tying |
| 4 | `tri_ali` | 10,000 utts | — | Realign with the triphone model |
| 5 | `LDA + MLLT` | 10,000 utts, 35 iters | 9-frame LDA + MLLT, HMM-GMM triphone | Discriminant feature projection |
| 6 | `lda_ali` | 10,000 utts | — | Realign with the LDA/MLLT model |
| 7 | `sat` | 20,000 utts, 35 iters | fMLLR-adapted HMM-GMM triphone | Speaker-adaptive training |
| 8 | `sat_ali` | 50,000 utts | — | Realign with SAT model + second fMLLR pass |
| 9 | `sat_2` | full training corpus | fMLLR-adapted HMM-GMM triphone | Final SAT model on all clean utts |
| 10 | `mfa align` | full corpus | model from stage 9 | Produces the published TextGrids |

Why the fixed-subset curriculum matters for comparability:

- **Same model capacity across languages** — monophone→triphone→LDA→SAT uses the
  same number of Gaussians, states, and iterations regardless of how big the
  parent corpus is, so a Croatian model and a Serbian model are literally the
  same architecture.
- **Same training signal depth** — each stage sees the subset size its features
  need to converge, not more; lowering noise from "too much data too early"
  that would otherwise differ per language depending on how much data it has.
- **Only the final stages and the align pass scale with corpus size** — which
  is where scaling *should* help (SAT benefits from more per-speaker data;
  alignment runs on all data).

Two of our pipeline additions sit *between* MFA runs (not inside `mfa train`)
and are what pushes the recipe from "stock MFA" to "consistent cross-language
publication":

- **Round 1 → filter → round 2.** After the first full-corpus align, we drop
  the lowest 5 % by log-likelihood and the top 5 % by phone-duration deviation
  (`filter_round.py`), then retrain. Removes transcription/audio outliers that
  would otherwise bias SAT's fMLLR transforms toward noise.
- **Variant dictionary pipeline.** Every numeral / acronym / abbreviation /
  symbol in the LAB that's not in the dict gets a grapheme-faithful
  pronunciation via the `tools/variants_in/<lang>/` funnel. Without this, MFA
  silently truncates an utterance at the first OOV word, and your boundaries
  on `ovn` ("over night") after `OOV_123` are garbage.

---

## Status

- **HR** — r1 model trained; first full-corpus align completed with the
  acronym/variant fix (Dec 2026). r2 retrain in progress — blocked twice,
  first by a staging bug that produced 538k dead `.flac` symlinks against a
  flat layout assumption (fixed by switching the corpus to the intact `.wav`
  side and deleting the broken links), then by the MFA 3.4.5 `word_interval_temp`
  crash at end-of-SAT (covered by patch #2 in `apply_mfa_wal_patch.sh`).
  Retest with the full patch bundle re-applied is the next step.
- **RS, SI** — repeat the recipe once HR is signed off.
- **CZ, PL** — out of scope until HR/RS/SI are green.

Trained models are intended for publication on CLARIN.SI (and likely HuggingFace) alongside the corresponding ParlaSpeech release.
