# parlaspeech-forced-alignment

Per-language forced aligner for [ParlaSpeech](https://www.clarin.si/repository/xmlui/handle/11356/1864) v4 — word + grapheme boundaries, TextGrid-first output, trained acoustic model per language for publication alongside the data.

Built on **Montreal Forced Aligner 3.x** with a dictionary-variants pipeline for numerals, acronyms, abbreviations, and symbols (the things MFA chokes on when they're in the lab transcript but not in the dict). Scope: HR, RS, SI first; CZ, PL later.

> **MFA vs Kaldi, briefly.** [Kaldi](https://kaldi-asr.org/) is the underlying C++ ASR toolkit — HMM/GMM + DNN acoustic modeling, FST decoding, the works. [MFA](https://montreal-forced-aligner.readthedocs.io/) is a Python package that *wraps Kaldi's binaries* (`gmm-align-compiled`, `acc-tree-stats`, etc.) with alignment-specific defaults, a pronunciation-dict abstraction, and a CLI tuned for the "train an acoustic model then force-align my corpus" workflow. Same engine; MFA skips the bespoke-recipe ceremony Kaldi otherwise demands for every new dataset.

---

## Quick start

1. Read `RECIPES.md` — the authoritative, phase-by-phase runbook. Set the variables at the top once per language, then run each `bash` block top-to-bottom.
2. Install the MFA env with `0_env_setup/setup_env_cpu.sh`. Re-apply the WAL tweak after any env rebuild (`0_env_setup/apply_mfa_wal_patch.sh` — avoids the `-j > 16` SQLite lock in MFA 3.x).
3. Phase 1 → Phase 5 is minutes-scale. Phase 7 (train) and Phase 9 (full-corpus align) are the hour/overnight stages.

Outputs land in `$WORK/aligned_r1_all/<year>/<speaker>/*.TextGrid` plus per-utterance and per-word metrics in `$WORK/meta/metrics.jsonl`.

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
            prepare.py --variants (dict rewrite) → mfa validate → mfa train → mfa align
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

## Status

- **HR** — r1 model trained; first full-corpus align completed with the acronym/variant fix (Dec 2026). Review pending.
- **RS, SI** — repeat the recipe once HR is signed off.
- **CZ, PL** — out of scope until HR/RS/SI are green.

Trained models are intended for publication on CLARIN.SI (and likely HuggingFace) alongside the corresponding ParlaSpeech release.
