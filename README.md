# parlaspeech-forced-alignment

Per-language forced aligner for [ParlaSpeech](https://clarinsi.github.io/parlaspeech/) v4 ([CLARIN.SI dataset page](https://www.clarin.si/repository/xmlui/handle/11356/1864)) — word + grapheme boundaries, TextGrid-first output, trained acoustic model per language for publication alongside the data.

Built on **Montreal Forced Aligner 3.x** with a dictionary-variants pipeline for numerals, acronyms, abbreviations, and symbols (the things MFA chokes on when they're in the lab transcript but not in the dict). Scope: HR, RS, SI first; CZ, PL later.

> **MFA vs Kaldi, briefly.** [Kaldi](https://kaldi-asr.org/) is the underlying C++ ASR toolkit — HMM/GMM + DNN acoustic modeling, FST decoding, the works. [MFA](https://montreal-forced-aligner.readthedocs.io/) is a Python package that *wraps Kaldi's binaries* (`gmm-align-compiled`, `acc-tree-stats`, etc.) with alignment-specific defaults, a pronunciation-dict abstraction, and a CLI tuned for the "train an acoustic model then force-align my corpus" workflow. Same engine; MFA skips the bespoke-recipe ceremony Kaldi otherwise demands for every new dataset.

---

## ICM-structured workflow

The repo follows an [ICM (Intent–Context–Mechanism) structure](https://github.com/RinDig/icm-architect).
`COMMANDS.md` is the shared entry point for everyone working the pipeline —
operators copy-paste numbered `### N.M` blocks; automated workflows read
`AGENTS.md` first for routing and hard rules, then find the same blocks. Either
way "run Phase 2.4" is unambiguous.

| File | Role |
|---|---|
| `AGENTS.md` | Agent entry point — routing table and hard rules |
| `BLUEPRINT.md` | Stable architecture and schema reference |
| `LOG.md` | Append-only session journal |
| `COMMANDS.md` | Phase-by-phase runbook (humans and agents) |

---

## Workflow overview

Each language follows ten steps in order.

1. Prepare the corpus and base dictionary from the upstream JSONL (`prepare.py`).

> `corpus_train/` · `corpus_all/` · `dict/<lang>.dict` · `needs_variants.tsv` · `tokens.jsonl`

2. Generate pronunciation variants for numerals, acronyms, abbreviations, and symbols (rule scripts, LLM batch, manual review).
3. Merge all variant sources and rewrite the dictionary (`merge_variants.py`, then `prepare.py --variants`).

> `variants/<lang>.tsv` · `dict/<lang>.dict` (final, with all variants)

4. Validate the dictionary and corpus against MFA (`mfa validate`).
5. Train the first acoustic model on a training subset (`mfa train` → r1 model).

> **r1 checkpoint** — `models/<lang>_r1.zip`. Phoneme inventory is locked here. Deployable immediately; not the published model, but useful for spot-checking coverage before the overnight r2 run.

6. Align the training subset with the r1 model (`mfa align`).
7. Filter out low-quality utterances (`filter_round.py`). The script removes the bottom 5 % by log-likelihood and the top 5 % by phone-duration deviation.
8. Train the second acoustic model on the filtered subset (`mfa train` → r2 model).

> **r2 checkpoint** — `models/<lang>_r2.zip`. The published acoustic model. Usable for alignment on any new audio that matches the phoneme inventory.

9. Align the full corpus with the r2 model (`mfa align` → published TextGrids).

> `aligned_r2_all/<year>/<speaker>/*.TextGrid` — the published per-utterance boundaries.

10. Extract metrics, sample for human review, and merge back into the upstream JSONL (`extract_metrics.py`, `sample_for_review.py`, `merge.py`).

> `meta/metrics.jsonl` · metric tiers appended to every TextGrid · `out/<LANG>.mfa.jsonl` (enriched upstream JSONL)

Steps 5, 8, and 9 are the overnight stages. `COMMANDS.md` has the exact commands and expected runtimes for each step.

**Log-likelihood** is the acoustic model's probability that the observed audio matches the aligned phoneme sequence. Low values indicate that the audio does not fit the transcript or is degraded. **Phone-duration deviation** measures how far each aligned phone's duration is from the typical duration for that phone. High values indicate that individual phones were assigned implausible time spans: collapsed to near-zero duration, or stretched to absorb surrounding silence. The two metrics catch different failure modes. Both are written as quality tiers into the published TextGrids by `extract_metrics.py`, and both can be used to select exemplar or low-quality utterances before publishing.

---

## Quick start

0. **Get the corpus.** Input data is ParlaSpeech v4 from [CLARIN.SI](https://www.clarin.si/repository/xmlui/handle/11356/1864). Standalone download and pre-preparation scripts (sourced from the SSP repo) live in `prereqs/1_corpus_prep/`. If you already have SSP checked out locally, point the scripts at your existing `data/` tree — no re-download needed.
1. Read `COMMANDS.md` — the authoritative, phase-by-phase runbook. Set the variables at the top once per language, then run each `bash` block top-to-bottom.
2. Install the MFA env with `prereqs/0_env_setup/setup_env_cpu.sh`. Re-apply the patch bundle after any env rebuild (`prereqs/0_env_setup/apply_mfa_wal_patch.sh` — adds a SQLite WAL tweak to avoid the `-j > 16` lock, a `has_words` guard around the end-of-SAT word_interval INSERT, and mirrors the SAT trainer's `uses_speaker_adaptation` flag onto the worker so the exported meta is correct).
3. Phases 1–4 are minutes-scale. Phase 5 (train r1), Phase 8 (train r2), and Phase 9 (full-corpus align) are the overnight stages.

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
| `COMMANDS.md` | **Phase-by-phase runbook.** Start here for usage. |
| `parlaspeech_forced_alignment_plan.md` | Original scoping doc. |

### `prereqs/` — environment and corpus acquisition

#### `prereqs/0_env_setup/`
Conda env spec (`mfa_cpu.yaml`), installer (`setup_env_cpu.sh`), and the MFA WAL patch that unlocks `-j 24+` without SQLite contention.

#### `prereqs/1_corpus_prep/`
Download and pre-preparation scripts sourced verbatim from the SSP (slavic-speech-pipeline) repo. Covers the full ParlaSpeech v4 release (HR, RS, SI, CZ, PL); a ParlaSpeech-v4-only trim is a pending next-pass edit. `sync_from_ssp.sh` refreshes these files from the upstream SSP `1_data_prep/` folder.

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

## Dict key naming — why `acr_` / `num_` / `abr_` / `sym_` prefixes

The dictionary and LAB files use prefixed keys — `acr_HDZ`, `num_280`, `abr_dr`, `sym_percent`. **MFA itself has no notion of the prefix**; the prefix is a surface-category routing tag inside the `prepare.py → dict → LAB` pipeline. `prepare.py tokens_of()` classifies each whitespace token by shape (uppercase 2+ letters → `acr_`, digit-containing → `num_`, period + known abbrev → `abr_`, symbol-containing → `sym_`, else bare word) and writes the prefixed key into the LAB. MFA then builds an FST per LAB token against *only* that key's pronunciations.

What this buys:
- **Isolation for homograph collisions** — if a letter-spelled acronym shares its lowercased form with a real word (e.g. a hypothetical "POT" acronym read "po te" colliding with the noun `pot`), the prefix keeps their pronunciations separate so MFA doesn't pick the wrong one per occurrence. The collision count is non-trivial in practice: HR has **689** acronym keys whose lowercased form is also a bare-word dict key — these are real routing decisions the prefix is making.
- **Variant-generation scoping** — `llm_variants.py` sees `acr_HDZ` and knows to emit letter-spells + case endings, not generic word declensions.
- **Audit clarity** — `grep ^acr_ dict/<lang>.dict` lists every acronym at a glance.

For acronyms with no lowercase homograph (HDZ, SDP, HRT, OECD…) the prefix is just bookkeeping — there's no collision to protect against. But since the classifier runs on every token regardless, this is near-free; the 689 real collisions justify keeping the scheme.

---

## Filled-pause handling — how `fp` reaches MFA

Filled pauses are propagated into both the dict and the LAB via a timing-aware injection in `prepare.py`.

- **Dict side**: one entry, `filledpause<TAB>fp`. "filledpause" is a word with exactly one pronunciation, which is one phoneme named `fp`.
- **LAB side**: for each utterance, `prepare.insert_fps()` walks the text tokens in order, computes each token's ASR start time from the overlapping ASR words in `e["words"]`, sorts the fps from `e["filled_pauses"]` by `time_s`, and inserts a `filledpause` token into the LAB **before** the first text token whose ASR start is ≥ the fp's midpoint. Trailing fps land at the end.

The injection is **position-aware**: an fp whose midpoint falls between words A and B shows up between them in the LAB. MFA then aligns `filledpause` as a word of one phoneme and lets Viterbi settle its exact interval. Because training corpora include these injected fps, the `fp` phoneme accumulates statistics across the whole range of fillers that appear in parliamentary speech (`ovaj`, `ono`, `uh`, `eh`, schwa, breaths, sometimes cough-ish noise) — one acoustic cluster modeling a messy class. Empirically this makes r1/r2 more robust in surround-fp territory (observed on HR sample packs: r2 sometimes trims silence + fp placement neatly where v3 Kaldi doesn't).

---

## The variant-input contract

Any new source — rule generator, LLM, Whisper-lattice harvester, human — drops a file in `tools/variants_in/<lang>/<NN>_<source>.{tsv,jsonl}`. `NN` is a 2-digit priority (higher overrides lower on `suppress`). The merger handles both formats.

**TSV** — `key<TAB>spoken`; `-key<TAB>spoken` suppresses a lower-priority variant.

**JSONL** — one line per key, inline arrays, no key repetition:

```json
{"key": "acr_rh", "add": ["republika hrvatska", "republike hrvatske"], "suppress": ["replublika hrvatska"]}
```

Full grammar in `ivan_dev/plan_docs/pipeline_design.md`.

**Variant cost versus coverage.** Generating an average of 31.1 entries per bare cardinal key, 12.8 per ordinal, and 6.0 per year-ordinal-with-*godine* sounds expensive, but Kaldi's beam search prunes the resulting HMM states so aggressively that the full variant dictionary adds well under 0.1 % of total alignment compute. The payoff is real: without variants, MFA silently drops every utterance at the first OOV token, and numerals alone account for up to 15 % of corpus occurrences — turning a silent data-loss into a solved problem.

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

## Dictionary and acoustic model

The dictionary maps words to phoneme sequences. The acoustic model describes what each phoneme sounds like in audio. Training learns the acoustic model from paired audio and transcripts. Alignment uses both to place start and end times on each word and phoneme in new audio.

The dictionary and the acoustic model have different update costs. Updating the dictionary changes only what the next alignment run sees. Adding new words, fixing pronunciations, and adding variants are all safe changes. The acoustic model is not affected and does not need to be retrained. Adding a phoneme the model has not seen is different: the acoustic model has no trained states for that phoneme, so a full retrain is required.

Pronunciation variants are stored as extra lines in the dictionary. During alignment, the aligner picks the variant that best fits the audio.

---

## HR r2 model — phoneme inventory

The HR r2 model uses the phoneme set listed below. Any word in an incoming dictionary that maps to a phoneme not on this list causes MFA to skip the utterance containing that word.

**Core Croatian phonemes (28):**
`a b c d dž e f g h i j k l lj m n nj o p r s t u v z ć č đ š ž`

**Intentional non-core entries:**
- `fp` — filled-pause phone; the only dictionary entry is `filledpause fp`
- `q w x y` — letter-name spellings introduced by foreign acronym expansion in the variant pipeline

**Fringe entries that should have been normalized before training:**
- `ä é ö ü` — German and French diacritics from foreign proper nouns in parliamentary speech
- `ň ş ţ` — Czech, Slovak, and Turkish diacritics from cited names
- `ӧ` — a Cyrillic character, almost certainly a single foreign name

These fringe phonemes appear in a small number of dictionary entries. The model has very few training examples for each one, so alignment quality on utterances containing them is low. The aligner does not degrade on utterances that do not contain these phonemes.

For subsequent languages (SI, RS, CZ, PL), add normalization rules to `langs.py` before the dictionary build. Map each foreign diacritic to its nearest equivalent phoneme in the target language.

---

## SI r2 model — phoneme inventory

The SI r2 model uses the phoneme set listed below. Any word in an incoming dictionary that maps to a phoneme not on this list causes MFA to skip the utterance containing that word.

**Core Slovenian phonemes (26):**
`a b c d e f g h i j k l m n o p r s t u v z ć č š ž`

Note: `ć` is not a standard Slovenian grapheme but appears in the parliamentary corpus via names and citations from neighbouring languages; it was not normalised before training and landed as a core phone.

**Intentional non-core entries:**
- `fp` — filled-pause phone; the only dictionary entry is `filledpause fp`
- `q w x y` — letter-name spellings introduced by foreign acronym expansion in the variant pipeline

No fringe diacritics entered the SI model. The inventory is otherwise clean.

---

## Status

- **HR** — r2 model trained; full-corpus alignment running (Dec 2026). Quality control pending alignment completion. Dict-level minor updates applied this cycle (boundary-vowel and boundary-consonant dedup variants for numerals). Open pre-publication task: purge foreign-diacritic fringe phonemes (ä é ö ü ň ş ţ ӧ) via a normaliser script — planned next session.
- **RS, SI** — repeat the recipe once HR quality control is signed off.
- **CZ, PL** — out of scope until HR/RS/SI are green.

Trained models are intended for publication on CLARIN.SI (and likely HuggingFace) alongside the corresponding ParlaSpeech release.

---

## Runtime log

Approximate wall-clock times per pipeline stage per language. Fill in as runs
complete; parse from `$WORK/logs/` timestamps. Total covers Phase 1 through end
of Phase 9 (full-corpus align).

| Stage | HR | RS | SI | CZ | PL |
|---|---|---|---|---|---|
| Phases 1–4 (data prep, variants, validate) | ~1 h* | | ~1.5 h* | | |
| Phase 5 — train r1 | 34.3 h | | 52.2 h | | |
| Phase 6 — align r1 (corpus_train) | 21.8 h | | 17.1 h | | |
| Phase 7 — filter | ~90 s† | | 2 min | | |
| Phase 8 — train r2 | 27.0 h | | 46.4 h | | |
| Phase 9 — align r2 (corpus_all) | 20.3 h | | | | |
| **Total (Phases 1–9)** | **~105 h** | | | | |

† HR Phase 7 wall-time was never captured; back-estimated from SI (119 s) via the corpus-hours ratio (HR 3.1 k h / SI 4.1 k h ≈ 0.76). Pre-refactor (per-utt `glob.glob`, single-core) SI took 5.6 h; the scandir + 16-thread rewrite at 2026-12-26 cut it to 119 s. See LOG.

\* `prepare.py` was refactored at 2026-12-26 to pre-scan the audio tree once (replacing 1 M+ per-utt `os.path.exists` syscalls with an O(1) set lookup). HR Phase 1–4 was measured under the old path; the new timing will be noticeably shorter on next re-run. See LOG.

## Author

[Ivan Porupski](https://porupski.github.io/cv/) — [Jožef Stefan Institute](https://www.ijs.si/ijsw/JSI), December 2026.

## License

TODO. See [`LICENSE`](LICENSE).
