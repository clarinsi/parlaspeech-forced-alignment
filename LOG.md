# LOG · parlaspeech-forced-alignment

Append-only session journal. Newest entry on top. Every entry datetime-stamped
(`date '+%Y-%m-%d %H:%M'`). Never edit old entries; a correction is a new entry
that names the one it corrects.

Log each relevant step: a file created, moved, or materially changed; a decision
and its reason; a run launched or finished (command + output dir); a dead end;
a handoff prompt written. Do not log individual tool calls.

---

## 2026-12-23 16:56 · README fixes + align-QC tool handover drafted

- **what:** (1) README dict-key section rewritten to acknowledge HR's
  689 real acr_↔bare-word collisions (confirmed by grep against
  `$WORK/dict/hr.dict`); earlier draft framed prefixes as "mostly
  bookkeeping" which turned out wrong. (2) Added a "Filled-pause
  handling — how `fp` reaches MFA" section explaining the dict entry
  (`filledpause<TAB>fp`) + the timing-aware `insert_fps` injection
  that places `filledpause` tokens between text tokens per fp midpoint
  vs ASR-start of surrounding words. (3) Drafted `ivan_dev/handovers/
  align_qc_handover.md` — self-contained prompt for a fresh Claude
  session to build `tools/collect_divergences.py` (producer) +
  `tools/align_qc.py` (curator loop, fp_qc.py-style terminal UI).
  Tool is for building GOLD per-word intervals from biggest v3↔r2
  disagreements; 50ms min delta, curator-only, single user.
- **why:** sample-pack review surfaced that v3 Kaldi is ALSO forward-grabby
  on cough/mic-hit→speech utterances — not ground truth. Need curated
  gold set to properly evaluate r2 and drive the Path C failure-mode
  study. Ivan prefers this done in a fresh session.
- **next:** Ivan copies the handover into a new Claude instance to
  implement. Once `divergences.jsonl` + `align_qc.py` exist, do a first
  pass of ~100 word pairs to calibrate thresholds.

---

## 2026-12-23 10:46 · scan_v3v4 sample packer — tiered by word count

- **what:** `tools/scan_v3v4.py` sample selection now packs per-threshold
  best+worst buckets instead of a single global 10+10. New `--word-thresholds`
  (default `5 10`) filters the scored pool by `r2_vs_v3.n_mfa_words >= T`
  before picking `--n-samples` (default 5) best and worst per tier. Default
  output: 20 TGs total (`ge5_best`, `ge5_worst`, `ge10_best`, `ge10_worst`).
  Manifest gains `n_mfa_words_r2` column.
- **where:** `tools/scan_v3v4.py` (CLI, selection loop, manifest row, docstring).
- **why:** previous `v3v4_samples.tar.gz` was dominated by 1-word utterances
  and visually unreviewable. Tiered pack ensures every bucket has utterances
  long enough to inspect in Praat.
- **next:** re-run on HR map (remote; Ivan to launch). Review the pack; decide
  whether to also add a `--only-tier` or export-contexts variant for the
  disfluency failure-mode study (priority #2).

---

## 2026-12-22 · HR LLM variant run — actual cost on Sonnet 5.6

- **what:** HR full-batch LLM variants run (acr+abr+sym, num via unmatched)
  completed on `anthropic/claude-sonnet-5.6`. **Actual cost: $8.17.**
- **why log:** script's up-front estimate was rough (uses first-batch token size
  × n_batches), diverges from actual once response variance is factored in.
  Recording the real number so we have calibration for RS/SI pricing budgets.
- **next:** fold a sampled context block into the LLM prompt (40 words before +
  token + 40 words after, ~10–20 contexts per key) — see today's planning
  entry below.

---

## 2026-12-21 · ICM adoption — COMMANDS.md restructure + scaffolding

- **what:** renamed `RECIPES.md` → `COMMANDS.md`; restructured 11 flat phases
  into 10 phases matching the README pipeline with `phase.command` numbering
  (1.1 through 10.4); added `AGENTS.md`, `BLUEPRINT.md`, `LOG.md`;
  updated `README.md` with ICM note, workflow checkpoints, and timing table stub
- **where:** repo root
- **why:** RECIPES.md phase numbering was flat and confusing (Phase 8.5, Phase 8.6
  as siblings of Phase 7); ICM files missing; phases didn't map to the tangibly
  big pipeline stages described in the README
- **next:** fill timing table as language runs complete; consider SCRATCHPAD.md
  if scratch notes accumulate

---

## 2026-12-21 · Log import — distilled from ivan_dev/plan_docs/log.md

Sessions 2026-11-30 through 2026-12-18. Full log retained at `ivan_dev/plan_docs/log.md`.
Order below: **pitfalls first**, then session entries newest → oldest.

**Pitfalls for new languages**
- Always run flatten+merge before `prepare.py --variants`. Dict gaps are silent: MFA drops utterances at the first OOV token.
- Apply all three patches before `mfa train`: WAL, `has_words` guard, SAT meta v2.
- Audio must be `.wav`; validate before training (`soundfile.LibsndfileError` in validate.log = broken audio, not a warning).
- Lock in `--temporary_directory "$MFA_TMP"` on every mfa call or the DB lands in `~/Documents/MFA/` and `extract_metrics.py` won't find it.

**2026-12-18 — r2 SAT meta bug: uses_speaker_adaptation=false (patch #3, the real fix)**
- Crash persisted: `KaldiFatalError: All stats are NULL` at sat_2 `automatically_obtain_questions`.
- Root cause: `SatTrainer.finalize_training` (sat.py:273-283) set `self.uses_speaker_adaptation = True` but not `self.worker`. Meta is written from worker → exported as `false`. sat_ali skipped the second fMLLR pass → sat_2 got empty tree stats → crash.
- v1 patch (set self + worker) confirmed ineffective: `TrainableAligner.meta` reads `training_configs[final_identifier].meta` (trainer.py:386) — each sibling config holds its own `False` default.
- **v2 patch (confirmed fixed):** iterate `self.worker.training_configs.values()`, set flag on each. Smoke test 2,000 utts / 20 speakers: trained end-to-end monophone→sat_3, 10,562 s (~2 h 56 m). Upstream PR candidate.
- Separate: 538,255 dead `.flac` symlinks in corpus_train2 deleted (had wrong flat-layout path); re-validated with `.wav` only.

**2026-12-16–17 — r2 SAT crash: word_interval_temp (patch #2)**
- `mfa train corpus_train2` crashed in SAT phase: `sqlite3.OperationalError: no such table: word_interval_temp`.
- Root cause: kalpy `extract_ctm` returned zero intervals on SAT first-pass arks → `word_intervals.csv` header-only → TEMP table never created → downstream INSERT crashed.
- Patch: `has_words` guard around word INSERT/DROP in `alignment/base.py` ~line 953. Sentinel `# <IJS-MFA-HAS-WORDS-GUARD>`. Folded into `apply_mfa_wal_patch.sh`.

**2026-12-15 — r1 re-align completed; path conventions locked**
- `mfa align corpus_all` with r1: **21.8 h wall-time** (78,668 s). TGs at `aligned_r1_all/<year>/<speaker>/`.
- `--temporary_directory "$MFA_TMP"` locked in for all future mfa calls; DB at `$WORK/_mfa_tmp/` not `~/Documents/MFA/`. All phases in RECIPES updated.
- `extract_metrics.py` and `sample_for_review.py` updated for single top-level `alignment_analysis.csv` and nested `year/speaker/` TG layout (rglob-based, layout-agnostic).

**2026-12-14 — r1 review; i-conjunction variants; pipeline tooling hardened**
- Root cause of `acr_rh` misalignment: flatten+merge step was never run → dict had no entry for it → "er ha" (2-phone fallback) with 2 s silence gap.
- Added `i`-conjunction generator in `gen_hr_num_variants.py` (`_with_i_conjunction()`); fixes `pedeset i dva` class.
- Praat tier names switched to CamelCase (`LogLikelihood`, `DurationDeviation`) to avoid Praat subscript rendering.
- `filter_round.py` on r1 align: **dropped 94,931 / 587,547 utts (~16%)**, kept 538,255 for corpus_train2 (union of bottom-5 % LL and top-5 % duration-deviation tails).

**2026-12-11 — Phase 9 partial crash: stray dirs + 3 broken symlinks**
- Phase 9 `mfa align` ran 6/8 year shards; 2018 and 2021 crashed on 3 broken `.wav` symlinks (0.08 s clips SSP never produced) + ~494 stray non-year dirs from a pre-`--year` prepare run that the shard loop iterated as if they were real shards.
- Fix: `prepare.py` now skips missing audio (logs to `meta/errors.jsonl`); RECIPES Phase 9 loop guards on `^[0-9]{4}$`.

**2026-12-10 — r1 model completed**
- `mfa train` on corpus_train: **34.3 h wall-time** (123,362 s). No crashes. `hr_r1.zip` 91 MB.

**2026-12-04 — Env + tools scaffolded**
- Added `0_env_setup/setup_env_cpu.sh`, `mfa_cpu.yaml`. Audio-tree symlink shim in `ivan_dev/`.
- `tools/merge_variants.py`, `flatten_llm_responses.py`, `manual_bootstrap.py`, `extract_metrics.py`, `sample_for_review.py` all written (not committed that session).

**2026-12-04 — HR full prepare; variant strategy locked**
- 922,671 segments → 587,547 train-eligible (63.7%); 18,316 unique variant keys (num=13.6k, acr=4.6k, sym=111, abr=17); 8 upstream duplicate-ID errors (harmless).
- Strategy: numerals = rule-based generator; acronyms = letter-spell + LLM top-200 word-reads; abbreviations/symbols = manual.
- Variant input contract: `tools/variants_in/<lang>/<NN>_<source>.{tsv,jsonl}`, higher `NN` wins on suppress.
- num2words `sr` post-processed via `_SR_TO_HR` table; `dve` deliberately kept bidirectional (heard in HR parliament).

**2026-11-30 — Kickoff: direction locked**
- MFA-only (old Kaldi bundle kept as eval baseline only). HR first, per-language models. RS/SI after HR QC.
