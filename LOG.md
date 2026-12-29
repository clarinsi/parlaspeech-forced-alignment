# LOG · parlaspeech-forced-alignment

Append-only session journal. Newest entry on top. Every entry datetime-stamped
(`date '+%Y-%m-%d %H:%M'`). Never edit old entries; a correction is a new entry
that names the one it corrects.

Log each relevant step: a file created, moved, or materially changed; a decision
and its reason; a run launched or finished (command + output dir); a dead end;
a handoff prompt written. Do not log individual tool calls.

---

## 2026-12-29 · tools/scan_v3v4.py — rework pack_sample() tier layout

`pack_sample()` now always writes exactly 7 fixed tiers regardless of which sources are present. Missing source → single `n/a` interval + `[warn]` line to stdout; empty `filled-pauses` is valid (not an error).

Tier order and names (final):

| Tier | Source |
|---|---|
| `original-text` | `v4rec["text"]` as single interval spanning full utterance |
| `asr-gold` | `v4rec["words"]` — ASR word-level timing; labels sliced from text via `char_s`/`char_e` |
| `filled-pauses` | `v4rec["filled_pause"]` — dedicated JSONL key; empty list if absent |
| `kaldi-v3` | `words_align` from v3 JSONL (SI gets `n/a` — no `words_align` there) |
| `mfa-r1-v4` | words tier from r1 MFA TextGrid, all intervals unfiltered |
| `mfa-r2-v4` | words tier from r2 MFA TextGrid, all intervals unfiltered |
| `review` | always empty — human annotation canvas |

`v4_lookup` extended to also retain `words` and `filled_pause` fields (were previously dropped to free memory). `_FP_RE` constant removed — filled pauses no longer sourced from MFA TG label filtering.

---

## 2026-12-26 23:45 · prepare.py + merge.py + extract_metrics.py — pre-emptive perf refactors

Audit sweep after the `filter_round.py` embarrassment. Three HIGH/MED hotspots found via Explore + manual verification; all three patched with the same shape (set/dict lookup instead of per-utt syscall, or `ThreadPoolExecutor` instead of serial I/O). Not yet proven on the clock — untouched by SI's current r2 run, will land on next 10.1/10.3/prepare re-run.

- **`prepare.py`** — the `os.path.exists(src)` per utterance hit the mounted audio FS once per JSONL row (587 k on HR, 1.1 M on SI). Replaced with a one-time `os.walk(a.audio_root)` that builds `audio_set` and an O(1) `src in audio_set` check. `[info]` lines print the index size and elapsed. Expected drop: 10-20 min off Phase 1.1/3.2 on mounted FS.
- **`tools/extract_metrics.py`** — per-utt `rewrite_tg_with_metrics` was called serially inside the main DB loop. Wrapped the whole loop with a `ThreadPoolExecutor(max_workers=--workers, default=16)` and a bounded `pending` dict of in-flight futures (drained to half when it hits `max(16, workers*2)`). JSONL writes stay serial; TG rewrites run in parallel. Memory bounded by in-flight count × `words_out` size, not 1 M × `words_out`.
- **`merge.py`** — `align_record()` refactored to return `(result, local_stats)` instead of mutating a passed-in `stats` counter (thread-unsafe). Added a tiny `_bounded_in_order` helper (deque of ≤ `workers*4` futures, yield in input order) so JSONL output preserves input line order. Main loop became a generator over `(e, m, tg_path)` triples fed through the threaded worker. `--workers` arg added (default 16).
- **Audit downgrades vs the subagent's first pass:**
  - `merge.py:123` recursive glob — ONE-TIME discovery, linear in TGs, not a hazard. Left alone.
  - `sample_for_review.py` discovery globs — same. Left alone.
  - `prepare.py` per-utt LAB/symlink writes — not threaded; shared state (`st` counter, `ftok`/`ftrain`/`fexcl` file handles) makes that refactor non-trivial for modest gain. Deferred.
- **README** — added `*` footnote to HR row "Phases 1–4" noting the `prepare.py` refactor; HR number is from the old path. Phase 10 (extract_metrics / merge) isn't in the runtime table so no mark needed there.
- **Not touched this session:** `filter_round.py` (already refactored), `validate_corpus.py` (clean — streaming JSONL, no FS ops in loop), `evaluate.py` (not on critical path, review-set scale).

**Next:** SI Phase 8.1 (r2 train) still running; when it lands, 9.1 (align r2 on `corpus_all`) → 10.1 (`extract_metrics.py`, now threaded) → 10.3 (`merge.py`, now threaded). First real-world measurement on the three fixes lands when 10.1 runs on SI.

---

## 2026-12-26 23:15 · filter_round.py refactor confirmed — 5.6 h → 119 s on SI

First post-refactor run on SI: **119 seconds** total (train 1,105,371 · aligned 1,105,371 · dropped 112,642 · kept 992,729). That's a **~170× speedup** vs the 20,000 s baseline. Scandir pass was negligible; symlink loop coasted through the 992k kept utts at ~8,400/s with 16 threads (progress ticks landed within 1 s of each other).

- **HR back-estimate updated.** Pre-refactor HR 7.1 was back-estimated at ~4.2 h (corpus-hours ratio). Post-refactor expectation: ~90 s on HR (0.76 × 119 s). Both README table and the 22:00 LOG back-estimate superseded by the new numbers.
- **COMMANDS.md § 7.1** heading restored to "minutes".

---

## 2026-12-26 22:30 · filter_round.py — scandir index + threaded symlinks

Addresses the single-core filter bottleneck surfaced in the previous entry (5.6 h on SI).

- **Root cause.** Line 71 of the old code: `glob.glob(f"{d}/{k}.*")` ran **once per kept utterance** (~993k calls on SI). Each glob did an `os.listdir(d)` on the speaker dir (∼1.8k files for SI), so cost was quadratic within each speaker — worse on remote/networked FS where every stat is a round-trip.
- **Fix.** Replaced the per-utterance glob with a **single `os.scandir` pass** over `corpus_train` that builds `{utt_stem: [(path, spk), …]}`. Then threaded the symlink creation with `ThreadPoolExecutor(max_workers=16, --workers N tunable)`. Speaker dirs in `corpus_train2/` are pre-created serially before the thread pool starts, so no `makedirs` race.
- **Shape.** Same CLI (added `--workers`), same output files (`meta/train_round2.list`, `meta/dropped_round1.list`, `corpus_train2/{spk}/*` symlinks), same filter semantics. Phase split into 4 stages with elapsed per step + 5 %-tick progress prints during the symlink loop.
- **Expected runtime.** Scandir pass on 1 M files should be ~30 s; the ~2 M symlink syscalls across 16 threads should land in a few minutes total. We'll know on RS/next SI-style run — if it's still hours something else is wrong.
- **COMMANDS.md § 7.1 heading** left as "hours" until the first post-refactor run confirms minutes-scale.

---

## 2026-12-26 22:00 · SI Phase 6.1 + 7.1 + 7.2 done; 8.1 launched; filter single-core bottleneck flagged

- **Phase 6.1 — align r1 on `corpus_train`** completed. Wall-time: **61,641.493 s ≈ 17.1 h** on 1,105,371 utts. For comparison HR 6.1 was 21.8 h on 587k utts; SI's bigger corpus aligned faster per-utt — same shape as the r1 training comparison (cleaner dict, fewer alignment retries). TGs under `ivan_dev/scratch/SI_full/aligned_r1/`.
- **Phase 7.1 — `filter_round.py`** completed. Wall-time: **20,000 s ≈ 5.6 h** on 1.105M utts → **112,642 dropped / 992,729 kept (~10.2 %)**, lower than HR's ~16 % drop (filter thresholds × corpus noise interaction). COMMANDS.md § 7.1 previously estimated "minutes" — that was wrong; `filter_round.py` is pure-Python single-core, CPU-bound on the alignment_analysis.csv pass. Updated COMMANDS.md and the README runtime table.
- **HR back-estimate.** HR Phase 7.1 wall-time was never captured in LOG. Using Ivan's corpus-hours ratio (HR 3.1k h / SI 4.1k h ≈ 0.76): HR 7.1 ≈ **4.2 h**. By utt-count ratio (587k/1,105k ≈ 0.53) it's closer to 3.0 h. Audio-hours ratio chosen as the headline estimate per Ivan.
- **Phase 7.2 — symlink preflight** clean: 0 dead symlinks in `corpus_train2/`.
- **Flag — filter_round.py single-threaded.** At corpus scales ≥ 1 M utts it's a real bottleneck. Per-utterance scoring is embarrassingly parallel; a `multiprocessing.Pool` or `pandas`/`polars` vectorized pass would cut 5.6 h to minutes. Not now (SI mid-flight), parked for a slower moment.
- **Next:** 8.1 (`mfa train r2` on `corpus_train2`) running now. Expect multi-hour, overnight; Ivan reports back on completion.

---

## 2026-12-24 22:45 · SI r1 training complete — 52.2 h wall-time

- **what:** `mfa train "$WORK/corpus_train" … si_r1.zip` on SI (1,105,371 utts) finished. Total: **187,913.885 s ≈ 52.2 h wall-time** (3,131 min). No crashes; model saved to `ivan_dev/scratch/SI_full/models/si_r1.zip`. Patch bundle (WAL + has_words + SAT meta v2) in place throughout. Progress profile from the tee log: monophone 25 min, transition-stats accumulation 82 min, SAT ali+lat collection ~2 h 20 m, final alignment-quality analysis ~7 h 20 m — tail stages (ark→DB→quality) dominate as usual on big corpora.
- **comparison:** HR r1 was 34.3 h on 587k utts → 212 segs/min; SI r1 is 52.2 h on 1.105M utts → 353 segs/min. SI's larger corpus ate more wall time but throughput actually improved (fewer OOV drops, cleaner dict).
- **next:** 5.2 verify (`ls -la "$WORK/models/si_r1.zip"`) then Phase 6.1 — `mfa align corpus_train` with r1. Command matches COMMANDS.md § 6.1 verbatim; Ivan reports back on completion.

---

## 2026-12-24 22:30 · align_qc QoL round + collect_divergences full/subset split

Batch of UX fixes across two curator sessions. Pattern folded back into the portable workflow reference.

- **`collect_divergences.py` — output split.** Always writes the complete ranked `divergences.jsonl` unconditionally. `--per-tier N` and `--limit N` now control an **alongside** subset file (`divergences_pt{N}.jsonl` / `divergences_lim{N}.jsonl`), never gate whether the full file exists. Full = "pick a different subset later" artifact; subset = what the curator opens. `[done]` prints both counts.
- **`align_qc.py` — run picker.** If any prior runs exist, pick-list of `[ new run{N+1} ]` + every existing run, cursor defaults to the **latest existing run** (not "new"). Picking an existing run appends to it; all prior runs' decisions still union-load as `decided`.
- **`align_qc.py` — queue ordering.** `_choose_order` rewritten: **decided items come first**, undecided second. Within each half, words from the same `utterance_id` cluster together and sort by `word_idx` (chronological inside the utterance). Random order shuffles utterances, not words; `max_delta` ranks utterances by worst-word delta. Opening position jumps to first undecided → continuing a run with 9 decided now shows `[10/1497]` instead of `[1/1497]`.
- **`align_qc.py` — MP4 banner.** After help panel at startup, bold-yellow `OPEN MP4 IN NEW TAB — CLICK TO OPEN: /tmp/align_qc_clip.mp4` with blank lines around it.
- **`align_qc.py` — nav skip-render.** UP/DOWN sets a `_came_from_nav` flag; next header draw skips `_render_if` / `_mp4_if`, so UP/DOWN is instant. Press S to force re-render on the current item.
- **`align_qc.py` — D = disfluency toggle, no advance.** Reverted earlier "D auto-advances" behavior. D is metadata about the audio clip: toggles `disfluency` flag on the current item (True↔False), works with or without a prior decision, stays on item. Row carries forward other flags via `base_prev` if present.
- **`align_qc.py` — R/c/C split, S regens PNG+MP4.** R triggers `aplay` only (speaker); when `--aplay` is off R is removed from the status bar. `c/C` write a wider-pad clip WAV (VSCode preview refreshes). `S` re-renders spec AND rebuilds the MP4 in one shot.
- **`align_qc.py` — `[done]` no elapsed.** Removed `elapsed=…s` from the final TUI line; interactive-tool time is a hidden metric and showing it shames the curator.
- **`align_qc_spec.py` — spec bottom padding.** Added a 5th empty gridspec row (ratio 1.5, grey = figure background) and bumped FIGSIZE to `(12, 6.1)` so the VSCode media-player bar overlays the pad row instead of the r2 interval bar.
- **Reference-pack foldback:** new "Pipeline script patterns" section in the portable workflow guide codifying six recurring frictions (full-vs-subset outputs, run picker, MP4 banner, spec bottom pad, nav skip-render, D-key semantics, elapsed in `[done]`).

**Next:** Ivan continues curation runs on the current divergences; pipeline-side next milestone is SI Phase 6.1 (see entry above).

---

## 2026-12-24 15:12 · align-QC context tiers + phone notches + syll-bucket sampling

Four-way change so the curator can see **what phrase** they're judging and **where phone boundaries fall**, not just the isolated target word.

- **Producer schema extended** (`collect_divergences.py`):
  - `load_v3_words_align` now returns `(words_align, chars_align)` per id. V3 phone timings come from `chars_align` (char-level, Kaldi MFA).
  - New `scan_v3v4.read_tg_phones` mirrors `read_tg_words` on the "phones" tier.
  - Added `count_syll(word)` helper. Rule: `a/e/i/o/u` always count; syllabic `r` counts only when *neither* neighbour is a vowel (`prst`=1, `završno`=3, `vrh`=1).
  - Each divergence record now carries six new context arrays: `utt_{v3,r1,r2}_words` + `utt_{v3,r1,r2}_phones` (same `[text, start, end]` shape as the existing `utt_r2_words`), plus `syll_n` and `syll_bucket` on the target.
- **Sampling stratified by syllable buckets**: `--per-tier N` now splits each of fine/coarse/catastrophic across syll buckets `1 / 2-3 / 4+` (`SYLL_BUCKETS` constant), ≈ `N/3` per cell → **9 cells per shard**. Total output size stays ≈ `N × #tiers`. Print breakdown shows pool + kept per cell.
- **Spec renderer rewrite** (`align_qc_spec.py::_draw_interval_bar`):
  - Context words within the visible window laid out as light-gray boxes with labels (Praat-tier style). Target interval still drawn on top in system color (zorder bumped so overlay stays legible).
  - Phone-boundary notches (ruler-style, top + bottom of the bar) from the system's phone list. Dedup'd to a set of boundary times so adjacent-phone shared edges don't double-stroke.
  - `render_png` signature grew `ctx_{v3,r1,r2}` + `phones_{v3,r1,r2}` kwargs (all optional — backward compat with old records).
- **Consumer threading** (`align_qc.py::_render_if`): pulls the new arrays off `it.raw` and passes them through.

Verified with a Croatian-ish synthetic phrase (`ako se uzme u obzir treba pažljivo pratiti`, target `treba`): pixel scan on `/tmp/_test_spec.png` finds gray context (~28k px per row), colored targets (red/blue/green), notch pixels (~5k per row). MP4 cursor still sweeps cleanly (206 → 694 → 1282 px at t=0.1/0.5/1.0 s).

**Deferred (TODO in `render_png` docstring):** window logic should switch from `pad_s`-based to `±3 context words with ≥1 s minimum pad`, with the clip WAV cut to the same window ("audio and words should match"). Currently context is clipped to the existing `pad_s` window; functional but doesn't honour the ±3-word rule yet.

**Next:** Ivan reruns `collect_divergences.py` — new fields are produced, and the sampling spreads across syll buckets (expect 1/3 of each tier to be single-syllable, 1/3 2-3-syll, 1/3 4+-syll). Then curate against the new schema.

---

## 2026-12-24 14:00 · align-QC MP4 playback fixes (codec, cursor render, dpi)

Round-3 MP4 output had several issues surfaced by first in-anger use. All land in `tools/align_qc_spec.py`:

- **Audio codec: AAC → libmp3lame.** VSCode's Chromium-backed media preview couldn't decode the AAC-in-MP4 (video played, audio dead). Swapped `-c:a aac -b:a 160k` → `-c:a libmp3lame -b:a 128k`. libmp3lame is maximally compatible and already in the mfa env's ffmpeg build.
- **Cursor defaults: yellow 2px → darkred 10px.** 2 px is visually imperceptible at this figure size, and thin yellow gets eaten by yuv420p chroma subsampling. New defaults: `cursor_color="darkred@0.9"`, `cursor_width=10`.
- **DPI alignment for axis bbox.** `fig.canvas.get_width_height()` + `ax.get_window_extent()` return pixels at `fig.dpi` (matplotlib default 100), while `savefig(dpi=120)` writes the PNG at 120 — so the cursor x-range was in a 1200-wide coord system vs a 1440-wide PNG. Cursor swept only the left ~80 % of the real axis. Fix: construct the figure with `dpi=DPI` up front, so bbox and saved PNG agree.
- **drawbox → overlay for moving cursor.** Root cause of invisible cursor: **ffmpeg 6.x `drawbox` evaluates its `x/y/w/h` expressions only once at filter-init**, so the time-varying `x='L+W*t/dur'` stayed pinned at `t=0` forever. Despite the filter advertising timeline support (`T` flag), that only applies to the `enable` option, not the geometry expressions. Switched to the `overlay` filter with `eval=frame` and a dynamically-generated solid-color cursor PNG (PIL) — overlay *does* re-evaluate per frame, so the cursor actually slides. Cursor PNG written to a `tempfile.mkstemp()` path and unlinked after ffmpeg returns.

Verified via synthetic 3-s sine smoke test + per-frame pixel scan (`PIL`). ffprobe: h264 1440×624 + mp3 16 kHz. Cursor x at t=0.5/1.0/1.5s → 440/793/1174 pixels, matches `60 + 1320*t/1.8` to ~1 %.

**Next:** Ivan opens `/tmp/_test_out.mp4` (and subsequent `align_qc.py` runs) in VSCode to confirm the cursor sweeps left→right and the player bar scrubs cleanly.

---

## 2026-12-24 02:50 · align-QC round 3: NW pairing, MP4 cursor, multi-flag schema

Three structural fixes based on first-pass curation feedback:

- **Producer pairing — Needleman-Wunsch.** Position-based v3↔r2 pairing was generating cascading false positives (both aligners can drop/insert words independently; one filled-pause or skipped Kaldi token shifts all subsequent indices). `tools/collect_divergences.py` now does global sequence alignment on normalized text (`strip_prefix + .lower()`), emits divergences only for match cells. r1 is aligned independently against v3 and joined where both have a match. Word_idx on emitted rows is the r2 word index (so `fmt_local_ctx` keeps resolving to the right context word). Dropped `utt_has_repeated_tokens` flag and `.repeated.jsonl` sidecar — obsolete with NW. **Requires producer rerun** (~40 min).
- **MP4 playback with sliding cursor.** Static PNG + separately-played WAV left no way to tell what part of the audio was playing. `tools/align_qc_spec.py` now captures the spectrogram's axis bbox in PNG pixel coords after savefig and builds `/tmp/align_qc_clip.mp4` via ffmpeg's `drawbox` filter with a time-expression `x=L+W*t/dur`. Yellow 2px vertical line spans the full stacked figure, synced to audio playback. VSCode's media preview plays MP4 directly. Falls back silently to PNG+WAV if ffmpeg missing. Build time ~0.5–1s per item. `--no-mp4` opts out.
- **Decision schema — multi-flag + disfluency.** Rewrote the decision row to carry independent `v3_ok`, `r1_ok`, `r2_ok`, `disfluency`, `discard` fields instead of a single enum. Shortcut keys (1-6/A/N/X) set flag combos; `D` after any decision amends with `disfluency=true`; `/` attaches a comment; `W` writes a standalone note-only row. `shortcut` field preserves the keystroke for audit. Append-only: latest row per div_id wins on reload. Downstream one-hot is trivial.
- **TUI port.** `make_help_panel()` boxed startup panel + `make_status_bar()` one-liner under each item, both styled after `fp_bootstrapper/04_qc/fp_qc.py`. Prev-decision echo line shows a compact color-coded summary (`v3+ r1– r2+ disfl`) when revisiting an already-decided item.

All sat on top of the audio fallback + `--audio-root` fix from round 2. `--aplay` still off by default (remote server stays silent).

**Next:** Ivan reruns the producer with NW pairing, then reruns `align_qc.py` against the new divergences.jsonl. Open `/tmp/align_qc_clip.mp4` in VSCode's media preview once per session.

---

## 2026-12-24 01:30 · align-QC round 2: audio fallback, word-centered ctx, Praat spec port

- **what:**
  - `tools/align_qc.py`
    - `resolve_audio()` fallback chain: stored path → ext swap (.wav↔.flac) → `--audio-root` with 1/2/3 trailing path parts → "dot-restored" variant (reverses `clean_key`'s `.u<n>` → `_u<n>` so stem can match the untouched processed_audio filename). Resolution cached per div_id.
    - New `--audio-root` + `--ctx-words` flags.
    - Header no longer shows the full utt_text. New `fmt_local_ctx()` renders `utt_r2_words[word_idx±ctx_words]` with the target word bolded, ellipses marking truncation.
    - Header tightened: audio status tag (`audio ok` / `AUDIO MISSING`) at top, system colors on v3/r1/r2 labels, spec path shown as a copyable line, "repeated-tokens" demoted to a warn tag.
    - Cleaned duplicate "audio missing" print by resolving once and threading the result through `_play_if` + `_render_if`.
  - `tools/align_qc_spec.py` rewritten around `fp_bootstrapper/04_qc/fp_spec.py`: Praat-style spectrogram with F0 + F1/F2/F3 + glottal pulses on row 0, three stacked interval rows beneath, dashed system-color vlines through all rows. Graceful librosa-STFT fallback when parselmouth isn't installed (lower fidelity but functional).
- **producer run outcome** (previous command, 42 min, 2520s): 922,679 map rows → 745k with r2 compared → 619k survive 50ms pre-filter → **608,206 utterances with ≥1 divergent word · 2,675,962 divergent words total**. Tiered output: 500 fine + 500 coarse + 500 catastrophic + 1,323 repeated-token sidecar rows. Divergences file lands at `$WORK/meta/divergences.jsonl`. Numbers feel right — 2.68M divergent words off 745k compared utterances is ~3.6/utt, which matches the vibe of "most utterances have at least one 50ms+ disagreement, a few have many."
- **why the audio was broken:** `build_file_index` uses `rglob`, which returns symlinks regardless of target existence. corpus_all's symlinks pointed at processed_audio paths whose targets no longer exist on this remote — so wav_idx returned dead paths. The fallback chain now works around it; `--audio-root "$AUDIO"` is the intended invocation.
- **parselmouth deferred:** mfa env lacks `praat-parselmouth`. Spec currently falls back to librosa STFT (no pitch / formants / pulses). `pip install praat-parselmouth` inside the mfa env unlocks fp_spec-quality rendering; the renderer auto-detects.
- **next:** Ivan re-runs with `--audio-root "$AUDIO"`, confirms audio resolves. Decide on parselmouth install. Then first real curation session on the fine tier.

---

## 2026-12-23 23:20 · collect_contexts: canonicalize scope keys on load

- **what:** `tools/collect_contexts.py` `load_scope` now runs every scope key through a re-derived `safe_key` (strip prefix → safe_key → re-add prefix; preserves ordinal `_o` suffix). Writes a stderr `[warn]` with the first 5 raw->canonical renames when anything changed. Also fixed `ivan_dev/scratch/ctx_smoke/{needs,unmatched}.tsv` to canonical form (`acr_hdz_a` / `num_covid_19` instead of `acr_HDZ-a` / `num_COVID-19`).
- **why:** handover flagged that `acr_HDZ-a` and `num_COVID-19` smoke keys produced empty contexts. Root cause was not in collect_contexts itself — the real `needs_variants.tsv` from `prepare.py` always writes canonical keys (`acr_hdz_a`, `num_covid_19`) and the real pipeline matches fine. The hand-authored smoke fixtures broke the test by using raw casing + hyphens, which could never match what `tokens_of` emits. Canonicalization-on-load hardens the tool against hand-authored / legacy scope files without masking real bugs (the warning is loud).
- **verified:** smoke re-run — all 3 keys now get contexts. Also confirmed a raw-form `needs.tsv` triggers the warning and still matches via the canonical form.
- **next:** none — standalone fix. Does not block align-QC.


- **what:** three tools landed in `tools/` for the v3↔r1↔r2 word-level gold curation loop the handover described.
  - `tools/collect_divergences.py` — producer. Reads `v3v4_map.jsonl` + v3 JSONL + v4 JSONL + r1/r2 TGs, pairs words by position (same `strip_prefix + .lower()` rule as `scan_v3v4.compare_words`), emits per-word rows where max abs delta ≥ `--min-delta-ms` (default 50). Rows carry `tier` (fine 50-200ms / coarse 200-500 / catastrophic 500+), `utt_has_repeated_tokens` flag, three intervals, deltas block with max_abs, audio_path, full r2 word list for context. Sidecar `.repeated.jsonl` auto-written for position-pairing-unreliable utterances. `--per-tier N` for balanced sampling across tiers (defaults to 500 each → 1500 total).
  - `tools/align_qc_spec.py` — stacked-subplot spec renderer. Librosa STFT spectrogram on row 0; three thin rows beneath for v3/r1/r2 interval bars, each in system color with dashed vlines extending through every row. No overlays colliding on the same axes (Ivan's design call). Standalone CLI + `render_png()` for align_qc.py import.
  - `tools/align_qc.py` — curator TUI. Modeled on `fp_bootstrapper/04_qc/fp_qc.py`: ported `Player`, `getch`, `read_line_raw`, `load_clip`, simplified `pick_from_list`; stripped role/dataset/blind/IAA scaffolding. Keybinds: `1/2/3` v3/r1/r2 best · `4/5/6` v3/r1/r2 offender · `0/N` neither · `A` all · `X` discard · `W` note · `/` attach comment to last decision · `R` replay · `c/C` ±1s/±3s context · `S` refresh spec · `↑↓` nav · `J` jump · `Z` reshuffle · `Q`/Esc quit. Run files at `ivan_dev/scratch/align_qc_runs/<user>__curator__<stem>__run<N>.jsonl`, append-only, latest row per div_id wins (natural amend semantics). Shuffle by default, `--order max_delta` forces biggest-first.
- **smoke:** `collect_divergences.py` ran on HR to `divergences_smoke.jsonl` (50 rows, `--require-exact`, 40 min). Found: 619k utterances pass pre-filter (max_delta ≥ 50ms), 608k have ≥1 divergent word, 2.67M divergent words total. Top-of-list is dominated by catastrophic systematic failures (17-34s deltas), driven by: (a) repeated-word tokens in text causing position-pairing to latch onto wrong occurrence; (b) silence-trim divergence between v3 and MFA; (c) forward-grab across long gaps. Motivated the tier-bucket add + repeated-token sidecar before the production run.
- **production run queued:** without `--require-exact`, `--per-tier 500` — ~40 min, writes `$WORK/meta/divergences.jsonl` (+ `.repeated.jsonl` sidecar) + `$WORK/logs/collect_divergences.log`.
- **why:** v3 is not gold — early samples showed v3 forward-grabby too. Need per-word gold intervals (plus antigold) + failure-mode taxonomy to do real r2 evaluation + drive Path C. Tier buckets map to fp_qc's type grouping so fine/coarse/catastrophic can be reviewed as cohorts, like V/N/VN.
- **next:** Ivan launches the tiered producer, then runs `align_qc.py` on the resulting divergences.jsonl. First session should calibrate on the `fine` tier (adjudicable boundary calls) before descending into coarse + catastrophic.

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
