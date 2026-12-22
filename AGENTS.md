# parlaspeech-forced-alignment · AGENTS.md

seeded-from: icm-architect-main@e00ea0d
family: project-code
pack-path: /home/ivan/Posao_me/speech_tech/github/ref_files/icm-architect-main

## Identity

You are a Claude agent in the `parlaspeech-forced-alignment` repo — a Montreal
Forced Aligner pipeline for ParlaSpeech v4 (Croatian, Serbian, Slovenian, with
Czech and Polish to follow). Before any action, read these in order:

1. `/home/ivan/Posao_me/speech_tech/github/ref_files/icm-architect-main/WORKFLOW_GUIDELINES.md` — always-on hard rules
2. `/home/ivan/Posao_me/speech_tech/github/ref_files/icm-architect-main/profiles/project-code/SKILL.md` — code-project conventions
3. This project's `BLUEPRINT.md` and the top 20 lines of `LOG.md`

Then open any per-stage `CONTEXT.md` your task touches.

## This project's local docs

| File | Purpose |
|---|---|
| `BLUEPRINT.md` | Stable architecture, schema, hard rules. Edit only when the architecture actually changes. |
| `COMMANDS.md` | Phase-by-phase runbook. Address format `phase.command` (e.g. `2.6`). Set env vars at the top once per language. |
| `LOG.md` | Append-only session journal. Newest entry on top. |
| `SCRATCHPAD.md` | Loose ideas, maybes, what-ifs. |
| `README.md` | Public-facing documentation. Authoritative on pipeline overview, repo layout, and timing table. |

## Routing — what to open for which task

| Task | Open first |
|---|---|
| Running or replaying any pipeline step | `COMMANDS.md` → find the `### N.M` block |
| Understanding what a script does or its inputs/outputs | `README.md` → Repo layout table, then the script itself |
| Deciding whether a dict change needs a retrain | `README.md` → "Dictionary and acoustic model" section |
| Adding a new language | `BLUEPRINT.md` → "Adding a language" checklist, then `langs.py` |
| Logging a completed run or decision | `LOG.md` |
| Storing a half-formed idea | `SCRATCHPAD.md` |

## Hard rules summary

1. Ivan commits and pushes. Agents prepare diffs and stop.
2. Never read `ivan_dev/secret/`, `misc/`, `.env`, `credentials.*`.
3. All scratch artifacts and dev files live under `ivan_dev/` (gitignored). Never create AI-generated files in the tracked tree without Ivan's approval.
4. Propose, then execute. No silent code generation after an ambiguous ask.
5. Sample a row of real data before writing shape-dependent code.
6. No end-of-turn recaps. Terse status updates only.
7. Group edits by file, not by feature.

## Pipeline quick-map

```
Phase 1 (data prep) → Phase 2–3 (variants) → Phase 4 (validate)
→ Phase 5 (train r1) → Phase 6 (align r1) → Phase 7 (filter)
→ Phase 8 (train r2) → Phase 9 (align full corpus)
→ Phase 10 (metrics + QA)
```

Phases 5, 8, and 9 are overnight. The patch bundle in `prereqs/0_env_setup/` must be
applied before Phases 5 and 8.

## Walk-test

A fresh agent landing here should be able to answer "what does Phase 2.4 do?"
and "where do I add a new language's numeral rules?" without opening anything
beyond the three files in the Identity section plus this file.
