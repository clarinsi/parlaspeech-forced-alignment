#!/usr/bin/env python3
"""Call an OpenRouter LLM to spell out acronyms / abbreviations / symbols / mixed
numerals the rule-based generator couldn't handle. Writes per-kind TSVs.

Language-agnostic by design — swap `--letter-map tools/letters/<lang>.json`
and `--lang <code>` for RS / SI / CZ / PL. Reads the OR API key from
`--key-file` (default `ivan_dev/secret/key.txt`).

Safe-by-default:
- Never writes to input files.
- Refuses to overwrite output files without `--force`.
- `--dry-run` prints a cost estimate and a sample prompt; no API calls.
- `--limit N` caps targets (sorted by needs-variants `count` desc), so you can
  run on 100 keys first, eyeball the output, then let it loose.

Inputs that feed this script:
- `--needs`      needs_variants.tsv  (from prepare.py)
- `--unmatched`  unmatched.tsv       (from gen_<lang>_num_variants.py, optional)
- `--letter-map` tools/letters/<lang>.json  (used to build the acronym hint)
- `--contexts`   contexts.jsonl      (from tools/collect_contexts.py, optional)
                 per-key utterance windows that let the model see case/number
                 usage. If missing a key, that key simply gets no contexts.
- `--prior-variants` one or more TSVs of previously-emitted `key\tvariant`
                 lines (rule-based output, earlier LLM runs, manual seeds).
                 Shown to the model so it refines/extends rather than starts
                 cold. Capped per key by --max-prior-variants.

Outputs (in `--out-dir`):
- `<lang>_acr_llm.tsv`,  `<lang>_abr_llm.tsv`,
- `<lang>_sym_llm.tsv`,  `<lang>_num_llm.tsv`

Concatenate alongside the rule-based generator's `hr_num_generated.tsv` to
build the full variants file for `prepare.py --variants`.
"""
import argparse
import csv
import datetime
import json
import os
import re
import sys
import time
import urllib.request


OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# $/M tokens, approximate — update when prices shift.
# Unknown models fall back to (0, 0), so cost estimate silently shows $0.
PRICING = {
    "anthropic/claude-sonnet-5.6": (3.00, 15.00),
    "anthropic/claude-sonnet-4.6": (3.00, 15.00),
    "anthropic/claude-opus-4.7":   (15.00, 75.00),
    "anthropic/claude-opus-4.6":   (15.00, 75.00),
    "anthropic/claude-haiku-4.5":  (0.80, 4.00),
    "google/gemini-2.5-flash":     (0.30, 2.50),
    "google/gemini-2.5-pro":       (1.25, 10.00),
    "deepseek/deepseek-chat":      (0.27, 1.10),
}


# ─────────────────────────── letter-map helpers ───────────────────────────
def load_letter_map(path):
    """JSON of [{'letter': 'A a', 'name': 'a'}, ...] → lowercase-key dict."""
    entries = json.load(open(path, encoding="utf-8"))
    out = {}
    for e in entries:
        for L in e["letter"].split():
            out[L.lower()] = e["name"]
    return out


def letter_spell(word: str, letter_map: dict) -> str:
    """'HDZ' + HR map -> 'ha de ze'. Digraphs matched longest-first."""
    s = word.lower()
    digraphs = sorted((k for k in letter_map if len(k) > 1), key=lambda k: -len(k))
    out, i = [], 0
    while i < len(s):
        hit = next((d for d in digraphs if s.startswith(d, i)), None)
        if hit:
            out.append(letter_map[hit])
            i += len(hit)
        else:
            ch = s[i]
            if ch in letter_map:
                out.append(letter_map[ch])
            i += 1
    return " ".join(out)


# ─────────────────────────────── scope + prompt ───────────────────────────────
def parse_key_kind(key: str) -> str:
    for p in ("acr", "abr", "sym", "num"):
        if key.startswith(p + "_"):
            return p
    return "unknown"


def build_messages(entries, lang, letter_map):
    sys_msg = (
        f"You generate {lang.upper()} spoken pronunciations for parliamentary ASR alignment.\n"
        "For each target, emit ALL plausible spoken forms a native speaker would use,\n"
        "including common grammatical case/number variants (gen/dat/loc/instr), both\n"
        "for the base and for any suffix after a hyphen (e.g. '-a', '-u').\n"
        "\n"
        "Acronym handling:\n"
        "  - Some acronyms are READ LETTER-BY-LETTER (e.g. HDZ → 'ha de ze', 'ha de ze a').\n"
        "  - Others are READ AS A WORD (e.g. MOST → 'most', 'mosta', 'mostu').\n"
        "  - Many allow BOTH; emit both when both are natural.\n"
        "  - The 'hint' field is a mechanical letter-spell; USE IT if the acronym is\n"
        "    actually spelled out, OVERRIDE IT when it's read as a word. Hint of 'n/a'\n"
        "    means this is not an acronym — treat as word/compound.\n"
        "Numerals with letters (e.g. COVID-19 → 'kovid devetnaest') are expected.\n"
        "\n"
        "Extra signals (optional per target):\n"
        "  - 'context:' lines show the target as used in real sentences, with the\n"
        "    target wrapped in [brackets]. Use them to pick case/number forms that\n"
        "    actually occur. Contexts are raw text and may contain typos — treat as\n"
        "    informative, not authoritative.\n"
        "  - 'prior:' lines are previously-generated variants for this key. Treat\n"
        "    them as a starting proposal: keep what's correct, drop errors, add any\n"
        "    missing natural forms. Do NOT just echo them back.\n"
        "\n"
        "OUTPUT FORMAT, STRICT (no commentary, no extra lines):\n"
        "key=<target key>\n"
        "<variant 1>\n"
        "<variant 2>\n"
        "...\n"
        "---\n"
        "key=<next target key>\n"
        "..."
    )
    lines = []
    for e in entries:
        hint = e["hint"] or "n/a"
        lines.append(f"key={e['key']}  orig={e['orig']!r}  hint={hint}")
        for ctx in e.get("contexts") or ():
            before = ctx.get("before", "")
            token = ctx.get("token", e["orig"])
            after = ctx.get("after", "")
            snippet = " ".join(x for x in (before, f"[{token}]", after) if x)
            lines.append(f"  context: {snippet}")
        for v in e.get("prior") or ():
            lines.append(f"  prior: {v}")
    user_msg = (
        "Produce pronunciations for the following targets, one target per key= block,\n"
        "separated by '---'. Lowercase letters (and ščćžđ) only, plus spaces between\n"
        "letter-names. No punctuation, no digits, no comments.\n\n"
        + "\n".join(lines)
    )
    return [{"role": "system", "content": sys_msg},
            {"role": "user",   "content": user_msg}]


_CLEAN = re.compile(r"[^a-zščćžđ\s-]")


def parse_response(text: str):
    """Return {key: [variant, ...]}"""
    out, cur, cur_vars = {}, None, []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line == "---":
            if cur:
                out[cur] = cur_vars
            cur, cur_vars = None, []
            continue
        if line.lower().startswith("key="):
            if cur:
                out[cur] = cur_vars
            cur = line.split("=", 1)[1].strip()
            cur_vars = []
            continue
        if cur:
            v = _CLEAN.sub("", line.lower()).strip()
            v = re.sub(r"\s+", " ", v)
            if v:
                cur_vars.append(v)
    if cur:
        out[cur] = cur_vars
    return out


# ─────────────────────────────── OpenRouter call ───────────────────────────────
def call_or(api_key, model, messages, max_retries=3, timeout=120):
    data = json.dumps({"model": model, "messages": messages,
                       "temperature": 0.3}).encode()
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(
                OPENROUTER_URL, data=data, method="POST",
                headers={"Authorization": f"Bearer {api_key}",
                         "Content-Type": "application/json",
                         # OpenRouter dashboard attribution — otherwise "app unknown".
                         "X-Title": "parlaspeech-forced-alignment",
                         "HTTP-Referer": "https://github.com/clarinsi/parlaspeech-forced-alignment"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                payload = json.load(r)
            msg = payload["choices"][0]["message"]["content"]
            usage = payload.get("usage", {})
            return msg, usage
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            print(f"  retry {attempt + 1}: {e}", file=sys.stderr)
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


# ─────────────────────────────── main ───────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--needs", required=True)
    ap.add_argument("--unmatched", default=None,
                    help="unmatched.tsv from gen_<lang>_num_variants.py (optional)")
    ap.add_argument("--letter-map", required=True)
    ap.add_argument("--lang", default="hr")
    ap.add_argument("--model", default="anthropic/claude-sonnet-4.6")
    ap.add_argument("--kinds", default="acr,abr,sym,num",
                    help="comma-separated subset of acr,abr,sym,num")
    ap.add_argument("--limit", type=int, default=0,
                    help="cap number of targets (sorted by count desc). 0 = all")
    ap.add_argument("--batch-size", type=int, default=15)
    ap.add_argument("--contexts", default=None,
                    help="contexts.jsonl from tools/collect_contexts.py "
                         "(optional per-key utterance windows)")
    ap.add_argument("--max-contexts", type=int, default=20,
                    help="cap contexts shown per key (default: 20)")
    ap.add_argument("--prior-variants", nargs="+", default=None,
                    help="one or more TSVs of prior key\\tvariant lines")
    ap.add_argument("--max-prior-variants", type=int, default=10,
                    help="cap prior variants shown per key (default: 10)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="print cost estimate + sample prompt, no API calls")
    ap.add_argument("--key-file", default="ivan_dev/secret/key.txt")
    a = ap.parse_args()
    t0 = time.monotonic()
    print(f"[start] {time.strftime('%Y-%m-%d %H:%M:%S')}")

    kinds_wanted = set(a.kinds.split(","))
    letter_map = load_letter_map(a.letter_map)

    # Pull acr / abr / sym from needs_variants. Skip 'num' here — numerals are
    # either rule-handled already or pulled below from the unmatched.tsv with a
    # letter filter, so pure-digit num keys never reach the LLM.
    rows = []
    # quoting=QUOTE_NONE: prepare.py writes raw `example` text — a stray `"`
    # in a token (e.g. 'DUTB"') would otherwise make csv eat rows until the
    # next `"` and splice them into a single field.
    for r in csv.DictReader(open(a.needs, encoding="utf-8"),
                             delimiter="\t", quoting=csv.QUOTE_NONE):
        kind = parse_key_kind(r["key"])
        if kind not in kinds_wanted or kind == "num":
            continue
        hint = letter_spell(r["example"], letter_map) if kind == "acr" else None
        rows.append({"key": r["key"], "orig": r["example"], "kind": kind,
                     "hint": hint, "count": int(r["count"])})

    # num_* only via unmatched.tsv AND only when the example contains letters
    # (e.g. 'COVID-19', '90-tih', '10-ak'). Pure-digit unmatched (3-digit
    # ordinals, decimals) stay unaligned-as-spn; expansion path for the
    # comprehensive generator.
    HAS_LETTERS = re.compile(r"[A-Za-zčćžšđČĆŽŠĐ]")
    if a.unmatched and "num" in kinds_wanted and os.path.isfile(a.unmatched):
        for r in csv.DictReader(open(a.unmatched, encoding="utf-8"),
                                 delimiter="\t", quoting=csv.QUOTE_NONE):
            if not HAS_LETTERS.search(r.get("example", "")):
                continue
            rows.append({"key": r["key"], "orig": r["example"], "kind": "num",
                         "hint": None, "count": int(r["count"])})

    rows.sort(key=lambda r: -r["count"])
    if a.limit:
        rows = rows[:a.limit]
    print(f"targets in scope: {len(rows)}")
    if not rows:
        print("nothing to do.")
        return

    ctx_map = {}
    if a.contexts:
        with open(a.contexts, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                ctx_map[rec["key"]] = rec.get("contexts") or []
        print(f"contexts loaded for {sum(1 for v in ctx_map.values() if v):,} "
              f"keys (file has {len(ctx_map):,})")

    prior_map = {}
    if a.prior_variants:
        for path in a.prior_variants:
            if not os.path.isfile(path):
                print(f"  prior-variants skipped (not found): {path}")
                continue
            n = 0
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.rstrip("\n")
                    if not line or line.startswith("#") or "\t" not in line:
                        continue
                    k, v = line.split("\t", 1)
                    prior_map.setdefault(k, []).append(v)
                    n += 1
            print(f"  prior-variants {path}: {n:,} lines")
        for k in prior_map:
            # Preserve first-seen order; dedupe.
            seen, keep = set(), []
            for v in prior_map[k]:
                if v not in seen:
                    seen.add(v)
                    keep.append(v)
            prior_map[k] = keep
        print(f"  prior-variants cover {len(prior_map):,} keys")

    for r in rows:
        if ctx_map:
            r["contexts"] = (ctx_map.get(r["key"]) or [])[:a.max_contexts]
        if prior_map:
            r["prior"] = (prior_map.get(r["key"]) or [])[:a.max_prior_variants]

    # Cost estimate (uses the first batch as a size proxy).
    first_batch = rows[:min(a.batch_size, len(rows))]
    sample_msgs = build_messages(first_batch, a.lang, letter_map)
    sample_text = sample_msgs[0]["content"] + "\n\n" + sample_msgs[1]["content"]
    per_batch_in_tokens = max(1, len(sample_text.split()))
    n_batches = (len(rows) + a.batch_size - 1) // a.batch_size
    est_in = per_batch_in_tokens * n_batches
    est_out = len(rows) * 25
    p_in, p_out = PRICING.get(a.model, (0, 0))
    est_cost = est_in / 1e6 * p_in + est_out / 1e6 * p_out
    print(f"model:              {a.model}")
    print(f"batches:            {n_batches} × {a.batch_size} keys")
    print(f"approx in-tokens:   {est_in:,}")
    print(f"approx out-tokens:  {est_out:,}")
    print(f"approx cost ($):    {est_cost:.2f}")

    if a.dry_run:
        print("\n--- SAMPLE PROMPT (first batch) ---")
        print(sample_text[:2500])
        print(f"\nDRY RUN — no API calls, no files written  elapsed={time.monotonic()-t0:.0f}s")
        return

    if not os.path.isfile(a.key_file):
        sys.exit(f"--key-file not found: {a.key_file}")
    api_key = open(a.key_file).read().strip()
    if not api_key:
        sys.exit(f"--key-file is empty: {a.key_file}")

    os.makedirs(a.out_dir, exist_ok=True)
    out_paths = {k: os.path.join(a.out_dir, f"{a.lang}_{k}_llm.tsv")
                 for k in ("acr", "abr", "sym", "num")}
    jsonl_path = os.path.join(a.out_dir, f"{a.lang}_llm_responses.jsonl")
    for p in list(out_paths.values()) + [jsonl_path]:
        if os.path.exists(p) and not a.force:
            sys.exit(f"refuse to overwrite {p}; use --force")
    out_fp = {k: open(p, "w", encoding="utf-8") for k, p in out_paths.items()}
    jsonl_fp = open(jsonl_path, "w", encoding="utf-8")

    total_in, total_out, failed = 0, 0, []
    batches = [rows[i:i + a.batch_size] for i in range(0, len(rows), a.batch_size)]
    for i, batch in enumerate(batches, 1):
        ts = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        try:
            msg, usage = call_or(api_key, a.model,
                                 build_messages(batch, a.lang, letter_map))
        except Exception as e:
            print(f"batch {i}/{len(batches)}  FAILED: {e}", file=sys.stderr)
            for r in batch:
                failed.append(r["key"])
                jsonl_fp.write(json.dumps({
                    "key": r["key"], "orig": r["orig"], "kind": r["kind"],
                    "hint": r["hint"], "count": r["count"], "variants": [],
                    "n_contexts": len(r.get("contexts") or []),
                    "n_prior": len(r.get("prior") or []),
                    "model": a.model, "lang": a.lang, "timestamp": ts,
                    "error": str(e),
                }, ensure_ascii=False) + "\n")
            jsonl_fp.flush()
            continue
        total_in += usage.get("prompt_tokens", 0)
        total_out += usage.get("completion_tokens", 0)
        parsed = parse_response(msg)
        wrote = 0
        for r in batch:
            variants = parsed.get(r["key"], [])
            jsonl_fp.write(json.dumps({
                "key": r["key"], "orig": r["orig"], "kind": r["kind"],
                "hint": r["hint"], "count": r["count"], "variants": variants,
                "n_contexts": len(r.get("contexts") or []),
                "n_prior": len(r.get("prior") or []),
                "model": a.model, "lang": a.lang, "timestamp": ts,
            }, ensure_ascii=False) + "\n")
            if not variants:
                failed.append(r["key"])
                continue
            for v in variants:
                out_fp[r["kind"]].write(f"{r['key']}\t{v}\n")
                wrote += 1
        for fp in out_fp.values():
            fp.flush()
        jsonl_fp.flush()
        print(f"batch {i}/{len(batches)}  wrote {wrote}  "
              f"tok(in/out) {usage.get('prompt_tokens', 0)}/{usage.get('completion_tokens', 0)}")

    for fp in out_fp.values():
        fp.close()
    jsonl_fp.close()

    actual = total_in / 1e6 * p_in + total_out / 1e6 * p_out
    print(f"\ndone. input {total_in:,}  output {total_out:,}  actual cost ${actual:.2f}  elapsed={time.monotonic()-t0:.0f}s")
    print(f"failed keys: {len(failed)} (sample: {failed[:10]})")
    print(f"wrote to {a.out_dir}/{a.lang}_{{acr,abr,sym,num}}_llm.tsv")


if __name__ == "__main__":
    main()
