#!/usr/bin/env python3
"""Terminal-driven word-alignment curator loop.

Consumes `divergences.jsonl` from `tools/collect_divergences.py` and lets a
single curator cast per-word votes on which of (v3 Kaldi, r1 MFA, r2 MFA)
placed the word correctly — or that none did, or that all three are
acceptable, or that the row is unusable (systematic mangle).

Patterns cribbed from fp_bootstrapper/04_qc/fp_qc.py (same Ivan, same DNA).

Keybinds
    1 / 2 / 3     v3 / r1 / r2 is the best placement
    4 / 5 / 6     v3 / r1 / r2 is the offender (other two acceptable)
    0 / N         neither is correct  (antigold)
    A             all three acceptable
    X             unusable (systematic mangle — discard from gold)
    W             standalone freeform note
    /             (after a decision) attach a comment to the just-written row
    R             replay the word clip (narrow)
    c / C         play ±1s / ±3s context around the word
    S             re-render the spectrogram PNG
    ↑ / ↓         prev / next undecided item (wraps)
    J             jump to item # (1-indexed within current queue)
    Z             reshuffle the remaining undecided items
    Q / Esc       save and quit

Decision JSONL schema — one row written per keystroke:
    {
      "div_id": "...", "ts": "2026-12-23T14:02:11+01:00",
      "run_id": 1,
      "decision": "v3_best"|"r1_best"|"r2_best"
                 |"v3_bad"|"r1_bad"|"r2_bad"
                 |"neither"|"all"|"discard"|"comment",
      "comment": "optional freeform",
      "decision_time_s": 4.3,
      "played_contexts": ["R", "c"],
      "max_abs_delta_ms": 176,
      "tier": "fine"|"coarse"|"catastrophic",
      "utt_has_repeated_tokens": true
    }

On reload, the LATEST row per div_id wins (append-only amend semantics).

Run inside the `mfa` mamba env. Run files land under
    ivan_dev/scratch/align_qc_runs/<user>__curator__<stem>__run<N>.jsonl
by default; override via --out-dir.
"""
import argparse
import datetime as _dt
import getpass
import json
import os
import random
import re
import select
import signal
import subprocess
import sys
import termios
import time
import tty
from dataclasses import dataclass
from pathlib import Path

import soundfile as sf

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from align_qc_spec import render_png as _render_png  # noqa: E402


# ─── constants ────────────────────────────────────────────────────────────

ESC = "\x1b"
BS = {"\x7f", "\x08"}
CR = {"\r", "\n"}

DEFAULT_OUT_DIR = Path("ivan_dev/scratch/align_qc_runs")
DEFAULT_SPEC_PNG = Path("/tmp/align_qc_spec.png")
DEFAULT_CLIP_WAV = Path("/tmp/align_qc_clip.wav")

DECISION_KEYS = {
    "1": "v3_best", "2": "r1_best", "3": "r2_best",
    "4": "v3_bad",  "5": "r1_bad",  "6": "r2_bad",
    "0": "neither", "n": "neither", "N": "neither",
    "a": "all",     "A": "all",
    "x": "discard", "X": "discard",
}
DECISION_LABEL = {
    "v3_best": "v3 best",
    "r1_best": "r1 best",
    "r2_best": "r2 best",
    "v3_bad":  "v3 bad (r1+r2 ok)",
    "r1_bad":  "r1 bad (v3+r2 ok)",
    "r2_bad":  "r2 bad (v3+r1 ok)",
    "neither": "neither",
    "all":     "all acceptable",
    "discard": "discard (systematic)",
    "comment": "comment",
}
COLOR_V3, COLOR_R1, COLOR_R2 = 203, 39, 77   # red-ish, blue-ish, green-ish
TIER_COLORS = {"fine": 108, "coarse": 214, "catastrophic": 196}


# ─── pretty-print helpers ─────────────────────────────────────────────────

PRETTY = True

def c(text, code=None, bold=False):
    if not PRETTY or code is None:
        return "\033[1m" + text + "\033[0m" if bold else text
    prefix = "\033[1m" if bold else ""
    return prefix + "\033[38;5;" + str(code) + "m" + text + "\033[0m"


def b(text):
    return c(text, bold=True)


def dim(text):
    return "\033[2m" + text + "\033[0m" if PRETTY else text


def _menu_write(s):
    sys.stdout.write(s)
    sys.stdout.flush()


# ─── audio ────────────────────────────────────────────────────────────────

class Player:
    """Writes each clip to a stable path (so VSCode's media preview stays open
    on it and refreshes between items). Only spawns `aplay` if `use_aplay=True`
    — default off so the remote server stays silent during VPN sessions."""

    def __init__(self, sr=16000, clip_path=DEFAULT_CLIP_WAV, use_aplay=False):
        self.sr = sr
        self.clip_path = Path(clip_path)
        self.use_aplay = use_aplay
        self._proc = None

    def play(self, clip):
        self.stop()
        self.clip_path.parent.mkdir(parents=True, exist_ok=True)
        # 16-bit PCM — VSCode's built-in audio preview reads PCM reliably;
        # float WAV sometimes doesn't play in the preview.
        sf.write(str(self.clip_path), clip, self.sr,
                 format="WAV", subtype="PCM_16")
        if self.use_aplay:
            try:
                self._proc = subprocess.Popen(
                    ["aplay", "-q", str(self.clip_path)],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
            except FileNotFoundError:
                self._proc = None

    def stop(self):
        if self._proc and self._proc.poll() is None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=0.5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
        self._proc = None


def load_clip(path, start_s, end_s, pad_s):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    info = sf.info(str(path))
    sr = info.samplerate
    s = max(0, int(round((start_s - pad_s) * sr)))
    e = min(info.frames, int(round((end_s + pad_s) * sr)))
    data, sr = sf.read(str(path), start=s, stop=e, dtype="float32",
                      always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != 16000:
        import librosa
        data = librosa.resample(data, orig_sr=sr, target_sr=16000)
    return data


# ─── keystroke input ──────────────────────────────────────────────────────

def getch():
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = os.read(fd, 1).decode("utf-8", errors="replace")
        if ch == ESC:
            ready, _, _ = select.select([sys.stdin], [], [], 0.05)
            if ready:
                seq = os.read(fd, 2).decode("utf-8", errors="replace")
                if seq == "[A":
                    return "UP"
                if seq == "[B":
                    return "DOWN"
                return ""
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
    return ch


def read_line_raw(prompt, initial=""):
    sys.stdout.write(prompt)
    if initial:
        sys.stdout.write(initial)
    sys.stdout.flush()
    buf = list(initial)
    while True:
        ch = getch()
        if ch == ESC:
            sys.stdout.write("\r\x1b[2K")
            sys.stdout.flush()
            return None
        if ch in CR:
            sys.stdout.write("\n")
            sys.stdout.flush()
            return "".join(buf).strip()
        if ch in BS:
            if buf:
                buf.pop()
                sys.stdout.write("\b \b")
                sys.stdout.flush()
            else:
                sys.stdout.write("\r\x1b[2K")
                sys.stdout.flush()
                return None
            continue
        if isinstance(ch, str) and ch.isprintable():
            buf.append(ch)
            sys.stdout.write(ch)
            sys.stdout.flush()


def pick_from_list(title, items, default_idx=0):
    """Nav + letter-filter list picker. Enter picks, Esc cancels. Returns the
    picked string or None. Simplified clone of fp_qc.pick_from_list."""
    if not items:
        return None
    sel = min(default_idx, len(items) - 1)
    search = ""
    drawn = 0

    def _visible():
        if not search:
            return list(range(len(items)))
        s = search.lower()
        return [i for i, it in enumerate(items) if s in it.lower()]

    while True:
        if drawn:
            _menu_write("\x1b[" + str(drawn) + "F\x1b[J")
        drawn = 0
        header = b(title)
        if search:
            header += "  " + dim("(filter: " + search + ")")
        _menu_write(header + "\n")
        drawn += 1
        vis = _visible()
        if not vis:
            _menu_write(dim("  (no match — BS to clear)") + "\n")
            drawn += 1
        else:
            if sel not in vis:
                sel = vis[0]
            for i in vis:
                if i == sel:
                    _menu_write("\x1b[7m ▶ " + items[i] + "\x1b[0m\n")
                else:
                    _menu_write("   " + items[i] + "\n")
                drawn += 1
        _menu_write(dim("  ↑/↓ · type to filter · Enter · Esc") + "\n")
        drawn += 1
        ch = getch()
        if ch == "UP" and vis:
            i = vis.index(sel) if sel in vis else 0
            sel = vis[(i - 1) % len(vis)]
        elif ch == "DOWN" and vis:
            i = vis.index(sel) if sel in vis else -1
            sel = vis[(i + 1) % len(vis)]
        elif ch in CR and vis:
            picked = items[sel]
            _menu_write("\x1b[" + str(drawn) + "F\x1b[J")
            return picked
        elif ch == ESC:
            _menu_write("\x1b[" + str(drawn) + "F\x1b[J")
            return None
        elif ch in BS:
            if search:
                search = search[:-1]
            else:
                _menu_write("\x1b[" + str(drawn) + "F\x1b[J")
                return None
        elif ch and len(ch) == 1 and ch.isprintable():
            search += ch


# ─── data & run file ──────────────────────────────────────────────────────

RUN_RE = re.compile(r"^(?P<user>[^_]+)__curator__(?P<ds>.+?)__run(?P<n>\d+)\.jsonl$")


@dataclass
class Item:
    div_id: str
    utterance_id: str
    word: str
    word_idx: int
    tier: str
    max_abs_delta_ms: float
    audio_path: str | None
    v3: dict | None
    r1: dict | None
    r2: dict | None
    utt_text: str
    utt_has_repeated_tokens: bool
    raw: dict


def load_divergences(path):
    items = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            items.append(Item(
                div_id=r["div_id"],
                utterance_id=r.get("utterance_id", ""),
                word=r.get("word", ""),
                word_idx=int(r.get("word_idx", 0)),
                tier=r.get("tier", "catastrophic"),
                max_abs_delta_ms=r.get("deltas_ms", {}).get("max_abs", 0.0),
                audio_path=r.get("audio_path"),
                v3=r.get("v3"),
                r1=r.get("r1"),
                r2=r.get("r2"),
                utt_text=r.get("utt_text", ""),
                utt_has_repeated_tokens=r.get("utt_has_repeated_tokens", False),
                raw=r,
            ))
    return items


def list_runs(out_dir, user, dataset):
    """Enumerate existing run files for (user, dataset). Newest first."""
    if not out_dir.exists():
        return []
    runs = []
    for p in out_dir.iterdir():
        m = RUN_RE.match(p.name)
        if not m:
            continue
        if m["user"] != user or m["ds"] != dataset:
            continue
        rows = load_decisions_from(p)
        runs.append({
            "n": int(m["n"]),
            "path": p,
            "decided_count": len(rows),
            "last_ts": max((r.get("ts") or "" for r in rows.values()), default=""),
        })
    runs.sort(key=lambda d: d["n"], reverse=True)
    return runs


def load_decisions_from(path):
    """Return {div_id: latest_row} from a single run file."""
    out = {}
    if not path.exists():
        return out
    for line in path.open(encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        k = r.get("div_id")
        if not k:
            continue
        prev = out.get(k)
        if prev is None or (r.get("ts") or "") >= (prev.get("ts") or ""):
            out[k] = r
    return out


def load_decisions_union(paths):
    """Union of decisions across multiple run files; latest ts wins."""
    out = {}
    for p in paths:
        for k, r in load_decisions_from(p).items():
            prev = out.get(k)
            if prev is None or (r.get("ts") or "") >= (prev.get("ts") or ""):
                out[k] = r
    return out


# ─── display helpers ──────────────────────────────────────────────────────

def _fmt_interval(iv, color):
    if iv is None:
        return dim("n/a")
    dur = (iv["end"] - iv["start"]) * 1000
    return c(f"{iv['start']:.3f}–{iv['end']:.3f}s ({dur:.0f}ms)", color)


def _fmt_deltas(d):
    """Pretty-print the deltas dict; max_abs highlighted."""
    parts = []
    for k in ("v3_r2_start", "v3_r2_end", "v3_r1_start", "v3_r1_end",
              "r1_r2_start", "r1_r2_end"):
        v = d.get(k)
        if v is not None:
            parts.append(f"{k}={v:.0f}")
    tail = c(f"max_abs={d.get('max_abs', 0):.0f}ms", 196, bold=True)
    return "  ".join(parts) + "  " + tail


def _tier_tag(tier):
    code = TIER_COLORS.get(tier, 244)
    return c(f"[{tier}]", code, bold=True)


def render_item_header(it, idx, total, n_done, remaining, ctx_words,
                       resolved_path, spec_png, clip_wav, audio_only):
    rep = c("  ⚠ repeated-tokens", 220, bold=True) if it.utt_has_repeated_tokens else ""
    print()
    print(b(f"── item {idx+1}/{total}  decided:{n_done}  remaining:{remaining} ──")
          + rep)
    print(f"  {_tier_tag(it.tier)}  max {c(f'{it.max_abs_delta_ms:.0f}ms', 196, bold=True)}  "
          f"{dim(it.div_id)}")
    utt_r2 = it.raw.get("utt_r2_words") or []
    print("  " + b("ctx: ") + fmt_local_ctx(utt_r2, it.word_idx, ctx_words, it.word))
    print(f"  {c('v3:', COLOR_V3)} {_fmt_interval(it.v3, COLOR_V3)}   "
          f"{c('r1:', COLOR_R1)} {_fmt_interval(it.r1, COLOR_R1)}   "
          f"{c('r2:', COLOR_R2)} {_fmt_interval(it.r2, COLOR_R2)}")
    print("  " + _fmt_deltas(it.raw.get("deltas_ms", {})))
    if resolved_path is None:
        stored_tail = "/".join((it.audio_path or "").split("/")[-3:]) or "(none)"
        print(c(f"  audio: MISSING  (stored: {stored_tail})", 196, bold=True))
    else:
        live = resolved_path.exists()
        tag = c("ok", 108) if live else c("resolved but vanished", 196, bold=True)
        src = "stored" if str(resolved_path) == (it.audio_path or "") else "fallback"
        print(dim(f"  audio: {resolved_path}  [{tag}, {src}]"))
        if not audio_only:
            print(dim(f"  spec:  {spec_png}"))
        print(dim(f"  clip:  {clip_wav}"))


def print_statusbar():
    print()
    print("  " + b("1/2/3") + " best  " + b("4/5/6") + " offender  "
          + b("0/N") + " none  " + b("A") + " all  " + b("X") + " discard  "
          + b("W") + " note  " + b("/") + " attach")
    print("  " + b("R") + " replay  " + b("c/C") + " ctx 1s/3s  "
          + b("S") + " spec  " + b("↑/↓") + " nav  " + b("J") + " jump  "
          + b("Z") + " reshuffle  " + b("Q") + " quit")


# ─── main loop ────────────────────────────────────────────────────────────

def _iso_now():
    return _dt.datetime.now(_dt.timezone.utc).astimezone().isoformat(timespec="seconds")


def _derive_dataset_tag(div_path):
    """Short tag derived from divergences file stem (safe for run filenames)."""
    tag = div_path.stem
    tag = re.sub(r"[^A-Za-z0-9_-]", "_", tag)
    return tag or "align"


def _choose_order(items, order, decided, seed):
    """Return the queue of Item objects in the requested order, decided ones last.

    Undecided come first (in order); decided appended after (same order).
    """
    undec = [it for it in items if it.div_id not in decided]
    dec = [it for it in items if it.div_id in decided]
    if order == "random":
        rng = random.Random(seed)
        rng.shuffle(undec)
    else:  # max_delta
        undec.sort(key=lambda it: it.max_abs_delta_ms, reverse=True)
    return undec + dec


def resolve_audio(stored_path, root=None, exts=(".wav", ".flac")):
    """Resolve a (possibly dead) stored audio path to an actually-readable file.

    Tries, in order:
      1. the stored path verbatim
      2. the stored path with each ext swapped in
      3. if `root` is given, root / tail-of-stored (1, 2, 3 trailing parts)
         with each extension in `exts`
      4. the "dot-restored" variant: the producer's `clean_key` replaces dots
         with underscores. If root is given, try `<parent_id>/<segment_id>.ext`
         form by restoring the leftmost underscore group before `_u<digits>`.
    Returns a Path, or None if nothing exists.
    """
    if stored_path is None:
        return None
    p = Path(stored_path)
    if p.exists():
        return p
    for ext in exts:
        q = p.with_suffix(ext)
        if q.exists():
            return q
    if root is None:
        return None
    root = Path(root)
    parts = p.parts
    for n in (1, 2, 3):
        if n > len(parts):
            break
        tail = Path(*parts[-n:])
        for ext in exts:
            cand = root / tail.with_suffix(ext)
            if cand.exists():
                return cand
    # "dot-restored" variant: producer renames `ParlaMint-HR_...0.u123_a-b` →
    # `ParlaMint-HR_...0_u123_a-b`. Reverse the first `_u<digits>` boundary.
    stem = p.stem
    m = re.search(r"_(u\d+_)", stem)
    if m:
        restored = stem[:m.start()] + "." + stem[m.start() + 1:]
        parent = stem[:m.start()]  # e.g. ParlaMint-HR_2020-03-26-0
        for ext in exts:
            for cand in (root / parent / (restored + ext),
                         root / (restored + ext),
                         root / parent / (stem + ext)):
                if cand.exists():
                    return cand
    return None


def _span_bounds(v3, r1, r2):
    """Union span across all available intervals: {start, end} or None.
    Spec render + clip playback both reference this bound so what you see
    is what you hear."""
    ivs = [iv for iv in (v3, r1, r2) if iv is not None]
    if not ivs:
        return None
    return {"start": min(iv["start"] for iv in ivs),
            "end":   max(iv["end"]   for iv in ivs)}


def _play_if(player, resolved_path, iv, pad_s, actions_log, action_tag):
    if resolved_path is None or iv is None:
        return
    try:
        clip = load_clip(resolved_path, iv["start"], iv["end"], pad_s)
        player.play(clip)
        actions_log.append(action_tag)
    except FileNotFoundError:
        print(dim(f"  (audio missing: {resolved_path})"))
    except Exception as ex:
        print(dim(f"  (playback error: {ex})"))


def _render_if(it, resolved_path, spec_png, pad_s):
    """Trigger a spec PNG render for the current item. Silently skip on errors.
    The spec window matches what _play_if uses: [min_start - pad_s, max_end + pad_s]."""
    if resolved_path is None or it.v3 is None or it.r2 is None:
        return
    try:
        _render_png(
            out_path=spec_png,
            audio_path=resolved_path,
            word=it.word,
            v3=it.v3, r1=it.r1, r2=it.r2,
            pad_s=pad_s,
        )
    except Exception as ex:
        print(dim(f"  (spec render skipped: {ex})"))


def fmt_local_ctx(utt_r2_words, word_idx, radius, target):
    """Format a word-centered context slice from utt_r2_words. The target word
    (at word_idx) is bolded; ellipses mark truncation on either side."""
    if not utt_r2_words:
        return c(target, 231, bold=True)
    lo = max(0, word_idx - radius)
    hi = min(len(utt_r2_words), word_idx + radius + 1)
    parts = []
    for i in range(lo, hi):
        w = utt_r2_words[i][0] if utt_r2_words[i] else ""
        if i == word_idx:
            parts.append(c(w, 231, bold=True))
        else:
            parts.append(w)
    prefix = dim("… ") if lo > 0 else ""
    suffix = dim(" …") if hi < len(utt_r2_words) else ""
    return prefix + " ".join(parts) + suffix


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--divergences", type=Path,
                    help="input divergences.jsonl (interactive picker if omitted)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                    help=f"run file directory (default: {DEFAULT_OUT_DIR})")
    ap.add_argument("--user", default=None,
                    help="curator name for run filenames (default: $USER)")
    ap.add_argument("--order", choices=("random", "max_delta"), default="random",
                    help="initial queue order. Reshuffle live with Z.")
    ap.add_argument("--seed", type=int, default=None,
                    help="shuffle seed (default: time-based)")
    ap.add_argument("--pad-s", type=float, default=1.0,
                    help="pad added before min(v3,r1,r2 start) and after "
                         "max(v3,r1,r2 end) for the clip + spec window. "
                         "Both audio playback and the spectrogram render use "
                         "this same window so what you see is what you hear "
                         "(default 1.0s).")
    ap.add_argument("--ctx-small-s", type=float, default=2.0,
                    help="c keybind pad (default 2.0s)")
    ap.add_argument("--ctx-large-s", type=float, default=5.0,
                    help="C keybind pad (default 5.0s)")
    ap.add_argument("--spec-png", type=Path, default=DEFAULT_SPEC_PNG,
                    help=f"spec PNG path (default: {DEFAULT_SPEC_PNG})")
    ap.add_argument("--clip-wav", type=Path, default=DEFAULT_CLIP_WAV,
                    help=f"stable WAV path for the current clip; open once in "
                         f"VSCode's audio preview and it auto-refreshes "
                         f"(default: {DEFAULT_CLIP_WAV})")
    ap.add_argument("--audio-root", type=Path, default=None,
                    help="fallback root for audio when the stored path is a "
                         "dead symlink (tries progressive path suffixes + "
                         "extension swap under this root).")
    ap.add_argument("--ctx-words", type=int, default=5,
                    help="words of local context shown on each side of the "
                         "target word (default: 5)")
    ap.add_argument("--audio-only", action="store_true",
                    help="skip spec PNG render (saves ~0.5s per item)")
    ap.add_argument("--no-autoplay", action="store_true",
                    help="don't refresh the clip file on item display "
                         "(press R to refresh on demand)")
    ap.add_argument("--aplay", action="store_true",
                    help="spawn `aplay` on every play. Off by default — on a "
                         "remote machine this would make the server play out "
                         "loud with no benefit to you. VSCode media preview "
                         "on the clip-wav file is the normal path.")
    a = ap.parse_args()

    t0 = time.monotonic()
    print(f"[start] {time.strftime('%Y-%m-%d %H:%M:%S')}")

    # Resolve inputs ------------------------------------------------------
    div_path = a.divergences
    if div_path is None:
        candidates = sorted(
            Path("ivan_dev/scratch").rglob("divergences*.jsonl"))
        if not candidates:
            print("no --divergences given and nothing under ivan_dev/scratch/.")
            sys.exit(2)
        picked = pick_from_list(
            "pick a divergences file",
            [str(p) for p in candidates])
        if not picked:
            print("cancelled.")
            sys.exit(0)
        div_path = Path(picked)

    user = a.user or os.environ.get("USER") or getpass.getuser() or "curator"
    dataset = _derive_dataset_tag(div_path)
    a.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] load divergences: {div_path}")
    items = load_divergences(div_path)
    if not items:
        print("empty file — nothing to do.")
        return
    print(f"       loaded {len(items):,} rows  "
          f"(fine={sum(1 for it in items if it.tier=='fine'):,}  "
          f"coarse={sum(1 for it in items if it.tier=='coarse'):,}  "
          f"catastrophic={sum(1 for it in items if it.tier=='catastrophic'):,})")

    print(f"[2/4] run files under {a.out_dir}  (user={user}, dataset={dataset})")
    prev_runs = list_runs(a.out_dir, user, dataset)
    for r in prev_runs:
        print(f"       run{r['n']}: {r['decided_count']} decided, "
              f"last_ts={r['last_ts']}  ({r['path'].name})")

    next_n = (prev_runs[0]["n"] + 1) if prev_runs else 1
    run_path = a.out_dir / f"{user}__curator__{dataset}__run{next_n}.jsonl"
    decided = load_decisions_union([r["path"] for r in prev_runs])
    print(f"       opening run{next_n} → {run_path.name}  "
          f"({len(decided):,} already decided across prior runs)")

    seed = a.seed if a.seed is not None else int(time.time())
    print(f"[3/4] build queue (order={a.order}, seed={seed})")
    queue = _choose_order(items, a.order, decided, seed)

    # Jump to first undecided for initial position
    first_undec = next((i for i, it in enumerate(queue)
                        if it.div_id not in decided), 0)
    idx = first_undec

    print(f"[4/4] start curator loop — {len(queue) - len(decided):,} undecided  "
          f"→ {run_path}")
    print_statusbar()

    log_f = run_path.open("a", encoding="utf-8")
    player = Player(sr=16000, clip_path=a.clip_wav, use_aplay=a.aplay)
    prev_sigint = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    resolved_cache = {}

    def _resolve(it):
        if it.div_id not in resolved_cache:
            resolved_cache[it.div_id] = resolve_audio(it.audio_path, a.audio_root)
        return resolved_cache[it.div_id]

    try:
        last_div_id_written = None
        while 0 <= idx < len(queue):
            it = queue[idx]
            resolved_path = _resolve(it)
            remaining = sum(1 for qit in queue if qit.div_id not in decided)
            autoplay = (not a.no_autoplay) and (it.div_id not in decided)

            render_item_header(it, idx, len(queue), len(decided), remaining,
                               a.ctx_words, resolved_path, a.spec_png,
                               a.clip_wav, a.audio_only)
            if it.div_id in decided:
                print(c("  ✓ decided: " + decided[it.div_id].get("decision", "?"),
                        108))

            actions_log = []
            span = _span_bounds(it.v3, it.r1, it.r2)
            if not a.audio_only:
                _render_if(it, resolved_path, a.spec_png, a.pad_s)
            if autoplay:
                _play_if(player, resolved_path, span, a.pad_s,
                         actions_log, "auto")
            t_item = time.monotonic()

            consumed = False
            while not consumed:
                ch = getch()
                if ch == "":
                    continue
                if ch in ("Q", "q", ESC):
                    raise KeyboardInterrupt
                if ch == "UP":
                    idx = max(0, idx - 1)
                    consumed = True
                    break
                if ch == "DOWN":
                    idx = min(len(queue) - 1, idx + 1)
                    consumed = True
                    break
                if ch in ("J", "j"):
                    ans = read_line_raw(b("jump to # → "))
                    if ans and ans.isdigit():
                        new_i = int(ans) - 1
                        if 0 <= new_i < len(queue):
                            idx = new_i
                            consumed = True
                            break
                    continue
                if ch in ("Z", "z"):
                    seed = int(time.time())
                    print(dim(f"  reshuffling (seed={seed}) …"))
                    queue = _choose_order(items, "random", decided, seed)
                    idx = next((i for i, qit in enumerate(queue)
                                if qit.div_id not in decided), 0)
                    consumed = True
                    break
                if ch in ("R", "r"):
                    _play_if(player, resolved_path, span, a.pad_s,
                             actions_log, "R")
                    continue
                if ch == "c":
                    _play_if(player, resolved_path, span, a.ctx_small_s,
                             actions_log, "c")
                    continue
                if ch == "C":
                    _play_if(player, resolved_path, span, a.ctx_large_s,
                             actions_log, "C")
                    continue
                if ch in ("S", "s"):
                    _render_if(it, resolved_path, a.spec_png, a.pad_s)
                    actions_log.append("S")
                    print(dim(f"  spec re-rendered → {a.spec_png}"))
                    continue
                if ch in ("W", "w"):
                    note = read_line_raw(b("note → "))
                    if note:
                        row = _build_row(it, "comment", note,
                                         next_n, actions_log, t_item)
                        _append(log_f, row)
                        decided[it.div_id] = row
                        last_div_id_written = it.div_id
                        print(c("  ✓ note saved", 108))
                    continue
                if ch == "/":
                    if last_div_id_written != it.div_id:
                        print(dim("  no recent decision on this item to amend."))
                        continue
                    note = read_line_raw(b("attach comment → "))
                    if note:
                        prev = decided[it.div_id]
                        row = _build_row(it, prev.get("decision", "comment"),
                                         note, next_n, actions_log, t_item)
                        _append(log_f, row)
                        decided[it.div_id] = row
                        print(c("  ✓ comment attached", 108))
                    continue
                if ch in DECISION_KEYS:
                    dec = DECISION_KEYS[ch]
                    row = _build_row(it, dec, None, next_n, actions_log, t_item)
                    _append(log_f, row)
                    decided[it.div_id] = row
                    last_div_id_written = it.div_id
                    print(c(f"  ✓ {DECISION_LABEL[dec]}", 108, bold=True))
                    # advance to next undecided
                    nxt = _next_undecided(queue, idx + 1, decided)
                    if nxt is None:
                        print()
                        print(b("all items decided."))
                        raise KeyboardInterrupt
                    idx = nxt
                    consumed = True
                    break
                # unknown key — ignore

    except KeyboardInterrupt:
        pass
    finally:
        player.stop()
        log_f.close()
        try:
            signal.signal(signal.SIGINT, prev_sigint)
        except Exception:
            pass

    n_done_final = sum(1 for it in items if it.div_id in decided)
    print()
    print(f"[done] decided {n_done_final:,}/{len(items):,}  "
          f"run{next_n} → {run_path}  "
          f"elapsed={time.monotonic()-t0:.0f}s")


def _next_undecided(queue, start, decided):
    for i in range(start, len(queue)):
        if queue[i].div_id not in decided:
            return i
    for i in range(0, start):
        if queue[i].div_id not in decided:
            return i
    return None


def _build_row(it, decision, comment, run_n, actions_log, t_item):
    row = {
        "div_id": it.div_id,
        "ts": _iso_now(),
        "run_id": run_n,
        "decision": decision,
        "comment": comment,
        "decision_time_s": round(time.monotonic() - t_item, 2),
        "played_contexts": list(actions_log),
        "max_abs_delta_ms": it.max_abs_delta_ms,
        "tier": it.tier,
        "utt_has_repeated_tokens": it.utt_has_repeated_tokens,
    }
    return row


def _append(log_f, row):
    log_f.write(json.dumps(row, ensure_ascii=False) + "\n")
    log_f.flush()


if __name__ == "__main__":
    main()
