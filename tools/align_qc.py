#!/usr/bin/env python3
"""Terminal-driven word-alignment curator loop.

Consumes `divergences.jsonl` from `tools/collect_divergences.py` and lets a
single curator cast per-word votes on which of (v3 Kaldi, r1 MFA, r2 MFA)
placed the word correctly. Decision rows carry independent `v3_ok`,
`r1_ok`, `r2_ok` flags plus `disfluency` and `discard` so the schema is
one-hot-friendly for downstream training.

Patterns cribbed from fp_bootstrapper/04_qc/fp_qc.py (same Ivan, same DNA).

Keybinds (shortcut → flag combo on the decision row)
    1    v3 only:   v3_ok=1 r1_ok=0 r2_ok=0
    2    r1 only:   0 1 0
    3    r2 only:   0 0 1
    4    v3 bad:    0 1 1  (others acceptable)
    5    r1 bad:    1 0 1
    6    r2 bad:    1 1 0
    A    all ok:    1 1 1
    0/N  none ok:   0 0 0  (antigold)
    X    discard:   discard=1  (systematic mangle; keep in log, drop from gold)
    D    disfluency amend: re-emit last decision with disfluency=1
    W    standalone freeform note
    /    (after a decision) attach a comment to the just-written row
    R    replay the clip (writes to --clip-wav / --clip-mp4)
    c/C  wider pad (default 2s / 5s) around the same v3/r1/r2 span
    S    re-render spec + MP4
    ↑/↓  prev / next item (navigates freely, skips decided on advance)
    J    jump to item #N
    Z    reshuffle remaining undecided items
    Q    save and quit

Decision JSONL schema — one row per keystroke:
    {
      "div_id": "...", "ts": "2026-...", "run_id": 1,
      "shortcut": "3" | "D" | "X" | ...,
      "v3_ok":  true/false, "r1_ok": true/false, "r2_ok": true/false,
      "disfluency": false, "discard": false,
      "comment": "optional freeform",
      "decision_time_s": 4.3,
      "played_contexts": ["R", "c"],
      "max_abs_delta_ms": 176,
      "tier": "fine" | "coarse" | "catastrophic"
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
from align_qc_spec import (  # noqa: E402
    render_png as _render_png,
    make_mp4 as _make_mp4,
    have_ffmpeg,
)


# ─── constants ────────────────────────────────────────────────────────────

ESC = "\x1b"
BS = {"\x7f", "\x08"}
CR = {"\r", "\n"}

DEFAULT_OUT_DIR = Path("ivan_dev/scratch/align_qc_runs")
DEFAULT_SPEC_PNG = Path("/tmp/align_qc_spec.png")
DEFAULT_CLIP_WAV = Path("/tmp/align_qc_clip.wav")
DEFAULT_CLIP_MP4 = Path("/tmp/align_qc_clip.mp4")

# shortcut char → {flag: value, ...} plus a short human label for echo.
# v3_ok/r1_ok/r2_ok are the per-system judgments; discard is orthogonal and
# only set by X. disfluency is NEVER set by a direct shortcut — it's an
# amend-only flag toggled by D on top of the previous decision.
DECISION_SHORTCUTS = {
    "1": ({"v3_ok": True,  "r1_ok": False, "r2_ok": False}, "v3 only"),
    "2": ({"v3_ok": False, "r1_ok": True,  "r2_ok": False}, "r1 only"),
    "3": ({"v3_ok": False, "r1_ok": False, "r2_ok": True},  "r2 only"),
    "4": ({"v3_ok": False, "r1_ok": True,  "r2_ok": True},  "v3 bad (r1+r2 ok)"),
    "5": ({"v3_ok": True,  "r1_ok": False, "r2_ok": True},  "r1 bad (v3+r2 ok)"),
    "6": ({"v3_ok": True,  "r1_ok": True,  "r2_ok": False}, "r2 bad (v3+r1 ok)"),
    "A": ({"v3_ok": True,  "r1_ok": True,  "r2_ok": True},  "all acceptable"),
    "a": ({"v3_ok": True,  "r1_ok": True,  "r2_ok": True},  "all acceptable"),
    "0": ({"v3_ok": False, "r1_ok": False, "r2_ok": False}, "none (antigold)"),
    "N": ({"v3_ok": False, "r1_ok": False, "r2_ok": False}, "none (antigold)"),
    "n": ({"v3_ok": False, "r1_ok": False, "r2_ok": False}, "none (antigold)"),
    "X": ({"v3_ok": None,  "r1_ok": None,  "r2_ok": None, "discard": True}, "discard (systematic)"),
    "x": ({"v3_ok": None,  "r1_ok": None,  "r2_ok": None, "discard": True}, "discard (systematic)"),
}

COLOR_V3, COLOR_R1, COLOR_R2 = 203, 39, 77   # red-ish, blue-ish, green-ish
TIER_COLORS = {"fine": 108, "coarse": 214, "catastrophic": 196}
DONE_COLOR = 108
DISFL_COLOR = 220
DISCARD_COLOR = 196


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
                       resolved_path, spec_png, clip_wav, clip_mp4,
                       audio_only, prev_decision):
    print()
    tier = _tier_tag(it.tier)
    counter = c(f"[{idx+1}/{total}  decided:{n_done}  todo:{remaining}]", 244, bold=True)
    print(f"{counter} {tier}  {dim(it.div_id)}")
    utt_r2 = it.raw.get("utt_r2_words") or []
    print("  " + dim("ctx:") + "  " + fmt_local_ctx(utt_r2, it.word_idx, ctx_words, it.word))
    print(f"  {c('v3:', COLOR_V3)} {_fmt_interval(it.v3, COLOR_V3)}   "
          f"{c('r1:', COLOR_R1)} {_fmt_interval(it.r1, COLOR_R1)}   "
          f"{c('r2:', COLOR_R2)} {_fmt_interval(it.r2, COLOR_R2)}")
    print("  " + dim("deltas:") + "  " + _fmt_deltas(it.raw.get("deltas_ms", {})))
    if resolved_path is None:
        stored_tail = "/".join((it.audio_path or "").split("/")[-3:]) or "(none)"
        print(c(f"  audio: MISSING  (stored: {stored_tail})", 196, bold=True))
    else:
        live = resolved_path.exists()
        tag = c("ok", DONE_COLOR) if live else c("vanished", 196, bold=True)
        src = "stored" if str(resolved_path) == (it.audio_path or "") else "fallback"
        print(dim(f"  audio: {resolved_path}  [{tag}, {src}]"))
        if not audio_only:
            print(dim(f"  video: {clip_mp4}")
                  + dim(f"   ·  spec: {spec_png}  ·  clip: {clip_wav}"))
    if prev_decision:
        print("  " + _fmt_prev(prev_decision))


def _fmt_prev(row):
    """Compact one-line echo of the most recent decision for this div_id."""
    parts = []
    if row.get("discard"):
        parts.append(c("discard", DISCARD_COLOR, bold=True))
    else:
        for key, color in (("v3_ok", COLOR_V3), ("r1_ok", COLOR_R1), ("r2_ok", COLOR_R2)):
            v = row.get(key)
            if v is None:
                continue
            tag = key[:2] + ("+" if v else "–")
            parts.append(c(tag, color, bold=bool(v)))
    if row.get("disfluency"):
        parts.append(c("disfl", DISFL_COLOR, bold=True))
    if row.get("comment"):
        parts.append(dim("note=" + json.dumps(row["comment"])[:40]))
    tag = c("[✓ prev]", DONE_COLOR, bold=True)
    return tag + "  " + "  ".join(parts) if parts else tag


def make_help_panel():
    bK = b
    k = lambda s: bK("[" + s + "]")
    return (
        "\n"
        f"┌─ keys ─────────────────────────────────────────────────────────────────┐\n"
        f"│  {k('1')} v3 only · {k('2')} r1 only · {k('3')} r2 only                        │\n"
        f"│  {k('4')} v3 bad  · {k('5')} r1 bad  · {k('6')} r2 bad                        │\n"
        f"│  {k('A')} all ok  · {k('0')}/{k('N')} none ok (antigold) · {k('X')} discard systematic   │\n"
        f"│  {k('D')} toggle disfluency on current item (stays; works any time)    │\n"
        f"│  {k('W')} freeform note    {k('/')} attach comment to last decision         │\n"
        f"│  {k('R')} aplay (speaker)  {k('c')}/{k('C')} wider-pad clip  {k('S')} regen spec+mp4   │\n"
        f"│  {k('↑/↓')} navigate  {k('J')} jump #N  {k('Z')} reshuffle undecided  {k('Q')} save+quit │\n"
        f"│  {c('[✓]', DONE_COLOR)} = already decided — revisit at will; latest row wins       │\n"
        f"└────────────────────────────────────────────────────────────────────────┘\n"
    )


def make_status_bar(show_replay=True):
    k = lambda s: b("[" + s + "]")
    replay = f"{k('R')}eplay " if show_replay else ""
    return (
        f"  {k('1')}v3 {k('2')}r1 {k('3')}r2  {k('4')}¬v3 {k('5')}¬r1 {k('6')}¬r2  "
        f"{k('A')}all {k('0')}none {k('X')}disc {k('D')}disfl  "
        f"{k('W')}note {k('/')}attach  |  "
        f"{replay}{k('c/C')}tx {k('S')}pec  {k('↑↓')}nav {k('J')}ump {k('Q')}uit"
    )


# ─── main loop ────────────────────────────────────────────────────────────

def _iso_now():
    return _dt.datetime.now(_dt.timezone.utc).astimezone().isoformat(timespec="seconds")


def _derive_dataset_tag(div_path):
    """Short tag derived from divergences file stem (safe for run filenames)."""
    tag = div_path.stem
    tag = re.sub(r"[^A-Za-z0-9_-]", "_", tag)
    return tag or "align"


def _choose_order(items, order, decided, seed):
    """Return the queue with decided items first, then undecided.

    Within each half, items from the same utterance are grouped together
    and sorted by word_idx. Utterances are either randomly shuffled or
    ranked by their max delta descending.
    """
    undec = [it for it in items if it.div_id not in decided]
    dec = [it for it in items if it.div_id in decided]

    def _cluster(group, utt_order):
        utt_to_items = {}
        for it in group:
            utt_to_items.setdefault(it.utterance_id, []).append(it)
        for v in utt_to_items.values():
            v.sort(key=lambda it: it.word_idx)
        result = []
        for uid in utt_order:
            if uid in utt_to_items:
                result.extend(utt_to_items[uid])
        return result

    undec_utts = list(dict.fromkeys(it.utterance_id for it in undec))
    dec_utts = list(dict.fromkeys(it.utterance_id for it in dec))

    if order == "random":
        rng = random.Random(seed)
        rng.shuffle(undec_utts)
    else:  # max_delta — rank utterances by their worst word delta
        utt_max = {}
        for it in undec:
            utt_max[it.utterance_id] = max(utt_max.get(it.utterance_id, 0),
                                           it.max_abs_delta_ms)
        undec_utts.sort(key=lambda uid: utt_max.get(uid, 0), reverse=True)

    return _cluster(dec, dec_utts) + _cluster(undec, undec_utts)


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
    """Writes a clip to --clip-wav. Returns True on success (so the caller can
    conditionally make an MP4 afterwards)."""
    if resolved_path is None or iv is None:
        return False
    try:
        clip = load_clip(resolved_path, iv["start"], iv["end"], pad_s)
        player.play(clip)
        actions_log.append(action_tag)
        return True
    except FileNotFoundError:
        print(dim(f"  (audio missing: {resolved_path})"))
    except Exception as ex:
        print(dim(f"  (playback error: {ex})"))
    return False


def _render_if(it, resolved_path, spec_png, pad_s):
    """Render the spec PNG for this item. Returns the axis bbox px tuple on
    success (needed by the MP4 cursor writer), or None on skip/failure."""
    if resolved_path is None or it.v3 is None or it.r2 is None:
        return None
    try:
        raw = it.raw or {}
        result = _render_png(
            out_path=spec_png,
            audio_path=resolved_path,
            word=it.word,
            v3=it.v3, r1=it.r1, r2=it.r2,
            pad_s=pad_s,
            ctx_v3=raw.get("utt_v3_words") or None,
            ctx_r1=raw.get("utt_r1_words") or None,
            ctx_r2=raw.get("utt_r2_words") or None,
            phones_v3=raw.get("utt_v3_phones") or None,
            phones_r1=raw.get("utt_r1_phones") or None,
            phones_r2=raw.get("utt_r2_phones") or None,
        )
        if result is None:
            return None
        if isinstance(result, tuple):
            return result[1]  # axis_bbox_px
        return None
    except Exception as ex:
        print(dim(f"  (spec render skipped: {ex})"))
        return None


def _mp4_if(spec_png, clip_wav, mp4_path, axis_bbox_px):
    if axis_bbox_px is None:
        return
    try:
        _make_mp4(spec_png, clip_wav, mp4_path, axis_bbox_px)
    except Exception as ex:
        print(dim(f"  (mp4 build skipped: {ex})"))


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
                    help=f"stable WAV path for the current clip (default: "
                         f"{DEFAULT_CLIP_WAV})")
    ap.add_argument("--clip-mp4", type=Path, default=DEFAULT_CLIP_MP4,
                    help=f"stable MP4 path: spec + audio + sliding cursor. "
                         f"Open once in VSCode's media preview; VSCode plays "
                         f"the video and the yellow cursor tracks playback "
                         f"across the spectrogram (default: {DEFAULT_CLIP_MP4})")
    ap.add_argument("--no-mp4", action="store_true",
                    help="skip the MP4 build step (keep PNG + WAV only). "
                         "Useful if ffmpeg render time hurts your pace.")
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
    if prev_runs:
        new_label = f"[ new run{next_n} ]"
        choices = [new_label] + [
            f"run{r['n']}  —  {r['decided_count']} decided  "
            f"last={r['last_ts'][:16]}  {r['path'].name}"
            for r in prev_runs
        ]
        picked = pick_from_list("pick a run to open", choices, default_idx=1)
        if picked is None:
            print("cancelled.")
            sys.exit(0)
        if picked == new_label:
            chosen_n = next_n
            run_path = a.out_dir / f"{user}__curator__{dataset}__run{chosen_n}.jsonl"
        else:
            m = re.match(r"run(\d+)", picked)
            chosen_n = int(m.group(1))
            run_path = next(r["path"] for r in prev_runs if r["n"] == chosen_n)
    else:
        chosen_n = next_n
        run_path = a.out_dir / f"{user}__curator__{dataset}__run{chosen_n}.jsonl"
    next_n = chosen_n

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
    if not have_ffmpeg() and not a.no_mp4:
        print(dim("  (ffmpeg not found — MP4 cursor disabled; use VSCode "
                  "audio preview on --clip-wav instead)"))
    print(make_help_panel())
    print()
    print(c(f"  OPEN MP4 IN NEW TAB — CLICK TO OPEN: {a.clip_mp4}", 220, bold=True))
    print()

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
        _came_from_nav = False
        while 0 <= idx < len(queue):
            it = queue[idx]
            resolved_path = _resolve(it)
            remaining = sum(1 for qit in queue if qit.div_id not in decided)
            autoplay = (not a.no_autoplay) and (it.div_id not in decided)

            prev = decided.get(it.div_id)
            render_item_header(it, idx, len(queue), len(decided), remaining,
                               a.ctx_words, resolved_path, a.spec_png,
                               a.clip_wav, a.clip_mp4, a.audio_only, prev)
            print(make_status_bar(a.aplay))

            actions_log = []
            span = _span_bounds(it.v3, it.r1, it.r2)
            axis_bbox_px = None
            if not a.audio_only and not _came_from_nav:
                axis_bbox_px = _render_if(it, resolved_path, a.spec_png, a.pad_s)
            played = False
            if autoplay:
                played = _play_if(player, resolved_path, span, a.pad_s,
                                  actions_log, "auto")
            if played and axis_bbox_px is not None and not a.no_mp4:
                _mp4_if(a.spec_png, a.clip_wav, a.clip_mp4, axis_bbox_px)
            _came_from_nav = False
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
                    _came_from_nav = True
                    consumed = True
                    break
                if ch == "DOWN":
                    idx = min(len(queue) - 1, idx + 1)
                    _came_from_nav = True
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
                    if a.aplay:
                        _play_if(player, resolved_path, span, a.pad_s,
                                 actions_log, "R")
                    continue
                if ch in ("c", "C"):
                    pad = a.ctx_small_s if ch == "c" else a.ctx_large_s
                    _play_if(player, resolved_path, span, pad, actions_log, ch)
                    continue
                if ch in ("S", "s"):
                    axis_bbox_px = _render_if(it, resolved_path, a.spec_png, a.pad_s)
                    actions_log.append("S")
                    if axis_bbox_px is not None and not a.no_mp4:
                        _mp4_if(a.spec_png, a.clip_wav, a.clip_mp4, axis_bbox_px)
                        print(dim(f"  spec+mp4 re-rendered → {a.clip_mp4}"))
                    else:
                        print(dim(f"  spec re-rendered → {a.spec_png}"))
                    continue
                if ch in ("W", "w"):
                    note = read_line_raw(b("note → "))
                    if note:
                        row = _build_row(it, "W", note, next_n, actions_log, t_item,
                                         base_prev=None)
                        _append(log_f, row)
                        decided[it.div_id] = row
                        last_div_id_written = it.div_id
                        print(c("  ✓ note saved", DONE_COLOR, bold=True))
                    continue
                if ch == "/":
                    if last_div_id_written != it.div_id:
                        print(dim("  no recent decision on this item to amend."))
                        continue
                    note = read_line_raw(b("attach comment → "))
                    if note:
                        prev = decided[it.div_id]
                        row = _build_row(it, prev.get("shortcut", "/"), None,
                                         next_n, actions_log, t_item,
                                         base_prev=prev, comment=note)
                        _append(log_f, row)
                        decided[it.div_id] = row
                        print(c("  ✓ comment attached", DONE_COLOR, bold=True))
                    continue
                if ch in ("D", "d"):
                    cur_disfl = decided.get(it.div_id, {}).get("disfluency", False)
                    new_disfl = not cur_disfl
                    base_d = decided.get(it.div_id)
                    row = _build_row(it, "D", None, next_n, actions_log, t_item,
                                     base_prev=base_d, disfluency=new_disfl)
                    _append(log_f, row)
                    decided[it.div_id] = row
                    last_div_id_written = it.div_id
                    if new_disfl:
                        print(c("  ✓ disfluency flagged", DISFL_COLOR, bold=True))
                    else:
                        print(dim("  ✓ disfluency cleared"))
                    continue
                if ch in DECISION_SHORTCUTS:
                    flags, label = DECISION_SHORTCUTS[ch]
                    row = _build_row(it, ch, None, next_n, actions_log, t_item,
                                     flags=flags)
                    _append(log_f, row)
                    decided[it.div_id] = row
                    last_div_id_written = it.div_id
                    tier_col = TIER_COLORS.get(it.tier, DONE_COLOR)
                    print(c(f"  ✓ {label}", tier_col, bold=True))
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
    print(f"[done] decided {n_done_final:,}/{len(items):,}  run{next_n} → {run_path}")


def _next_undecided(queue, start, decided):
    for i in range(start, len(queue)):
        if queue[i].div_id not in decided:
            return i
    for i in range(0, start):
        if queue[i].div_id not in decided:
            return i
    return None


def _build_row(it, shortcut, note, run_n, actions_log, t_item,
               flags=None, base_prev=None, disfluency=None, comment=None):
    """Compose a decision JSONL row.

    * flags: {v3_ok, r1_ok, r2_ok, discard?} dict from DECISION_SHORTCUTS.
      When given, these override the base.
    * base_prev: if set, carry its flag values forward (amend semantics).
    * disfluency: True toggles the disfluency flag on this row.
    * comment: string attached to this row.

    If only `note` is given (standalone W), flags stay None; the row is a
    comment-only record.
    """
    row = {
        "div_id": it.div_id,
        "ts": _iso_now(),
        "run_id": run_n,
        "shortcut": shortcut,
        "v3_ok": None, "r1_ok": None, "r2_ok": None,
        "disfluency": False,
        "discard": False,
        "comment": None,
        "decision_time_s": round(time.monotonic() - t_item, 2),
        "played_contexts": list(actions_log),
        "max_abs_delta_ms": it.max_abs_delta_ms,
        "tier": it.tier,
    }
    if base_prev is not None:
        for k in ("v3_ok", "r1_ok", "r2_ok", "disfluency", "discard", "comment"):
            if k in base_prev:
                row[k] = base_prev[k]
    if flags is not None:
        for k, v in flags.items():
            row[k] = v
    if disfluency is not None:
        row["disfluency"] = bool(disfluency)
    if comment is not None:
        row["comment"] = comment
    if note is not None:
        row["comment"] = note
    return row


def _append(log_f, row):
    log_f.write(json.dumps(row, ensure_ascii=False) + "\n")
    log_f.flush()


if __name__ == "__main__":
    main()
