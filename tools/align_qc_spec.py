#!/usr/bin/env python3
"""Stacked-subplot spectrogram + interval-bar renderer for align_qc.py.

Layout (shared x-axis = time, seconds):
    row 0 (tall) : log-magnitude STFT spectrogram of the clip
    row 1 (thin) : v3-Kaldi word interval as a solid bar + dashed vlines
    row 2 (thin) : r1-MFA word interval (or "n/a" if missing)
    row 3 (thin) : r2-MFA word interval

Deliberate design choice (per Ivan): the three systems live on SEPARATE rows,
not overlaid on the spectrogram. Vertical dashed lines at each interval's
start/end extend through every row, colored per system, so the eye can trace
a system's boundaries down from the spec without graphics overlapping.

Can be imported by align_qc.py (`render_png(...)`) or run standalone for debug.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


SR_TARGET = 16000

# Fixed per-system colors. Keep in lockstep with align_qc.py's prompt coloring.
COLORS = {
    "v3": "#D62728",   # red
    "r1": "#1F77B4",   # blue
    "r2": "#2CA02C",   # green
}


def load_clip(path, start_s, end_s, pad_s):
    """Slice `path` to [start_s - pad_s, end_s + pad_s], return (clip, sr, t0).

    t0 is the absolute time (in the file) where the returned clip begins —
    the caller uses it to shift interval times onto the clip-local axis.
    """
    info = sf.info(str(path))
    sr = info.samplerate
    t0 = max(0.0, start_s - pad_s)
    s = int(round(t0 * sr))
    e = min(info.frames, int(round((end_s + pad_s) * sr)))
    data, sr = sf.read(str(path), start=s, stop=e, dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != SR_TARGET:
        import librosa
        data = librosa.resample(data, orig_sr=sr, target_sr=SR_TARGET)
        sr = SR_TARGET
    return data, sr, t0


def _compute_spectrogram(clip, sr, n_fft=512, hop=128):
    import librosa
    S = librosa.stft(clip, n_fft=n_fft, hop_length=hop, window="hann")
    mag = np.abs(S)
    db = 20.0 * np.log10(np.maximum(mag, 1e-6))
    t_axis = np.arange(mag.shape[1]) * hop / sr
    f_axis = np.linspace(0, sr / 2, mag.shape[0])
    return db, t_axis, f_axis


def _draw_interval_bar(ax, system, interval, color, x_min, x_max, t0):
    """Draw a single-row interval bar. interval=None → 'n/a'."""
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.set_facecolor("#F7F7F7")
    for spine in ("top", "right", "left", "bottom"):
        ax.spines[spine].set_visible(False)
    ax.text(x_min - 0.02 * (x_max - x_min), 0.5, system,
            va="center", ha="right", fontsize=11, fontweight="bold",
            color=color, transform=ax.transData)
    if interval is None:
        ax.text((x_min + x_max) / 2, 0.5, "n/a",
                va="center", ha="center", fontsize=10, color="#888")
        return
    s_rel = interval["start"] - t0
    e_rel = interval["end"] - t0
    rect = mpatches.Rectangle((s_rel, 0.15), e_rel - s_rel, 0.7,
                              facecolor=color, alpha=0.55, edgecolor=color,
                              linewidth=1.2)
    ax.add_patch(rect)
    dur_ms = (interval["end"] - interval["start"]) * 1000
    ax.text(e_rel + 0.01 * (x_max - x_min), 0.5,
            f"{s_rel:.3f}–{e_rel:.3f}  ({dur_ms:.0f}ms)",
            va="center", ha="left", fontsize=9, color="#333")


def render_png(out_path, audio_path, word, v3, r1, r2, pad_s=0.3):
    """Write a 4-row stacked PNG. Returns the output path on success, None if
    audio is missing / unreadable.

    v3 / r1 / r2 : dicts {"start": s, "end": e} in absolute time within audio_path.
                   r1 may be None (no pair).
    """
    audio_path = Path(audio_path)
    if not audio_path.exists():
        return None

    bounds = [b for b in (v3, r1, r2) if b]
    if not bounds:
        return None
    win_s = min(b["start"] for b in bounds)
    win_e = max(b["end"] for b in bounds)
    clip, sr, t0 = load_clip(audio_path, win_s, win_e, pad_s)
    if clip.size == 0:
        return None

    db, t_axis, f_axis = _compute_spectrogram(clip, sr)
    x_min, x_max = 0.0, len(clip) / sr

    fig = plt.figure(figsize=(12, 6), constrained_layout=True)
    gs = fig.add_gridspec(
        4, 1, height_ratios=[6, 1, 1, 1], hspace=0.08)
    ax_spec = fig.add_subplot(gs[0])
    ax_v3 = fig.add_subplot(gs[1], sharex=ax_spec)
    ax_r1 = fig.add_subplot(gs[2], sharex=ax_spec)
    ax_r2 = fig.add_subplot(gs[3], sharex=ax_spec)

    ax_spec.imshow(
        db,
        origin="lower",
        aspect="auto",
        extent=[t_axis[0], t_axis[-1], f_axis[0], f_axis[-1] / 1000],
        cmap="magma",
    )
    ax_spec.set_ylabel("kHz")
    ax_spec.set_title(f"word: “{word}”   (window: {win_s:.2f}–{win_e:.2f}s, "
                      f"pad ±{pad_s:.2f}s)", fontsize=11)
    ax_spec.tick_params(axis="x", labelbottom=False)

    for sys_name, interval, color, ax in (
        ("v3", v3, COLORS["v3"], ax_v3),
        ("r1", r1, COLORS["r1"], ax_r1),
        ("r2", r2, COLORS["r2"], ax_r2),
    ):
        _draw_interval_bar(ax, sys_name, interval, color, x_min, x_max, t0)
        if interval is not None:
            s_rel = interval["start"] - t0
            e_rel = interval["end"] - t0
            for ax_v in (ax_spec, ax_v3, ax_r1, ax_r2):
                ax_v.axvline(s_rel, color=color, linestyle="--",
                             linewidth=1.2, alpha=0.75)
                ax_v.axvline(e_rel, color=color, linestyle="--",
                             linewidth=1.2, alpha=0.75)

    ax_r2.set_xlabel(f"time (s)   [clip-local, 0 = {t0:.2f}s of file]")
    ax_r2.tick_params(axis="x", labelbottom=True)
    ax_r2.set_xticks(np.linspace(x_min, x_max, 7))

    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _cli():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", required=True, type=Path)
    ap.add_argument("--word", required=True)
    ap.add_argument("--v3", nargs=2, type=float, metavar=("S", "E"), required=True)
    ap.add_argument("--r1", nargs=2, type=float, metavar=("S", "E"), default=None)
    ap.add_argument("--r2", nargs=2, type=float, metavar=("S", "E"), required=True)
    ap.add_argument("--pad", type=float, default=0.3)
    ap.add_argument("--out", type=Path, default=Path("/tmp/align_qc_spec.png"))
    a = ap.parse_args()
    t0 = time.monotonic()
    print(f"[start] {time.strftime('%Y-%m-%d %H:%M:%S')}")
    v3 = {"start": a.v3[0], "end": a.v3[1]}
    r1 = {"start": a.r1[0], "end": a.r1[1]} if a.r1 else None
    r2 = {"start": a.r2[0], "end": a.r2[1]}
    out = render_png(a.out, a.audio, a.word, v3, r1, r2, pad_s=a.pad)
    if out is None:
        print(f"[done] render failed (missing/unreadable audio or no bounds)  "
              f"elapsed={time.monotonic()-t0:.1f}s")
        sys.exit(1)
    print(f"[done] -> {out}  elapsed={time.monotonic()-t0:.1f}s")


if __name__ == "__main__":
    _cli()
