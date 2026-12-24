"""align_qc_spec — Praat-style spectrogram renderer for the align-QC loop.

Adapted from fp_bootstrapper/04_qc/fp_spec.py. Writes a PNG using the Agg
backend (no interactive window). Open the PNG in a VS Code tab once — it
auto-refreshes on each render.

Layout (one axes per row, shared x-axis):
    row 0 (tall) : Praat-style spectrogram (pitch + F1/F2/F3 + glottal pulses)
    row 1 (thin) : v3-Kaldi word interval bar
    row 2 (thin) : r1-MFA word interval bar
    row 3 (thin) : r2-MFA word interval bar

System colors are mirrored in the spec via dashed vertical markers at each
interval's start/end, so the eye drops straight down from a landmark in the
spectrogram to the right row below.

Public API
----------
    path = render_png(out_path, audio_path, word, v3, r1, r2, pad_s=1.0,
                      show_pulses=True, show_pitch=True, show_formants=True,
                      dark_bg=False)

Standalone smoke-test:
    python tools/align_qc_spec.py <wav> <word> <v3_s> <v3_e> <r2_s> <r2_e> \\
        [--r1 s e] [--pad PAD] [--out PATH]
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker

try:
    import soundfile as sf
    _HAS_SF = True
except ImportError:
    _HAS_SF = False

try:
    import parselmouth
    from parselmouth.praat import call as praat_call
    _HAS_PARSELMOUTH = True
except ImportError:
    _HAS_PARSELMOUTH = False

HAS_SPEC = _HAS_SF and _HAS_PARSELMOUTH


PAD_S         = 1.0
SPEC_MAX_HZ   = 4000.0
SPEC_WIN_S    = 0.005
F_SAMPLE_STEP = 0.010
FORMANT_MAX   = 5500.0
FORMANT_N     = 5

PITCH_MIN_HZ  = 50.0
PITCH_MAX_HZ  = 500.0

COL_FORMANT  = "#cc0000"
COL_PITCH    = "#0055cc"
COL_PULSE    = "#007722"
COL_EDGE     = "#aaaaaa"

# System colors — match align_qc.py's ANSI-color intent as closely as the
# matplotlib palette allows.
COL_V3  = "#d62728"   # red
COL_R1  = "#1f77b4"   # blue
COL_R2  = "#2ca02c"   # green
COL_SYS = {"v3": COL_V3, "r1": COL_R1, "r2": COL_R2}

FIGSIZE = (12, 6.1)
DPI     = 120


def _fallback_spectrogram(audio, sr, max_hz=SPEC_MAX_HZ):
    """librosa STFT spec used when parselmouth isn't installed. Lower fidelity
    but functional. Returns (sg_db, t_axis, f_axis)."""
    import librosa
    S = librosa.stft(audio.astype(np.float32), n_fft=512, hop_length=128,
                     window="hann")
    mag = np.abs(S)
    db = 20.0 * np.log10(np.maximum(mag, 1e-6))
    db = np.clip(db, db.max() - 50, db.max())
    t_axis = np.arange(mag.shape[1]) * 128 / sr
    f_axis = np.linspace(0, sr / 2, mag.shape[0])
    mask = f_axis <= max_hz
    return db[mask], t_axis, f_axis[mask]


def _draw_interval_bar(ax, system, interval, color, x_min, x_max,
                       context_words=None, phones=None):
    """Render a Praat-tier-style interval row.

    Context words within [x_min, x_max] are laid out as light-gray boxes
    with labels so you can see what phrase surrounds the target. The target
    interval itself is drawn on top in the system color. Phone boundaries
    are drawn as small ruler-notch ticks at the top edge of the bar.
    """
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.set_facecolor("#F7F7F7")
    for spine in ("top", "right", "left", "bottom"):
        ax.spines[spine].set_visible(False)
    ax.text(x_min - 0.015 * (x_max - x_min), 0.5, system,
            va="center", ha="right", fontsize=10, fontweight="bold",
            color=color, transform=ax.transData)

    span = x_max - x_min
    # Context word row — gray boxes with labels
    if context_words:
        for entry in context_words:
            if not entry or len(entry) < 3:
                continue
            w = entry[0] or ""
            try:
                s = float(entry[1]); e = float(entry[2])
            except (TypeError, ValueError):
                continue
            if e <= x_min or s >= x_max:
                continue
            s_c, e_c = max(s, x_min), min(e, x_max)
            rect = mpatches.Rectangle((s_c, 0.18), e_c - s_c, 0.64,
                                      facecolor="#E4E4E4", edgecolor="#AAAAAA",
                                      linewidth=0.6, zorder=1)
            ax.add_patch(rect)
            if (e_c - s_c) >= 0.015 * span:
                ax.text((s_c + e_c) / 2, 0.5, w,
                        va="center", ha="center", fontsize=7, color="#333",
                        zorder=2, clip_on=True)

    # Phone-boundary notches — ruler-style ticks at top + bottom of the bar
    if phones:
        boundaries = set()
        for entry in phones:
            if not entry or len(entry) < 3:
                continue
            try:
                s = float(entry[1]); e = float(entry[2])
            except (TypeError, ValueError):
                continue
            if x_min <= s <= x_max:
                boundaries.add(round(s, 4))
            if x_min <= e <= x_max:
                boundaries.add(round(e, 4))
        for b in boundaries:
            ax.plot([b, b], [0.82, 0.90], color="#666",
                    linewidth=0.7, zorder=3)
            ax.plot([b, b], [0.10, 0.18], color="#666",
                    linewidth=0.7, zorder=3)

    # Target interval on top
    if interval is None:
        ax.text((x_min + x_max) / 2, 0.5, "n/a",
                va="center", ha="center", fontsize=9, color="#888")
        return
    s = interval["start"]
    e = interval["end"]
    rect = mpatches.Rectangle((s, 0.15), e - s, 0.7,
                              facecolor=color, alpha=0.55, edgecolor=color,
                              linewidth=1.4, zorder=4)
    ax.add_patch(rect)
    dur_ms = (e - s) * 1000
    ax.text(e + 0.008 * span, 0.5,
            f"{s:.3f}–{e:.3f}  ({dur_ms:.0f}ms)",
            va="center", ha="left", fontsize=8, color="#333", zorder=5)


def render_png(out_path, audio_path, word, v3, r1, r2,
               pad_s=PAD_S,
               show_pulses=True, show_pitch=True, show_formants=True,
               dark_bg=False,
               ctx_v3=None, ctx_r1=None, ctx_r2=None,
               phones_v3=None, phones_r1=None, phones_r2=None):
    """Render a stacked spec+intervals PNG. Returns the output path or None
    if audio can't be loaded.

    ctx_{v3,r1,r2}:    [[word_text, start_s, end_s], ...] laid out as
                       light-gray textgrid-tier boxes under the target.
    phones_{v3,r1,r2}: [[phone, start_s, end_s], ...] rendered as small
                       ruler-notch ticks on the top+bottom edges of the
                       interval bar.

    TODO: window logic — currently the x-range is [min(interval.start) − pad,
    max(interval.end) + pad]. Switch to ±3 words with ≥1s min pad so audio
    clip and rendered context window always match (see align_qc.py load_clip).
    """
    out_path = Path(out_path)
    audio_path = Path(audio_path)
    if not audio_path.exists() or not _HAS_SF:
        return None

    intervals = [iv for iv in (v3, r1, r2) if iv is not None]
    if not intervals:
        return None
    win_s = min(iv["start"] for iv in intervals)
    win_e = max(iv["end"] for iv in intervals)

    info = sf.info(str(audio_path))
    sr = info.samplerate
    t0 = max(0.0, win_s - pad_s)
    t1 = win_e + pad_s
    fr_start = int(t0 * sr)
    fr_end = min(int(t1 * sr), info.frames)
    with sf.SoundFile(str(audio_path)) as f:
        f.seek(fr_start)
        audio = f.read(fr_end - fr_start, dtype="float64", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    t0 = fr_start / sr
    t1 = t0 + len(audio) / sr

    # ── spectrogram + pitch + formants + pulses ───────────────────────────
    sg_db = t_spec = f_spec = None
    t_form = f1_arr = f2_arr = f3_arr = None
    t_pitch = pitch_vals = None
    pulse_times = []

    if _HAS_PARSELMOUTH:
        try:
            snd = parselmouth.Sound(audio, sampling_frequency=float(sr),
                                    start_time=t0)
            spec = snd.to_spectrogram(window_length=SPEC_WIN_S,
                                      maximum_frequency=SPEC_MAX_HZ)
            sg = spec.values
            sg_db = 10 * np.log10(sg + 1e-10)
            sg_db = np.clip(sg_db, sg_db.max() - 50, sg_db.max())
            t_spec = np.linspace(spec.xmin, spec.xmax, sg.shape[1])
            f_spec = np.linspace(spec.ymin, spec.ymax, sg.shape[0])

            pitch_obj = None
            try:
                pitch_obj = snd.to_pitch_cc()
            except Exception:
                pass

            if show_formants:
                try:
                    formant = snd.to_formant_burg(
                        max_number_of_formants=FORMANT_N,
                        maximum_formant=FORMANT_MAX,
                    )
                    t_form = np.arange(t0, t1, F_SAMPLE_STEP)
                    f1_v, f2_v, f3_v = [], [], []
                    for t in t_form:
                        voiced = True
                        if pitch_obj is not None:
                            pv = pitch_obj.get_value_at_time(t)
                            voiced = (pv is not None and not np.isnan(pv)
                                      and pv > 0)
                        if voiced:
                            def _fv(n, _t=t):
                                v = formant.get_value_at_time(n, _t)
                                return (v if (v is not None
                                              and not np.isnan(v)) else np.nan)
                            f1_v.append(_fv(1))
                            f2_v.append(_fv(2))
                            f3_v.append(_fv(3))
                        else:
                            f1_v.append(np.nan)
                            f2_v.append(np.nan)
                            f3_v.append(np.nan)
                    f1_arr = np.array(f1_v)
                    f2_arr = np.array(f2_v)
                    f3_arr = np.array(f3_v)
                except Exception:
                    pass

            if pitch_obj is not None:
                try:
                    t_pitch = np.arange(t0, t1, 0.010)
                    vals = []
                    for t in t_pitch:
                        v = pitch_obj.get_value_at_time(t)
                        vals.append(v if (v is not None and not np.isnan(v)
                                          and v > 0) else np.nan)
                    pitch_vals = np.array(vals)
                except Exception:
                    pass

            if show_pulses and pitch_obj is not None:
                try:
                    pulses = praat_call([snd, pitch_obj], "To PointProcess (cc)")
                    n_pts = int(praat_call(pulses, "Get number of points"))
                    for i in range(1, n_pts + 1):
                        pt = praat_call(pulses, "Get time from index", i)
                        if t0 <= pt <= t1:
                            pulse_times.append(pt)
                except Exception:
                    pass
        except Exception:
            sg_db = None

    if sg_db is None:
        # parselmouth unavailable or failed — librosa fallback
        sg_db, t_rel, f_spec = _fallback_spectrogram(audio, sr)
        t_spec = t_rel + t0

    # ── axes style ────────────────────────────────────────────────────────
    if dark_bg:
        axes_fc, cmap, fig_fc, txt_col = "#1a1a1a", "Greys_r", "#222222", "#cccccc"
    else:
        axes_fc, cmap, fig_fc, txt_col = "white", "Greys", "#333333", "#cccccc"

    # ── draw ──────────────────────────────────────────────────────────────
    # dpi fixed up front so the pixel coords we read from the renderer below
    # match the DPI savefig writes at — otherwise cursor bbox and saved PNG
    # disagree (fig.canvas default dpi=100, savefig dpi=120 → 20% mismatch).
    fig = plt.figure(figsize=FIGSIZE, dpi=DPI, constrained_layout=True)
    gs = fig.add_gridspec(5, 1, height_ratios=[7, 1, 1, 1, 1.5], hspace=0.05)
    ax_spec = fig.add_subplot(gs[0])
    ax_v3 = fig.add_subplot(gs[1], sharex=ax_spec)
    ax_r1 = fig.add_subplot(gs[2], sharex=ax_spec)
    ax_r2 = fig.add_subplot(gs[3], sharex=ax_spec)
    ax_pad = fig.add_subplot(gs[4])
    ax_pad.set_facecolor(fig_fc)
    ax_pad.set_xticks([])
    ax_pad.set_yticks([])
    for spine in ax_pad.spines.values():
        spine.set_visible(False)

    fig.patch.set_facecolor(fig_fc)
    ax_spec.set_facecolor(axes_fc)

    ax_spec.pcolormesh(t_spec, f_spec, sg_db, cmap=cmap, shading="auto",
                       vmin=sg_db.min(), vmax=sg_db.max(), zorder=1)

    if f1_arr is not None:
        kw = dict(color=COL_FORMANT, linewidth=1.4, zorder=3)
        ax_spec.plot(t_form, f1_arr, **kw)
        ax_spec.plot(t_form, f2_arr, **kw)
        ax_spec.plot(t_form, f3_arr, **kw)

    notch_h = SPEC_MAX_HZ * 0.05
    for pt in pulse_times:
        ax_spec.vlines(pt, 0, notch_h, color=COL_PULSE, linewidth=0.6,
                       alpha=0.9, zorder=2)

    ax_spec.set_ylim(0, SPEC_MAX_HZ)
    ax_spec.set_xlim(t0, t1)
    ax_spec.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: f"{int(v/1000)}k" if v >= 1000 else str(int(v))))
    ax_spec.tick_params(colors=txt_col, labelsize=7, labelbottom=False)
    for spine in ax_spec.spines.values():
        spine.set_edgecolor("#555555")
    ax_spec.set_ylabel("Hz", color=txt_col, fontsize=8)
    ax_spec.set_title(
        f"word: “{word}”   window {win_s:.2f}–{win_e:.2f}s   pad ±{pad_s:.2f}s",
        color=txt_col, fontsize=10, pad=4,
    )

    # F0 secondary axis
    ax2 = ax_spec.twinx()
    ax2.set_facecolor("none")
    ax2.set_ylim(PITCH_MIN_HZ, PITCH_MAX_HZ)
    ax2.set_ylabel("F0 Hz", color=COL_PITCH, fontsize=7)
    ax2.tick_params(axis="y", colors=COL_PITCH, labelsize=7)
    ax2.yaxis.set_major_locator(mticker.MultipleLocator(100))
    for spine in ax2.spines.values():
        spine.set_edgecolor("#555555")
    if (show_pitch and t_pitch is not None and pitch_vals is not None
            and not np.all(np.isnan(pitch_vals))):
        ax2.plot(t_pitch, pitch_vals, color=COL_PITCH, linewidth=1.2,
                 alpha=0.9, zorder=3)

    # interval bars + cross-row dashed markers
    for sys_name, interval, color, ax, ctx, ph in (
        ("v3", v3, COL_V3, ax_v3, ctx_v3, phones_v3),
        ("r1", r1, COL_R1, ax_r1, ctx_r1, phones_r1),
        ("r2", r2, COL_R2, ax_r2, ctx_r2, phones_r2),
    ):
        _draw_interval_bar(ax, sys_name, interval, color, t0, t1,
                           context_words=ctx, phones=ph)
        if interval is not None:
            for ax_v in (ax_spec, ax_v3, ax_r1, ax_r2):
                ax_v.axvline(interval["start"], color=color, linestyle="--",
                             linewidth=1.1, alpha=0.75)
                ax_v.axvline(interval["end"], color=color, linestyle="--",
                             linewidth=1.1, alpha=0.75)

    ax_r2.set_xlabel("time (s, absolute)", color=txt_col, fontsize=8)
    ax_r2.tick_params(axis="x", labelbottom=True, colors=txt_col, labelsize=7)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Trigger layout so ax bboxes are stable before savefig + bbox query.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bbox_spec = ax_spec.get_window_extent(renderer)
    bbox_r2 = ax_r2.get_window_extent(renderer)
    fig_w_px, fig_h_px = fig.canvas.get_width_height()
    # matplotlib origin is bottom-left; PNG is top-left — flip y.
    ax_left_px   = int(bbox_spec.x0)
    ax_right_px  = int(bbox_spec.x1)
    cursor_top_px = max(0, fig_h_px - int(bbox_spec.y1))
    cursor_bot_px = min(fig_h_px, fig_h_px - int(bbox_r2.y0))
    axis_bbox_px = (ax_left_px, ax_right_px,
                    cursor_top_px, cursor_bot_px,
                    fig_w_px, fig_h_px,
                    t0, t1)

    fig.savefig(str(out_path), dpi=DPI, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path, axis_bbox_px


def have_ffmpeg():
    return shutil.which("ffmpeg") is not None


def make_mp4(spec_png, clip_wav, mp4_path, axis_bbox_px,
             cursor_color="darkred@0.9", cursor_width=10, framerate=25):
    """Combine spec PNG + clip WAV into an MP4 with a vertical cursor line
    sliding across the time axis in sync with audio playback.

    axis_bbox_px: tuple returned by render_png — (ax_left_px, ax_right_px,
    cursor_top_px, cursor_bot_px, fig_w_px, fig_h_px, t_start_s, t_end_s).

    Returns the output path on success, or None on failure (ffmpeg missing,
    missing inputs, nonzero exit).
    """
    spec_png = Path(spec_png)
    clip_wav = Path(clip_wav)
    mp4_path = Path(mp4_path)
    if not spec_png.exists() or not clip_wav.exists():
        return None
    if not have_ffmpeg():
        return None
    ax_left, ax_right, y_top, y_bot, _fw, _fh, t_start, t_end = axis_bbox_px
    dur = max(0.01, t_end - t_start)
    ax_w = max(1, ax_right - ax_left)
    cur_h = max(1, y_bot - y_top)

    # Render the cursor as a solid-color PNG and composite it with overlay.
    # ffmpeg 6.x drawbox evaluates x/y/w/h only once at filter-init, so a
    # time-varying x expression stays fixed at t=0 and the box never moves.
    # overlay re-evaluates with eval=frame, so the cursor actually slides.
    try:
        from PIL import Image, ImageColor
    except ImportError:
        return None
    color_name = cursor_color.split("@", 1)[0]
    try:
        rgb = ImageColor.getrgb(color_name)[:3]
    except ValueError:
        rgb = (139, 0, 0)
    import os
    import tempfile
    fd, cursor_path_str = tempfile.mkstemp(suffix=".png",
                                           prefix="align_qc_cursor_")
    os.close(fd)
    cursor_png = Path(cursor_path_str)
    Image.new("RGB", (max(1, cursor_width), cur_h), rgb).save(cursor_png)

    overlay_x = f"{ax_left}+{ax_w}*t/{dur:.4f}"
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-loop", "1", "-framerate", str(framerate), "-i", str(spec_png),
        "-loop", "1", "-framerate", str(framerate), "-i", str(cursor_png),
        "-i", str(clip_wav),
        "-filter_complex",
        f"[0:v][1:v]overlay=x='{overlay_x}':y={y_top}:eval=frame[v]",
        "-map", "[v]", "-map", "2:a",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "libmp3lame", "-b:a", "128k",
        "-shortest",
        "-movflags", "+faststart",
        str(mp4_path),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
    except subprocess.CalledProcessError as ex:
        sys.stderr.write(
            f"[warn] ffmpeg failed: {ex.returncode}\n"
            f"       stderr: {ex.stderr.decode('utf-8', 'replace')[:400]}\n")
        return None
    finally:
        try:
            cursor_png.unlink()
        except OSError:
            pass
    return mp4_path


def _cli():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", type=Path)
    ap.add_argument("word")
    ap.add_argument("v3_s", type=float)
    ap.add_argument("v3_e", type=float)
    ap.add_argument("r2_s", type=float)
    ap.add_argument("r2_e", type=float)
    ap.add_argument("--r1", nargs=2, type=float, default=None,
                    metavar=("S", "E"))
    ap.add_argument("--pad", type=float, default=PAD_S)
    ap.add_argument("--out", type=Path, default=Path("/tmp/align_qc_spec.png"))
    ap.add_argument("--dark", action="store_true")
    a = ap.parse_args()
    v3 = {"start": a.v3_s, "end": a.v3_e}
    r2 = {"start": a.r2_s, "end": a.r2_e}
    r1 = {"start": a.r1[0], "end": a.r1[1]} if a.r1 else None
    result = render_png(a.out, a.audio, a.word, v3, r1, r2,
                        pad_s=a.pad, dark_bg=a.dark)
    out = result[0] if isinstance(result, tuple) else result
    if not out:
        print("render failed (audio missing or no bounds)", file=sys.stderr)
        sys.exit(1)
    print(f"written → {out}")


if __name__ == "__main__":
    _cli()
