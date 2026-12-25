"""Live proof charts for Audio-to-Math Steganography v2.

Renders the three graphics used in the local UI and README:
    1. Algebraic Curve Synth geometry
    2. STFT Frequency-Band Math bit ratios
    3. Compression survival benchmark (v1 LSB vs v2 math)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from engine_v2 import D_BIT0, D_BIT1, D_CLEAN, MELODY_PATTERN, NOTE_DUR

BG = "#0D1117"
PANEL = "#161B22"
BORDER = "#30363D"
TEXT = "#E6EDF3"
MUTED = "#8B949E"
CYAN = "#58A6FF"
GREEN = "#3FB950"
RED = "#F85149"
AMBER = "#D29922"
PURPLE = "#BC8CFF"


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": PANEL,
            "axes.edgecolor": BORDER,
            "axes.labelcolor": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": TEXT,
            "grid.color": BORDER,
            "grid.alpha": 0.45,
            "font.family": "DejaVu Sans",
        }
    )


def render_algebra_curve(
    out_path: str,
    bits: list[int],
    decoded_message: str | None = None,
    snr_db: float | None = None,
    bits_correct: int | None = None,
    bits_total: int | None = None,
    settings: dict | None = None,
) -> str:
    _style()
    fig, ax = plt.subplots(figsize=(12.4, 4.6), dpi=140)
    cfg = settings or {}
    note_dur = float(cfg.get("note_dur", NOTE_DUR))
    d_clean = float(cfg.get("d_clean", D_CLEAN))
    d_bit0 = float(cfg.get("d_bit0", D_BIT0))
    d_bit1 = float(cfg.get("d_bit1", D_BIT1))
    melody_pattern = list(cfg.get("melody") or MELODY_PATTERN)
    sample_bits = (bits[16:22] if len(bits) >= 22 else bits[:6]) or [0, 1, 0, 1, 0, 1]
    melody = [melody_pattern[i % len(melody_pattern)] for i in range(len(sample_bits))]
    v_local = np.linspace(0, note_dur, 250)
    y_top = max(melody) + 4.2 if melody else 83.4
    y_bot = min(melody) - 2.0 if melody else 68.2

    for i, (midi_m, bit) in enumerate(zip(melody, sample_bits)):
        t_seg = i * note_dur + v_local
        y_clean = midi_m + 2.2 * np.exp(-d_clean * v_local)
        d_enc = d_bit1 if bit == 1 else d_bit0
        y_enc = midi_m + 2.2 * np.exp(-d_enc * v_local)
        color = GREEN if bit == 1 else CYAN
        ax.plot(
            t_seg,
            y_clean,
            color="#C9D1D9",
            lw=1.4,
            ls="--",
            alpha=0.75,
            label=f"Clean: d = {d_clean:.1f}" if i == 0 else None,
        )
        ax.plot(
            t_seg,
            y_enc,
            color=color,
            lw=2.2,
            alpha=0.95,
            label=(f"Bit 1: d = {d_bit1:.1f}" if bit == 1 else f"Bit 0: d = {d_bit0:.1f}")
            if i < 2
            else None,
        )
        ax.text(
            (i + 0.5) * note_dur,
            midi_m + 2.55,
            f"bit {bit}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=color,
            bbox=dict(boxstyle="round,pad=0.2", fc=BG, ec=color, lw=0.8, alpha=0.9),
        )

    status = ""
    if decoded_message:
        status = f"  |  Decoded: '{decoded_message}'"
        if bits_correct is not None and bits_total is not None:
            status += f" ({bits_correct}/{bits_total} bits"
            if snr_db is not None:
                status += f", Signal-to-Noise Ratio (SNR) {snr_db:.1f} dB"
            status += ")"
    ax.set_title(
        "1. Algebraic Curve Synth  |  y(v) = M + 2.2·e^(-d·v)" + status,
        fontsize=11,
        fontweight="bold",
        loc="left",
        pad=10,
        color=TEXT,
    )
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Algebraic Pitch Curve y(v) [MIDI]")
    ax.set_xlim(-0.01, len(sample_bits) * note_dur + 0.32)
    ax.set_ylim(y_bot, y_top)
    ax.grid(True)
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(
        by_label.values(),
        by_label.keys(),
        loc="upper left",
        frameon=True,
        facecolor=BG,
        edgecolor=BORDER,
        fontsize=8.5,
        ncol=3,
    )

    axins = inset_axes(ax, width="31%", height="64%", loc="center right", borderpad=1.6)
    axins.set_facecolor(BG)
    zoom_m = 76 if not melody else melody[min(1, len(melody) - 1)]
    v_z = np.linspace(0.012, min(0.095, max(0.040, note_dur - 0.015)), 200)
    axins.plot(v_z * 1000, zoom_m + 2.2 * np.exp(-d_clean * v_z), color="#C9D1D9", ls="--", lw=1.4)
    axins.plot(v_z * 1000, zoom_m + 2.2 * np.exp(-d_bit0 * v_z), color=CYAN, lw=2.0)
    axins.plot(v_z * 1000, zoom_m + 2.2 * np.exp(-d_bit1 * v_z), color=GREEN, lw=2.0)
    axins.fill_between(
        v_z * 1000,
        zoom_m + 2.2 * np.exp(-d_bit1 * v_z),
        zoom_m + 2.2 * np.exp(-d_bit0 * v_z),
        color=PURPLE,
        alpha=0.18,
    )
    axins.set_title("Zoomed Math Delta (Δd = ±0.8)", fontsize=8.5, color=AMBER, fontweight="bold")
    axins.set_xlabel("Note local time v (ms)", fontsize=7.5)
    axins.set_ylabel("y(v)", fontsize=7.5)
    axins.tick_params(labelsize=7)
    axins.grid(True, alpha=0.35)
    for spine in axins.spines.values():
        spine.set_edgecolor(AMBER)
        spine.set_linewidth(1.0)

    fig.savefig(out_path, dpi=140, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    return out_path


def render_stft_ratios(
    out_path: str,
    ratios: list[float],
    bits: list[int],
    decoded_message: str | None = None,
    crc_ok: bool | None = None,
    source_label: str = "decoded audio",
) -> str:
    _style()
    fig, ax = plt.subplots(figsize=(12.4, 4.6), dpi=140)

    # Payload starts after 16-bit sync + 8-bit length.
    start_b = 24 if len(ratios) > 24 else 0
    show_n = min(32, max(0, len(ratios) - start_b))
    if show_n == 0:
        show_n = min(32, len(ratios))
        start_b = 0
    ratios_n = list(ratios[start_b : start_b + show_n])
    bits_n = list(bits[start_b : start_b + show_n]) if bits else [1 if r >= 0 else 0 for r in ratios_n]
    if len(bits_n) < len(ratios_n):
        bits_n.extend([1 if r >= 0 else 0 for r in ratios_n[len(bits_n) :]])

    xs = np.arange(len(ratios_n))
    colors = [GREEN if r >= 0 else CYAN for r in ratios_n]
    ax.bar(xs, ratios_n, color=colors, width=0.68, edgecolor=BG, linewidth=0.6, zorder=3)
    ax.axhline(0.0, color=AMBER, ls="--", lw=1.4, zorder=4, label="Decision Threshold (R = 0)")

    ymax = max((max(ratios_n) * 1.38) if ratios_n else 1.35, 1.35)
    ymin = min((min(ratios_n) * 1.38) if ratios_n else -1.35, -1.35)
    ax.set_ylim(ymin, ymax)
    ax.set_xlim(-0.8, max(len(ratios_n) - 0.2, 1))

    for x, ratio, bit in zip(xs, ratios_n, bits_n):
        va = "bottom" if ratio >= 0 else "top"
        dy = 0.04 if ratio >= 0 else -0.04
        ax.text(
            x,
            ratio + dy,
            str(bit),
            ha="center",
            va=va,
            fontsize=8,
            fontweight="bold",
            color=GREEN if bit == 1 else CYAN,
        )

    payload = "".join(str(b) for b in bits_n)
    letters = []
    for g in range(0, len(bits_n) // 8):
        byte_bits = bits_n[g * 8 : (g + 1) * 8]
        val = 0
        for bit in byte_bits:
            val = (val << 1) | bit
        ch = chr(val) if 32 <= val < 127 else "?"
        letters.append(f"'{ch}' ({''.join(str(b) for b in byte_bits)})")
    for g, label in enumerate(letters):
        x0 = g * 8 - 0.45
        x1 = (g + 1) * 8 - 0.55
        if g > 0:
            ax.axvline(g * 8 - 0.5, color=BORDER, ls=":", lw=1.1, zorder=2)
        ax.text(
            (x0 + x1) / 2,
            ymax * 0.87,
            label,
            ha="center",
            va="center",
            fontsize=8.4,
            fontweight="bold",
            color=TEXT,
            bbox=dict(boxstyle="round,pad=0.25", fc=BG, ec=BORDER, lw=0.9),
        )

    crc_txt = ""
    if crc_ok is True:
        crc_txt = " · CRC-8 PASS"
    elif crc_ok is False:
        crc_txt = " · CRC-8 FAIL"
    msg_txt = f"'{decoded_message}'" if decoded_message else payload
    ax.set_title(
        f"2. Short-Time Fourier Transform (STFT) Frequency-Band Math — {source_label}: {msg_txt}{crc_txt}",
        fontsize=11,
        fontweight="bold",
        loc="left",
        pad=10,
        color=TEXT,
    )
    ax.set_xlabel("Payload Bit Index (first bits of message after 16-bit sync + 8-bit length)")
    ax.set_ylabel("Sub-Band Log-Energy Ratio R")
    ax.set_xticks(range(0, max(len(ratios_n), 1), 2))
    ax.grid(True, axis="y")
    ax.legend(loc="lower right", frameon=True, facecolor=BG, edgecolor=BORDER, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, facecolor=BG)
    plt.close(fig)
    return out_path


def render_survival(
    out_path: str,
    v1_accs: list[float],
    v2_stft_accs: list[float],
    v2_synth_accs: list[float],
    v1_snr_db: float,
    v2_stft_snr_db: float,
    v2_synth_snr_db: float,
) -> str:
    _style()
    fig, ax = plt.subplots(figsize=(12.4, 4.8), dpi=140)
    formats = ["Uncompressed WAV", "AAC 128k (.m4a)", "MP3 128k (.mp3)"]
    x = np.arange(len(formats))
    w = 0.24
    b1 = ax.bar(
        x - w,
        v1_accs,
        width=w,
        color=RED,
        label=f"v1 Least Significant Bit (LSB), Signal-to-Noise Ratio {v1_snr_db:.1f} dB",
        zorder=3,
    )
    b2 = ax.bar(
        x,
        v2_stft_accs,
        width=w,
        color=GREEN,
        label=f"v2 Short-Time Fourier Transform (STFT), Signal-to-Noise Ratio {v2_stft_snr_db:.1f} dB",
        zorder=3,
    )
    b3 = ax.bar(
        x + w,
        v2_synth_accs,
        width=w,
        color=CYAN,
        label=f"v2 Algebraic Curve Synth, Signal-to-Noise Ratio {v2_synth_snr_db:.1f} dB",
        zorder=3,
    )
    ax.axhline(50.0, color=AMBER, ls="--", lw=1.2, zorder=4)
    ax.text(2.55, 52.5, "Random guess (50%)", ha="right", va="bottom", fontsize=8.2, color=AMBER, fontweight="bold")

    for group in (b1, b2, b3):
        for rect in group:
            h = rect.get_height()
            status = "PASS" if h >= 99.0 else "WIPED"
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                h + 2.2,
                f"{h:.1f}%\n({status})",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color=TEXT,
            )

    ax.set_title(
        "3. Compression Survival: v1 Least Significant Bit (LSB) vs v2 Audio-to-Math",
        fontsize=11,
        fontweight="bold",
        loc="left",
        pad=10,
        color=TEXT,
    )
    ax.set_ylabel("Bit Recovery Accuracy (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(formats, fontsize=9.5, color=TEXT)
    ax.set_ylim(0, 138)
    ax.set_xlim(-0.52, 2.72)
    ax.grid(True, axis="y")
    ax.legend(loc="upper center", frameon=True, facecolor=BG, edgecolor=BORDER, fontsize=8.4, ncol=3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, facecolor=BG)
    plt.close(fig)
    return out_path


def render_proof_panel(
    out_path: str,
    synth_bits: list[int],
    synth_message: str,
    synth_snr_db: float,
    synth_bits_correct: int,
    synth_bits_total: int,
    stft_ratios: list[float],
    stft_bits: list[int],
    stft_message: str,
    stft_crc_ok: bool,
    v1_accs: list[float],
    v2_stft_accs: list[float],
    v2_synth_accs: list[float],
    v1_snr_db: float,
    v2_stft_snr_db: float,
    v2_synth_snr_db: float,
) -> str:
    """Three-panel chart matching the local v2 proof graphics."""
    tmp = Path(out_path).parent
    p1 = tmp / "_panel_algebra.png"
    p2 = tmp / "_panel_stft.png"
    p3 = tmp / "_panel_survive.png"
    render_algebra_curve(
        str(p1),
        synth_bits,
        decoded_message=synth_message,
        snr_db=synth_snr_db,
        bits_correct=synth_bits_correct,
        bits_total=synth_bits_total,
    )
    render_stft_ratios(
        str(p2),
        stft_ratios,
        stft_bits,
        decoded_message=stft_message,
        crc_ok=stft_crc_ok,
        source_label="decoded from AAC 128k",
    )
    render_survival(
        str(p3),
        v1_accs,
        v2_stft_accs,
        v2_synth_accs,
        v1_snr_db,
        v2_stft_snr_db,
        v2_synth_snr_db,
    )

    from PIL import Image, ImageDraw, ImageFont

    images = [Image.open(p).convert("RGB") for p in (p1, p2, p3)]
    width = max(im.width for im in images)
    header_h = 90
    gap = 16
    height = header_h + sum(im.height for im in images) + gap * 2
    canvas = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(canvas)
    try:
        title_font = ImageFont.truetype("DejaVuSans-Bold.ttf", 28)
        sub_font = ImageFont.truetype("DejaVuSans.ttf", 16)
    except OSError:
        title_font = ImageFont.load_default()
        sub_font = title_font
    title = "Audio-to-Math Steganography v2 — Verified Proof of Concept"
    subtitle = "Blind decodes on saved WAV, Advanced Audio Coding (AAC) 128k (.m4a), and MP3 128k (.mp3) files"
    draw.text((width // 2, 28), title, fill=TEXT, font=title_font, anchor="mm")
    draw.text((width // 2, 62), subtitle, fill=MUTED, font=sub_font, anchor="mm")
    y = header_h
    for im in images:
        canvas.paste(im, ((width - im.width) // 2, y))
        y += im.height + gap
    canvas.save(out_path)
    for path in (p1, p2, p3):
        path.unlink(missing_ok=True)
    return out_path
