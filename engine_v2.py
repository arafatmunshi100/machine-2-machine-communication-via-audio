"""Version 2: Audio-to-Math Steganography.

Two working modes:

    Mode A — Algebraic Curve Synth
        Generates a melody + bassline from explicit algebraic curves and hides
        bits in tiny decay-rate nudges of y(v) = M + 2.2 * exp(-d * v).

    Mode B — STFT Frequency-Band Math
        Hides bits in paired mid-frequency log-energy ratios of real audio.

Public API:
    encode_synth(message, wav_path) -> dict
    decode_synth(path) -> dict
    encode_stft(input_path, message, output_path) -> dict
    decode_stft(path) -> dict
    run_survival_benchmark(...) -> dict

FFmpeg unwraps WAV / AAC / MP3 / MP4 to PCM. The hiding math is the algebra
and the STFT ratios, not container metadata.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, hilbert, istft, sosfiltfilt, stft

import engine

SR = 44100

# --- Mode A: Algebraic Curve Synth ---
NOTE_DUR = 0.11
DEFAULT_BPM = 60.0 / NOTE_DUR  # notes per minute on the default grid
D_CLEAN = 18.0
D_DELTA = 0.8
D_BIT0 = D_CLEAN - D_DELTA
D_BIT1 = D_CLEAN + D_DELTA
SYNTH_SYNC = 0xAC
SYNTH_MAX_MESSAGE_BYTES = 32
MIN_NOTE_DUR = 0.10
MAX_NOTE_DUR = 0.40
MELODY_PATTERN = [69, 72, 76, 79, 76, 72, 74, 71, 69, 72, 76, 81, 79, 76, 74, 72]
BASS_PATTERN = [45, 45, 48, 48, 41, 41, 43, 43]
MELODY_PRESETS = {
    "pentatonic": MELODY_PATTERN,
    "major": [60, 62, 64, 65, 67, 69, 71, 72, 71, 69, 67, 65, 64, 62, 60, 62],
    "arp": [69, 76, 81, 76, 72, 76, 81, 84, 81, 76, 72, 69, 72, 76, 81, 76],
    "bounce": [67, 67, 70, 74, 70, 67, 65, 65, 69, 72, 69, 65, 67, 70, 74, 77],
}
BASS_PRESETS = {
    "pentatonic": BASS_PATTERN,
    "major": [36, 36, 41, 41, 43, 43, 36, 36],
    "arp": [45, 45, 41, 41, 48, 48, 43, 43],
    "bounce": [43, 43, 46, 46, 41, 41, 38, 38],
}
NOTE_NAME_TO_PC = {
    "C": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3, "E": 4, "F": 5,
    "F#": 6, "GB": 6, "G": 7, "G#": 8, "AB": 8, "A": 9, "A#": 10, "BB": 10, "B": 11,
}

# --- Mode B: STFT Frequency-Band Math ---
NPERSEG = 2048
HOP = 512
NOVERLAP = NPERSEG - HOP
FRAMES_PER_BIT = 7
START_FRAME = 12
STFT_SYNC = 0xA55A
STFT_MAX_MESSAGE_BYTES = 64
TARGET_TAU = 0.52
MAX_GAIN = 1.68

BAND_PAIRS: list[tuple[slice, slice]] = []
_base_bin = 32
_band_w = 7
for _k in range(8):
    _a = _base_bin + (2 * _k) * _band_w
    _b = _base_bin + (2 * _k + 1) * _band_w
    BAND_PAIRS.append((slice(_a, _a + _band_w), slice(_b, _b + _band_w)))

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".aac", ".mp4", ".m4v", ".mov", ".flac", ".ogg"}
VIDEO_EXTS = {".mp4", ".m4v", ".mov"}


class EngineV2Error(Exception):
    """Raised when v2 embed/decode cannot complete."""


def crc8(data: bytes) -> int:
    crc = 0
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if (crc & 0x80) else (crc << 1) & 0xFF
    return crc


def _payload_bytes(message: str, max_bytes: int) -> bytes:
    if not message:
        raise EngineV2Error("message is empty")
    raw = message.encode("utf-8")
    if len(raw) > max_bytes:
        raise EngineV2Error(f"message too long (max {max_bytes} bytes)")
    if len(raw) > 255:
        raise EngineV2Error("message too long (max 255 bytes)")
    return raw


def synth_message_to_bits(message: str) -> list[int]:
    payload = _payload_bytes(message, SYNTH_MAX_MESSAGE_BYTES)
    packet = bytes([SYNTH_SYNC, len(payload)]) + payload + bytes([crc8(payload)])
    return _bytes_to_bits(packet)


def stft_message_to_bits(message: str) -> list[int]:
    payload = _payload_bytes(message, STFT_MAX_MESSAGE_BYTES)
    packet = bytes([(STFT_SYNC >> 8) & 0xFF, STFT_SYNC & 0xFF, len(payload)]) + payload + bytes(
        [crc8(payload)]
    )
    return _bytes_to_bits(packet)


def _bytes_to_bits(data: bytes) -> list[int]:
    bits: list[int] = []
    for byte in data:
        for i in range(7, -1, -1):
            bits.append((byte >> i) & 1)
    return bits


def _bits_to_bytes(bits: list[int]) -> bytes:
    raw = bytearray()
    for i in range(0, len(bits) - (len(bits) % 8), 8):
        val = 0
        for j in range(8):
            val = (val << 1) | bits[i + j]
        raw.append(val)
    return bytes(raw)


def synth_bits_to_message(bits: list[int]) -> tuple[str | None, bool, bytes]:
    if len(bits) < 24:
        return None, False, b""
    raw = _bits_to_bytes(bits)
    if not raw or raw[0] != SYNTH_SYNC:
        return None, False, raw
    length = raw[1]
    if length == 0 or len(raw) < 2 + length + 1:
        return None, False, raw
    payload = raw[2 : 2 + length]
    ok = crc8(payload) == raw[2 + length]
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError:
        text = payload.decode("latin-1", errors="replace")
    return text, ok, raw


def stft_bits_to_message(bits: list[int]) -> tuple[str | None, bool, bytes]:
    if len(bits) < 32:
        return None, False, b""
    raw = _bits_to_bytes(bits)
    if len(raw) < 4:
        return None, False, raw
    sync = (raw[0] << 8) | raw[1]
    if sync != STFT_SYNC:
        return None, False, raw
    length = raw[2]
    if length == 0 or len(raw) < 3 + length + 1:
        return None, False, raw
    payload = raw[3 : 3 + length]
    ok = crc8(payload) == raw[3 + length]
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError:
        text = payload.decode("latin-1", errors="replace")
    return text, ok, raw


def midi_to_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def parse_note_token(token: str) -> int:
    raw = token.strip().upper().replace("♯", "#")
    if not raw:
        raise EngineV2Error("empty note in melody pattern")
    try:
        midi = int(raw)
    except ValueError:
        midi = None
    if midi is not None:
        if midi < 24 or midi > 96:
            raise EngineV2Error(f"MIDI note out of range: {token}")
        return midi
    if len(raw) >= 2 and raw[-1].isdigit():
        octave = int(raw[-1])
        name = raw[:-1]
        if name not in NOTE_NAME_TO_PC:
            raise EngineV2Error(f"unknown note name: {token}")
        midi = 12 * (octave + 1) + NOTE_NAME_TO_PC[name]
        if midi < 24 or midi > 96:
            raise EngineV2Error(f"note out of range: {token}")
        return midi
    raise EngineV2Error(f"could not parse note: {token}")


def parse_melody_pattern(text: str | None, preset: str = "pentatonic") -> list[int]:
    if text and text.strip():
        tokens = [tok for tok in text.replace(",", " ").split() if tok]
        if len(tokens) < 2:
            raise EngineV2Error("melody pattern needs at least 2 notes")
        return [parse_note_token(tok) for tok in tokens]
    key = (preset or "pentatonic").strip().lower()
    if key not in MELODY_PRESETS:
        raise EngineV2Error(f"unknown melody preset: {preset}")
    return list(MELODY_PRESETS[key])


def normalize_synth_settings(
    preset: str = "pentatonic",
    melody: str | None = None,
    bpm: float | None = None,
    octave: int = 0,
    key: int = 0,
    bass: bool = True,
    decay: float | None = None,
) -> dict:
    notes = parse_melody_pattern(melody, preset)
    bpm_val = float(DEFAULT_BPM if bpm is None else bpm)
    if bpm_val < 60.0 / MAX_NOTE_DUR or bpm_val > 60.0 / MIN_NOTE_DUR:
        raise EngineV2Error(
            f"tempo must be between {60.0 / MAX_NOTE_DUR:.0f} and {60.0 / MIN_NOTE_DUR:.0f} notes per minute"
        )
    octave_val = int(octave)
    key_val = int(key)
    if octave_val < -2 or octave_val > 2:
        raise EngineV2Error("octave must be between -2 and +2")
    if key_val < -6 or key_val > 6:
        raise EngineV2Error("key transpose must be between -6 and +6 semitones")
    decay_val = float(D_CLEAN if decay is None else decay)
    if decay_val < 12.0 or decay_val > 26.0:
        raise EngineV2Error("base decay must be between 12 and 26")
    shift = 12 * octave_val + key_val
    melody_notes = [int(np.clip(n + shift, 24, 96)) for n in notes]
    bass_src = BASS_PRESETS.get((preset or "pentatonic").strip().lower(), BASS_PATTERN)
    bass_notes = [int(np.clip(n + shift, 24, 72)) for n in bass_src]
    note_dur = 60.0 / bpm_val
    return {
        "preset": (preset or "pentatonic").strip().lower(),
        "melody": melody_notes,
        "bass_notes": bass_notes,
        "bpm": bpm_val,
        "note_dur": note_dur,
        "octave": octave_val,
        "key": key_val,
        "bass": bool(bass),
        "d_clean": decay_val,
        "d_bit0": decay_val - D_DELTA,
        "d_bit1": decay_val + D_DELTA,
    }


def default_synth_settings() -> dict:
    return normalize_synth_settings()


def compute_snr_db(clean: np.ndarray, encoded: np.ndarray) -> float:
    n = min(len(clean), len(encoded))
    if n == 0:
        return 0.0
    diff = encoded[:n].astype(np.float64) - clean[:n].astype(np.float64)
    sig_pow = float(np.mean(clean[:n].astype(np.float64) ** 2))
    noise_pow = float(np.mean(diff ** 2))
    return float(10.0 * np.log10(sig_pow / max(noise_pow, 1e-18)))


def save_wav16(path: str, audio: np.ndarray, rate: int = SR) -> None:
    pcm = np.clip(np.round(np.asarray(audio, dtype=np.float64) * 32767.0), -32768, 32767).astype(
        np.int16
    )
    wavfile.write(path, rate, pcm)


def ffmpeg_exe() -> str:
    return engine._ffmpeg_exe()


def run_ffmpeg(args: list[str], what: str) -> None:
    cmd = [ffmpeg_exe(), "-hide_banner", "-y", *args]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    proc = subprocess.run(cmd, capture_output=True, creationflags=flags)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        tail = err[-800:] if err else "unknown ffmpeg error"
        raise EngineV2Error(f"{what} failed: {tail}")


def load_audio_mono(path: str, rate: int = SR) -> np.ndarray:
    """Decode any audio/video file to mono float64 PCM at `rate`."""
    if not Path(path).is_file():
        raise EngineV2Error(f"file not found: {path}")
    tmpdir = tempfile.mkdtemp(prefix="m2m-v2-load-")
    wav_path = os.path.join(tmpdir, "in.wav")
    try:
        run_ffmpeg(
            ["-i", path, "-vn", "-ac", "1", "-ar", str(rate), "-acodec", "pcm_s16le", wav_path],
            "extracting audio",
        )
        sr, pcm = wavfile.read(wav_path)
        if sr != rate:
            raise EngineV2Error("unexpected sample rate after decode")
        if pcm.size == 0:
            raise EngineV2Error("audio track is empty")
        if pcm.ndim > 1:
            pcm = pcm.mean(axis=1)
        return pcm.astype(np.float64) / 32768.0
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def compress_aac(src: str, dst: str, bitrate: str = "128k") -> None:
    run_ffmpeg(["-i", src, "-vn", "-c:a", "aac", "-b:a", bitrate, dst], "AAC encode")


def compress_mp3(src: str, dst: str, bitrate: str = "128k") -> None:
    run_ffmpeg(["-i", src, "-vn", "-c:a", "libmp3lame", "-b:a", bitrate, dst], "MP3 encode")


def mux_video_aac(video_path: str, wav_path: str, output_mp4: str, bitrate: str = "192k") -> None:
    """Copy the picture and write a single AAC track that carries the v2 math payload."""
    out_dir = Path(output_mp4).parent
    if out_dir and not out_dir.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        [
            "-i",
            video_path,
            "-i",
            wav_path,
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            bitrate,
            "-shortest",
            "-movflags",
            "+faststart",
            output_mp4,
        ],
        "writing MP4",
    )
    if not Path(output_mp4).is_file() or Path(output_mp4).stat().st_size == 0:
        raise EngineV2Error("failed to write output MP4")


# ---------------------------------------------------------------------------
# Mode A — Algebraic Curve Synth
# ---------------------------------------------------------------------------


def synthesize_algebra_audio(
    bits: list[int] | None,
    n_notes: int,
    settings: dict | None = None,
) -> tuple[np.ndarray, list[float]]:
    cfg = settings or default_synth_settings()
    note_dur = float(cfg["note_dur"])
    melody_pattern = list(cfg["melody"])
    bass_pattern = list(cfg["bass_notes"])
    d_clean = float(cfg["d_clean"])
    d_bit0 = float(cfg["d_bit0"])
    d_bit1 = float(cfg["d_bit1"])
    use_bass = bool(cfg["bass"])

    n_samples_note = int(round(note_dur * SR))
    audio = np.zeros(n_notes * n_samples_note, dtype=np.float64)
    d_used: list[float] = []

    v = np.arange(n_samples_note, dtype=np.float64) / SR
    attack_len = min(n_samples_note // 4, int(0.003 * SR))
    attack = np.ones(n_samples_note, dtype=np.float64)
    if attack_len > 1:
        attack[:attack_len] = np.linspace(0.0, 1.0, attack_len)
    tail_len = min(n_samples_note // 4, int(0.004 * SR))
    tail = np.ones(n_samples_note, dtype=np.float64)
    if tail_len > 1:
        tail[-tail_len:] = np.linspace(1.0, 0.0, tail_len)

    for idx in range(n_notes):
        midi_m = melody_pattern[idx % len(melody_pattern)]
        midi_b = bass_pattern[(idx // 2) % len(bass_pattern)]
        if bits is None or idx >= len(bits):
            d = d_clean
        else:
            d = d_bit1 if bits[idx] == 1 else d_bit0
        d_used.append(d)

        y_midi = midi_m + 0.15 * 2.2 * np.exp(-d * v)
        inst_freq = midi_to_hz(y_midi)
        phase = 2.0 * np.pi * np.cumsum(inst_freq) / SR
        env = np.exp(-d * v) * attack * tail
        melody = env * (
            0.68 * np.sin(phase) + 0.22 * np.sin(2.0 * phase) + 0.10 * np.sin(3.0 * phase)
        )

        bass = 0.0
        if use_bass:
            bass_freq = midi_to_hz(midi_b)
            bass_phase = 2.0 * np.pi * bass_freq * v
            bass_env = np.exp(-8.0 * v) * attack * tail
            bass = 0.32 * bass_env * (0.85 * np.sin(bass_phase) + 0.15 * np.sin(2.0 * bass_phase))

        start = idx * n_samples_note
        audio[start : start + n_samples_note] = 0.55 * melody + bass

    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0.9:
        audio = audio * (0.88 / peak)
    return audio, d_used


def _bits_from_decay(d_est: list[float]) -> list[int]:
    """Recover bits from fitted decay rates without knowing the encoder's base d."""
    if not d_est:
        return []
    arr = np.asarray(d_est, dtype=np.float64)
    c0 = float(np.min(arr))
    c1 = float(np.max(arr))
    if c1 - c0 < 0.35:
        thresh = D_CLEAN
    else:
        for _ in range(10):
            mid = 0.5 * (c0 + c1)
            low = arr[arr < mid]
            high = arr[arr >= mid]
            if low.size == 0 or high.size == 0:
                break
            c0 = float(low.mean())
            c1 = float(high.mean())
        thresh = 0.5 * (c0 + c1)
    return [1 if d >= thresh else 0 for d in d_est]


def melody_envelope(audio: np.ndarray) -> np.ndarray:
    sos = butter(4, [380.0, 4500.0], btype="bandpass", fs=SR, output="sos")
    mel_band = sosfiltfilt(sos, audio)
    analytic_env = np.abs(hilbert(mel_band))
    win = max(1, int(0.004 * SR))
    kernel = np.ones(win) / win
    return np.convolve(analytic_env, kernel, mode="same")


def decode_algebra_audio(
    audio: np.ndarray,
    n_notes: int,
    note_dur: float = NOTE_DUR,
    offset: int | None = None,
    envelope: np.ndarray | None = None,
) -> dict:
    smooth_env = envelope if envelope is not None else melody_envelope(audio)

    n_samples_note = int(round(note_dur * SR))
    best_offset = 0
    if offset is None:
        best_score = -1e18
        search_notes = min(8, n_notes)
        max_off = min(4096, max(1, len(smooth_env) - search_notes * n_samples_note))
        for off in range(0, max_off, 16):
            score = 0.0
            for k in range(search_notes):
                s = off + k * n_samples_note
                pre = (
                    float(smooth_env[max(0, s - int(0.004 * SR)) : s + 1].mean())
                    if s > 0
                    else 0.0
                )
                post = float(smooth_env[s + int(0.004 * SR) : s + int(0.012 * SR)].mean())
                score += post - pre
            if score > best_score:
                best_score = score
                best_offset = off
    else:
        best_offset = max(0, int(offset))

    fit_end = min(0.088, max(0.040, note_dur - 0.012))
    i0 = int(0.014 * SR)
    i1 = int(fit_end * SR)
    if i1 <= i0 + 8:
        i1 = i0 + 8
    v_fit = np.arange(i0, i1, dtype=np.float64) / SR
    v_mean = float(v_fit.mean())
    v_denom = float(np.sum((v_fit - v_mean) ** 2)) or 1.0

    d_est: list[float] = []
    for idx in range(n_notes):
        start = best_offset + idx * n_samples_note
        seg = smooth_env[start + i0 : start + i1]
        if len(seg) < len(v_fit):
            d_est.append(D_CLEAN)
            continue
        log_e = np.log(np.maximum(seg, 1e-6))
        slope = float(np.sum((v_fit - v_mean) * (log_e - log_e.mean())) / v_denom)
        d_est.append(-slope)

    bits_est = _bits_from_decay(d_est)
    msg, crc_ok, raw = synth_bits_to_message(bits_est)
    return {
        "offset_samples": best_offset,
        "d_est": d_est,
        "bits_est": bits_est,
        "decoded_message": msg,
        "crc_ok": crc_ok,
        "raw": raw,
        "note_dur": note_dur,
    }


def estimate_note_duration(audio: np.ndarray) -> float:
    sos = butter(4, [380.0, 4500.0], btype="bandpass", fs=SR, output="sos")
    mel_band = sosfiltfilt(sos, audio)
    env = np.abs(hilbert(mel_band))
    win = max(1, int(0.004 * SR))
    smooth = np.convolve(env, np.ones(win) / win, mode="same")
    novelty = np.maximum(0.0, np.diff(smooth, prepend=smooth[0]))
    min_dist = int(MIN_NOTE_DUR * SR)
    thresh = float(np.percentile(novelty, 92))
    candidate_idx = np.flatnonzero(novelty >= thresh)
    peaks: list[int] = []
    last = -min_dist
    for i in candidate_idx:
        ii = int(i)
        if ii - last >= min_dist:
            peaks.append(ii)
            last = ii
    if len(peaks) < 6:
        return NOTE_DUR
    ioi = np.diff(peaks) / SR
    ioi = ioi[(ioi >= MIN_NOTE_DUR * 0.85) & (ioi <= MAX_NOTE_DUR * 1.15)]
    if ioi.size == 0:
        return NOTE_DUR
    return float(np.median(ioi))


def encode_synth(message: str, wav_path: str, settings: dict | None = None) -> dict:
    cfg = settings or default_synth_settings()
    bits = synth_message_to_bits(message)
    n_notes = len(bits)
    clean, _ = synthesize_algebra_audio(None, n_notes, cfg)
    encoded, d_used = synthesize_algebra_audio(bits, n_notes, cfg)
    save_wav16(wav_path, encoded)
    recovered = decode_algebra_audio(encoded, n_notes, cfg["note_dur"])
    duration_s = n_notes * float(cfg["note_dur"])
    return {
        "mode": "synth",
        "message": message,
        "bits": bits,
        "n_bits": n_notes,
        "d_used": d_used,
        "duration_s": duration_s,
        "payload_bps": n_notes / duration_s,
        "snr_db": compute_snr_db(clean, encoded),
        "wav_path": wav_path,
        "self_check": recovered["decoded_message"],
        "crc_ok": recovered["crc_ok"],
        "settings": cfg,
    }


def _decode_if_crc(audio: np.ndarray, n_notes: int, note_dur: float) -> dict | None:
    if n_notes < 24:
        return None
    dec = decode_algebra_audio(audio, n_notes, note_dur)
    if dec["crc_ok"] and dec["decoded_message"]:
        return dec
    for trim in range(1, 4):
        if n_notes - trim < 24:
            break
        retry = decode_algebra_audio(audio, n_notes - trim, note_dur)
        if retry["crc_ok"] and retry["decoded_message"]:
            return retry
    return None


def _try_decode_synth_audio(audio: np.ndarray, note_dur: float) -> dict | None:
    n_samples_note = int(round(note_dur * SR))
    if n_samples_note <= 0:
        return None
    n_notes = max(0, len(audio) // n_samples_note)
    found = _decode_if_crc(audio, n_notes, note_dur)
    if found is not None:
        return found
    probe = decode_algebra_audio(audio, min(n_notes, 32), note_dur) if n_notes >= 24 else None
    if probe is not None:
        d_probe = np.asarray(probe["d_est"], dtype=np.float64)
        if d_probe.size and float(d_probe.max() - d_probe.min()) < 0.45:
            return None
    # Advanced Audio Coding / MP3 can smear a note fit; scan a small priming window.
    envelope = melody_envelope(audio)
    max_shift = min(4096, max(0, len(audio) - 24 * n_samples_note))
    for shift in range(0, max_shift, 16):
        header = decode_algebra_audio(audio, min(n_notes, 24), note_dur, offset=shift, envelope=envelope)
        raw = header.get("raw") or b""
        if not raw or raw[0] != SYNTH_SYNC:
            continue
        found = decode_algebra_audio(audio, n_notes, note_dur, offset=shift, envelope=envelope)
        if found["crc_ok"] and found["decoded_message"]:
            return found
    return None


def decode_synth(path: str) -> dict:
    audio = load_audio_mono(path)
    estimated = estimate_note_duration(audio)
    candidates = [NOTE_DUR]
    # Then try the onset-estimated grid so a user-chosen tempo still decodes blindly.
    if MIN_NOTE_DUR * 0.9 <= estimated <= MAX_NOTE_DUR * 1.1:
        snapped_bpm = round(60.0 / estimated)
        candidates.extend(
            [
                float(estimated),
                round(float(estimated), 3),
                round(float(estimated), 2),
                60.0 / max(1, snapped_bpm),
            ]
        )
        for delta in (-0.002, 0.002, -0.004, 0.004):
            candidates.append(float(estimated + delta))
    grid = [60.0 / bpm for bpm in range(int(60.0 / MAX_NOTE_DUR), int(60.0 / MIN_NOTE_DUR) + 1, 15)]

    seen: set[int] = set()
    ordered: list[float] = []
    for dur in candidates:
        key = int(round(dur * 100000))
        if key in seen:
            continue
        seen.add(key)
        ordered.append(dur)

    dec = None
    for dur in ordered:
        n_samples_note = int(round(dur * SR))
        if n_samples_note <= 0:
            continue
        n_notes = max(0, len(audio) // n_samples_note)
        trial = _decode_if_crc(audio, n_notes, dur)
        if trial is not None:
            dec = trial
            break
    if dec is None:
        for dur in ordered[:4]:
            trial = _try_decode_synth_audio(audio, dur)
            if trial is not None:
                dec = trial
                break
    if dec is None:
        for dur in grid:
            n_samples_note = int(round(dur * SR))
            if n_samples_note <= 0:
                continue
            n_notes = max(0, len(audio) // n_samples_note)
            trial = _decode_if_crc(audio, n_notes, dur)
            if trial is not None:
                dec = trial
                break
    if dec is None:
        raise EngineV2Error("no hidden message found")
    raw = dec["raw"]
    length = raw[1] if len(raw) > 1 else 0
    packet_bits = (2 + length + 1) * 8
    used_bits = dec["bits_est"][:packet_bits]
    return {
        "mode": "synth",
        "message": dec["decoded_message"],
        "crc_ok": True,
        "bits_est": used_bits,
        "d_est": dec["d_est"][:packet_bits],
        "offset_samples": dec["offset_samples"],
        "n_bits": packet_bits,
        "duration_s": len(audio) / SR,
        "note_dur": dec.get("note_dur", NOTE_DUR),
    }


# ---------------------------------------------------------------------------
# Mode B — STFT Frequency-Band Math
# ---------------------------------------------------------------------------


def _stft_frame_count(n_samples: int) -> int:
    if n_samples < NPERSEG:
        return 0
    # Matches scipy.signal.stft(..., boundary="zeros") frame counts at 44.1 kHz.
    return 2 + (n_samples // HOP)


def stft_capacity_bits(n_samples: int) -> int:
    frames = _stft_frame_count(n_samples)
    usable = frames - START_FRAME
    if usable <= 0:
        return 0
    return usable // FRAMES_PER_BIT


def stft_max_message_bytes(n_samples: int) -> int:
    bits = stft_capacity_bits(n_samples)
    header = 32  # 16-bit sync + 8-bit length + 8-bit CRC
    if bits < header + 8:
        return 0
    return min(STFT_MAX_MESSAGE_BYTES, (bits - header) // 8)


def inspect_media(path: str) -> dict:
    """Return duration and Short-Time Fourier Transform payload capacity for a clip."""
    audio = load_audio_mono(path)
    n_samples = int(len(audio))
    duration_s = n_samples / SR
    capacity_bits = stft_capacity_bits(n_samples)
    header_bits = 32
    max_bytes = stft_max_message_bytes(n_samples)
    payload_bits = max(0, max_bytes * 8)
    used_sec = (capacity_bits * FRAMES_PER_BIT * HOP) / SR if capacity_bits else 0.0
    bps = capacity_bits / used_sec if used_sec else 0.0
    return {
        "path": path,
        "duration_s": round(duration_s, 3),
        "sample_rate": SR,
        "samples": n_samples,
        "capacity_bits": capacity_bits,
        "header_bits": header_bits,
        "payload_bits": payload_bits,
        "max_message_bytes": max_bytes,
        "max_message_chars": max_bytes,
        "payload_bps": round(bps, 2),
        "guidance": (
            f"This clip is {duration_s:.2f} seconds. "
            f"Short-Time Fourier Transform (STFT) mode can hide {capacity_bits} bits total, "
            f"including a {header_bits}-bit sync/length/CRC header, "
            f"so the secret message can be at most {max_bytes} bytes "
            f"({max_bytes} ASCII characters)."
        ),
    }


def slot_ratio(mag2: np.ndarray, f_start: int, f_end: int) -> float:
    eps = 1e-10
    ratios = []
    for sa, sb in BAND_PAIRS:
        ea = float(np.mean(mag2[sa, f_start:f_end])) + eps
        eb = float(np.mean(mag2[sb, f_start:f_end])) + eps
        ratios.append(np.log(ea / eb))
    return float(np.mean(ratios))


def encode_stft_audio(audio: np.ndarray, bits: list[int]) -> np.ndarray:
    need = stft_capacity_bits(len(audio))
    if len(bits) > need:
        raise EngineV2Error(
            f"audio too short to hold this message (need {len(bits)} bits, capacity {need})"
        )
    out = np.asarray(audio, dtype=np.float64).copy()
    for it in range(2):
        _, _, zxx = stft(out, fs=SR, nperseg=NPERSEG, noverlap=NOVERLAP, window="hann")
        mag = np.abs(zxx)
        phase = np.angle(zxx)
        mag2 = mag ** 2
        tau_iter = TARGET_TAU * (1.12 if it == 0 else 1.05)

        for idx, bit in enumerate(bits):
            f0 = START_FRAME + idx * FRAMES_PER_BIT
            f1 = f0 + FRAMES_PER_BIT
            if f1 > zxx.shape[1]:
                raise EngineV2Error(f"audio too short for bit {idx}")
            ratio = slot_ratio(mag2, f0 + 1, f1 - 1)
            sign = 1.0 if bit == 1 else -1.0
            if sign * ratio < tau_iter:
                deficit = tau_iter - sign * ratio
                gain = float(np.clip(np.exp(deficit / 4.0), 1.0, MAX_GAIN))
                for sa, sb in BAND_PAIRS:
                    if sign > 0:
                        mag[sa, f0:f1] *= gain
                        mag[sb, f0:f1] /= gain
                    else:
                        mag[sa, f0:f1] /= gain
                        mag[sb, f0:f1] *= gain

        z_new = mag * np.exp(1j * phase)
        _, out = istft(z_new, fs=SR, nperseg=NPERSEG, noverlap=NOVERLAP, window="hann")
        out = out[: len(audio)]

    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 0.99:
        out = out * (0.98 / peak)
    return out


def extract_ratios_at_offset(audio: np.ndarray, offset: int, n_bits: int) -> list[float]:
    if offset >= 0:
        shifted = audio[offset:]
    else:
        shifted = np.pad(audio, (-offset, 0))
    _, _, zxx = stft(shifted, fs=SR, nperseg=NPERSEG, noverlap=NOVERLAP, window="hann")
    mag2 = np.abs(zxx) ** 2
    ratios = []
    for idx in range(n_bits):
        f0 = START_FRAME + idx * FRAMES_PER_BIT
        f1 = f0 + FRAMES_PER_BIT
        if f1 > mag2.shape[1]:
            ratios.append(0.0)
            continue
        ratios.append(slot_ratio(mag2, f0 + 1, f1 - 1))
    return ratios


def _sync_score(ratios_16: np.ndarray, sync_signs: np.ndarray) -> float:
    matches = float(np.sum((ratios_16 >= 0) == (sync_signs > 0)))
    return matches * 10.0 + float(np.sum(ratios_16 * sync_signs))


def find_stft_offset(audio: np.ndarray) -> int:
    sync_bits = [(STFT_SYNC >> i) & 1 for i in range(15, -1, -1)]
    sync_signs = np.array([1.0 if b == 1 else -1.0 for b in sync_bits])
    best_off = 0
    best_score = -1e18
    for off in range(-2048, 2049, 128):
        ratios = np.array(extract_ratios_at_offset(audio, off, 16))
        score = _sync_score(ratios, sync_signs)
        if score > best_score:
            best_score = score
            best_off = off
    for off in range(best_off - 128, best_off + 129, 16):
        ratios = np.array(extract_ratios_at_offset(audio, off, 16))
        score = _sync_score(ratios, sync_signs)
        if score > best_score:
            best_score = score
            best_off = off
    return best_off


def decode_stft_audio(audio: np.ndarray) -> dict:
    capacity = stft_capacity_bits(len(audio))
    if capacity < 32:
        raise EngineV2Error("audio too short to hold a message")

    best_off = find_stft_offset(audio)
    header_ratios = extract_ratios_at_offset(audio, best_off, 24)
    header_bits = [1 if r >= 0.0 else 0 for r in header_ratios]
    header_bytes = _bits_to_bytes(header_bits)
    if len(header_bytes) < 3 or ((header_bytes[0] << 8) | header_bytes[1]) != STFT_SYNC:
        # Try a few nearby locks before giving up.
        recovered = None
        for delta in (-64, -48, -32, -16, 16, 32, 48, 64):
            trial_off = best_off + delta
            trial = extract_ratios_at_offset(audio, trial_off, 24)
            trial_bits = [1 if r >= 0.0 else 0 for r in trial]
            trial_bytes = _bits_to_bytes(trial_bits)
            if len(trial_bytes) >= 3 and ((trial_bytes[0] << 8) | trial_bytes[1]) == STFT_SYNC:
                best_off = trial_off
                header_bytes = trial_bytes
                recovered = True
                break
        if not recovered:
            raise EngineV2Error("no hidden message found")

    length = header_bytes[2]
    if length == 0 or length > STFT_MAX_MESSAGE_BYTES:
        raise EngineV2Error("no hidden message found")
    n_bits = (3 + length + 1) * 8
    if n_bits > capacity:
        raise EngineV2Error("no hidden message found")

    ratios = extract_ratios_at_offset(audio, best_off, n_bits)
    bits_est = [1 if r >= 0.0 else 0 for r in ratios]
    msg, crc_ok, _raw = stft_bits_to_message(bits_est)
    if not crc_ok or not msg:
        raise EngineV2Error("no hidden message found")
    return {
        "mode": "stft",
        "message": msg,
        "crc_ok": True,
        "offset_samples": best_off,
        "ratios": ratios,
        "bits_est": bits_est,
        "n_bits": n_bits,
        "duration_s": len(audio) / SR,
    }


def encode_stft(input_path: str, message: str, output_path: str) -> dict:
    bits = stft_message_to_bits(message)
    audio = load_audio_mono(input_path)
    max_bytes = stft_max_message_bytes(len(audio))
    raw = message.encode("utf-8")
    if len(raw) > max_bytes:
        raise EngineV2Error(
            f"audio too short for this message (max {max_bytes} bytes for this clip)"
        )
    encoded = encode_stft_audio(audio, bits)
    snr = compute_snr_db(audio, encoded)

    out_ext = Path(output_path).suffix.lower()
    tmpdir = tempfile.mkdtemp(prefix="m2m-v2-stft-")
    try:
        wav_out = os.path.join(tmpdir, "encoded.wav")
        save_wav16(wav_out, encoded)
        if out_ext in VIDEO_EXTS:
            mux_video_aac(input_path, wav_out, output_path)
        elif out_ext == ".wav":
            shutil.copyfile(wav_out, output_path)
        elif out_ext in {".m4a", ".aac"}:
            compress_aac(wav_out, output_path, "192k")
        elif out_ext == ".mp3":
            compress_mp3(wav_out, output_path, "192k")
        else:
            raise EngineV2Error(f"unsupported output type: {out_ext}")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    used_sec = (len(bits) * FRAMES_PER_BIT * HOP) / SR
    self_check = decode_stft(output_path)
    return {
        "mode": "stft",
        "message": message,
        "bits": bits,
        "n_bits": len(bits),
        "duration_s": len(audio) / SR,
        "payload_span_s": used_sec,
        "payload_bps": len(bits) / used_sec if used_sec else 0.0,
        "snr_db": snr,
        "capacity_bits": stft_capacity_bits(len(audio)),
        "max_message_bytes": max_bytes,
        "output_path": output_path,
        "self_check": self_check["message"],
        "crc_ok": self_check["crc_ok"],
        "ratios": self_check["ratios"],
        "clean_audio": audio,
        "encoded_audio": encoded,
    }


def decode_stft(path: str) -> dict:
    audio = load_audio_mono(path)
    return decode_stft_audio(audio)


# ---------------------------------------------------------------------------
# Compression survival benchmark (v1 LSB vs v2 math)
# ---------------------------------------------------------------------------


def _bit_accuracy(true_bits: list[int], got_bits: list[int]) -> float:
    n = min(len(true_bits), len(got_bits))
    if n == 0:
        return 0.0
    correct = sum(1 for a, b in zip(true_bits[:n], got_bits[:n]) if a == b)
    return 100.0 * correct / len(true_bits)


def _lsb_embed_bits(pcm16: np.ndarray, bits: list[int], start: int = 0) -> np.ndarray:
    out = np.ascontiguousarray(pcm16, dtype=np.int16).copy()
    if start + len(bits) > out.size:
        raise EngineV2Error("audio too short for LSB benchmark")
    u = out.view(np.uint16)
    for i, bit in enumerate(bits):
        u[start + i] = (u[start + i] & np.uint16(0xFFFE)) | np.uint16(bit)
    return out


def _lsb_read_bits(pcm16: np.ndarray, n_bits: int, start: int = 0) -> list[int]:
    flat = np.ascontiguousarray(pcm16, dtype=np.int16).reshape(-1)
    u = flat.view(np.uint16)
    return [int(u[start + i] & 1) for i in range(n_bits)]


def run_survival_benchmark(
    source_media: str,
    message: str = "HI",
    workdir: str | None = None,
) -> dict:
    """Encode the same short message with v1 LSB, v2 STFT, and v2 synth.

    Compress each payload to AAC 128k and MP3 128k, then decode blindly.
    """
    own_tmp = workdir is None
    work = Path(workdir or tempfile.mkdtemp(prefix="m2m-v2-survive-"))
    work.mkdir(parents=True, exist_ok=True)
    try:
        clean = load_audio_mono(source_media)
        pcm = np.clip(np.round(clean * 32767.0), -32768, 32767).astype(np.int16)

        stft_bits = stft_message_to_bits(message)
        if len(stft_bits) > stft_capacity_bits(len(clean)):
            raise EngineV2Error("source clip is too short for the survival benchmark message")

        # v1 LSB on the same mono PCM
        v1_pcm = _lsb_embed_bits(pcm, stft_bits)
        v1_wav = work / "v1_lsb.wav"
        wavfile.write(str(v1_wav), SR, v1_pcm)
        v1_aac = work / "v1_lsb.m4a"
        v1_mp3 = work / "v1_lsb.mp3"
        compress_aac(str(v1_wav), str(v1_aac))
        compress_mp3(str(v1_wav), str(v1_mp3))

        v1_results = {}
        for label, path in [("WAV", v1_wav), ("AAC 128k", v1_aac), ("MP3 128k", v1_mp3)]:
            loaded = load_audio_mono(str(path))
            loaded_pcm = np.clip(np.round(loaded * 32767.0), -32768, 32767).astype(np.int16)
            # Blind LSB read from the start of the file. After AAC/MP3 the bits are gone;
            # hunting for a lucky alignment would hide that wipe.
            if len(stft_bits) > loaded_pcm.size:
                bits = [0] * len(stft_bits)
            else:
                bits = _lsb_read_bits(loaded_pcm, len(stft_bits), start=0)
            acc = _bit_accuracy(stft_bits, bits)
            msg, crc_ok, _ = stft_bits_to_message(bits)
            v1_results[label] = {
                "bit_accuracy_pct": round(acc, 2),
                "decoded_message": msg if crc_ok else None,
                "crc_ok": bool(crc_ok),
                "bits_est": bits,
            }

        # v2 STFT on real audio
        v2_audio = encode_stft_audio(clean, stft_bits)
        v2_wav = work / "v2_stft.wav"
        save_wav16(str(v2_wav), v2_audio)
        v2_aac = work / "v2_stft.m4a"
        v2_mp3 = work / "v2_stft.mp3"
        compress_aac(str(v2_wav), str(v2_aac))
        compress_mp3(str(v2_wav), str(v2_mp3))
        v2_stft_results = {}
        v2_ratios = {}
        for label, path in [("WAV", v2_wav), ("AAC 128k", v2_aac), ("MP3 128k", v2_mp3)]:
            try:
                dec = decode_stft(str(path))
                acc = _bit_accuracy(stft_bits, dec["bits_est"])
                v2_stft_results[label] = {
                    "bit_accuracy_pct": round(acc, 2),
                    "decoded_message": dec["message"],
                    "crc_ok": dec["crc_ok"],
                    "bits_est": dec["bits_est"],
                    "ratios": dec["ratios"],
                    "offset_samples": dec["offset_samples"],
                }
                v2_ratios[label] = dec["ratios"]
            except EngineV2Error:
                # Fall back to known-length bit read so the chart still shows accuracy.
                audio = load_audio_mono(str(path))
                off = find_stft_offset(audio)
                ratios = extract_ratios_at_offset(audio, off, len(stft_bits))
                bits = [1 if r >= 0.0 else 0 for r in ratios]
                acc = _bit_accuracy(stft_bits, bits)
                v2_stft_results[label] = {
                    "bit_accuracy_pct": round(acc, 2),
                    "decoded_message": None,
                    "crc_ok": False,
                    "bits_est": bits,
                    "ratios": ratios,
                    "offset_samples": off,
                }
                v2_ratios[label] = ratios

        # v2 Algebraic Curve Synth
        synth_bits = synth_message_to_bits(message)
        synth_clean, _ = synthesize_algebra_audio(None, len(synth_bits))
        synth_enc, d_used = synthesize_algebra_audio(synth_bits, len(synth_bits))
        synth_wav = work / "v2_synth.wav"
        save_wav16(str(synth_wav), synth_enc)
        synth_aac = work / "v2_synth.m4a"
        synth_mp3 = work / "v2_synth.mp3"
        compress_aac(str(synth_wav), str(synth_aac))
        compress_mp3(str(synth_wav), str(synth_mp3))
        v2_synth_results = {}
        synth_d = {}
        for label, path in [("WAV", synth_wav), ("AAC 128k", synth_aac), ("MP3 128k", synth_mp3)]:
            audio = load_audio_mono(str(path))
            dec = decode_algebra_audio(audio, len(synth_bits))
            acc = _bit_accuracy(synth_bits, dec["bits_est"])
            msg, crc_ok, _ = synth_bits_to_message(dec["bits_est"])
            v2_synth_results[label] = {
                "bit_accuracy_pct": round(acc, 2),
                "decoded_message": msg if crc_ok else None,
                "crc_ok": bool(crc_ok),
                "bits_est": dec["bits_est"],
                "d_est": dec["d_est"],
            }
            synth_d[label] = dec["d_est"]

        v1_snr = compute_snr_db(clean, v1_pcm.astype(np.float64) / 32768.0)
        v2_snr = compute_snr_db(clean, v2_audio)
        synth_snr = compute_snr_db(synth_clean, synth_enc)

        return {
            "message": message,
            "stft_bits": stft_bits,
            "synth_bits": synth_bits,
            "v1_snr_db": round(v1_snr, 2),
            "v2_stft_snr_db": round(v2_snr, 2),
            "v2_synth_snr_db": round(synth_snr, 2),
            "v1_results": v1_results,
            "v2_stft_results": v2_stft_results,
            "v2_synth_results": v2_synth_results,
            "stft_ratios_aac": v2_ratios.get("AAC 128k", []),
            "synth_d_aac": synth_d.get("AAC 128k", []),
            "synth_d_used": d_used,
            "workdir": str(work),
        }
    finally:
        if own_tmp:
            shutil.rmtree(work, ignore_errors=True)
