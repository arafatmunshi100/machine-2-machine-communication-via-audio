"""Hide and recover an arbitrary text message in an MP4 audio track (LSB).

Public API:
    embed(input_mp4, message, output_mp4)
    decode(input_mp4) -> str

FFmpeg is used only to unwrap MP4 audio to PCM samples and wrap those
samples back into MP4. The hiding math is LSB on int16 samples.
"""

from __future__ import annotations

import os
import struct
import subprocess
import tempfile
import wave
import zlib
from pathlib import Path

import numpy as np

MAGIC = b"M2M1"
MAX_MESSAGE_BYTES = 256
_HEADER_PREFIX = 6  # magic (4) + length (2)


class EngineError(Exception):
    """Raised when embed/decode cannot complete."""


def embed(input_mp4: str, message: str, output_mp4: str) -> None:
    """Hide `message` in the audio of `input_mp4` and write `output_mp4`."""
    if not message:
        raise EngineError("message is empty")
    payload = _pack_payload(message)
    tmpdir = tempfile.mkdtemp(prefix="m2m-")
    try:
        wav_in = os.path.join(tmpdir, "in.wav")
        wav_out = os.path.join(tmpdir, "out.wav")
        _extract_pcm(input_mp4, wav_in, prefer_alac=False)
        samples, rate, channels = _read_wav(wav_in)
        encoded = _embed_lsb(samples, payload)
        _write_wav(wav_out, encoded, rate, channels)
        _mux_mp4(input_mp4, wav_out, output_mp4)
    finally:
        _rmtree(tmpdir)


def decode(input_mp4: str) -> str:
    """Return whatever text was previously hidden in `input_mp4`."""
    tmpdir = tempfile.mkdtemp(prefix="m2m-")
    try:
        wav_in = os.path.join(tmpdir, "in.wav")
        _extract_pcm(input_mp4, wav_in, prefer_alac=True)
        samples, _, _ = _read_wav(wav_in)
        return _decode_samples(samples)
    finally:
        _rmtree(tmpdir)


# --- payload framing (ruler for unknown-length text, not a known phrase) ---


def _pack_payload(message: str) -> bytes:
    raw = message.encode("utf-8")
    if len(raw) > MAX_MESSAGE_BYTES:
        raise EngineError(f"message too long (max {MAX_MESSAGE_BYTES} bytes)")
    body = MAGIC + struct.pack(">H", len(raw)) + raw
    crc = zlib.crc32(body) & 0xFFFFFFFF
    return body + struct.pack(">I", crc)


def _unpack_payload(data: bytes) -> str:
    if len(data) < _HEADER_PREFIX + 4:
        raise EngineError("no hidden message found")
    if data[:4] != MAGIC:
        raise EngineError("no hidden message found")
    length = struct.unpack(">H", data[4:6])[0]
    end = _HEADER_PREFIX + length
    if len(data) < end + 4:
        raise EngineError("no hidden message found")
    raw = data[_HEADER_PREFIX:end]
    crc_got = struct.unpack(">I", data[end : end + 4])[0]
    crc_want = zlib.crc32(data[:end]) & 0xFFFFFFFF
    if crc_got != crc_want:
        raise EngineError("no hidden message found")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise EngineError("no hidden message found") from exc


def _decode_samples(samples: np.ndarray) -> str:
    need_prefix_bits = _HEADER_PREFIX * 8
    if samples.size < need_prefix_bits:
        raise EngineError("audio too short to hold a message")
    prefix = _lsb_to_bytes(samples, need_prefix_bits)
    if prefix[:4] != MAGIC:
        raise EngineError("no hidden message found")
    length = struct.unpack(">H", prefix[4:6])[0]
    if length > MAX_MESSAGE_BYTES:
        raise EngineError("no hidden message found")
    total_bytes = _HEADER_PREFIX + length + 4
    if samples.size < total_bytes * 8:
        raise EngineError("audio too short to hold a message")
    packed = _lsb_to_bytes(samples, total_bytes * 8)
    return _unpack_payload(packed)


# --- LSB on int16 PCM ---


def _embed_lsb(samples: np.ndarray, payload: bytes) -> np.ndarray:
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))
    flat = np.ascontiguousarray(samples, dtype=np.int16).reshape(-1)
    if bits.size > flat.size:
        raise EngineError(
            f"audio too short to hold this message "
            f"(need {bits.size} samples, have {flat.size})"
        )
    out = flat.copy()
    u = out.view(np.uint16)
    n = int(bits.size)
    u[:n] = (u[:n] & np.uint16(0xFFFE)) | bits.astype(np.uint16)
    return out


def _lsb_to_bytes(samples: np.ndarray, n_bits: int) -> bytes:
    flat = np.ascontiguousarray(samples, dtype=np.int16).reshape(-1)
    if n_bits > flat.size:
        raise EngineError("audio too short to hold a message")
    u = flat.view(np.uint16)
    bits = (u[:n_bits] & np.uint16(1)).astype(np.uint8)
    return np.packbits(bits).tobytes()


# --- WAV ---


def _read_wav(path: str) -> tuple[np.ndarray, int, int]:
    with wave.open(path, "rb") as wav:
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        rate = wav.getframerate()
        nframes = wav.getnframes()
        raw = wav.readframes(nframes)
    if width != 2:
        raise EngineError("expected 16-bit PCM audio")
    samples = np.frombuffer(raw, dtype="<i2").copy()
    if samples.size == 0:
        raise EngineError("audio track is empty")
    return samples, rate, channels


def _write_wav(path: str, samples: np.ndarray, rate: int, channels: int) -> None:
    pcm = np.ascontiguousarray(samples, dtype="<i2")
    with wave.open(path, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm.tobytes())


# --- FFmpeg unwrap / wrap (not the hiding math) ---


def _ffmpeg_exe() -> str:
    import imageio_ffmpeg

    exe = imageio_ffmpeg.get_ffmpeg_exe()
    if not exe or not Path(exe).exists():
        raise EngineError("ffmpeg binary not found")
    return exe


def _run_ffmpeg(args: list[str], what: str) -> None:
    cmd = [_ffmpeg_exe(), "-hide_banner", "-y", *args]
    flags = 0
    if os.name == "nt":
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.run(
        cmd,
        capture_output=True,
        creationflags=flags,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        tail = err[-800:] if err else "unknown ffmpeg error"
        raise EngineError(f"{what} failed: {tail}")


def _extract_pcm(input_mp4: str, wav_path: str, prefer_alac: bool = False) -> None:
    if not Path(input_mp4).is_file():
        raise EngineError(f"file not found: {input_mp4}")
    attempts: list[list[str]] = []
    if prefer_alac:
        # New files: AAC at 0:a:0 (playback) and ALAC at 0:a:1 (LSB payload).
        # Older ALAC-only files have a single stream at 0:a:0.
        attempts.append(
            ["-i", input_mp4, "-map", "0:a:1", "-vn", "-acodec", "pcm_s16le", wav_path]
        )
    attempts.append(
        ["-i", input_mp4, "-map", "0:a:0", "-vn", "-acodec", "pcm_s16le", wav_path]
    )
    attempts.append(["-i", input_mp4, "-vn", "-acodec", "pcm_s16le", wav_path])
    last_error = None
    for args in attempts:
        try:
            _run_ffmpeg(args, "extracting audio from video")
            break
        except EngineError as exc:
            last_error = exc
    else:
        raise last_error or EngineError("no audio track found in the video")
    if not Path(wav_path).is_file() or Path(wav_path).stat().st_size == 0:
        raise EngineError("no audio track found in the video")


def _mux_mp4(input_mp4: str, wav_path: str, output_mp4: str) -> None:
    """Copy video. Write AAC for playback plus ALAC that keeps the LSB payload."""
    out_dir = Path(output_mp4).parent
    if out_dir and not out_dir.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
    # Two maps of the same WAV: AAC is the default track players actually hear.
    # ALAC is lossless so decode can recover the bits. Windows/Chrome cannot
    # play ALAC-in-MP4, which is why ALAC-only output sounded muted.
    _run_ffmpeg(
        [
            "-i",
            input_mp4,
            "-i",
            wav_path,
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a:0",
            "aac",
            "-b:a:0",
            "192k",
            "-c:a:1",
            "alac",
            "-disposition:a:0",
            "default",
            "-disposition:a:1",
            "0",
            "-movflags",
            "+faststart",
            output_mp4,
        ],
        "writing MP4",
    )
    if not Path(output_mp4).is_file() or Path(output_mp4).stat().st_size == 0:
        raise EngineError("failed to write output MP4")


def _rmtree(path: str) -> None:
    import shutil

    shutil.rmtree(path, ignore_errors=True)
