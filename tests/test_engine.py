"""Engine tests. Messages are supplied by each test — nothing is hardcoded in decode."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import engine
from engine import EngineError


def _sine(n=8000, seed=0):
    rng = np.random.default_rng(seed)
    # mix a tone with noise so LSBs are not already all-zero
    t = np.arange(n, dtype=np.float64)
    tone = 8000 * np.sin(2 * np.pi * 440 * t / 44100)
    noise = rng.integers(-200, 200, size=n)
    return np.clip(tone + noise, -32768, 32767).astype(np.int16)


def test_round_trip_several_unknown_messages():
    messages = [
        "hello",
        "the cat sat on the mat",
        "ok",
        "café 東京",
        "A" * 200,
    ]
    samples = _sine(20000)
    for msg in messages:
        payload = engine._pack_payload(msg)
        encoded = engine._embed_lsb(samples, payload)
        got = engine._decode_samples(encoded)
        assert got == msg, f"decoder must return the exact user string, got {got!r}"


def test_decode_does_not_expect_a_known_phrase():
    samples = _sine(12000)
    payload = engine._pack_payload("something the tests just made up")
    encoded = engine._embed_lsb(samples, payload)
    assert engine._decode_samples(encoded) == "something the tests just made up"


def test_clean_audio_has_no_message():
    samples = _sine(8000, seed=3)
    with pytest.raises(EngineError, match="no hidden message"):
        engine._decode_samples(samples)


def test_bad_crc_rejected():
    samples = _sine(12000)
    payload = bytearray(engine._pack_payload("flip me"))
    payload[-1] ^= 0xFF
    encoded = engine._embed_lsb(samples, bytes(payload))
    with pytest.raises(EngineError, match="no hidden message"):
        engine._decode_samples(encoded)


def test_message_too_long():
    with pytest.raises(EngineError, match="too long"):
        engine._pack_payload("x" * (engine.MAX_MESSAGE_BYTES + 1))


def test_audio_too_short():
    payload = engine._pack_payload("hello there")
    tiny = np.zeros(8, dtype=np.int16)
    with pytest.raises(EngineError, match="too short"):
        engine._embed_lsb(tiny, payload)


def test_empty_message_rejected():
    with pytest.raises(EngineError, match="empty"):
        engine.embed("nope.mp4", "", "out.mp4")


def _ffmpeg():
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def _make_clip(path: Path, seconds=2.0):
    flags = 0
    if os.name == "nt":
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    cmd = [
        _ffmpeg(),
        "-hide_banner",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c=blue:s=320x240:d={seconds}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:duration={seconds}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, creationflags=flags)
    if proc.returncode != 0:
        pytest.skip(proc.stderr.decode("utf-8", errors="replace")[-400:])


def test_mp4_embed_decode_arbitrary_sentence(tmp_path):
    src = tmp_path / "src.mp4"
    out = tmp_path / "out.mp4"
    _make_clip(src)
    assert src.is_file()
    sentence = "meet at the old oak tree"
    engine.embed(str(src), sentence, str(out))
    assert out.is_file()
    assert out.suffix.lower() == ".mp4"
    assert engine.decode(str(out)) == sentence


def test_mp4_round_trip_second_unrelated_message(tmp_path):
    src = tmp_path / "src.mp4"
    out = tmp_path / "out.mp4"
    _make_clip(src)
    engine.embed(str(src), "red balloon", str(out))
    assert engine.decode(str(out)) == "red balloon"


def test_mp4_playback_audio_is_not_silent(tmp_path):
    src = tmp_path / "src.mp4"
    out = tmp_path / "out.mp4"
    play = tmp_path / "play.wav"
    _make_clip(src)
    engine.embed(str(src), "sound check", str(out))
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    probe = subprocess.run(
        [_ffmpeg(), "-hide_banner", "-i", str(out)],
        capture_output=True,
        creationflags=flags,
    )
    info = probe.stderr.decode("utf-8", errors="replace")
    assert "Audio: aac" in info
    assert "Audio: alac" in info
    proc = subprocess.run(
        [
            _ffmpeg(),
            "-hide_banner",
            "-y",
            "-i",
            str(out),
            "-map",
            "0:a:0",
            "-acodec",
            "pcm_s16le",
            str(play),
        ],
        capture_output=True,
        creationflags=flags,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")[-400:]
    samples, _, _ = engine._read_wav(str(play))
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    assert rms > 500, f"playback track is effectively silent (rms={rms:.1f})"
    assert engine.decode(str(out)) == "sound check"
