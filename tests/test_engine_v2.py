"""v2 engine tests. Messages are supplied by each test — nothing is hardcoded in decode."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import engine_v2
from engine_v2 import EngineV2Error

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "assets" / "Panada Talking.mp4"


def _ffmpeg():
    return engine_v2.ffmpeg_exe()


def _midband_clip(path: Path, seconds: float = 8.0, seed: int = 0) -> None:
    """Write a mono WAV with energy in the STFT mid-bands so ratios are measurable."""
    rng = np.random.default_rng(seed)
    n = int(seconds * engine_v2.SR)
    t = np.arange(n, dtype=np.float64) / engine_v2.SR
    audio = 0.18 * rng.normal(size=n)
    for freq in (740, 980, 1220, 1480, 1760, 2100, 2480, 2860):
        audio += 0.07 * np.sin(2 * np.pi * freq * t + rng.uniform(0, 6.28))
    peak = np.max(np.abs(audio))
    audio = 0.7 * audio / peak
    engine_v2.save_wav16(str(path), audio)


def test_synth_round_trip_wav_and_aac(tmp_path):
    wav = tmp_path / "synth.wav"
    aac = tmp_path / "synth.m4a"
    message = "hello v2"
    info = engine_v2.encode_synth(message, str(wav))
    assert wav.is_file()
    assert info["crc_ok"]
    assert engine_v2.decode_synth(str(wav))["message"] == message
    engine_v2.compress_aac(str(wav), str(aac), "128k")
    decoded = engine_v2.decode_synth(str(aac))
    assert decoded["message"] == message
    assert decoded["crc_ok"]


def test_synth_second_unrelated_message_mp3(tmp_path):
    wav = tmp_path / "synth.wav"
    mp3 = tmp_path / "synth.mp3"
    engine_v2.encode_synth("red balloon", str(wav))
    engine_v2.compress_mp3(str(wav), str(mp3), "128k")
    assert engine_v2.decode_synth(str(mp3))["message"] == "red balloon"


def test_synth_custom_tempo_and_decay_round_trip(tmp_path):
    wav = tmp_path / "custom.wav"
    aac = tmp_path / "custom.m4a"
    settings = engine_v2.normalize_synth_settings(
        preset="major",
        melody="C4 E4 G4 C5",
        bpm=300,
        octave=0,
        key=0,
        bass=False,
        decay=16.0,
    )
    engine_v2.encode_synth("custom", str(wav), settings=settings)
    assert engine_v2.decode_synth(str(wav))["message"] == "custom"
    engine_v2.compress_aac(str(wav), str(aac), "128k")
    assert engine_v2.decode_synth(str(aac))["message"] == "custom"


def test_inspect_media_reports_capacity(tmp_path):
    src = tmp_path / "src.wav"
    _midband_clip(src, seconds=8.0, seed=9)
    info = engine_v2.inspect_media(str(src))
    assert info["duration_s"] >= 7.9
    assert info["max_message_bytes"] >= 1
    assert info["capacity_bits"] >= 32 + 8


def test_synth_rejects_empty_and_long():
    with pytest.raises(EngineV2Error, match="empty"):
        engine_v2.synth_message_to_bits("")
    with pytest.raises(EngineV2Error, match="too long"):
        engine_v2.synth_message_to_bits("x" * (engine_v2.SYNTH_MAX_MESSAGE_BYTES + 1))


def test_synth_clean_audio_has_no_message(tmp_path):
    clean, _ = engine_v2.synthesize_algebra_audio(None, 40)
    wav = tmp_path / "clean.wav"
    engine_v2.save_wav16(str(wav), clean)
    with pytest.raises(EngineV2Error, match="no hidden message"):
        engine_v2.decode_synth(str(wav))


def test_stft_round_trip_wav_and_aac(tmp_path):
    src = tmp_path / "src.wav"
    out = tmp_path / "out.wav"
    aac = tmp_path / "out.m4a"
    _midband_clip(src, seconds=8.0, seed=1)
    message = "aac ok"
    info = engine_v2.encode_stft(str(src), message, str(out))
    assert info["self_check"] == message
    assert engine_v2.decode_stft(str(out))["message"] == message
    engine_v2.compress_aac(str(out), str(aac), "128k")
    decoded = engine_v2.decode_stft(str(aac))
    assert decoded["message"] == message
    assert decoded["crc_ok"]


def test_stft_mp3_round_trip(tmp_path):
    src = tmp_path / "src.wav"
    out = tmp_path / "out.wav"
    mp3 = tmp_path / "out.mp3"
    _midband_clip(src, seconds=8.0, seed=2)
    engine_v2.encode_stft(str(src), "mp3 ok", str(out))
    engine_v2.compress_mp3(str(out), str(mp3), "128k")
    assert engine_v2.decode_stft(str(mp3))["message"] == "mp3 ok"


def test_stft_sample_mp4_short_message(tmp_path):
    if not SAMPLE.is_file():
        pytest.skip("sample video missing")
    out = tmp_path / "sample_v2.mp4"
    info = engine_v2.encode_stft(str(SAMPLE), "HI", str(out))
    assert out.is_file()
    assert info["self_check"] == "HI"
    assert engine_v2.decode_stft(str(out))["message"] == "HI"


def test_stft_clean_audio_has_no_message(tmp_path):
    src = tmp_path / "src.wav"
    _midband_clip(src, seconds=6.0, seed=3)
    with pytest.raises(EngineV2Error, match="no hidden message"):
        engine_v2.decode_stft(str(src))


def test_stft_message_too_long_for_short_clip(tmp_path):
    src = tmp_path / "src.wav"
    out = tmp_path / "out.wav"
    _midband_clip(src, seconds=3.0, seed=4)
    with pytest.raises(EngineV2Error, match="too short"):
        engine_v2.encode_stft(str(src), "this message is too long", str(out))


def test_v1_lsb_wiped_by_aac_while_v2_survives(tmp_path):
    src = tmp_path / "src.wav"
    _midband_clip(src, seconds=8.0, seed=5)
    bench = engine_v2.run_survival_benchmark(str(src), message="HI", workdir=str(tmp_path / "bench"))
    assert bench["v1_results"]["WAV"]["bit_accuracy_pct"] == 100.0
    assert bench["v1_results"]["AAC 128k"]["bit_accuracy_pct"] < 70.0
    assert bench["v1_results"]["MP3 128k"]["bit_accuracy_pct"] < 70.0
    assert bench["v2_stft_results"]["WAV"]["crc_ok"]
    assert bench["v2_stft_results"]["AAC 128k"]["crc_ok"]
    assert bench["v2_stft_results"]["MP3 128k"]["crc_ok"]
    assert bench["v2_stft_results"]["AAC 128k"]["decoded_message"] == "HI"
    assert bench["v2_synth_results"]["AAC 128k"]["crc_ok"]
    assert bench["v2_synth_results"]["AAC 128k"]["decoded_message"] == "HI"
    assert bench["v2_synth_results"]["MP3 128k"]["decoded_message"] == "HI"


def test_ffmpeg_is_available():
    proc = subprocess.run([_ffmpeg(), "-version"], capture_output=True)
    assert proc.returncode == 0
