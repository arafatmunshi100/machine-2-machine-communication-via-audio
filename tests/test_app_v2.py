"""Flask harness tests for v1 pages and v2 endpoints."""

import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import app as app_module
import engine_v2

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "assets" / "Panada Talking.mp4"


@pytest.fixture
def client():
    app_module.app.config["TESTING"] = True
    with app_module.app.test_client() as client:
        yield client


def test_v1_page_still_renders(client):
    res = client.get("/")
    assert res.status_code == 200
    body = res.get_data(as_text=True)
    assert "MACHINE 2 MACHINE COMMUNICATION VIA AUDIO" in body
    assert "ENCODER" in body
    assert "DECODER" in body
    assert "V1 (LSB)" in body
    assert "V2: ALGEBRA SYNTH" in body
    assert "V2: STFT REAL AUDIO" in body
    assert "COMPARE &amp; FLAWS" in body


def test_v2_hub_and_split_pages_render(client):
    hub = client.get("/v2")
    assert hub.status_code == 200
    hub_body = hub.get_data(as_text=True)
    assert "OPEN ALGEBRA SYNTH" in hub_body
    assert "OPEN STFT REAL AUDIO" in hub_body
    assert "TEST COMPRESSION SURVIVAL" not in hub_body

    synth = client.get("/v2/synth")
    assert synth.status_code == 200
    synth_body = synth.get_data(as_text=True)
    assert "ALGEBRA SYNTH" in synth_body
    assert "y(v) = M + 2.2" in synth_body
    assert "/screenshots/v2_algebra_curve.png" in synth_body
    assert "SHORT-TIME FOURIER TRANSFORM (STFT) TURNS" not in synth_body

    stft = client.get("/v2/stft")
    assert stft.status_code == 200
    stft_body = stft.get_data(as_text=True)
    assert "SHORT-TIME FOURIER TRANSFORM (STFT)" in stft_body
    assert "/v2/inspect" in stft_body
    assert "/screenshots/v2_stft_bits.png" in stft_body
    assert "CREATE AUDIO AND HIDE A MESSAGE" not in stft_body


def test_compare_page_renders(client):
    res = client.get("/compare")
    assert res.status_code == 200
    body = res.get_data(as_text=True)
    assert "COMPARE" in body
    assert "TEST COMPRESSION SURVIVAL" in body
    assert "KNOWN FLAWS" in body
    assert "LEAST SIGNIFICANT BIT (LSB)" in body
    assert "SHORT-TIME FOURIER TRANSFORM (STFT)" in body
    assert "/screenshots/v1_vs_v2_compression.png" in body


def test_v2_synth_encode_and_decode_endpoints(client, tmp_path):
    res = client.post("/v2/synth/encode", data={"message": "flask synth"})
    assert res.status_code == 200
    body = res.get_data(as_text=True)
    assert "flask synth" in body
    assert "DOWNLOAD WAV" in body
    assert "/v2/chart/" in body

    wav_href = None
    for line in body.splitlines():
        if "DOWNLOAD WAV" in line and "href=" in line:
            wav_href = line.split('href="')[1].split('"')[0]
            break
    assert wav_href
    wav_res = client.get(wav_href)
    assert wav_res.status_code == 200
    wav_path = tmp_path / "from_ui.wav"
    wav_path.write_bytes(wav_res.data)
    assert engine_v2.decode_synth(str(wav_path))["message"] == "flask synth"

    dec = client.post(
        "/v2/synth/decode",
        data={"audio": (io.BytesIO(wav_res.data), "from_ui.wav")},
        content_type="multipart/form-data",
    )
    assert dec.status_code == 200
    assert "flask synth" in dec.get_data(as_text=True)


def test_v2_stft_encode_decode_sample(client, tmp_path):
    if not SAMPLE.is_file():
        pytest.skip("sample video missing")
    res = client.post(
        "/v2/stft/encode",
        data={"message": "HI", "use_sample": "1"},
        content_type="multipart/form-data",
    )
    assert res.status_code == 200, res.get_data(as_text=True)
    body = res.get_data(as_text=True)
    assert "HI" in body
    assert "DOWNLOAD MP4" in body

    mp4_href = None
    for line in body.splitlines():
        if "DOWNLOAD MP4" in line and "href=" in line:
            mp4_href = line.split('href="')[1].split('"')[0]
            break
    assert mp4_href
    mp4_res = client.get(mp4_href)
    assert mp4_res.status_code == 200
    mp4_path = tmp_path / "from_ui.mp4"
    mp4_path.write_bytes(mp4_res.data)
    assert engine_v2.decode_stft(str(mp4_path))["message"] == "HI"

    dec = client.post(
        "/v2/stft/decode",
        data={"media": (io.BytesIO(mp4_res.data), "from_ui.mp4")},
        content_type="multipart/form-data",
    )
    assert dec.status_code == 200
    assert "HI" in dec.get_data(as_text=True)


def test_v2_inspect_sample_capacity(client):
    if not SAMPLE.is_file():
        pytest.skip("sample video missing")
    res = client.get("/v2/inspect?sample=1")
    assert res.status_code == 200
    data = res.get_json()
    assert data["duration_s"] > 5
    assert data["max_message_bytes"] >= 2
    assert data["capacity_bits"] > data["header_bits"]
    assert "Short-Time Fourier Transform (STFT)" in data["guidance"]


def test_v2_synth_custom_music_controls(client):
    res = client.post(
        "/v2/synth/encode",
        data={
            "message": "tune",
            "preset": "arp",
            "melody": "69 76 81 76",
            "bpm": "300",
            "octave": "1",
            "key": "2",
            "bass_present": "1",
            "decay": "16.5",
        },
    )
    assert res.status_code == 200, res.get_data(as_text=True)
    body = res.get_data(as_text=True)
    assert "tune" in body
    assert "PLAY GENERATED WAV" in body
    assert "TEMPO: 300.0" in body


def test_v1_embed_decode_still_works(client, tmp_path):
    if not SAMPLE.is_file():
        pytest.skip("sample video missing")
    with SAMPLE.open("rb") as fh:
        res = client.post(
            "/embed",
            data={"message": "v1 still works", "video": (fh, "Panada Talking.mp4")},
            content_type="multipart/form-data",
        )
    assert res.status_code == 200
    out = tmp_path / "v1.mp4"
    out.write_bytes(res.data)
    with out.open("rb") as fh:
        dec = client.post(
            "/decode",
            data={"video": (fh, "v1.mp4")},
            content_type="multipart/form-data",
        )
    assert dec.status_code == 200
    assert "v1 still works" in dec.get_data(as_text=True)
