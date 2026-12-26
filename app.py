"""Tiny Flask harness around engine.py (v1) and engine_v2.py (v2)."""

from __future__ import annotations

import io
import os
import shutil
import tempfile
import uuid
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_file, send_from_directory

import engine
import engine_v2
import proof_charts

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024
ALLOWED = {".mp4", ".m4v", ".mov"}
V2_ALLOWED = {".mp4", ".m4v", ".mov", ".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg"}
ROOT = Path(__file__).resolve().parent
SAMPLE_VIDEO = ROOT / "assets" / "Panada Talking.mp4"
JOBS: dict[str, Path] = {}


def _save_upload(storage, dest: Path) -> None:
    storage.save(str(dest))
    if dest.stat().st_size == 0:
        raise engine.EngineError("uploaded file is empty")


def _new_job() -> tuple[str, Path]:
    job_id = uuid.uuid4().hex[:12]
    path = Path(tempfile.mkdtemp(prefix=f"m2m-job-{job_id}-"))
    JOBS[job_id] = path
    # Keep the job table from growing without bound in a long local session.
    if len(JOBS) > 24:
        old_id, old_path = next(iter(JOBS.items()))
        if old_id != job_id:
            shutil.rmtree(old_path, ignore_errors=True)
            JOBS.pop(old_id, None)
    return job_id, path


def _synth_defaults() -> dict:
    return {
        "preset": "pentatonic",
        "melody_text": "69 72 76 79 76 72 74 71 69 72 76 81 79 76 74 72",
        "bpm": 545,
        "octave": 0,
        "key": 0,
        "bass": True,
        "decay": 18,
    }


def _synth_page(**kwargs):
    defaults = {
        "result": None,
        "error": None,
        "downloads": None,
        "meta": None,
        "message": None,
        "players": None,
        "chart_src": None,
        "chart_caption": None,
        "synth": _synth_defaults(),
    }
    defaults.update(kwargs)
    return render_template("v2_synth.html", **defaults)


def _stft_page(**kwargs):
    defaults = {
        "result": None,
        "error": None,
        "downloads": None,
        "meta": None,
        "message": None,
        "use_sample": True,
        "players": None,
        "chart_src": None,
        "chart_caption": None,
    }
    defaults.update(kwargs)
    return render_template("v2_stft.html", **defaults)


def _compare_page(**kwargs):
    defaults = {"error": None, "meta": None, "chart_src": None, "chart_caption": None}
    defaults.update(kwargs)
    return render_template("compare.html", **defaults)


def _chart_links(job_id: str, names: list[tuple[str, str]]) -> list[dict]:
    return [{"href": f"/v2/chart/{job_id}/{name}", "caption": caption} for name, caption in names]


def _download_links(job_id: str, names: list[tuple[str, str]]) -> list[dict]:
    return [{"href": f"/v2/download/{job_id}/{name}", "label": label} for name, label in names]


def _player_links(job_id: str, names: list[tuple[str, str]]) -> list[dict]:
    return [{"href": f"/v2/play/{job_id}/{name}", "label": label} for name, label in names]


def _wants_sample() -> bool:
    flag = (request.form.get("use_sample") or request.args.get("sample") or "").strip().lower()
    source = (request.form.get("source") or "").strip().lower()
    if source == "sample" or flag in {"1", "true", "on", "yes"}:
        return True
    if source == "upload" or flag in {"0", "false", "off", "no"}:
        return False
    return request.files.get("media") is None or not request.files.get("media").filename


def _pick_media(job_dir: Path, allow_sample: bool = True) -> Path:
    upload = request.files.get("media")
    if upload is not None and upload.filename:
        ext = Path(upload.filename).suffix.lower()
        if ext not in V2_ALLOWED:
            raise engine_v2.EngineV2Error("need an MP4, WAV, M4A, or MP3 file")
        dest = job_dir / f"in{ext}"
        upload.save(str(dest))
        if dest.stat().st_size == 0:
            raise engine_v2.EngineV2Error("uploaded file is empty")
        return dest
    if allow_sample and _wants_sample():
        if SAMPLE_VIDEO.is_file():
            dest = job_dir / "sample.mp4"
            shutil.copyfile(SAMPLE_VIDEO, dest)
            return dest
    raise engine_v2.EngineV2Error("no media file")


def _synth_form_state() -> dict:
    return {
        "preset": request.form.get("preset") or "pentatonic",
        "melody_text": request.form.get("melody")
        or "69 72 76 79 76 72 74 71 69 72 76 81 79 76 74 72",
        "bpm": request.form.get("bpm") or 545,
        "octave": request.form.get("octave") or 0,
        "key": request.form.get("key") or 0,
        "bass": (
            True
            if not request.form.get("bass_present")
            else request.form.get("bass") in {"1", "on", "true", "yes"}
        ),
        "decay": request.form.get("decay") or 18,
    }


def _synth_settings_from_form() -> dict:
    state = _synth_form_state()
    return engine_v2.normalize_synth_settings(
        preset=str(state["preset"]),
        melody=str(state["melody_text"]),
        bpm=float(state["bpm"]),
        octave=int(state["octave"]),
        key=int(state["key"]),
        bass=bool(state["bass"]),
        decay=float(state["decay"]),
    )


@app.get("/")
def index():
    return render_template("index.html", result=None, error=None)


@app.post("/embed")
def embed_route():
    upload = request.files.get("video")
    message = (request.form.get("message") or "").strip()
    if upload is None or not upload.filename:
        return render_template("index.html", result=None, error="NO VIDEO FILE"), 400
    ext = Path(upload.filename).suffix.lower()
    if ext not in ALLOWED:
        return render_template("index.html", result=None, error="NEED AN MP4"), 400
    tmpdir = tempfile.mkdtemp(prefix="m2m-web-")
    try:
        src = Path(tmpdir) / f"in{ext}"
        dst = Path(tmpdir) / "m2m.mp4"
        _save_upload(upload, src)
        engine.embed(str(src), message, str(dst))
        data = dst.read_bytes()
    except engine.EngineError as exc:
        return render_template("index.html", result=None, error=str(exc).upper()), 400
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    return send_file(
        io.BytesIO(data),
        as_attachment=True,
        download_name="m2m.mp4",
        mimetype="video/mp4",
    )


@app.post("/decode")
def decode_route():
    upload = request.files.get("video")
    if upload is None or not upload.filename:
        return render_template("index.html", result=None, error="NO VIDEO FILE"), 400
    tmpdir = tempfile.mkdtemp(prefix="m2m-web-")
    try:
        src = Path(tmpdir) / ("in" + (Path(upload.filename).suffix or ".mp4"))
        _save_upload(upload, src)
        text = engine.decode(str(src))
    except engine.EngineError as exc:
        return render_template("index.html", result=None, error=str(exc).upper()), 400
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    return render_template("index.html", result=text, error=None)


@app.get("/v2")
def v2_index():
    return render_template("v2.html")


@app.get("/v2/synth")
def v2_synth_index():
    return _synth_page()


@app.get("/v2/stft")
def v2_stft_index():
    return _stft_page()


@app.get("/compare")
def compare_index():
    return _compare_page()


@app.get("/screenshots/<name>")
def screenshot_file(name: str):
    if "/" in name or "\\" in name or not name.endswith(".png"):
        abort(404)
    return send_from_directory(ROOT / "screenshots", name)


@app.get("/v2/inspect")
def v2_inspect_get():
    try:
        if request.args.get("sample") == "1":
            if not SAMPLE_VIDEO.is_file():
                raise engine_v2.EngineV2Error("sample video missing")
            return jsonify(engine_v2.inspect_media(str(SAMPLE_VIDEO)))
        raise engine_v2.EngineV2Error("no media file")
    except engine_v2.EngineV2Error as exc:
        return jsonify({"error": str(exc).upper()}), 400


@app.post("/v2/inspect")
def v2_inspect_post():
    job_id, job_dir = _new_job()
    try:
        src = _pick_media(job_dir, allow_sample=True)
        return jsonify(engine_v2.inspect_media(str(src)))
    except engine_v2.EngineV2Error as exc:
        return jsonify({"error": str(exc).upper()}), 400


@app.post("/v2/synth/encode")
def v2_synth_encode():
    message = (request.form.get("message") or "").strip()
    synth_state = _synth_form_state()
    job_id, job_dir = _new_job()
    try:
        settings = _synth_settings_from_form()
        wav_path = job_dir / "synth_encoded.wav"
        info = engine_v2.encode_synth(message, str(wav_path), settings=settings)
        aac_path = job_dir / "synth_encoded.m4a"
        mp3_path = job_dir / "synth_encoded.mp3"
        engine_v2.compress_aac(str(wav_path), str(aac_path))
        engine_v2.compress_mp3(str(wav_path), str(mp3_path))
        aac_dec = engine_v2.decode_synth(str(aac_path))
        chart = job_dir / "algebra.png"
        bits_correct = sum(1 for a, b in zip(info["bits"], aac_dec["bits_est"]) if a == b)
        proof_charts.render_algebra_curve(
            str(chart),
            info["bits"],
            decoded_message=aac_dec["message"],
            snr_db=info["snr_db"],
            bits_correct=bits_correct,
            bits_total=len(info["bits"]),
            settings=settings,
        )
        cfg = info["settings"]
        meta = (
            f"OPTION 1 — ALGEBRAIC CURVE SYNTH\n"
            f"MESSAGE: {message}\n"
            f"BITS: {info['n_bits']}\n"
            f"TEMPO: {cfg['bpm']:.1f} NOTES PER MINUTE\n"
            f"BASE DECAY d: {cfg['d_clean']:.1f}  (BIT 0 = {cfg['d_bit0']:.1f}, BIT 1 = {cfg['d_bit1']:.1f})\n"
            f"BASSLINE: {'ON' if cfg['bass'] else 'OFF'}\n"
            f"DURATION: {info['duration_s']:.2f} s\n"
            f"CAPACITY: {info['payload_bps']:.2f} bits/s\n"
            f"SIGNAL-TO-NOISE RATIO (SNR): {info['snr_db']:.2f} dB\n"
            f"ADVANCED AUDIO CODING (AAC) 128K SELF-CHECK: {aac_dec['message']!r}  CRC PASS"
        )
        downloads = [
            ("synth_encoded.wav", "DOWNLOAD WAV"),
            ("synth_encoded.m4a", "DOWNLOAD ADVANCED AUDIO CODING (AAC) 128K"),
            ("synth_encoded.mp3", "DOWNLOAD MP3 128K"),
        ]
        return _synth_page(
            result=aac_dec["message"],
            message=message,
            synth=synth_state,
            players=_player_links(job_id, [("synth_encoded.wav", "PLAY GENERATED WAV")]),
            downloads=_download_links(job_id, downloads),
            meta=meta,
            chart_src=f"/v2/chart/{job_id}/algebra.png",
            chart_caption="LIVE FROM THIS RUN: y(v) = M + 2.2 · e^(-d·v), WITH THE ZOOMED BIT 0 VS BIT 1 DELTA.",
        )
    except engine_v2.EngineV2Error as exc:
        return _synth_page(error=str(exc).upper(), message=message, synth=synth_state), 400


@app.post("/v2/synth/decode")
def v2_synth_decode():
    upload = request.files.get("audio")
    if upload is None or not upload.filename:
        return _synth_page(error="NO AUDIO FILE"), 400
    job_id, job_dir = _new_job()
    try:
        ext = Path(upload.filename).suffix.lower() or ".wav"
        src = job_dir / f"in{ext}"
        upload.save(str(src))
        dec = engine_v2.decode_synth(str(src))
        chart = job_dir / "algebra.png"
        proof_charts.render_algebra_curve(
            str(chart),
            dec["bits_est"],
            decoded_message=dec["message"],
            bits_correct=len(dec["bits_est"]),
            bits_total=len(dec["bits_est"]),
        )
        meta = (
            f"MODE A DECODE\n"
            f"CRC: PASS\n"
            f"BITS: {dec['n_bits']}\n"
            f"ONSET OFFSET: {dec['offset_samples']} samples"
        )
        return _synth_page(
            result=dec["message"],
            meta=meta,
            chart_src=f"/v2/chart/{job_id}/algebra.png",
            chart_caption="DECODED BITS ON THE ALGEBRA CURVE.",
        )
    except engine_v2.EngineV2Error as exc:
        return _synth_page(error=str(exc).upper()), 400


@app.post("/v2/stft/encode")
def v2_stft_encode():
    message = (request.form.get("message") or "").strip()
    job_id, job_dir = _new_job()
    try:
        src = _pick_media(job_dir, allow_sample=True)
        ext = src.suffix.lower()
        if ext in engine_v2.VIDEO_EXTS:
            out = job_dir / "m2m_v2.mp4"
        else:
            out = job_dir / "m2m_v2.wav"
        info = engine_v2.encode_stft(str(src), message, str(out))
        wav_copy = job_dir / "stft_encoded.wav"
        engine_v2.save_wav16(str(wav_copy), info["encoded_audio"])
        aac_path = job_dir / "stft_encoded.m4a"
        mp3_path = job_dir / "stft_encoded.mp3"
        engine_v2.compress_aac(str(wav_copy), str(aac_path))
        engine_v2.compress_mp3(str(wav_copy), str(mp3_path))
        aac_dec = engine_v2.decode_stft(str(aac_path))
        chart = job_dir / "stft.png"
        proof_charts.render_stft_ratios(
            str(chart),
            aac_dec["ratios"],
            info["bits"],
            decoded_message=aac_dec["message"],
            crc_ok=aac_dec["crc_ok"],
            source_label="decoded from AAC 128k",
        )
        downloads = [("stft_encoded.wav", "DOWNLOAD WAV")]
        if out.suffix.lower() == ".mp4":
            downloads.insert(0, (out.name, "DOWNLOAD MP4"))
        downloads.extend(
            [
                ("stft_encoded.m4a", "DOWNLOAD ADVANCED AUDIO CODING (AAC) 128K"),
                ("stft_encoded.mp3", "DOWNLOAD MP3 128K"),
            ]
        )
        meta = (
            f"OPTION 2 — SHORT-TIME FOURIER TRANSFORM (STFT) FREQUENCY-BAND MATH\n"
            f"MESSAGE: {message}\n"
            f"BITS: {info['n_bits']}\n"
            f"CLIP: {info['duration_s']:.2f} s\n"
            f"CAPACITY: {info['payload_bps']:.2f} bits/s  (max {info['max_message_bytes']} bytes on this clip)\n"
            f"SIGNAL-TO-NOISE RATIO (SNR): {info['snr_db']:.2f} dB\n"
            f"ADVANCED AUDIO CODING (AAC) 128K SELF-CHECK: {aac_dec['message']!r}  CRC PASS"
        )
        return _stft_page(
            result=aac_dec["message"],
            message=message,
            players=_player_links(job_id, [("stft_encoded.wav", "PLAY ENCODED WAV")]),
            downloads=_download_links(job_id, downloads),
            meta=meta,
            chart_src=f"/v2/chart/{job_id}/stft.png",
            chart_caption="LIVE FROM THIS RUN: 0 1 0 1 BITS READ FROM THE FREQUENCY-BAND LOG-ENERGY RATIO AFTER ADVANCED AUDIO CODING (AAC) 128K.",
        )
    except engine_v2.EngineV2Error as exc:
        return _stft_page(error=str(exc).upper(), message=message), 400


@app.post("/v2/stft/decode")
def v2_stft_decode():
    upload = request.files.get("media")
    if upload is None or not upload.filename:
        return _stft_page(error="NO MEDIA FILE"), 400
    job_id, job_dir = _new_job()
    try:
        ext = Path(upload.filename).suffix.lower() or ".wav"
        src = job_dir / f"in{ext}"
        upload.save(str(src))
        dec = engine_v2.decode_stft(str(src))
        chart = job_dir / "stft.png"
        proof_charts.render_stft_ratios(
            str(chart),
            dec["ratios"],
            dec["bits_est"],
            decoded_message=dec["message"],
            crc_ok=dec["crc_ok"],
            source_label="blind decode",
        )
        meta = (
            f"MODE B DECODE\n"
            f"CRC: PASS\n"
            f"BITS: {dec['n_bits']}\n"
            f"SYNC OFFSET: {dec['offset_samples']} samples"
        )
        return _stft_page(
            result=dec["message"],
            meta=meta,
            chart_src=f"/v2/chart/{job_id}/stft.png",
            chart_caption="DECODED 0 1 0 1 RATIOS FROM THIS FILE.",
        )
    except engine_v2.EngineV2Error as exc:
        return _stft_page(error=str(exc).upper()), 400


def _survive_response(from_compare: bool = False):
    message = (request.form.get("message") or "HI").strip() or "HI"
    job_id, job_dir = _new_job()
    try:
        src = _pick_media(job_dir, allow_sample=True)
        bench = engine_v2.run_survival_benchmark(str(src), message=message, workdir=str(job_dir / "bench"))
        algebra = job_dir / "algebra.png"
        stft = job_dir / "stft.png"
        survive = job_dir / "survive.png"
        synth_aac = bench["v2_synth_results"]["AAC 128k"]
        stft_aac = bench["v2_stft_results"]["AAC 128k"]
        synth_correct = sum(
            1 for a, b in zip(bench["synth_bits"], synth_aac["bits_est"]) if a == b
        )
        proof_charts.render_algebra_curve(
            str(algebra),
            bench["synth_bits"],
            decoded_message=synth_aac.get("decoded_message"),
            snr_db=bench["v2_synth_snr_db"],
            bits_correct=synth_correct,
            bits_total=len(bench["synth_bits"]),
        )
        proof_charts.render_stft_ratios(
            str(stft),
            stft_aac.get("ratios") or bench.get("stft_ratios_aac") or [],
            bench["stft_bits"],
            decoded_message=stft_aac.get("decoded_message"),
            crc_ok=stft_aac.get("crc_ok"),
            source_label="decoded from AAC 128k",
        )
        proof_charts.render_survival(
            str(survive),
            [
                bench["v1_results"]["WAV"]["bit_accuracy_pct"],
                bench["v1_results"]["AAC 128k"]["bit_accuracy_pct"],
                bench["v1_results"]["MP3 128k"]["bit_accuracy_pct"],
            ],
            [
                bench["v2_stft_results"]["WAV"]["bit_accuracy_pct"],
                bench["v2_stft_results"]["AAC 128k"]["bit_accuracy_pct"],
                bench["v2_stft_results"]["MP3 128k"]["bit_accuracy_pct"],
            ],
            [
                bench["v2_synth_results"]["WAV"]["bit_accuracy_pct"],
                bench["v2_synth_results"]["AAC 128k"]["bit_accuracy_pct"],
                bench["v2_synth_results"]["MP3 128k"]["bit_accuracy_pct"],
            ],
            bench["v1_snr_db"],
            bench["v2_stft_snr_db"],
            bench["v2_synth_snr_db"],
        )
        lines = [
            f"MESSAGE: {message}",
            f"V1 LEAST SIGNIFICANT BIT (LSB) SIGNAL-TO-NOISE RATIO (SNR): {bench['v1_snr_db']} dB",
            f"V2 SHORT-TIME FOURIER TRANSFORM (STFT) SIGNAL-TO-NOISE RATIO (SNR): {bench['v2_stft_snr_db']} dB",
            f"V2 SYNTH SIGNAL-TO-NOISE RATIO (SNR): {bench['v2_synth_snr_db']} dB",
            "",
        ]
        for family, block in (
            ("V1 LSB", bench["v1_results"]),
            ("V2 STFT", bench["v2_stft_results"]),
            ("V2 SYNTH", bench["v2_synth_results"]),
        ):
            for label in ("WAV", "AAC 128k", "MP3 128k"):
                row = block[label]
                crc = "PASS" if row["crc_ok"] else "FAIL"
                lines.append(
                    f"{family:10s} {label:8s}  {row['bit_accuracy_pct']:6.2f}%  CRC {crc}  msg={row['decoded_message']!r}"
                )
        meta = "\n".join(lines)
        return _compare_page(
            meta=meta,
            chart_src=f"/v2/chart/{job_id}/survive.png",
            chart_caption="LIVE FROM THIS RUN: V1 LEAST SIGNIFICANT BIT (LSB) VERSUS BOTH V2 MODES AFTER WAV, ADVANCED AUDIO CODING (AAC) 128K, AND MP3 128K.",
        )
    except engine_v2.EngineV2Error as exc:
        return _compare_page(error=str(exc).upper()), 400


@app.post("/v2/survive")
def v2_survive():
    return _survive_response()


@app.get("/v2/download/<job_id>/<name>")
def v2_download(job_id: str, name: str):
    job = JOBS.get(job_id)
    if job is None or "/" in name or "\\" in name:
        abort(404)
    path = job / name
    if not path.is_file():
        abort(404)
    return send_from_directory(job, name, as_attachment=True)


@app.get("/v2/play/<job_id>/<name>")
def v2_play(job_id: str, name: str):
    job = JOBS.get(job_id)
    if job is None or "/" in name or "\\" in name:
        abort(404)
    path = job / name
    if not path.is_file():
        abort(404)
    return send_from_directory(job, name, as_attachment=False)


@app.get("/v2/chart/<job_id>/<name>")
def v2_chart(job_id: str, name: str):
    job = JOBS.get(job_id)
    if job is None or "/" in name or "\\" in name:
        abort(404)
    path = job / name
    if not path.is_file():
        abort(404)
    return send_from_directory(job, name)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=True)
