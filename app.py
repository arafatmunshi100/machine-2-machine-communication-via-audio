"""Tiny Flask harness around engine.py. Encoder and decoder live in engine.py."""

from __future__ import annotations

import io
import os
import shutil
import tempfile
from pathlib import Path

from flask import Flask, render_template, request, send_file

import engine

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024
ALLOWED = {".mp4", ".m4v", ".mov"}


def _save_upload(storage, dest: Path) -> None:
    storage.save(str(dest))
    if dest.stat().st_size == 0:
        raise engine.StegoError("uploaded file is empty")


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
    tmpdir = tempfile.mkdtemp(prefix="stego-web-")
    try:
        src = Path(tmpdir) / f"in{ext}"
        dst = Path(tmpdir) / "stego.mp4"
        _save_upload(upload, src)
        engine.embed(str(src), message, str(dst))
        data = dst.read_bytes()
    except engine.StegoError as exc:
        return render_template("index.html", result=None, error=str(exc).upper()), 400
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    return send_file(
        io.BytesIO(data),
        as_attachment=True,
        download_name="stego.mp4",
        mimetype="video/mp4",
    )


@app.post("/decode")
def decode_route():
    upload = request.files.get("video")
    if upload is None or not upload.filename:
        return render_template("index.html", result=None, error="NO VIDEO FILE"), 400
    tmpdir = tempfile.mkdtemp(prefix="stego-web-")
    try:
        src = Path(tmpdir) / ("in" + (Path(upload.filename).suffix or ".mp4"))
        _save_upload(upload, src)
        text = engine.decode(str(src))
    except engine.StegoError as exc:
        return render_template("index.html", result=None, error=str(exc).upper()), 400
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    return render_template("index.html", result=text, error=None)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=True)
