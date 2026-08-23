# audio-stego

Hide an arbitrary text message in the **audio track of an MP4**, then read that same unknown text back when the processed MP4 is uploaded again.

The engine is one file: [`engine.py`](engine.py). The HTML page is only a test harness.

## How it works

1. **Unwrap.** FFmpeg decodes the MP4 audio into 16-bit PCM samples. FFmpeg does **not** hide the message; it only turns compressed audio into numbers.
2. **Hide (LSB).** Each payload bit is written into the least-significant bit of a PCM sample. The other 15 bits stay the same, so the track still sounds like the original.
3. **Wrap.** The picture stream is copied (`-c:v copy`). The audio is stored as **ALAC (Apple Lossless)** inside `.mp4` so those exact samples — LSBs included — survive. AAC/MP3 would destroy them.

Decode is the reverse: unwrap → read LSBs → parse a short length header → return **whatever UTF-8 text was embedded**. The decoder does not know the message in advance.

Framing (not a secret phrase):

| Field   | Size    | Why |
|---------|---------|-----|
| `STEG`  | 4 bytes | tell a clean MP4 from a marked one |
| length  | 2 bytes | how many UTF-8 bytes follow |
| message | N bytes | the user string |
| crc32   | 4 bytes | reject corruption instead of printing junk |

Max message size in v1: **256 bytes**.

## Run

```
cd D:\Code\audio-stego
pip install -r requirements.txt
python -m pytest
python app.py
```

Open http://127.0.0.1:5000

- **ENCODER:** pick an MP4, type any sentence, download `stego.mp4`
- **DECODER:** upload that downloaded file, read the sentence back

The page is hyperlink-blue on white text, on purpose. Sharp and blocky.

## What will wipe the message

- Re-encoding audio as AAC/MP3 (YouTube, WhatsApp, most “export MP4” tools)
- Playing the file in a browser and saving a transcode

Round-trip that works: **this app’s output file, uploaded back into this app.** VLC can play the output. HTML5 `<video>` often cannot play ALAC; the page downloads instead of playing.

## Layout

```
engine.py      embed() / decode() — LSB + framing + ffmpeg unwrap/wrap
app.py         Flask: GET /  POST /embed  POST /decode
templates/     one HTML page
tests/         unknown-message round-trips, no hardcoded production phrase
```

## Later methods (not in v1)

LSB is the v1 engine. Same `embed` / `decode` surface could later grow:

- echo hiding
- phase coding
- spread-spectrum
- psychoacoustic masking
