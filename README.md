# Machine 2 Machine communication via audio

Put a short text message into audio. Send the file. Read the message back.

This repo has two engines:

- **v1** hides bits in Pulse-Code Modulation (PCM) Least Significant Bit (LSB). It works for a local round-trip. Re-encoding wipes the bits.
- **v2** hides bits in algebra and frequency math. The message can survive Advanced Audio Coding (AAC) 128k and MP3 128k.

Anyone who clones the repo can run the same local page and test both versions.

## Glossary

- **Least Significant Bit (LSB):** the lowest bit of each audio sample. Changing it is almost silent, but compression rewrites those bits.
- **Pulse-Code Modulation (PCM):** raw uncompressed audio samples, usually 16-bit integers in a WAV file.
- **Short-Time Fourier Transform (STFT):** a way to turn a waveform into frequency-strength numbers over short time windows.
- **Signal-to-Noise Ratio (SNR):** how loud the original sound is compared with the change made to hide the message. Higher SNR means less audible change.
- **Advanced Audio Coding (AAC):** a common lossy audio codec used in `.m4a` files and many video uploads.

## Screenshots

v1 test page (blue background, white text, on purpose):

![v1 test page](screenshots/page.png)

v1 reading a message back:

![v1 decoder result](screenshots/decode.png)

v2 local test page, with Option 1 music controls and Option 2 capacity inspection:

![v2 test page](screenshots/v2_page.png)

Option 1 result after creating a custom synth track and decoding it:

![v2 synth result](screenshots/v2_synth_ui.png)

v2 proof graphics from a real encode / compress / decode run:

![v2 proof graphics](screenshots/v2_proof.png)

v1 vs v2 comparison page:

![v1 vs v2 compare](screenshots/v2_compare.png)

Sample clip used while testing:

![sample video frame](screenshots/sample.png)

Sample file: [`assets/Panada Talking.mp4`](assets/Panada%20Talking.mp4)

## Run

```
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000

1. **V1 Least Significant Bit (LSB)** — upload an MP4, type any message, download the new MP4, then read it back
2. **V2 MATH**
   - **Option 1 — Create Audio (Algebraic Curve Synth):** shape the generated track, type a secret message, play / download / decode it, and view the live curve-delta graphic
   - **Option 2 — Existing Audio or Video (Short-Time Fourier Transform — STFT):** use the built-in sample or upload a file. The page inspects duration and shows the exact maximum message capacity, with a live character counter
3. **COMPARE** — side-by-side table plus the compression survival test

Engine files: `engine.py` (v1) and `engine_v2.py` (v2). The HTML pages are only a harness.

## v1 — Pulse-Code Modulation (PCM) Least Significant Bit (LSB)

v1 writes the message into the least significant bit of each 16-bit sample, then wraps the audio back into MP4.

- High capacity (this harness caps messages at 256 bytes)
- Signal-to-Noise Ratio (SNR) around 112 dB, so the change is essentially inaudible
- YouTube, WhatsApp, Advanced Audio Coding (AAC), and MP3 wipe the bits

## v2 — Audio-to-Math Steganography

v2 has two working modes.

### Option 1 — Algebraic Curve Synth

Builds a melody and bassline from explicit curves:

```
y(v) = M + 2.2 * exp(-d * v)
```

The local page lets you choose a melody preset or edit the note pattern, set tempo / notes per minute, shift octave or key, toggle the bassline, and set the base decay steepness.

Each bit nudges the decay rate around that base value:

- bit 0: `d = base - 0.8`
- bit 1: `d = base + 0.8`
- default clean reference: `d = 18.0`

The packet is `sync (0xAC) + length + payload + CRC-8`. The decoder bandpass-filters the melody, fits `ln(E(v)) = c - d*v`, and recovers the bits from WAV, Advanced Audio Coding (AAC) 128k, or MP3 128k.

### Option 2 — Short-Time Fourier Transform (STFT) Frequency-Band Math

Works on real uploaded audio or video, including the sample clip. The encoder converts audio to a Short-Time Fourier Transform (STFT) and hides bits in paired mid-frequency log-energy ratios:

- `R < 0` → bit 0
- `R >= 0` → bit 1

The packet is `sync (0xA55A) + length + payload + CRC-8`. The decoder searches a small sample offset so Advanced Audio Coding (AAC) / MP3 priming delay does not break the read.

As soon as you pick the sample or upload a file, the page calls `/v2/inspect` and shows duration, total bits, header bits, and the maximum message size in bytes and characters.

The 6 second sample video only holds a few characters in this mode. Longer clips hold more.

## v1 vs v2

| | v1 Least Significant Bit (LSB) | v2 Algebraic Curve Synth | v2 Short-Time Fourier Transform (STFT) |
|---|---|---|---|
| How bits are hidden | Least Significant Bit of each Pulse-Code Modulation (PCM) sample | Decay rate `d` of `y(v)` | Paired mid-band log-energy ratio `R` |
| Carrier | Any MP4 audio track | Generated synth melody + bass | Real uploaded or sample audio / video |
| Capacity | High (256 byte cap here) | About 9 bits/sec at default tempo | About 12 bits/sec |
| Signal-to-Noise Ratio (SNR) | About 112 dB | About 29 dB | About 17–22 dB on real clips |
| Uncompressed WAV | Survives | Survives | Survives |
| Advanced Audio Coding (AAC) 128k / MP3 128k | Wiped to about 50% random bits | Survives | Survives |

On the v2 page, **TEST COMPRESSION SURVIVAL** encodes the same short message with v1 and both v2 modes, re-encodes each file, and draws the three proof graphics from that run.

## Known flaws and tradeoffs (v2)

- Payload capacity is much lower than Least Significant Bit (LSB): about 9–12 bits per second
- Signal-to-Noise Ratio (SNR) is lower: about 17–29 dB versus about 112 dB for Least Significant Bit (LSB). Quality is traded for robustness
- The 6 second sample video only holds a few characters in Short-Time Fourier Transform (STFT) mode
- Extreme low-bitrate voice codecs (for example 24 kbps Opus) can wipe the math
- Speed or pitch changes, and speaker-to-mic room echo, need stronger error correction and chirp sync
- Option 1 is a generated synth clip, not a hidden layer on top of an existing song

## What is broken / later (v1)

- YouTube, WhatsApp, and most re-encodes wipe the message
- Message cap is 256 bytes
- Method is Least Significant Bit (LSB) only
- Page is ugly. Fine for now.

## Tests

```
pytest
```
