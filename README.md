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

v2 hub page:

![v2 hub](screenshots/v2_page.png)

## Proof charts

The Algebraic Curve Synth hides each bit by nudging the decay of `y(v) = M + 2.2 · e^(-d·v)`. Bit 0 uses a slightly slower decay and bit 1 uses a slightly faster decay; the zoomed inset shows that small math gap.

![Algebraic Curve Synth geometry: bit 0 versus bit 1](screenshots/v2_algebra_curve.png)

After Advanced Audio Coding (AAC) 128k, the Short-Time Fourier Transform (STFT) decoder still reads the hidden `0 1 0 1` pattern from the mid-band log-energy ratio. Bars below the dashed line are bit 0; bars on or above the line are bit 1.

![Short-Time Fourier Transform extracts 0 1 0 1 after AAC 128k](screenshots/v2_stft_bits.png)

On uncompressed WAV, v1 and both v2 modes recover every bit. After AAC 128k or MP3 128k, v1 Least Significant Bit (LSB) falls toward a random guess, while v2 Algebraic Curve Synth and v2 STFT stay at 100%.

![v1 Least Significant Bit wiped by compression while v2 survives](screenshots/v1_vs_v2_compression.png)

Sample clip used while testing:

![sample video frame](screenshots/sample.png)

Sample file: [`assets/Panada Talking.mp4`](assets/Panada%20Talking.mp4)

## Run

```
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000

1. **V1 (LSB)** at `/` — upload an MP4, type any message, download the new MP4, then read it back
2. **V2: ALGEBRA SYNTH** at `/v2/synth` — shape the generated track, type a secret message, play / download / decode it, and view the live curve-delta graphic
3. **V2: STFT REAL AUDIO** at `/v2/stft` — use the built-in sample or upload a file. The page inspects duration and shows the exact maximum message capacity, with a live character counter
4. **COMPARE & FLAWS** at `/compare` — compression survival test, v1 vs v2 table, and known tradeoffs

`/v2` is a short chooser that links to the two v2 tools.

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

On `/compare`, **TEST COMPRESSION SURVIVAL** encodes the same short message with v1 and both v2 modes, re-encodes each file, and draws the survival bar chart from that run.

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
