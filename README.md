# Machine 2 Machine communication via audio

Put a short text message into a video's audio. Send the video. Read the message back from the same file.

This is v1. It works for a local round-trip. It has flaws. That is the point — this repo is the base to build on.

## Screenshots

The test page (blue background, white text, on purpose):

![test page](screenshots/page.png)

Reading a message back:

![decoder result](screenshots/decode.png)

Sample clip used while testing:

![sample video frame](screenshots/sample.png)

Sample file: [`assets/Panada Talking.mp4`](assets/Panada%20Talking.mp4)

## Run

```
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000

1. **Encoder** — upload an MP4, type any message, download the new MP4
2. **Decoder** — upload that downloaded MP4, read the message

Engine is one file: `engine.py`. The HTML page is only a harness.

## What is broken / later

- YouTube, WhatsApp, and most re-encodes wipe the message
- Message cap is 256 bytes
- Method is LSB only. Later: echo hiding, phase coding, spread-spectrum, psychoacoustic masking
- Page is ugly. Fine for now.
