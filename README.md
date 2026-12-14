# Static-smart-assistant

A desktop voice assistant in Python with a 1920s AM-radio voice persona, designed to later drive an ESP32-C3 robot over WebSockets.

## Milestone 1: audio I/O + radio voice DSP

- `assistant/audio_io.py`: 16 kHz mono float32 mic capture in 20 ms chunks, speaker playback, swappable source/sink interfaces
- `assistant/voice_dsp.py`: edge-tts synthesis, Butterworth bandpass + tube saturation + tremolo + static + tuning sweep, cached clips
- `test_milestone1.py`: interactive test (instant interruption clip, record-and-radio playback)
- `docs/milestone1_explained.md`: how and why everything works

## Setup (Windows, Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe test_milestone1.py
```

The first run needs internet (edge-tts uses Microsoft's online voice service). After that the interruption clip is cached in `cache/`.

## License

This project is licensed under the [MIT License](LICENSE).
