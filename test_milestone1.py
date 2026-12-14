from __future__ import annotations

import msvcrt
import time

import numpy as np

from assistant.audio_io import CHUNK_MS, SAMPLE_RATE, MicrophoneSource, SpeakerSink, record
from assistant.voice_dsp import INTERRUPTION_TEXT, apply_radio, load_interruption_clip

RECORD_SECONDS = 3.0

MENU = f"""
  [n]  fire the cached "{INTERRUPTION_TEXT}"
  [r]  record {RECORD_SECONDS:.0f}s from the mic, play it back through the 1920s radio
  [o]  replay the last recording without the filter
  [s]  stop playback
  [q]  quit
"""


def wait_key() -> str:
    return msvcrt.getwch().lower()


def countdown() -> None:
    for n in (3, 2, 1):
        print(f"  {n}...", end="", flush=True)
        time.sleep(0.6)
    print("  speak!")


def main() -> None:
    print(f"Audio: {SAMPLE_RATE} Hz mono float32, {CHUNK_MS} ms chunks")
    print("Loading interruption clip (first run synthesizes it, later runs read it from disk)...")
    start = time.perf_counter()
    clip = load_interruption_clip()
    print(f"  ready in {(time.perf_counter() - start) * 1000:.0f} ms, {len(clip) / SAMPLE_RATE:.2f} s long")

    speaker = SpeakerSink()
    last_recording: np.ndarray | None = None
    print(MENU)

    while True:
        key = wait_key()
        if key == "n":
            start = time.perf_counter()
            speaker.play(clip)
            print(f"  Na-na-naaa! (playback started {(time.perf_counter() - start) * 1000:.1f} ms after keypress)")
        elif key == "r":
            speaker.stop()
            countdown()
            with MicrophoneSource() as mic:
                last_recording = record(mic, RECORD_SECONDS)
            peak = float(np.max(np.abs(last_recording)))
            print(f"  captured {len(last_recording)} samples, peak level {peak:.2f}, overflows {mic.overflows}")
            if peak < 0.01:
                print("  (that was very quiet: check the mic is not muted in Windows Sound settings)")
            start = time.perf_counter()
            radio = apply_radio(last_recording)
            print(f"  DSP took {(time.perf_counter() - start) * 1000:.0f} ms, playing...")
            speaker.play(radio)
        elif key == "o":
            if last_recording is None:
                print("  nothing recorded yet, press [r] first")
            else:
                speaker.play(last_recording)
                print("  playing raw recording")
        elif key == "s":
            speaker.stop()
        elif key in ("q", "\x1b"):
            speaker.stop()
            print("Bye!")
            return


if __name__ == "__main__":
    main()
