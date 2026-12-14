# Milestone 1, explained

This guide walks through every piece of Milestone 1: what each file does, why it's built the way it is, and the math underneath. Read it with the code open next to it.

```
proj/
├── assistant/
│   ├── __init__.py
│   ├── audio_io.py       mic in, speaker out, chunk format
│   └── voice_dsp.py      text-to-speech, 1920s radio filter, clip cache
├── cache/                generated .wav files (git-ignored, rebuilt on demand)
├── docs/
│   └── milestone1_explained.md
├── requirements.txt
└── test_milestone1.py    interactive CLI test
```

Run it:

```powershell
.\.venv\Scripts\python.exe test_milestone1.py
```

---

## 1. The big picture

A voice assistant is a pipeline of stages that pass audio and text along:

```
AudioSource ──chunks──▶ [later: wake word → speech-to-text → brain → reply text]
                                                                    │
AudioSink ◀──samples── apply_radio ◀── synthesize ◀─────────────────┘
```

Milestone 1 builds the two ends. The important design decision is that every stage only talks to the next one through a **small, fixed interface**:

- An `AudioSource` gives you 20 ms chunks of float32 samples via `read_chunk()`.
- An `AudioSink` takes a float32 array via `play()`.

`MicrophoneSource` is one implementation. Later a `WebSocketSource` (audio streamed from the ESP32-C3) will be another. Everything downstream (`record()`, the future wake-word detector) only calls `read_chunk()`, so it never knows or cares where the audio came from. That's the point of the `Protocol` classes in `audio_io.py`: they describe the shape, not the implementation.

`QueueSource` already holds the shared logic. A future WebSocket source would subclass it and call `self.push(pcm16_to_float(message))` whenever a packet arrives. That's the whole integration.

---

## 2. Digital audio in 5 minutes

Sound is air pressure changing over time. A microphone turns it into a voltage; a sound card measures that voltage many times per second. Each measurement is a **sample**.

| Term | Our value | Meaning |
|---|---|---|
| Sample rate | 16,000 Hz | 16,000 measurements per second |
| Channels | 1 (mono) | One mic signal, not left/right |
| Format | float32 in [-1, 1] | 0 is silence, ±1 is full scale |
| Chunk | 20 ms = 320 samples | How much audio we hand around at a time |

### Nyquist: why 16 kHz is enough

A sample rate of *fs* can only represent frequencies up to **fs / 2** (the Nyquist frequency). Anything higher "folds back" as a fake lower tone (aliasing). At 16 kHz we can represent up to 8 kHz.

Speech intelligibility lives almost entirely below 4 kHz (the consonant hiss of "s" goes up to ~8 kHz), so 16 kHz is the standard for speech recognition models. Music uses 44.1/48 kHz because it needs up to 20 kHz. Fewer samples means less CPU, less memory and, for the ESP32, less Wi-Fi bandwidth.

### float32 vs int16

Inside Python we use float32 because math is easy: multiply by 0.5 to halve the volume, add two signals to mix them, and values slightly above 1.0 don't wrap around.

Over the wire to the ESP32 we'll use **int16 PCM** (−32768 … 32767), because that's what its I²S mic and DAC speak natively, and it's half the size. `float_to_pcm16` / `pcm16_to_float` convert between them. The round-trip error measured in testing was 0.00006, inaudible.

Bandwidth for the future WebSocket link:
320 samples × 2 bytes = **640 bytes per chunk**, 50 chunks/s = **32 kB/s**. Trivial for an ESP32-C3's Wi-Fi.

---

## 3. `audio_io.py` walkthrough

### The callback thread

```python
sd.InputStream(samplerate=16000, blocksize=320, channels=1, dtype="float32", callback=self._callback)
```

PortAudio (the C library under `sounddevice`) runs its **own real-time thread**. Every time the sound card has 320 new samples, it calls `_callback(indata, ...)`. Rules for that callback:

1. **Be fast.** If it takes longer than 20 ms, the next block has nowhere to go: an *input overflow*, which you hear as a glitch. We do almost nothing in it: copy the samples and put them in a queue.
2. **Copy the data.** `indata` is a buffer PortAudio reuses for the next block. If you keep a reference without `.copy()`, your stored audio gets overwritten.
3. `indata[:, 0]` takes channel 0 from the 2-D `(frames, channels)` array.

This is the **producer/consumer** pattern: the audio thread produces chunks into a `queue.Queue`, and your main thread consumes them with `read_chunk()`. The queue is thread-safe and decouples the two speeds. `max_chunks=500` (10 s) caps memory if nobody reads; extra chunks are counted in `dropped_chunks` instead of crashing.

### `record()`

It pulls chunks until it has `seconds × sample_rate` samples, then trims to the exact length. It works with **any** `AudioSource`, which is what makes it reusable for the ESP32 later. The timeout stops it from hanging forever if a source dies.

### Clean playback: why the fades?

If a sound starts at a sample value of 0.4 instead of 0, the speaker cone jumps instantly. A jump is a broadband impulse, which you hear as a **click**. `prepare_for_playback` multiplies the first and last 5 ms (80 samples) by a 0→1 ramp, so the signal eases in and out. It also clips to [-1, 1] so nothing overflows the DAC.

`sd.play()` replaces whatever is currently playing, which is exactly the behavior an interruption clip needs: pressing `n` cuts off anything else instantly.

---

## 4. Latency: sample rate and buffer size

Latency is the delay between a sound happening and your code (or ears) getting it. The core formula is:

```
buffer latency = buffer size (samples) / sample rate (samples per second)
```

| Chunk | At 16 kHz | At 48 kHz |
|---|---|---|
| 160 samples | 10 ms | 3.3 ms |
| **320 samples** | **20 ms** | 6.7 ms |
| 1024 samples | 64 ms | 21 ms |

Your code can't see a sample until the **whole chunk** containing it has been filled, so the chunk duration is a floor on input latency. The driver and OS add their own buffers on top (Windows MME is typically 20–100 ms; WASAPI is lower). `latency="low"` asks PortAudio for the smallest safe buffers.

**The trade-off:**

- **Smaller chunks** give lower latency, but more callbacks per second and less time per callback. If Python is ever late (garbage collection, a busy CPU), you get overflows and glitches.
- **Bigger chunks** are more robust, but feel laggy. Above ~150 ms round-trip, conversation starts to feel unnatural.

**Why 20 ms?** It's the standard frame size in speech processing: WebRTC voice activity detection takes 10/20/30 ms frames, Opus uses 20 ms, and most ASR feature extractors use 25 ms windows with a 10 ms hop. It's short enough to be responsive and long enough to contain a couple of pitch periods of a voice (a 100 Hz voice has a 10 ms period).

**Raising the sample rate at a fixed chunk duration** doesn't change latency; it just means more samples per chunk and more CPU. Raising it at a **fixed sample count** lowers latency. That's why audio latency should be thought of in **milliseconds**, not samples.

### Why pre-cache the interruption?

Measured on your machine:

| Path | Time |
|---|---|
| Synthesize with edge-tts + DSP | **~2000 ms** |
| Read cached `.wav` from disk | **< 1 ms** |
| `sd.play()` start | a few ms |

A two-second pause before "Na-na-naaa!" kills the joke. Anything that must react instantly gets rendered ahead of time.

> **Note:** `edge-tts` is **not offline**. It sends the text to Microsoft's online Edge "Read Aloud" service and streams back MP3. It's CPU-light because the work happens on Microsoft's servers, but it needs internet. That's another reason to cache: the interruption clip works offline once it's on disk. If you later need fully offline TTS, swap `synthesize_async` for a local engine like Piper; nothing else has to change.

---

## 5. `voice_dsp.py` walkthrough

### Synthesis

1. `edge_tts.Communicate(...).stream()` yields audio pieces asynchronously; we join the `"audio"` ones into MP3 bytes.
2. `soundfile` decodes the MP3 (libsndfile ≥ 1.1 supports MP3) to float32 at 24 kHz.
3. `resample(…, 24000, 16000)` converts to our pipeline rate.

`synthesize_async` exists alongside `synthesize` because later the assistant will likely run an asyncio event loop (WebSockets are async), and `asyncio.run()` can't be called from inside a running loop.

### Resampling with `resample_poly`

24000 → 16000 is a ratio of 2/3, found with `gcd(24000, 16000) = 8000`. Conceptually, `resample_poly` (1) inserts zeros to **upsample ×2** to 48 kHz, (2) **low-pass filters** to remove everything above the new Nyquist (8 kHz) so nothing aliases, and (3) keeps every 3rd sample to **downsample ÷3**. It does this efficiently with a *polyphase* filter, so it never actually computes the samples it throws away.

### The radio chain

```
voice ─▶ normalize ─▶ [+ tuning sweep] ─▶ BANDPASS ─▶ normalize ─▶ TANH TUBE ─▶ TREMOLO ─▶ + STATIC ─▶ BANDPASS ─▶ normalize(0.9)
          (transmitter mic)                                                                                         (receiver speaker)
```

Each block models a physical part of a 1920s broadcast.

---

## 6. The math behind the vintage sound

### 6.1 The 350–3200 Hz Butterworth bandpass

**Why that band sounds "old".** 1920s radio was limited at both ends:

- **Low end:** carbon microphones and the small paper-cone speakers of the era couldn't move enough air to reproduce bass. AM broadcast audio was also deliberately limited to fit in its channel.
- **High end:** AM stations were spaced ~10 kHz apart, so audio bandwidth was ~5 kHz or less, and receivers rolled off far earlier.

What that does to a voice:

| Voice component | Frequency | After the filter |
|---|---|---|
| Fundamental pitch (men ~85–155 Hz, women ~165–255 Hz) | below 350 | **removed** |
| Chest resonance and warmth | 100–300 | **removed**, so it sounds thin and "boxy" |
| Formants F1–F3 (what makes vowels recognizable) | ~300–3000 | **kept**, so speech stays intelligible |
| Sibilance and air ("s", "f", breath) | 4–8 kHz | **removed**, so it sounds muffled and distant |

You still hear the pitch even though the fundamental is gone. That's the **missing fundamental** effect: the harmonics at 2f, 3f, 4f… are spaced f apart, and your brain infers f from the spacing. The telephone has relied on this for a century (its band is 300–3400 Hz, almost the same).

Measured on a synthesized test sentence (share of total energy):

| Band | Raw TTS | After radio chain |
|---|---|---|
| 0–200 Hz | −9 dB | **−43 dB** |
| 350–3200 Hz | −3 dB | **−0.5 dB** (nearly all energy) |
| 5–8 kHz | −20 dB | **−59 dB** |

**Why Butterworth?** Its magnitude response is *maximally flat* in the passband, with no ripples:

```
|H(jω)|² = 1 / (1 + (ω/ωc)^(2N))
```

At the cutoff ω = ωc the gain is 1/2 in power (**−3 dB**). Beyond it, the response falls at **6·N dB per octave**. `butter(4, [350, 3200], btype="bandpass")` makes a 4th-order prototype that becomes an **8th-order** bandpass: 4 poles for each edge, so each skirt falls at ~**24 dB/octave**. Measured on the real filter: −3.0 dB at 350 and 3200 Hz, 0 dB at 1 kHz, **−27 dB at 175 Hz** (one octave below), −47 dB at 100 Hz. The top edge is even steeper, **−53 dB at 6400 Hz**. That's because the digital version is made with the *bilinear transform*, which squeezes the whole analog frequency axis (0 to ∞) into 0 to 8 kHz and places a zero exactly at Nyquist, pulling the response down hard as it approaches 8 kHz. It's steep enough to sound like a cheap speaker, without the ringing of sharper filter types.

**Why `output="sos"`?** A high-order filter written as one big polynomial is numerically fragile: tiny float rounding in the coefficients can move poles outside the unit circle and make the filter blow up. **Second-order sections** split it into a cascade of 2nd-order "biquads", each stable on its own. Always use SOS for orders above ~4.

**Why `sosfilt` and not `sosfiltfilt`?** `sosfilt` is **causal**: each output sample depends only on current and past inputs, so it can run chunk by chunk in real time (needed later for streaming to the ESP32). `sosfiltfilt` runs the filter forward and backward for zero phase shift, but it needs the whole signal in advance. The small phase shift of `sosfilt` is inaudible here.

### 6.2 `tanh` vacuum-tube saturation

A tube amplifier pushed hard doesn't clip sharply like a digital system; it **rounds off** the peaks. `tanh` has exactly that shape: linear near zero, smoothly flattening toward ±1.

```
y = tanh(drive · x) / tanh(drive)
```

- `drive` (3.0) sets how hard we push. With x normalized to peak 1.0, quiet parts stay almost linear and loud parts get squashed.
- Dividing by `tanh(drive)` maps an input of 1.0 back to an output of 1.0, so drive changes the *character* without changing the peak level.

**Why it sounds "warm" and "vintage": harmonics.** Expand tanh as a Taylor series:

```
tanh(u) = u − u³/3 + 2u⁵/15 − …
```

Feed in a pure tone u = sin(ωt). Using sin³θ = (3 sin θ − sin 3θ)/4, the **u³ term creates a new tone at 3ω**, the u⁵ term creates 5ω, and so on. tanh is an **odd function** (tanh(−u) = −tanh(u)), so it only produces **odd harmonics**, which give a slightly buzzy, "hollow" edge.

Real triode tubes are **asymmetric**: they clip one half of the wave differently from the other. That's what `tube_bias` (0.15) models:

```
y = tanh(drive · (x + bias)) − tanh(drive · bias)
```

Shifting the input off-center adds an even-powered term (u²), and sin²θ = (1 − cos 2θ)/2 produces a **2nd harmonic** (one octave up), plus a DC offset. The second harmonic is musically consonant, and it's the classic "tube warmth". Subtracting tanh(drive·bias) keeps silence at zero, and the final bandpass removes any leftover DC.

With voices (many frequencies at once), saturation also creates **intermodulation** products (f₁ ± f₂) that add grit. It also **compresses**: loud syllables are squashed while quiet ones aren't, so the voice sounds dense and "broadcast-loud", like an announcer.

**Why the second bandpass?** Saturation creates harmonics above 3200 Hz (a 2 kHz formant's 3rd harmonic is at 6 kHz). Real radios distorted first, then played through a small speaker, so we filter again to put everything back inside the band.

### 6.3 Tremolo

```
gain(t) = 1 − depth · ½(1 + sin(2π · 4.5 · t))
```

This slowly swings the volume between 1.0 and 0.88 at 4.5 Hz, imitating the fading and wobble of a weak AM signal. Mathematically it's **amplitude modulation**: multiplying by a sine adds faint copies (sidebands) of every frequency at ±4.5 Hz, which you hear as a gentle waver rather than as new pitches.

### 6.4 Static

- **Hiss:** white Gaussian noise (equal energy at all frequencies), at 1.5% amplitude.
- **Crackle:** random clicks whose count follows a **Poisson distribution** (8 per second on average). That's the natural model for independent random events, like atmospheric discharges.

Both are added *before* the final bandpass, so the noise is shaped by the same "speaker" as the voice and sounds like it's coming from inside the radio rather than sitting on top of it.

### 6.5 The tuning sweep

Old superheterodyne receivers mix the incoming station with an internal oscillator. While you turn the dial past a station, two signals beat against each other and produce a **whistle** whose pitch equals their frequency difference, sliding as you turn. `tuning_sweep` makes:

- a sine whose frequency glides **exponentially** from 2800 Hz to 450 Hz. Exponential because pitch perception is logarithmic: equal ratios sound like equal steps. Phase is the running sum of frequency (φ = 2π Σ f / fs), which keeps the glide click-free.
- noise with randomly jumping loudness every 10 ms ("scratch").
- a smooth envelope so it fades in, then hands off to the voice.

### 6.6 Deterministic randomness

`np.random.default_rng(settings.seed)` makes the static and sweep **identical every run** for the same settings. That matters for the cache: the same input always gives the same output.

---

## 7. The cache

```python
key = sha1(repr((text, voice, settings, SAMPLE_RATE)))[:12]   ->   cache/radio_<key>.wav
```

The filename is a fingerprint of **everything that affects the sound**. Change the text, the voice, or any DSP knob, and you get a new key, so stale audio can't be played by mistake. Same inputs give the same key, so the file is reused. `Voice` and `RadioSettings` are `frozen` dataclasses, so their `repr` is stable and they can't be changed accidentally after creation.

Clips are saved as 16-bit PCM WAV: uncompressed (instant to load), lossless at our resolution, and the same format the ESP32 will eventually play.

---

## 8. Things to try (best way to learn)

Each one is a single change; listen to the difference.

1. `RadioSettings(low_hz=80, high_hz=7000)`: almost a modern voice. Then try `(500, 2500)`: a tin-can telephone.
2. `drive=1.0` vs `drive=8.0`: clean vs fuzz. Set `tube_bias=0` and listen for the warmth disappearing.
3. `filter_order=1` vs `8`: gentle vs brick-wall band edges.
4. `tremolo_depth=0.5`: a station fading in and out.
5. Swap `Voice(name=...)`. List voices with `.\.venv\Scripts\edge-tts.exe --list-voices`.
6. In `audio_io.py`, set `CHUNK_MS = 5` and watch whether `overflows` climbs; then `CHUNK_MS = 100` and feel the lag.
7. Plot the filter's frequency response:

```python
from scipy.signal import sosfreqz
import numpy as np
from assistant.voice_dsp import _bandpass_sos
w, h = sosfreqz(_bandpass_sos(350, 3200, 4, 16000), worN=2048, fs=16000)
for f in (100, 175, 350, 1000, 3200, 6400):
    print(f, round(20 * np.log10(abs(h[np.argmin(abs(w - f))])), 1), "dB")
```

---

## 9. What Milestone 2 will plug into

- **Voice activity detection** reads `read_chunk()` 20 ms at a time.
- **Barge-in:** while the assistant talks, if the mic detects you speaking, call `speaker.play(clip)`. It's already instant.
- **ESP32-C3:** add `WebSocketSource(QueueSource)` and `WebSocketSink`, both speaking int16 PCM at 16 kHz in 20 ms frames.
