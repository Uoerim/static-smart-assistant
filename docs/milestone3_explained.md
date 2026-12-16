# Milestone 3, explained: tone features and a GRU that hears *how* you speak

Milestone 2 answered "is someone talking, and did they say *marvin*?". Milestone 3 answers a different question: **how did they say it?** Calm, energetic/playful, or urgent/frustrated. The words don't matter here. The melody, loudness and brightness of the voice do.

```
proj/
├── assistant/
│   ├── features.py            + prepare_phrase, pitch_track, tone_features  (46 numbers per 10 ms)
│   ├── ravdess.py             RAVDESS download, emotion -> tone mapping, actor splits, feature cache
│   ├── download.py            the resumable downloader (moved out of speech_commands.py, shared now)
│   └── models/
│       └── gru_tone.py        2-layer GRU + mean/max pooling + MLP head, training loop, update-gate probe
├── train_milestone3.py        download -> features -> train GRU (-> MFCC-only comparison) -> test metrics
└── test_milestone3.py         sample clips, full analysis of one recorded phrase, live phrase-by-phrase
```

---

## 0. Running it

```powershell
.\.venv\Scripts\python.exe train_milestone3.py --ablation
.\.venv\Scripts\python.exe test_milestone3.py
```

- `train_milestone3.py` downloads RAVDESS (208 MB, once), extracts features with every CPU core (about 40 s on the i5 with 11 worker processes), then trains. `--ablation` also trains a second GRU that only sees the MFCCs, so you can measure what pitch/energy/centroid add. It is not saved.
- `test_milestone3.py` menu: `1` sample clips, `2` record 3 s and show everything, `3` live: talk, pause, get a verdict per phrase. `--samples` runs option 1 and exits.

Nothing new to install: pYIN pitch tracking is part of librosa.

---

## 1. The data: RAVDESS, and turning 8 emotions into 3 tones

RAVDESS has 24 professional actors (12 female, 12 male), each saying two sentences ("Kids are talking by the door", "Dogs are sitting by the door") in 8 emotions, at two intensities, twice. That's 60 clips per actor, 1440 in total. The file name holds the labels: `03-01-05-02-01-01-12.wav` = audio-only, speech, **emotion 05 (angry)**, **intensity 02 (strong)**, statement 1, repetition 1, **actor 12**.

The sentences are identical across emotions. That's the point: the only thing that differs is *delivery*, so the model cannot cheat by reading the words.

We group the emotions by how they sound (mostly by *arousal*, how activated the voice is):

| our tone | RAVDESS emotions | what it sounds like |
|---|---|---|
| calm | neutral, calm, sad | low energy, narrow pitch range, soft onsets |
| energetic | happy, surprised | high and *bouncy* pitch, bright, lively rhythm |
| urgent | angry, fearful, disgust | tense, loud bursts, pressed or shaky voice |

Two decisions worth noticing:

- **Split by actor, not by clip.** Actors 1-18 train, 19-21 validate, 22-24 test. If one actor's clips were in both train and test, the model could recognise *the actor* and the sentence they tend to emphasise, and test accuracy would lie. This way every test voice is a stranger, just like you will be.
- **Class weights.** Calm has 3 emotions, energetic only 2, so the loss weighs each class inversely to its size, and we report *balanced accuracy* (the mean of per-class recall) so the biggest class can't inflate the score.

Training clips also get one noisy copy each (white noise at 10-30 dB SNR), because your room is not a recording studio.

---

## 2. Features: what "tone" looks like in numbers (`features.py`)

### 2.1 Getting the phrase ready: `prepare_phrase`

1. **Peak-normalise** to 0.5. Your mic gain, distance and Windows input level would otherwise change every loudness number. After this, "loud" means *loud relative to the rest of the phrase*, which is what a listener hears as emphasis.
2. **Trim silence** at both ends (anything 35 dB below the peak). RAVDESS clips have ~1 s of silence around the speech; your live phrases have a pre-roll. Neither carries tone.
3. **Bound the length**: 0.3 s to 6 s.

### 2.2 The 46 numbers per 10 ms frame: `tone_features`

| columns | feature | what it captures |
|---|---|---|
| 0-12 | MFCC | vocal-tract shape: *timbre*, vowel quality, breathiness, tension |
| 13-25 | Δ MFCC | how fast timbre is changing (crisp vs slurred articulation) |
| 26-38 | ΔΔ MFCC | acceleration of that change |
| 39 | energy (dB below the phrase's loudest frame) | stress, loud bursts, trailing off |
| 40 | Δ energy | attack: how sharply syllables start |
| 41 | log spectral centroid | *brightness*: the "centre of mass" of the spectrum |
| 42 | Δ centroid | |
| 43 | pitch (semitones relative to this phrase's median) | intonation: the melody of the sentence |
| 44 | Δ pitch | pitch *movement*: rising, falling, wobbling |
| 45 | voicing (1 = vocal folds vibrating) | where pitch is meaningful, plus rhythm of voiced/unvoiced |

The first 39 are exactly Milestone 2's MFCC features. We reuse `mfcc()`, and the new 7 are stacked next to them on the same 10 ms grid.

**RMS energy.** `librosa.feature.rms` gives √(mean(x²)) for each 32 ms frame. We convert to dB (`20·log10`) because loudness perception is logarithmic, subtract the phrase maximum (so 0 dB = the loudest moment), and floor at −60 dB so silence doesn't produce −∞.

**Spectral centroid.** For each frame, `Σ f·|X(f)| / Σ |X(f)|`: the average frequency, weighted by how much energy each frequency has. When you push your voice (anger, excitement) the vocal folds snap shut faster, which puts more energy into high harmonics, so the centroid rises. We take its log because, like pitch, we perceive frequency ratios rather than differences.

**Pitch with pYIN.** The fundamental frequency f0 is how many times per second your vocal folds open and close (roughly 85-180 Hz for low voices, 165-255 Hz for higher ones; excited speech can jump well above that).

- *YIN* finds the period by asking "at what lag τ does the signal best match a shifted copy of itself?" using a normalised difference function d'(τ), and picks the first dip below a threshold.
- *pYIN* (probabilistic YIN) tries **many** thresholds, turns each dip into a pitch *candidate* with a probability, then runs a **Viterbi decoder over an HMM** whose hidden states are "pitch bin k, voiced" and "unvoiced". Yes, the same Viterbi algorithm from Milestone 2's HMM: it picks the smoothest believable pitch path, so you don't get octave jumps from frame to frame.
- Pitch is only defined while the vocal folds vibrate. During "s", "t" or silence pYIN says *unvoiced* and returns NaN. We store 0 there, plus the voicing flag, so the GRU knows when to trust column 43.

Speed trick: pYIN is expensive (~2.5 s for 3 s of audio at the default settings on the laptop). Running it every 20 ms with a 0.25-semitone grid makes it about 12× faster, and the pitch is then linearly interpolated onto the 10 ms MFCC frames. Intonation doesn't change meaningfully faster than that.

**Why semitones relative to the median?** A semitone is a ratio, 2^(1/12). `12·log2(f0 / median f0)` makes a phrase that rises from your usual pitch by 4 semitones look the same whether you have a deep or a high voice. Without this, absolute pitch mostly encodes *who is speaking* (and their gender), not *how*. The cost: we lose "this person is speaking higher than usual overall", which is a real cue for excitement. Fixing that needs a per-user baseline (see "Things to try").

**Deltas.** `librosa.feature.delta` fits a local slope over ±4 frames: Δc_t = Σ n·(c_{t+n} − c_{t−n}) / (2·Σ n²). Tone lives in *movement*: a calm sentence and an angry one can have similar average timbre but very different rates of change.

---

## 3. The GRU (`models/gru_tone.py`)

### 3.1 Architecture

```
46 features / frame
   │
GRU layer 1 (96 units) ──dropout 0.3──> GRU layer 2 (96 units)      runs over every frame
   │
hidden states h_1 ... h_T  ──>  mean over time  ⊕  max over time   (192 numbers)
   │
Dropout -> Linear 192->96 -> ReLU -> Dropout -> Linear 96->3  ->  softmax: calm / energetic / urgent
```

**Variable length.** Phrases are 1.1-5 s (110-500 frames). A batch is zero-padded to the longest one, and `pack_padded_sequence` tells the GRU each real length so it never processes padding. A mask then keeps the padding out of the pooling too.

**Pooling instead of the last step.** Milestone 2's RNN read only its final hidden state. Here we average *and* max every hidden state. Tone is spread across the phrase (an angry burst in the middle matters as much as the end), and pooling gives every frame a short gradient path to the loss, which helps training. Max catches "it happened once, strongly"; mean catches "it was like this throughout".

### 3.2 Training details

| choice | why |
|---|---|
| AdamW, lr 1e-3, weight decay 1e-3, cosine schedule | weight decay fights overfitting on only 18 training actors; the cosine schedule gives big steps early, careful ones late |
| dropout 0.3 between layers and in the head | same reason: 2160 phrases is small for ~116k parameters |
| random crop (keep 60-100% of the phrase) | the model can't memorise how a sentence starts or ends, and learns from partial phrases, which is what the live mode often sends |
| label smoothing 0.1 | the targets are "90% sure", not "100% sure". Acted emotions overlap (is "surprised" energetic or urgent?), so overconfidence is wrong anyway |
| gradient clipping at 1.0 | same safety net as Milestone 2, and we print the norm so you can compare |
| keep the best *validation* epoch | the validation actors decide when to stop, not the test actors |

### 3.3 The update-gate probe

`ToneClassifier.update_gate()` re-runs layer 1 **by hand** with the trained weights and records z_t at every frame. (The smoke test checked that this hand-written loop gives exactly the same hidden states as PyTorch's GRU.) Menu option 2 prints the average z every 200 ms, so you can watch the network decide when to hold its memory and when to overwrite it.

---

## 4. How the GRU fixes what hurt the vanilla RNN

Recall Milestone 2: `h_t = tanh(W_x x_t + W_h h_{t-1} + b)`. Backpropagation through time multiplies one Jacobian per step:

∂h_T/∂h_k = Π_{t=k+1..T} diag(tanh'(·)) · W_h

tanh' ≤ 1, and unless W_h is tuned exactly right, the product shrinks (or explodes) **exponentially** in T − k. Over 100 frames, frame 1 barely affects the loss, so the RNN cannot learn from it. We saw the symptoms: noisy validation accuracy and gradient norms creeping up until clipping had to rescue them.

The GRU replaces the "always overwrite" step with a learned, per-unit choice:

```
r_t = σ(W_ir x_t + W_hr h_{t-1} + b_r)                 reset gate
z_t = σ(W_iz x_t + W_hz h_{t-1} + b_z)                 update gate
n_t = tanh(W_in x_t + b_in + r_t ⊙ (W_hn h_{t-1} + b_hn))   candidate memory
h_t = (1 − z_t) ⊙ n_t + z_t ⊙ h_{t-1}
```

**Update gate z: the gradient highway.** Look at the last line. Through the direct path, ∂h_t/∂h_{t-1} contains the term **diag(z_t)**, with no weight matrix and no tanh'. When a unit sets z ≈ 1 it copies its memory forward almost unchanged, and the gradient flows back through it almost unchanged too: a product of numbers close to 1 instead of numbers well below 1. It's the same idea as a residual connection: *keep* is the default and *change* is learned. The network can hold "this phrase started with an angry burst" for 300 frames because the units storing it close their update gates.

**Reset gate r: a clean slate for new evidence.** r decides how much of the old memory is used to *compute* the candidate n_t. With r ≈ 0 the candidate is built from the current frame alone, so the unit can respond sharply to a new event (a pitch jump, a loud onset) without the old state's history interfering, and z then decides whether to commit that candidate to memory. Splitting *what to read* (r) from *what to write* (z) is something the vanilla RNN cannot do: it reads and writes everything, every step.

**Why this matters for tone specifically.** Tone is a *phrase-level* property built from scattered evidence: a rise at the end of a question, a burst in the middle, a trembling voice throughout. The model must carry evidence across hundreds of frames, which is exactly the regime where the vanilla RNN's gradients vanished.

GRUs don't make gradients immortal. If z stays low, the path still decays, and very long sequences still suffer. That's a large part of why LSTMs (a separate *cell state* with additive updates) and later Transformers (direct attention between any two frames) exist. Those come later.

---

## 5. Why pitch and delta features matter for tone

- **MFCCs alone describe the instrument, not the melody.** The 40 broad mel bands and the cut to 13 cepstral coefficients that make MFCCs good for recognising *words* deliberately smooth away the harmonic fine structure, which is where pitch lives. A calm and an excited "Dogs are sitting by the door" have similar vowels, so similar MFCCs, but very different melodies. Pitch puts the melody back.
- **Arousal is mostly prosody.** Happy, surprised, angry and fearful speech all raise pitch *variability*, energy contrast and spectral brightness compared with neutral/calm/sad. Those are columns 39-45.
- **Tone is in change, not level.** A level is easy to disturb (your mic, your natural pitch). *Changes* are much more robust: Δpitch says "it rose 5 semitones in 200 ms", Δenergy says "this syllable hit hard", ΔMFCC says "articulation is crisp and fast". After peak normalisation and median-relative pitch, nearly everything the GRU sees is relative or a rate of change.
- **The GRU turns frame cues into phrase judgements.** Δ features are local (±40 ms). The GRU integrates them across the phrase: "big pitch swings + bright + bursty energy over 2 seconds" means energetic or urgent, and how *tense* the timbre is (MFCC) separates those two.

The `--ablation` run measures this directly. See the results below.

---

## 6. Results

### Our first run (Intel i5 PC, CPU only)

```
train: 2160 phrases (actors 1-18, half of them the noisy copies), 109-501 frames
  val:  180 phrases (actors 19-21)       test: 180 phrases (actors 22-24)
feature extraction: 39 s on 11 processes         training: ~22 s per epoch, 40 epochs, ~15 min
```

| | full features (46) | MFCC only (39) |
|---|---|---|
| test accuracy | **0.828** | 0.750 |
| test balanced accuracy | **0.831** | 0.740 |
| energetic recall | **40/48** | 29/48 |
| happy → energetic | **79%** | 54% |
| surprised → energetic | **88%** | 67% |
| angry → urgent | 92% | 92% |
| best val balanced accuracy | 0.777 (epoch 21) | 0.787 |

Full-feature confusion matrix on the test actors (rows = truth):

```
             calm  energetic  urgent
calm           52          1       7
energetic       3         40       5
urgent          9          6      57
```

Where each RAVDESS emotion ended up (full model): neutral and calm 100% calm · happy 79% energetic · surprised 88% energetic · angry 92% urgent · disgust 88% urgent · **fearful only 58% urgent (25% calm)** · **sad 67% calm, 29% urgent**.

### What to learn from it

1. **Pitch and energy earn their place, and you can see exactly where.** Adding 7 prosody columns lifted test accuracy by 8 points. Nearly all of the gain is in *energetic*: happy and surprised are told apart from angry/disgust by their bouncy, rising melody, which MFCCs smooth away. Angry was already 92% from MFCCs alone, because a pressed, tense voice changes the *timbre* a lot.
2. **One example of the cues** (menu option 2, actor 23 saying the same sentence): calm took 2.74 s with a 1072 Hz median centroid; angry took 1.36 s with a 1721 Hz centroid. Pitch range was 8.1 semitones in *both*. Tone is a combination of cues, never one number, which is why we give the GRU all of them frame by frame and let it learn the combination.
3. **The errors make sense.** Sad ↔ fearful is the classic confusion: both are low-valence and often shaky or breathy, but we put them in different groups (sad by arousal into calm, fearful into urgent). A human labeller would hesitate there too.
4. **Overfitting is the limit, not the GRU.** Training loss fell to ~0.32 (the floor with label smoothing = the model is nearly perfect on the training actors), while validation stayed around 0.70-0.78. 18 voices are not many. More *actors* would help more than a bigger network.
5. **Validation with 3 actors is noisy.** The MFCC-only model had the *better* validation score (0.787 vs 0.777) and the *worse* test score. With 180 test clips, the standard error of an accuracy near 0.8 is about ±3 points, so differences under ~5 points between single runs are not trustworthy. The 8-point gap here is real, but run a few seeds before believing a smaller one.
6. **Confident when wrong.** One fearful test clip got *calm 0.91*. Softmax probabilities are not calibrated certainties, especially on voices unlike the training set. Treat a 0.9 as "strongly leaning", not "90% sure".
7. **Gradients behaved.** The median gradient norm peaked around 2.2 mid-training and then fell to ~0.3 as the learning rate annealed, whereas Milestone 2's RNN climbed to ~2.2 and stayed there (that run had no learning-rate schedule, so the comparison is suggestive, not a fair experiment). In the update-gate probe, mean z sits around 0.45-0.6 and 5-20% of units hold z > 0.9 at any moment: a few units act as long-term memory while most keep updating.
8. **The Alastor radio clip** came out *calm 0.59 / energetic 0.35*. It's a synthetic TTS voice passed through a 350-3200 Hz bandpass, which cuts the energy below 350 Hz (where many fundamentals live) and squashes the brightness cue. Domain shift again, like the RNN's false wake guesses in Milestone 2.

---

## 7. Things to try

- **Per-user pitch baseline.** Record 10 s of your calm voice, store your median f0, and add a feature "phrase median pitch relative to *my* baseline". This brings back the overall-pitch cue that relative pitch throws away.
- **Bidirectional GRU** (`bidirectional=True`, head input 4 × hidden): each frame sees the future too. That's fine for classifying a finished phrase, though not for streaming.
- **Smaller or larger models**: `--hidden 64` / `--hidden 128`, `--layers 1`. With 18 training actors the bottleneck is data, not capacity.
- **Add a dataset**: CREMA-D (91 actors) would help most, because more *voices* beats more clips per voice.
- **Plot z over time** for a calm vs an urgent phrase (menu 2 prints it), and look for units that hold steady for the whole phrase.

## 8. What's next

The live mode already segments phrases with an energy gate. Later milestones can swap that gate for the Milestone 2 RNN VAD, feed the tone into the assistant's replies (Alastor answering an urgent tone differently from a playful one), and move up to LSTMs and Transformers.
