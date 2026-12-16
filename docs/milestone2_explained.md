# Milestone 2, explained: MFCCs, HMMs and vanilla RNNs

Milestone 1 gave us clean 16 kHz audio. Milestone 2 teaches the assistant to *listen*: to tell silence from speech, and to notice when someone says the wake word **"marvin"**. We build it twice, with two classic models, so you can see how they think differently.

```
proj/
├── assistant/
│   ├── features.py            audio -> MFCC sequences (shared by both models)
│   ├── speech_commands.py     dataset download, splits, augmentation, feature cache
│   ├── paths.py
│   └── models/
│       ├── hmm_state.py       wake-word HMM vs background HMM (hmmlearn)
│       └── rnn_vad.py         3-class vanilla RNN (PyTorch nn.RNN)
├── train_milestone2.py        download -> features -> train HMM -> train RNN -> test metrics
├── test_milestone2.py         sample clips, 1 s deep analysis, live microphone
├── data/                      dataset + feature cache (git-ignored)
└── checkpoints/               trained models (git-ignored)
```

---

## 0. Running it

On the Intel PC (x64 Windows, Python 3.12):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train_milestone2.py
.\.venv\Scripts\python.exe test_milestone2.py
```

The first training run streams the 2.3 GB Speech Commands archive and keeps only ~250 MB, then extracts features once (cached in `data/features_v1.npz`). Later runs skip both steps. Useful flags:

```powershell
.\.venv\Scripts\python.exe train_milestone2.py --only rnn --epochs 25 --hidden 128
.\.venv\Scripts\python.exe test_milestone2.py --samples
```

> **Why not on the ARM laptop?** `hmmlearn` and `soxr` (used by librosa) ship pre-built Windows wheels only for x64. On ARM64, pip tries to compile them and needs the Visual C++ Build Tools. Everything is fine on an x64 machine.

---

## 1. The task

**Google Speech Commands v0.02**: ~105,000 one-second clips of 35 words from thousands of speakers, plus long recordings of background noise (`_background_noise_`: running tap, white/pink noise, someone exercising, washing dishes).

We turn it into three classes:

| Label | Where the examples come from |
|---|---|
| `silence` | random 1 s slices of background noise at random volumes, plus pure digital silence |
| `speech` | every other word (a 1-in-25 sample, ~4,100 clips) |
| `wake` | every "marvin" clip (~2,100) |

We use the dataset's official `validation_list.txt` / `testing_list.txt` splits. They're split **by speaker**, so test results measure how well the model handles voices it has never heard. Mixing speakers across splits would leak information and inflate the scores.

**Augmentation** (training set only): random loudness (×0.1 to ×2) and, half the time, mixed-in background noise at 5–30 dB SNR (signal-to-noise ratio). Your laptop mic in a real room sounds nothing like a clean studio clip, and augmentation makes training look more like reality. Validation and test stay clean so the numbers stay honest.

We read the dataset ourselves with `soundfile` instead of `torchaudio.datasets.SPEECHCOMMANDS`. torchaudio is in maintenance mode (its audio loading moved to a separate package), and our own loader lets us extract only the subset we need while the archive downloads, instead of saving 2.3 GB to disk.

---

## 2. Features: why MFCCs?

Raw audio is 16,000 numbers per second that wiggle wildly; the same word said twice never produces the same samples. We want a representation that changes when the **sounds** change and ignores what doesn't matter (phase, exact pitch, tiny timing shifts). MFCCs are the classic answer. `features.mfcc()` does this:

1. **Frame**: cut the audio into 25 ms windows (400 samples), one every 10 ms (160 samples). Speech is roughly *stationary* (unchanging) over ~25 ms, so one frame ≈ one sound. 1 s gives **101 frames** (with `center=True` padding).
2. **Window + FFT**: multiply each frame by a Hann window (to avoid edge clicks, like the fades in Milestone 1), then take a 512-point FFT to get the power at each frequency.
3. **Mel filterbank**: pool the FFT bins into **40 triangular bands** spaced on the mel scale, `mel = 2595·log10(1 + f/700)`. That's roughly linear below 1 kHz and logarithmic above, matching how the ear's cochlea resolves pitch: lots of detail in low frequencies, less up high.
4. **Log**: take the log of each band's energy. Loudness perception is logarithmic, and the log turns *multiplication* into *addition*: speech is (vocal cords) × (vocal tract filter), and log makes it (cords) + (tract), which lets the next step separate them.
5. **DCT**: a Discrete Cosine Transform over the 40 log energies, keeping the first **13 coefficients**. Low coefficients describe the smooth overall *shape* of the spectrum (the vocal tract, meaning which vowel or consonant), and high coefficients describe fine ripples (pitch harmonics, which we throw away). The DCT also **decorrelates** the features, which matters for the HMM (see §3.4).
6. **Deltas**: append the first and second time derivatives (Δ, ΔΔ) of the 13 coefficients, estimated over ±4 frames. A single frame shows *where* the sound is; deltas show *where it's going*. Total: **39 numbers per 10 ms**.

Two practical details:

- **Dither**: we add very faint noise (3×10⁻⁵) before the MFCC step. Digital silence (exact zeros) gives `log(0) = −∞`-like values that a real mic never produces, and the dither keeps training and live audio consistent.
- **`Normalizer`**: each of the 39 dimensions is standardized to mean 0 / std 1 using **training-set statistics only**, and the same numbers are stored inside both model checkpoints. If the RNN and HMM saw differently scaled inputs at test time than in training, their outputs would be meaningless. "Consistent inputs" means the same function *and* the same statistics everywhere.

---

## 3. The HMM (`models/hmm_state.py`)

### 3.1 The idea

A **Hidden Markov Model** says: there's a hidden **state** we can't see (here, which part of the word is being spoken), and at each 10 ms step:

1. the model is in some state *s*,
2. it emits an observation (our 39-dim MFCC vector) drawn from that state's probability distribution,
3. it jumps to the next state according to a **transition matrix** *A*, where `A[i, j] = P(next state = j | current state = i)`.

The **Markov assumption**: the next state depends *only* on the current state, not on the history. That's the HMM's whole "memory": a single integer.

Parameters:

| Symbol | hmmlearn attribute | Meaning |
|---|---|---|
| π | `startprob_` | probability of starting in each state |
| A | `transmat_` | state-to-state transition probabilities |
| μ, Σ | `means_`, `covars_` | each state's Gaussian over MFCC vectors (diagonal covariance) |

### 3.2 Two HMMs make a detector

- **Wake HMM**: 8 states, **left-to-right**. State *i* can only stay (`A[i,i]`) or advance (`A[i,i+1]`). It's built to walk through "(silence) m-ar-v-i-n (silence)" in order. Zeros in A stay zero during training, so the topology is enforced.
- **Background HMM**: 8 states, **ergodic** (any state can go to any state). It's a generic "everything else" model, trained on other words and noise.

For a window *X*, each model gives a log-likelihood log P(X | model). The detection score is the **log-likelihood ratio per frame**:

```
score = (log P(X | wake) − log P(X | background)) / frames
```

A positive score means the wake model explains the audio better. We divide by the number of frames so the score doesn't scale with length. The **threshold** is picked on the validation set to maximize balanced accuracy (the average of wake recall and non-wake rejection), because there are far more non-wake examples and plain accuracy would reward "always say no".

### 3.3 The three classic HMM algorithms

1. **Evaluation**: P(X | model), via the **forward algorithm** (`model.score`). Define α_t(j) = P(x₁…x_t, state_t = j). Then:
   `α_t(j) = [Σ_i α_{t−1}(i) · A[i,j]] · b_j(x_t)`
   It sums over *all* possible state paths in O(T·N²) instead of N^T. With T=101 frames and N=8 states, that's ~6,500 operations instead of 8¹⁰¹. It's computed in log space because multiplying 101 small probabilities underflows to zero.
2. **Decoding**: the single most likely state path, via the **Viterbi algorithm** (`model.decode`). It's the same recursion with `max` instead of `Σ`, plus back-pointers. `test_milestone2.py` prints it, for example `s0(250ms) -> s1(60ms) -> s2(90ms) -> … -> s7(300ms)`, which shows you where the model thinks each sound of "marvin" starts and ends.
3. **Training**: **Baum–Welch** (Expectation-Maximization, `model.fit`). The E-step uses forward-backward to compute how much each frame "belongs" to each state; the M-step re-estimates A, μ, Σ as weighted averages. Each iteration can only increase the training likelihood.

**Flat start**: EM needs a starting point. `flat_start` cuts every "marvin" sequence into 8 equal time slices and initializes state *i* from slice *i*. Crude, but it puts the states in the right order, and EM then refines the boundaries.

### 3.4 Why diagonal covariance?

A full 39×39 covariance has 780 parameters per state; diagonal has 39. With ~1,700 training words, full covariance would overfit and be numerically fragile. Diagonal assumes the dimensions are independent, which is roughly true precisely *because* the DCT in step 5 decorrelated them. That's why MFCC + diagonal-Gaussian HMMs were the standard speech recognizer for ~30 years.

---

## 4. The vanilla RNN (`models/rnn_vad.py`)

### 4.1 The recurrence

An Elman RNN reads one frame at a time and keeps a **hidden state vector** h (64 numbers per layer):

```
h_t = tanh(W_x · x_t + W_h · h_{t−1} + b)
```

- `W_x` (64×39) maps the current MFCC frame in.
- `W_h` (64×64) carries the past forward. **It's the same matrix at every step.**
- `tanh` keeps values in (−1, 1).

We stack **2 layers**: layer 2 reads layer 1's h sequence. After the last frame, a linear layer turns h_101 into 3 scores (logits), and softmax turns those into probabilities. The architecture is "many-to-one": a whole sequence in, one label out.

`forward()` returns logits for *every* frame. Training only uses the last one, but `test_milestone2.py` option 2 prints the belief after every 100 ms, so you can watch the RNN change its mind as the word arrives.

### 4.2 Training details, and why each exists

| Choice | Why |
|---|---|
| Cross-entropy loss with **class weights** ∝ 1/count | Classes are unbalanced; without weights, the rarest class ("wake") gets ignored. |
| **Adam**, lr 1e-3 | Adapts the step size per parameter; a robust default. |
| **Gradient clipping** (max norm 1.0) | Vanilla RNNs suffer *exploding* gradients (see §5). Clipping rescales any oversized gradient so one bad batch can't wreck the weights. The training log prints the median gradient norm per epoch so you can watch it. |
| Dropout 0.1 between layers | Light regularization. |
| Keep the **best validation epoch** | Training accuracy always rises; validation tells us when it stops generalizing. |

### 4.3 Saving

`RnnClassifier.save` stores the config, weights, normalizer statistics and label names in one `.pt` file, and `load` uses `weights_only=True`. Plain `torch.load` can run arbitrary code hidden in a pickle; `weights_only` refuses anything but tensors and basic types. The HMM is saved with `joblib` (a pickle), so only load HMM files you made yourself.

---

## 5. HMM state vs RNN hidden state

| | HMM | Vanilla RNN |
|---|---|---|
| Memory | **one discrete state** out of N (here 8) | a **continuous vector** in ℝ⁶⁴ per layer |
| Uncertainty | explicit: forward probabilities α spread over all states | implicit: smeared across the vector's values |
| Transitions | a **probability table** A[i,j], learned by counting (EM) | a **deterministic function** tanh(W_x x + W_h h), learned by gradient descent |
| What it can remember | only "which state am I in"; the past beyond that is forgotten by design (Markov) | in principle, anything about the whole past that fits in 64 numbers |
| Observations | assumed independent given the state | no independence assumption |
| Type | generative: models P(audio \| word) | discriminative: models P(label \| audio) directly |
| Data needs | small; works with hundreds of examples | larger; benefits from thousands |
| Interpretability | high: you can read the Viterbi path | low: the hidden units are not individually meaningful |

The core difference: an HMM *chooses* among a few discrete situations and knows nothing else. Two different histories that land in the same state are identical to it forever. An RNN *summarizes* the entire history into a continuous vector, so it can, for example, remember "a loud burst happened 400 ms ago" while also tracking the current sound. But nothing guarantees it will learn to.

---

## 6. Where vanilla RNNs struggle with long audio

**Backpropagation through time**: to learn from a mistake at frame 101, the gradient must flow back through every step. By the chain rule,

```
∂h_101 / ∂h_k  =  Π_{t=k+1..101}  diag(1 − h_t²) · W_h
```

That's a product of up to 100 Jacobian matrices. Each `tanh'` factor (1 − h²) is ≤ 1, and is often much smaller when units saturate near ±1.

- If the largest singular value of `diag(tanh') · W_h` is **< 1**, the product shrinks **exponentially**: 0.9¹⁰⁰ ≈ 0.00003. That's **vanishing gradients**: the network can't learn that frame 10 mattered for the answer at frame 101.
- If it's **> 1**, it grows exponentially (1.1¹⁰⁰ ≈ 13,780). That's **exploding gradients**: a single update throws the weights off. Clipping fixes this; it does **not** fix vanishing.

**What that means for audio:** at 10 ms per frame,

| Audio length | Frames | Vanilla RNN |
|---|---|---|
| 0.2 s (a syllable) | 20 | fine |
| 1 s (one word, our window) | 101 | workable, but it relies mostly on recent frames |
| 5 s (a sentence) | 500 | effectively can't link start and end |
| a conversation | thousands | hopeless |

You can see this in our model. Because the classifier reads only the **last** frame, a "marvin" said early in the window (followed by ~600 ms of silence) is harder for it than one said at the end. The information has to survive dozens of multiplications by `W_h` through the silence. Try it with option 2: say "marvin" right after "go!", then try again near the end of the second.

The fixes are what Milestone 3 is about. **GRU** and **LSTM** add *gates* and an *additive* memory path (`c_t = f·c_{t−1} + i·g`), so gradients can flow back through time almost unchanged. **Transformers** remove the recurrence entirely, letting every frame look at every other frame directly.

The HMM has a different long-sequence weakness: it doesn't suffer vanishing gradients (EM isn't gradient-based), but its memory is *by definition* just one state. It can't represent long-range context at all. Wanting "rich memory, but trainable over long spans" is the motivation for gated RNNs.

---

## 7. Reading the results

`train_milestone2.py` prints, for each model:

- **HMM**: `accuracy`, `wake_recall` (out of all real "marvin"s, how many it caught), `false_accept_rate` (out of everything else, how often it falsely fired). For a wake word, **false accepts are the expensive error**: an assistant that wakes up randomly is worse than one you sometimes have to repeat yourself to. You could raise the threshold to trade recall for fewer false accepts.
- **RNN**: test accuracy and a **confusion matrix**. Rows are the true label, columns the prediction; the diagonal is correct. Look at *which* mistakes it makes: speech ↔ wake confusions are "similar words"; silence ↔ speech confusions are usually quiet or noisy clips.

### Our first run

Trained on the Intel PC (Python 3.13, CPU only, default settings). Feature extraction took under a minute, the HMMs 41 s, and the RNN about 3–5 s per epoch.

**HMM** (threshold −0.717, picked on validation):

| Test metric | Value |
|---|---|
| accuracy | 0.843 |
| wake recall | 0.759 (caught 3 of 4 "marvin"s) |
| false accept rate | 0.138 |

**Vanilla RNN**: test accuracy **0.797**.

| actual ↓ / predicted → | silence | speech | wake |
|---|---|---|---|
| silence | **382** | 18 | 0 |
| speech | 1 | **346** | 114 |
| wake | 1 | 80 | **114** |

**What these numbers teach:**

1. **Silence vs speech is easy; the RNN almost never confuses them** (2 mistakes out of 856). Energy and spectral shape differ hugely, and a few frames are enough to tell. So as a *voice activity detector*, the vanilla RNN works.
2. **Wake vs other speech is hard for it.** It catches only 58% of "marvin"s and calls 25% of other words "wake". Telling "marvin" from "martin" or "on" needs the order of several sounds held in memory across ~50 frames, which is exactly where a vanilla RNN's vanishing gradients hurt (§6).
3. **Validation accuracy jumped around** between epochs (0.44 → 0.81 → 0.70) instead of rising smoothly, and gradient norms climbed above the clip value of 1.0 from epoch 9 on. That's the unstable training typical of vanilla RNNs; clipping kept it from diverging, but it can't make the loss landscape smooth.
4. **The HMM is the better wake detector here**, with a better balance of recall and false accepts, even though it's a 30-year-old technique with fewer parameters. Its left-to-right structure *encodes* "these sounds, in this order", so it doesn't have to learn that from gradients.
5. **On unfamiliar audio, the models disagree in an instructive way.** On the Milestone 1 radio clip ("Na-na-naaa! Hold your tongue, my dear!"), the RNN leaned toward "wake" in 6 of 8 windows (probabilities only 0.50–0.62, so it was unsure), while the HMM firmly rejected every window (scores −5 to −11, far below the −0.7 threshold). The RNN only learned "speech-like and not one of the words I've seen", while the HMM compares against an explicit model of what "marvin" sounds like. Discriminative models can be overconfident outside their training distribution.

Milestone 3's gated models (GRU, LSTM) should mainly improve point 2.

---

## 8. Things to try

1. `--hidden 16` vs `--hidden 128`: how does capacity change accuracy and training time?
2. In `rnn_vad.py`, change `loss_fn(logits[:, -1], y)` to average the per-frame losses over the last 30 frames. Does early-window "marvin" detection improve?
3. Change `WAKE_STATES` to 4 or 15. With too few states the HMM blurs sounds together; with too many, each state gets too little data.
4. Set `nonlinearity="relu"` in `nn.RNN` and remove gradient clipping. Watch the `grad norm` column explode.
5. Change `WAKE_WORD` to `"sheila"` or `"house"`, run `--rebuild-features`, then retrain.
6. In live mode, play speech from a YouTube video near the mic. How often does each model false-accept?

---

## 9. What's next

- **Milestone 3**: GRU / LSTM / Transformer on the same features and splits, so the comparison with this vanilla RNN is fair.
- The live loop in `test_milestone2.py` is the start of the real assistant: wake detection → (record the command) → speech-to-text → reply → Milestone 1's radio voice.
