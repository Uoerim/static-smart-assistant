# Milestone 5, explained: a Transformer that talks back (politely, or as Alastor)

Milestone 4 decided *what* you meant and *whether to cut you off*. Milestone 5 decides **what to say back**. A sequence-to-sequence Transformer reads a conditioned request and writes a reply word by word, in **Normal** mode or as **Alastor**. That includes the smug correction right after the Bi-LSTM gate interrupts you.

```
proj/
├── assistant/
│   ├── dialogue_data.py                user turns, every valid reply per mode/tone, tokenizer that keeps numbers
│   ├── nlp_data.py                     (Example now remembers which fact a sentence came from)
│   └── models/
│       ├── transformer_dialogue.py     positional encoding, masks, seq2seq nn.Transformer, greedy/top-k decoding,
│       │                               TransformerGate (encoder classifier for the benchmark)
│       └── bilstm_gate.py              (now also builds vanilla-RNN/GRU/LSTM variants for the benchmark)
├── train_transformer.py                train dialogue model -> test it -> 4-architecture benchmark -> scaling test
└── test_milestone5.py                  chat in text: Bi-LSTM gate + intent -> Transformer reply (-> radio voice)
```

---

## 0. Running it (laptop)

```powershell
.\.venv-x64\Scripts\python.exe train_transformer.py          # ~23 min dialogue + ~10 min benchmark + 1 min scaling
.\.venv-x64\Scripts\python.exe test_milestone5.py            # interactive
.\.venv-x64\Scripts\python.exe test_milestone5.py --demo     # scripted tour
```

`--skip-dialogue`, `--skip-benchmark` and `--skip-scaling` run only parts. In the chat: `/alastor`, `/normal`, `/tone urgent`, `/sample` (top-k), `/voice` (speak replies; Alastor goes through the Milestone 1 radio chain, Normal is clean TTS; needs internet), `/demo`.

---

## 1. The data (`dialogue_data.py`)

### 1.1 What the model is conditioned on

The **source** sequence starts with tags, then the words you said:

```
<alastor> <tone_urgent> <intent_set_reminder> remind me to water the plants in ten minutes
<normal>  <tone_calm>   <intent_statement> <interrupted> the sun revolves around
```

- **mode**: `<normal>` / `<alastor>`, chosen by you (or switched by asking).
- **tone**: Milestone 3's labels (`calm`, `energetic`, `urgent`). In text mode you set it with `/tone`. Once audio is wired in, the GRU will provide it.
- **intent**: Milestone 4's Bi-LSTM prediction. In training it's the true label, and 10% of the time it's replaced by `<intent_none>` so the model still copes when the intent is missing or unsure.
- **`<interrupted>`**: the gate cut you off. The words are only the part you got out.

They're plain tokens like any word, so attention can look at them from every position. That's how a single tag at position 0 changes the style of a 20-word reply.

### 1.2 Replies: every valid answer, not one

Each `Turn` knows **all** acceptable replies for each mode and tone:

| category | Normal | Alastor |
|---|---|---|
| false statement | "actually, the sky is blue." | "how delightfully wrong, darling! the sky is blue." |
| interrupted | "wait, the earth revolves around the sun." | "na na naaa! hold your tongue, my dear. the earth revolves around the sun." |
| true statement | "correct, a dog has four legs." | "quite right, my dear, a dog has four legs. how refreshingly sane!" |
| hypothetical | "interesting hypothetical!" | "what a delicious idea, my dear. pure fiction, of course." |
| fact question | "no, the earth revolves around the sun." | "ha ha! no, darling, …" |
| timer / reminder / time | "timer set for 12 minutes." | "tick tock, darling! 12 minutes on the clock." |
| about the assistant | "i am your voice assistant." | "i am alastor, the radio demon, my dear! at your service." |

Corrections come from Milestone 4's fact world: the *true* objects for the same subject and relation, plus hand-written ones where nothing true exists ("refrigerators do not have feelings"). The time is the special token `<time>`; the test script swaps in the real clock. A model can't know the time, so it learns *where* the time goes.

**Tone** adds a lead-in ("temper, temper!" for an urgent Alastor, "right away." for an urgent command in Normal mode). It's left out where it would be odd (a Normal-mode fact correction), so the model has to learn *when* tone matters.

**Style is checkable**: every Alastor reply contains one of `dear / darling / ha / naaa`, and no Normal reply does. `train_transformer.py` measures "right style for the mode" that way.

### 1.3 Training pairs

Every turn appears in **both modes**: same words, different tag, different reply. That's the cleanest way to teach the model the tag *is* the difference. Each epoch, `make_pairs` re-samples which valid reply is the target, the tone, and the intent dropout, so the model sees variety instead of memorising one string. Small categories are oversampled to ≥250 turns. Splits follow Milestone 4's: test turns have unseen lead-ins ("honestly…") and held-out negated/hypothetical/question compositions. Commands are split by their token sequence.

---

## 2. The Transformer (`models/transformer_dialogue.py`)

```
source ids ─ Embedding·√d ─ + sinusoidal PE ─> ENCODER ×3 ─────────────────────── memory
                                                [self-attention → feed-forward]       │
target ids (<bos> + reply) ─ Embedding·√d ─ + PE ─> DECODER ×3                        │
                                                [causal self-attention → cross-attention to memory → FF]
                                                         ─> Linear (tied to the embedding) ─> next-token logits
```

d_model 128, 4 heads, feed-forward 256, dropout 0.1, pre-LayerNorm (`norm_first=True`, more stable), 1.07 M parameters, 574-token vocabulary.

### 2.1 Positional encoding

Self-attention by itself is **order-blind**: "dog bites man" and "man bites dog" contain the same tokens. So we add a position signature to each embedding:

PE(pos, 2i) = sin(pos / 10000^(2i/d)),  PE(pos, 2i+1) = cos(pos / 10000^(2i/d))

Each pair of dimensions is a clock hand turning at its own speed: fast ones tell neighbours apart, slow ones give coarse position. Because sin(a+b) is a linear mix of sin(a) and cos(a), "k positions later" is a fixed linear transformation, so attention can easily learn *relative* offsets like "the word right after 'remind me to'". Nothing is learned and it works for any length up to the buffer (256).

Embeddings are multiplied by √d (`embed()`) so they aren't drowned out by the PE, which has values of ±1.

### 2.2 Multi-head self-attention

For every token, three projections: **query** q ("what am I looking for?"), **key** k ("what do I contain?"), **value** v ("what do I hand over?"):

Attention(Q, K, V) = softmax(QKᵀ / √d_k + mask) · V

Each token's new representation is a weighted average of all tokens' values, weighted by how well its query matches their keys. √d_k keeps the dot products from growing with dimension and saturating the softmax. **Multi-head** = 4 independent attentions of 32 dimensions each, concatenated. One head can track "which mode tag am I in", another "which word follows 'for'", another "the subject of the sentence".

The **encoder** uses self-attention over the source. The **decoder** has two kinds: *causal self-attention* over the reply so far, and **cross-attention**, where its queries look at the encoder's memory. Cross-attention is how "water the plants" gets copied from your request into the reply.

### 2.3 Masks

- **Padding masks** (`src_key_padding_mask`, `tgt_key_padding_mask`, `memory_key_padding_mask`): batches are padded to the longest sequence, and `True` = "this is padding, never attend to it". The smoke test checked that adding extra padding to a source changes nothing.
- **Causal mask** (`causal_mask(L)` = `True` above the diagonal): decoder position t may only attend to positions ≤ t. In training the decoder sees the **whole** correct reply at once (teacher forcing); without this mask, predicting word 5 could just peek at word 5. The smoke test changed the last target token and confirmed the predictions for all earlier positions stayed identical.

### 2.4 Teacher forcing

Training input to the decoder is `<bos> + reply` and the target is `reply + <eos>`, shifted by one. One forward pass gives predictions for *every* position in parallel, each from the true previous words. Loss: cross-entropy with **label smoothing 0.1**, which is why the training loss floors around 1.0 while the (unsmoothed) validation loss reaches 0.12. AdamW, **warm-up** for 400 steps then cosine decay (Transformers are fragile early, when attention patterns are random), gradient clipping at 1.0.

**Weight tying**: the output layer reuses the embedding matrix ("which token is this vector most like?"). This saves 73k parameters and helps copying. One gotcha we hit: with PyTorch's default embedding init (std 1), tied logits started huge and the first loss was 112 instead of ln(574) ≈ 6.4. Initialising the table at std 1/√d fixed it.

### 2.5 Decoding

- **Greedy**: always take the most likely next token. Deterministic, and best for checking.
- **Top-k with temperature**: divide logits by T, keep the k = 5 most likely, sample among them. More variety, a bit more risk. `/sample` toggles it.

`<pad>`, `<bos>` and `<unk>` are banned at every step. Generation stops at `<eos>` (or 40 tokens). The encoder runs once; the decoder is re-run on the growing reply each step (no key/value cache, which is fine at this size).

---

## 3. Results (laptop, x64 emulation, CPU)

### 3.1 Dialogue model

Training: 20 epochs × ~63 s (≈4,000 target tokens/s), 23 min. Val greedy-valid rate went 0.06 → 0.54 → 0.80 (epoch 5) → 0.96 (epoch 17), then flat.

Test (2,220 replies: unseen lead-ins and held-out compositions, both modes):

| metric | value |
|---|---|
| perplexity / next-token accuracy | 1.13 / 0.967 |
| greedy reply **exactly** one of the valid replies | **0.972** |
| reply in the right style for the mode | **1.000** |
| corrections state a true fact for that subject | 0.990 |
| slot values copied (durations, tasks, cities) | 0.979 |
| latency per greedy reply | 60 ms (median, batch 1; ~400 ms for the very first call) |

By category: chitchat, corrections, hypotheticals, yes/no questions, time, reminders and persona switches all 1.00; timers 0.95; interruptions 0.97; **agreeing with a true statement 0.85**.

The interesting failures are all in "agree", and they're two different lessons:

1. **Memory beats copying.** "the capital of germany is **not vienna**" → "that is right, the capital of germany is **not berlin**". The model *heard* vienna, but "capital of germany → berlin" was drilled in by hundreds of corrections, and that association outweighed cross-attention's copy. The same happened with "a spider does not have six **sides**" (from "a square has four sides"). These are held-out negated facts: the model never practised copying them in a negated sentence. Real systems add a *copy/pointer mechanism* or use a much bigger pre-trained model.
2. **No self-consistency.** "i am pretty sure the moon revolves around the earth" (true) → "I do not think so. The moon revolves around the earth." The unseen lead-in "i am pretty sure" pushed the *frame* towards disagreement, while the *content* came out right. Each token is locally likely, but nothing checks that the reply as a whole makes sense.

### 3.2 Architecture benchmark: the Milestone 4 task, four encoders

Same data, embeddings, heads, loss, 12 epochs each; the threshold is chosen on val for each. "GRU" is the Milestone 3 recurrent cell applied to words.

| model (12 epochs each) | intent acc | intent macro-F1 | gate acc | gate macro-F1 | parameters | train s/epoch | latency ms/sentence |
|---|---|---|---|---|---|---|---|
| Vanilla RNN | 0.996 | 0.995 | 0.938 | 0.903 | 93,192 | 6.3 | 1.26 |
| GRU | 0.995 | 0.997 | 0.968 | 0.950 | 161,544 | 9.3 | 1.79 |
| Bi-LSTM | 0.993 | 0.996 | 0.972 | 0.956 | 443,016 | 16.4 | 2.30 |
| Transformer encoder | 0.947 | 0.958 | 0.972 | 0.952 | 374,408 | 14.2 | 1.56 |

(Milestone 4's saved Bi-LSTM, trained for 25 epochs, scored intent macro-F1 0.989 / gate macro-F1 0.985 on the same test set.)

Reading it honestly:

- **Intent is easy for everyone** (templated commands). The Transformer is lowest at 0.958. With learned attention and no built-in notion of order beyond PE, it needs more epochs (or a warm-up) to reach the same place on 6-12-word inputs.
- **The gate separates the vanilla RNN** (0.903) from the gated models (~0.95). That's the long-range dependency story again: "not" and "if" have to survive several words.
- **Speed on CPU is not where Transformers shine here.** With 8-word sentences there's almost nothing to parallelise, so the recurrent models are just as fast.

### 3.3 Where the Transformer's speed comes from: sequence length

One training step (forward + backward), batch 16, width 128, 2 layers, on the laptop CPU:

| layer | 16 tokens | 64 tokens | 256 tokens | 1024 tokens |
|---|---|---|---|---|
| Vanilla RNN | 5 ms | 19 ms | 115 ms | 430 ms |
| GRU | 19 ms | 70 ms | 279 ms | 1087 ms |
| LSTM | 10 ms | 23 ms | 91 ms | 319 ms |
| Transformer encoder | 10 ms | 22 ms | 67 ms | 499 ms |

Recurrent time grows linearly with length, because the steps are strictly sequential. The Transformer is the fastest at 256 tokens, but its attention matrix grows with length², and at 1024 tokens on a CPU it falls behind the (highly optimised) LSTM kernel. A CPU has only a few cores to parallelise over. On a **GPU** with thousands of cores, the Transformer's handful of big matrix multiplications all run at once, while the RNN still has to wait for step t−1 before computing step t. That's the regime where Transformers train dramatically faster.

---

## 4. How attention, masking and position work together

1. **Positional encoding** gives each token "who am I" *and* "where am I", because self-attention otherwise treats the sequence as a bag of words.
2. **Multi-head self-attention** lets every token gather information from every other token **in one step**, whatever the distance: the `<alastor>` tag at position 0 reaches the 20th word of the reply directly, with no chain of hidden states in between. Each head learns its own kind of relation.
3. **The causal mask** makes the decoder honest. During training it sees the whole reply at once, but each position can only use the words before it, so what it learns is exactly what it can do at generation time, one token at a time. Padding masks make sure batch padding is never read.
4. **Cross-attention** joins the two halves: each reply position asks the encoded request "which of your words do I need now?". When you said "remind me to water the plants", it points at "water" and then at "the plants".

## 5. Why Transformers parallelise training better than RNN/GRU/LSTM

An RNN, GRU or LSTM computes h_t = f(h_{t−1}, x_t). You can't start step t until step t−1 is finished, so a 1,000-token sequence is 1,000 sequential steps, however much hardware you have. Gates fix *gradient flow*, not this.

In a Transformer layer, no position depends on another position's output *from the same layer*. All the queries, keys and values for the whole sequence are computed in a few large matrix multiplications, and attention for every position is computed at once. With teacher forcing plus the causal mask, even the decoder trains on every target position in one pass. The sequential depth is the number of layers (3 here), not the sequence length. The costs: attention memory and compute grow with length², and generation is still one token at a time.

---

## 6. Things to try

- **Top-k vs greedy**: `/sample`, then ask the same thing several times. When does sampling pick a *wrong* reply?
- **Ablate the mode tag**: give `<intent_none>` and see whether style still follows the mode. (It should, since mode is a separate tag.)
- **Copy mechanism**: add a pointer-generator head (mix "generate from vocabulary" with "copy a source token" using the cross-attention weights) and rerun the held-out negation tests ("…is not vienna").
- **Train the Transformer encoder longer, or with warm-up**, and see whether it catches up on intent.
- **Key/value caching** in `generate` so each step only computes the newest position, then measure latency again.

## 7. What's next

The live loop: microphone → VAD (Milestone 2) → ASR → word-by-word Bi-LSTM gate + intent (Milestone 4) and GRU tone (Milestone 3) → Transformer reply (Milestone 5) → radio voice (Milestone 1).
