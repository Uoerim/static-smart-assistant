# Milestone 4, explained: a Bi-LSTM that knows what you want and when you're wrong

Milestones 2 and 3 listened to *sound*. Milestone 4 works on *words*. It reads the text of what you say and answers two questions at once:

1. **Intent**: what do you want? `set_timer`, `get_time`, `set_reminder`, `chitchat`, `persona_switch`, or are you making a `statement` or asking a `question`?
2. **Interruption**: are you, right now, mid-sentence, *claiming* something false or absurd? If so, Alastor cuts in with "Na-na-naaa! Hold your tongue, my dear!"

```
proj/
├── assistant/
│   ├── nlp_data.py            tokenizer, vocabulary, the "fact world", sentence + prefix generation, splits
│   └── models/
│       └── bilstm_gate.py     2-layer Bi-LSTM with two heads, metrics, threshold choice, streaming policy
├── train_milestone4.py        build data -> train -> test metrics broken down by kind of sentence
└── test_milestone4.py         offline suite, live typing with interruptions, speech-pace replay
```

No audio here: the input is text. A later milestone will put speech recognition (ASR) in front of it. The live modes simulate that by feeding words one at a time, the way ASR delivers them.

---

## 0. Running it (works on the laptop)

This milestone needs only PyTorch, so it trains on the laptop in about 7 minutes, even under x64 emulation:

```powershell
.\.venv-x64\Scripts\python.exe train_milestone4.py
.\.venv-x64\Scripts\python.exe test_milestone4.py
```

Menu: `1` offline suite, `2` live typing (re-scored after every word, the clip plays when it fires), `3` replay a sentence at speaking pace and watch it get cut off. `--offline` runs option 1 and exits. On the PC use `.venv` instead of `.venv-x64`.

---

## 1. Text in, numbers out: `tokenize` and `Vocabulary`

**Tokenizing** turns `"It isn't true that the sky's green, 5 times!"` into a list of tokens:

1. lowercase, and curly apostrophes become straight ones;
2. **expand contractions**: `isn't → is not`, `can't → can not`, `what's → what is`. Without this, "isn't" and "is not" would be two unrelated tokens and the model would have to learn negation twice;
3. keep only runs of letters or digits, which drops punctuation (ASR doesn't produce it reliably anyway);
4. replace every number with `<num>`: "set a timer for 7 minutes" and "for 45 minutes" mean the same thing to the intent.

**The vocabulary** maps each token to an integer id. Two special ids: `<pad>` = 0 fills short sentences in a batch, and `<unk>` = 1 stands for any word not seen in training. It's built from the **training split only**: a word that only appears in the test set *should* be unknown, because that's the real situation with new users.

**Word dropout.** During training, 10% of words are randomly replaced by `<unk>`. The model learns not to depend on any single word, and learns what to do with words it doesn't know. That matters for ASR mistakes and for new phrasing.

**Embeddings.** `nn.Embedding(331, 64)` is a learnable table: row *i* is a 64-number vector for word *i*. Words used in similar ways ("hot"/"cold", "paris"/"london") drift towards similar vectors during training. The LSTM never sees words, only these vectors.

---

## 2. The dataset (`nlp_data.py`)

There's no public dataset of "assistant commands + true/false claims + their mid-sentence prefixes + hypotheticals", so we generate one. The interesting part is *how*: every label comes from rules you can read, not from hand-labelling.

### 2.1 Commands

Templates with slots, e.g. `"remind me to {task} {when}"`, with polite openers ("hey alastor", "could you"...). 5 command intents × 6-18 templates × random slot values.

### 2.2 The fact world

`FACTS` is a small hand-written world: 59 subject+relation pairs (9 of them absurd), each with objects that make it **true** or **false**:

```python
("orbits", "the earth", ["the sun"], ["the moon", "mars"])
("orbits", "the sun",   [],          ["the earth", "the moon"])
("can",    "rocks",     [],          ["think", "sing", "dance"])   absurd
```

Each relation has four grammatical forms. That's why they live in `RELATIONS`: "the sun **revolves** around", "does the sun **revolve** around", "if the sun **revolved** around".

From every (subject, relation, object) we generate:

| kind | example | interrupt? | intent |
|---|---|---|---|
| true / false / absurd | "i heard that the sun revolves around the earth" | false/absurd only | statement |
| negated | "the sun does **not** revolve around the earth" · "**it is not true that** fire is hot" | flips the truth | statement |
| hypothetical | "**if** the sun revolved around the earth what would happen" · "**suppose** the sky is green" | never | question/statement |
| question | "does the sun revolve around the earth" · "is it true that…" | never | question |

### 2.3 Prefixes: what "mid-sentence" means

Speech arrives one word at a time, so we also train on every **prefix** of every sentence. How do we label "the sun revolves around the"? With a rule over the whole generated world:

> **A prefix is an interruption only when every sentence in the world that continues it is false or absurd** (and it has at least 3 words).

- "the sun revolves around the" → its only continuations are "…the earth" and "…the moon", both false → **interrupt**.
- "the earth revolves around the" → could still end in "sun" (true) → **wait**.
- "if the sun revolved around the" → every continuation is hypothetical → **never**.
- "the sun does not revolve around the" → continuations are true → **silent**.

That's the *commit point*: the earliest moment a listener could fairly object. Note that it's relative to our world: in reality the sun does revolve around the galactic centre, but that object isn't in `FACTS`.

### 2.4 Splits that test something real

A random split would put "the sky is green" in train and "i think the sky is green" in test, and the test would just measure memory. Instead:

- **Lead-in phrases are split.** "i think", "did you know that"… are train-only; "i read that", "fun fact" are val-only; "honestly", "i am pretty sure" are **test-only** (and mostly `<unk>` words to the model).
- **Composition is held out.** For 40% of the facts, the negated, hypothetical and question forms appear *only* in val/test. To get "a spider does not have six legs" right, the model must combine *knowing the fact* (learned from plain statements) with *how "not" works* (learned from other facts).
- **Duplicates are removed by token sequence**, so "at 5 pm" in train and "at 7 pm" in test (both `at <num> pm`) can't leak.
- **Balancing**: the training split oversamples every intent up to the size of the largest, so commands aren't drowned out by statements. Val/test stay natural, which is why we report **macro-F1**.

---

## 3. The model (`models/bilstm_gate.py`)

```
word ids ──> Embedding 64 ──> dropout
        ──> LSTM layer 1  →→→ forward 96  +  ←←← backward 96
        ──> dropout ──> LSTM layer 2  →→→ 96  +  ←←← 96
                           │
     [ last forward state h→_T  |  last backward state h←_1  |  max over time ]   = 4 × 96 = 384
          │                                                    │
   intent head: Linear 384→96, ReLU, Linear→7            gate head: Linear 384→96, ReLU, Linear→1
   softmax → intent probabilities                          sigmoid → interruption score 0..1
```

- **`h→_T`**: the forward LSTM's state after reading the *whole* phrase left to right: "what everything so far adds up to".
- **`h←_1`**: the backward LSTM's state after reading right to left, ending at the first word: the same summary, but the *newest* word was read *first*.
- **Max over time** catches "one strongly suspicious moment anywhere".
- **Two heads, one body**: the intent and gate tasks share the embeddings and LSTM. Knowing "this is a hypothetical question" helps both, and it's half the compute.

**Training** (`train_gate`):

| choice | why |
|---|---|
| loss = cross-entropy(intent) + BCE-with-logits(gate) | one loss per head, summed so both shape the shared LSTM |
| `pos_weight` = negatives/positives in BCE | only ~8% of training items should interrupt; without the weight, "never interrupt" would be 92% accurate |
| Adam lr 2e-3, batch 64, 25 epochs | |
| dropout 0.3 + word dropout 0.1 | the dataset is templated; both stop the model memorising exact strings |
| **gradient clipping at 1.0** | LSTMs are much more stable than vanilla RNNs, but a rare batch can still spike. Clipping caps the step size |
| best epoch = best mean of val intent macro-F1 and gate macro-F1 | |
| threshold chosen on val | the score where the gate's macro-F1 on val is highest (0.21 here), saved in the checkpoint like Milestone 2's HMM threshold |

**Macro-F1.** For each class, F1 = 2·precision·recall / (precision + recall); macro-F1 is their plain average. Accuracy lets a big class hide a small one. Macro-F1 makes "persona_switch with 33 examples" count as much as "statement with 432".

### 3.1 Streaming and debouncing

`GateClassifier.stream(text)` scores *every prefix*: word 1, words 1-2, words 1-3… That's exactly what live ASR gives you. A bidirectional model can't be updated one word at a time (the backward direction has to start again from the new last word), so we re-run it on the whole prefix. For a 15-word sentence that's microseconds.

`interruption_point()` decides when to actually interrupt. **One word over the threshold is not enough** mid-sentence: in testing, "so my teacher said the moon…" spiked to 0.79 on "moon" because "teacher" and "said" were unknown words, then fell back to 0.00. So it takes **two words in a row** over the threshold, or **the sentence ending** over it. The cost is at most one word of delay ("the sun revolves *around*" instead of "the sun revolves"). This is the same idea as Milestone 3's live mode waiting 700 ms of quiet before deciding a phrase had ended.

---

## 4. Why an LSTM, and what the cell state does

Recall the vanilla RNN (Milestone 2): `h_t = tanh(W x_t + U h_{t-1})`. Each step multiplies the past by `U` and squashes it, so the influence of word 1 on word 10 decays roughly exponentially. The GRU (Milestone 3) added a gated shortcut. The LSTM goes further and keeps **two** states:

```
f_t = σ(W_f x_t + U_f h_{t-1} + b_f)        forget gate   (what to erase from memory)
i_t = σ(W_i x_t + U_i h_{t-1} + b_i)        input gate    (what to write)
g_t = tanh(W_g x_t + U_g h_{t-1} + b_g)     candidate     (what could be written)
o_t = σ(W_o x_t + U_o h_{t-1} + b_o)        output gate   (what to reveal this step)

c_t = f_t ⊙ c_{t-1} + i_t ⊙ g_t             cell state: the long-term memory
h_t = o_t ⊙ tanh(c_t)                       hidden state: what the rest of the network sees
```

**The cell state is a conveyor belt.** The update to `c` is *additive*: old memory times a forget factor, plus new content. There's no weight matrix and no squashing on the path from `c_{t-1}` to `c_t`, so the gradient flowing back along it is just multiplied by `f_t`. If the forget gate learns to stay near 1 for a unit, that unit holds a fact for as long as needed, and gradients reach far back without vanishing. (This additive path is what LSTMs were invented for, in 1997.)

**How that preserves "if" and "not":**

- **"if" at the start.** On reading "if", some units' input gates open and write a "this is hypothetical" flag into the cell; their forget gates then stay ≈1 for the rest of the clause. Eight words later, when "...revolved around the earth" would normally scream *false*, the flag is still in `c_t` unchanged, and the gate head sees both. A vanilla RNN would have overwritten "if" with "revolved around the earth" long before.
- **Negation.** "the earth does **not** revolve around the sun": "not" writes a "flip the verdict" bit that must survive until "sun" arrives, four words later. In "**it is not true that** fire is hot", the gap is five words and the flip applies to a whole clause.
- **The output gate** lets a unit *hold* the flag without *showing* it: `o_t` can be near 0 while the clause is still ambiguous and open when the decisive word arrives. A GRU has no separate exposed/hidden split. Its `h` is both memory and output.

Our results show this is learnable but not perfect. The hardest cases are exactly the long-range ones: negations of held-out facts, and "it is not true that…" wrapped around a whole clause (see §6).

## 5. Why bidirectional helps with partial phrases

A forward LSTM reads "the sun revolves around the" left to right. By the end its memory mixes everything, and early decisions ("the" was just a word) can't be revised. The **backward LSTM reads the prefix right to left**, so:

- **The newest word gets the freshest representation.** In a live prefix, the last word is the most important: it's the word that might have just made the sentence false. The backward pass reads it *first*, at full strength, before any decay.
- **Every word is seen in context from both sides.** At "sun", the backward state already knows "revolves around the" follows; at "earth", the forward state knows "if" came first. Each position's output `[h→_t, h←_t]` is "this word, given everything before *and* after it in the prefix so far".
- **Prefixes end abruptly.** "the capital of france is" is a fine prefix, and "…is london" is not. The backward direction starts exactly at the cut-off point, so it learns what kind of word *ends* a prefix (a dangling "the" or "is" versus a committed object) directly.

The price: the backward direction needs the whole input, so it can't be updated word by word in constant time. We re-run it on every new word, which is fine for sentence-length input. For hour-long streams you'd use a unidirectional model, or a bidirectional one over a sliding window.

---

## 6. Results (laptop, x64 emulation, CPU)

```
train: 14868 sentences (after oversampling commands) + 5722 prefixes (530 interruptions)
val:     946 sentences + 1328 prefixes          test: 738 sentences + 1135 prefixes
vocabulary 331 words, 443,016 parameters, ~16 s per epoch, 25 epochs = 403 s
best epoch: mean of val macro-F1s 0.985        threshold chosen on val: 0.21
```

| test set | accuracy | macro-F1 |
|---|---|---|
| intent (complete sentences) | 0.985 | 0.989 |
| interruption gate (sentences + prefixes) | 0.991 | 0.985 |

Gate behaviour on the test split, by kind of sentence:

| kind | should | n | fired |
|---|---|---|---|
| command | stay silent | 198 | 0.0% |
| true (with unseen lead-ins) | stay silent | 118 | 1.7% |
| false (with unseen lead-ins) | interrupt | 192 | 100% |
| absurd | interrupt | 32 | 100% |
| negated, now false | interrupt | 12 | 91.7% |
| **negated, now true** | stay silent | 24 | **29.2%** |
| hypothetical (held-out facts) | stay silent | 108 | 0.0% |
| question (held-out facts) | stay silent | 54 | 0.0% |
| prefix, committed to false | interrupt | 111 | 99.1% |
| prefix, still undecided | stay silent | 1024 | 0.6% |

Offline suite: **30/31**. In the live test, the gate fired after "…the sun revolves around" in a long replayed sentence, and stayed silent through "so my teacher said the moon is made of rock" and "what if the moon were made of cheese".

### What to learn from it

1. **Intent is easy here, the gate is not.** Intent macro-F1 hit 1.00 on validation by epoch 2. Templated commands are very separable. Real users phrase things far more freely, so treat 0.989 as "the pipeline works", not "intent is solved". The gate took ~19 epochs to plateau.
2. **"If" was learned compositionally; "not" only partly.** Hypotheticals of facts the model *never saw in hypothetical form* stayed silent 100% of the time: "if/what if/suppose → no claim" transfers to any content. Negation is harder, because the model must know the fact *and* flip it. "X does not …" where X is false (so the sentence is true) still fired 29% of the time on held-out facts. The offline failure was this kind: "it is not true that the sky is green" scored 0.29, just over the low 0.21 threshold.
3. **A low threshold trades false alarms for catching everything.** 0.21 maximised val macro-F1, but every extra false alarm is Alastor interrupting a correct sentence, which is annoying. A real assistant might pick a higher threshold on purpose: a missed falsehood costs less than a rude interruption.
4. **It only knows its own world.** "the capital of peru is lima" (true) fired at 0.92: Peru isn't in `FACTS`, and the model learned that "the capital of <unknown> is <unknown>" usually turned out false in training. A Bi-LSTM trained from scratch can only memorise the facts you give it. It has no knowledge of the world. That's the main motivation for the next milestone: Transformers pre-trained on huge text corpora come with general knowledge built in.
5. **Unknown words cause spikes, and policy handles them.** The "teacher said the moon" spike showed why a single-frame decision is fragile. Debouncing (two words in a row) fixed it without retraining. Real-time systems almost always have a decision policy on top of the model.
6. **Gradient norms stayed calm** (median 1.2 at the start, 0.3 by the end), with clipping as a safety net rather than a crutch.

---

## 7. Things to try

- **Raise the threshold** to 0.5 or 0.7 in the checkpoint (or add a `--threshold` flag) and rerun the offline suite: count how many interruptions you lose versus how many false alarms disappear.
- **More negation data**: add frames like "it is false that", "nobody thinks", "no way". Does the negated-but-true error rate drop?
- **Unidirectional ablation**: `bidirectional=False` (and halve the summary size). Compare prefix accuracy, and the word at which falsehoods fire.
- **Grow the world**: add a relation (e.g. `"is_bigger_than"`) and 10 facts, retrain, and check that the prefix labels behave (`train_milestone4.py` prints the counts).
- **Plug in real speech**: run a small offline ASR model (e.g. Whisper tiny or Vosk) on the microphone, feed its partial transcripts into `GateClassifier.stream`, and call `interruption_point` on each update.

## 8. What's next

The Transformer milestone replaces the from-scratch LSTM with self-attention, and ideally a pre-trained model that brings real-world knowledge, fixing lesson 4. It also has to stay fast enough to interrupt mid-sentence.
