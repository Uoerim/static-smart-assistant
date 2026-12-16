from __future__ import annotations

import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..dialogue_data import (BOS, EOS, PAD, UNK, Pair, Turn, Vocab, is_alastor_style, make_pairs, source_tokens,
                             tokenize)
from ..paths import CHECKPOINT_DIR

DIALOGUE_PATH = CHECKPOINT_DIR / "transformer_dialogue.pt"


class PositionalEncoding(nn.Module):
    """Adds sin/cos waves of different wavelengths so each position gets a unique, smoothly varying signature:

    PE[pos, 2i] = sin(pos / 10000^(2i/d)),   PE[pos, 2i+1] = cos(pos / 10000^(2i/d))
    """

    def __init__(self, d_model: int, max_len: int = 256, dropout: float = 0.1):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        frequency = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * frequency)
        pe[:, 1::2] = torch.cos(position * frequency)
        self.register_buffer("pe", pe, persistent=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:x.size(1)])


def causal_mask(length: int) -> torch.Tensor:
    """True above the diagonal = "may not look at": position t only attends to positions <= t."""
    return torch.triu(torch.ones(length, length, dtype=torch.bool), diagonal=1)


def encoder_stack(d_model: int, nhead: int, layers: int, feedforward: int, dropout: float) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(d_model, nhead, feedforward, dropout, batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False)


def decoder_stack(d_model: int, nhead: int, layers: int, feedforward: int, dropout: float) -> nn.TransformerDecoder:
    layer = nn.TransformerDecoderLayer(d_model, nhead, feedforward, dropout, batch_first=True, norm_first=True)
    return nn.TransformerDecoder(layer, layers, norm=nn.LayerNorm(d_model))


class TransformerGate(nn.Module):
    """Encoder-only Transformer with the same two heads as Milestone 4's Bi-LSTM, for the benchmark."""

    def __init__(self, vocab_size: int, num_intents: int, d_model: int = 128, nhead: int = 4, num_layers: int = 2,
                 dim_feedforward: int = 256, dropout: float = 0.1, pad_id: int = 0):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        nn.init.normal_(self.embedding.weight, std=d_model ** -0.5)
        self.position = PositionalEncoding(d_model, dropout=dropout)
        self.encoder = encoder_stack(d_model, nhead, num_layers, dim_feedforward, dropout)
        self.intent_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * d_model, d_model), nn.ReLU(),
                                         nn.Linear(d_model, num_intents))
        self.gate_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * d_model, d_model), nn.ReLU(),
                                       nn.Linear(d_model, 1))

    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        padding = torch.arange(tokens.size(1))[None, :] >= lengths[:, None]
        x = self.position(self.embedding(tokens) * math.sqrt(self.d_model))
        h = self.encoder(x, src_key_padding_mask=padding)
        keep = (~padding).unsqueeze(-1)
        mean = (h * keep).sum(dim=1) / lengths[:, None]
        peak = h.masked_fill(~keep, float("-inf")).max(dim=1).values
        summary = torch.cat([mean, peak], dim=-1)
        return self.intent_head(summary), self.gate_head(summary).squeeze(-1)


class DialogueTransformer(nn.Module):
    """Encoder-decoder nn.Transformer. Source and target share one vocabulary, one embedding table and the output
    projection (weight tying), so the model can copy words like "feed the cat" from the request into the reply."""

    def __init__(self, vocab_size: int, d_model: int = 128, nhead: int = 4, num_encoder_layers: int = 3,
                 num_decoder_layers: int = 3, dim_feedforward: int = 256, dropout: float = 0.1, pad_id: int = 0):
        super().__init__()
        self.config = dict(vocab_size=vocab_size, d_model=d_model, nhead=nhead,
                           num_encoder_layers=num_encoder_layers, num_decoder_layers=num_decoder_layers,
                           dim_feedforward=dim_feedforward, dropout=dropout, pad_id=pad_id)
        self.d_model = d_model
        self.pad_id = pad_id
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        nn.init.normal_(self.embedding.weight, std=d_model ** -0.5)
        self.position = PositionalEncoding(d_model, dropout=dropout)
        self.transformer = nn.Transformer(
            d_model, nhead, batch_first=True,
            custom_encoder=encoder_stack(d_model, nhead, num_encoder_layers, dim_feedforward, dropout),
            custom_decoder=decoder_stack(d_model, nhead, num_decoder_layers, dim_feedforward, dropout),
        )
        self.output = nn.Linear(d_model, vocab_size)
        self.output.weight = self.embedding.weight

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        """Embeddings start at std 1/sqrt(d) (sensible logits through the tied output layer); scaling by sqrt(d)
        brings them back to unit size so the positional encoding doesn't drown them out."""
        return self.position(self.embedding(ids) * math.sqrt(self.d_model))

    def forward(self, source: torch.Tensor, target_in: torch.Tensor) -> torch.Tensor:
        """Teacher forcing: every target position is predicted in parallel from the true previous tokens."""
        return self.output(self.transformer(
            self.embed(source), self.embed(target_in),
            tgt_mask=causal_mask(target_in.size(1)), tgt_is_causal=True,
            src_key_padding_mask=source == self.pad_id,
            tgt_key_padding_mask=target_in == self.pad_id,
            memory_key_padding_mask=source == self.pad_id,
        ))

    def encode(self, source: torch.Tensor) -> torch.Tensor:
        return self.transformer.encoder(self.embed(source), src_key_padding_mask=source == self.pad_id)

    def decode_step(self, target_in: torch.Tensor, memory: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        h = self.transformer.decoder(self.embed(target_in), memory, tgt_mask=causal_mask(target_in.size(1)),
                                     tgt_is_causal=True, memory_key_padding_mask=source == self.pad_id)
        return self.output(h[:, -1])


def pad_ids(sequences: list[list[int]], pad_id: int) -> torch.Tensor:
    batch = torch.full((len(sequences), max(len(s) for s in sequences)), pad_id, dtype=torch.long)
    for i, s in enumerate(sequences):
        batch[i, :len(s)] = torch.tensor(s, dtype=torch.long)
    return batch


class DialogueModel:
    """Network + vocabulary, with autoregressive decoding (greedy or top-k sampling)."""

    def __init__(self, model: DialogueTransformer, vocab: Vocab):
        self.model = model.eval()
        self.vocab = vocab
        self.banned = [vocab.id(t) for t in (PAD, BOS, UNK)]

    @torch.no_grad()
    def generate(self, sources: list[list[str]], max_len: int = 40, top_k: int = 0, temperature: float = 1.0,
                 seed: int | None = None) -> list[list[str]]:
        """Greedy (top_k=0): always the most likely next token. Top-k: sample among the k most likely,
        after dividing logits by `temperature` (lower = safer, higher = more varied)."""
        self.model.eval()
        generator = torch.Generator().manual_seed(seed) if seed is not None else None
        bos, eos, pad = self.vocab.id(BOS), self.vocab.id(EOS), self.vocab.id(PAD)
        source = pad_ids([self.vocab.encode(s) for s in sources], pad)
        memory = self.model.encode(source)
        output = torch.full((len(sources), 1), bos, dtype=torch.long)
        finished = torch.zeros(len(sources), dtype=torch.bool)
        for _ in range(max_len):
            logits = self.model.decode_step(output, memory, source) / temperature
            logits[:, self.banned] = float("-inf")
            if top_k:
                values, candidates = logits.topk(top_k, dim=-1)
                picked = torch.multinomial(torch.softmax(values, dim=-1), 1, generator=generator)
                next_id = candidates.gather(1, picked)
            else:
                next_id = logits.argmax(dim=-1, keepdim=True)
            next_id[finished] = pad
            output = torch.cat([output, next_id], dim=1)
            finished |= next_id.squeeze(1) == eos
            if finished.all():
                break
        replies = []
        for row in output[:, 1:].tolist():
            tokens = self.vocab.decode(row)
            replies.append(tokens[:tokens.index(EOS)] if EOS in tokens else [t for t in tokens if t != PAD])
        return replies

    def reply(self, mode: str, tone: str, intent: str, utterance: str, interrupted: bool = False,
              top_k: int = 0, temperature: float = 1.0) -> list[str]:
        return self.generate([source_tokens(mode, tone, intent, utterance, interrupted)], top_k=top_k,
                             temperature=temperature)[0]

    def save(self, path: Path = DIALOGUE_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": self.model.config, "state_dict": self.model.state_dict(),
                    "vocab": self.vocab.tokens}, path)

    @staticmethod
    def load(path: Path = DIALOGUE_PATH) -> DialogueModel:
        checkpoint = torch.load(path, weights_only=True)
        model = DialogueTransformer(**checkpoint["config"])
        model.load_state_dict(checkpoint["state_dict"])
        return DialogueModel(model, Vocab(checkpoint["vocab"]))


def _batch(pairs: list[Pair], vocab: Vocab) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pad, bos, eos = vocab.id(PAD), vocab.id(BOS), vocab.id(EOS)
    source = pad_ids([vocab.encode(p.source) for p in pairs], pad)
    targets = [vocab.encode(p.target) for p in pairs]
    target_in = pad_ids([[bos] + t for t in targets], pad)
    target_out = pad_ids([t + [eos] for t in targets], pad)
    return source, target_in, target_out


@torch.no_grad()
def teacher_forced_metrics(dialogue: DialogueModel, pairs: list[Pair], batch_size: int = 256) -> tuple[float, float]:
    """Mean cross-entropy per target token and next-token accuracy, given the true previous tokens."""
    dialogue.model.eval()
    pad = dialogue.vocab.id(PAD)
    total_loss = correct = count = 0.0
    for first in range(0, len(pairs), batch_size):
        source, target_in, target_out = _batch(pairs[first:first + batch_size], dialogue.vocab)
        logits = dialogue.model(source, target_in)
        mask = target_out != pad
        total_loss += nn.functional.cross_entropy(logits[mask], target_out[mask], reduction="sum").item()
        correct += (logits.argmax(-1)[mask] == target_out[mask]).sum().item()
        count += mask.sum().item()
    return total_loss / count, correct / count


def _contains(haystack: list[str], needle: str) -> bool:
    return f" {' '.join(tokenize(needle))} " in f" {' '.join(haystack)} "


def evaluate_replies(dialogue: DialogueModel, pairs: list[Pair], batch_size: int = 128) -> dict[str, object]:
    """Greedy-decodes every pair and checks it against what a correct reply must be or contain."""
    generated = []
    for first in range(0, len(pairs), batch_size):
        generated += dialogue.generate([p.source for p in pairs[first:first + batch_size]])
    valid, style, fixes, slots, by_category = [], [], [], [], {}
    for pair, reply in zip(pairs, generated):
        allowed = {" ".join(tokenize(r)) for r in pair.turn.replies(pair.mode, pair.tone)}
        ok = " ".join(reply) in allowed
        valid.append(ok)
        by_category.setdefault(pair.turn.category, []).append(ok)
        style.append(is_alastor_style(reply) == (pair.mode == "alastor"))
        if pair.turn.fixes:
            fixes.append(any(_contains(reply, fix) for fix in pair.turn.fixes))
        slot_values = [v.strip() for k, v in pair.turn.slots if k in ("d", "task", "city") and v.strip()]
        if slot_values:
            slots.append(all(_contains(reply, v) for v in slot_values))
    return {
        "valid": float(np.mean(valid)), "style": float(np.mean(style)),
        "fix": float(np.mean(fixes)) if fixes else float("nan"),
        "slots": float(np.mean(slots)) if slots else float("nan"),
        "by_category": {k: (float(np.mean(v)), len(v)) for k, v in sorted(by_category.items())},
        "samples": list(zip(pairs, generated)),
    }


def reply_latency_ms(dialogue: DialogueModel, pairs: list[Pair], count: int = 50) -> float:
    times = []
    for pair in pairs[:count]:
        start = time.perf_counter()
        dialogue.generate([pair.source])
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times))


def train_dialogue(train_turns: list[Turn], val_pairs: list[Pair], vocab: Vocab, epochs: int = 20,
                   batch_size: int = 64, lr: float = 5e-4, warmup_steps: int = 400, clip_norm: float = 1.0,
                   label_smoothing: float = 0.1, eval_size: int = 400, seed: int = 0,
                   **model_kwargs) -> DialogueModel:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = DialogueTransformer(len(vocab), pad_id=vocab.id(PAD), **model_kwargs)
    dialogue = DialogueModel(model, vocab)
    pad = vocab.id(PAD)
    loss_fn = nn.CrossEntropyLoss(ignore_index=pad, label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=0.01)
    steps_per_epoch = math.ceil(len(make_pairs(train_turns, random.Random(0))) / batch_size)
    total_steps = epochs * steps_per_epoch

    def schedule(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        return 0.5 * (1 + math.cos(math.pi * (step - warmup_steps) / max(1, total_steps - warmup_steps)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    eval_pairs = random.Random(seed).sample(val_pairs, min(eval_size, len(val_pairs)))
    print(f"  vocabulary {len(vocab)} tokens, {sum(p.numel() for p in model.parameters()):,} parameters")

    best_score, best_state = (-1.0, 0.0), None
    for epoch in range(1, epochs + 1):
        model.train()
        pairs = make_pairs(train_turns, rng, intent_dropout=0.1)
        rng.shuffle(pairs)
        start, total_loss, tokens, grad_norms = time.perf_counter(), 0.0, 0, []
        for first in range(0, len(pairs), batch_size):
            source, target_in, target_out = _batch(pairs[first:first + batch_size], vocab)
            logits = model(source, target_in)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), target_out.reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            grad_norms.append(float(nn.utils.clip_grad_norm_(model.parameters(), clip_norm)))
            optimizer.step()
            scheduler.step()
            n = int((target_out != pad).sum())
            total_loss += loss.item() * n
            tokens += n
        train_seconds = time.perf_counter() - start
        val_loss, val_acc = teacher_forced_metrics(dialogue, val_pairs)
        valid = evaluate_replies(dialogue, eval_pairs)["valid"]
        print(f"  epoch {epoch:2d}  train loss {total_loss / tokens:.3f}  val loss {val_loss:.3f} "
              f"(perplexity {math.exp(val_loss):.2f})  val token acc {val_acc:.3f}  valid replies {valid:.3f}  "
              f"grad norm {np.median(grad_norms):.2f}  lr {scheduler.get_last_lr()[0]:.1e}  "
              f"({train_seconds:.0f}s, {tokens / train_seconds:.0f} tok/s)", flush=True)
        score = (valid, -val_loss)
        if score > best_score:
            best_score, best_state = score, {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    print(f"  kept the epoch with the most valid greedy replies on val: {best_score[0]:.3f}")
    return dialogue
