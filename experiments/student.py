"""Controlled character BiLSTM ablation with label supervision and BERT distillation."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

from experiments.common import RUN, SEED, load, macro_f1, read, save, seed_all, targets
from router.labels import CODES

EMBED, HIDDEN = 128, 96
MODES = ("hard", "soft", "distilled")
BATCH, EXTRA, TEMP, HARD_WEIGHT = 32, 50, 2.5, 0.40


def embeddings(base, train, unlabeled):
    """PCA of the original unadapted word table. Same initialization in all arms."""
    alphabet = sorted({c for row in train + unlabeled for c in row["text"]})
    vocab = {key: i + 2 for i, key in enumerate(alphabet)}
    tokens = {s: i for i, s in enumerate(read(base / "vocab.txt").splitlines())}
    with safe_open(str(base / "model.safetensors"), framework="numpy") as f:
        table = f.get_tensor("bert.embeddings.word_embeddings.weight")
        matrix = table[[tokens.get(ch, tokens["[UNK]"]) for ch in alphabet]].astype(np.float64)
    centered = matrix - matrix.mean(0)
    _, vectors = np.linalg.eigh(centered.T @ centered)
    basis = vectors[:, -EMBED:]
    # Remove the arbitrary sign of each eigenvector for stable initialization.
    basis *= np.sign(basis[np.abs(basis).argmax(axis=0), np.arange(EMBED)])
    reduced = centered @ basis
    reduced /= np.maximum(np.linalg.norm(reduced, axis=1, keepdims=True), 1e-8)
    init = torch.zeros((len(vocab) + 2, EMBED))
    init[2:] = torch.as_tensor(reduced * math.sqrt(EMBED), dtype=torch.float32)
    return init, vocab


class Student(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.embedding = nn.Embedding(size, EMBED, padding_idx=0)
        self.drop = nn.Dropout(0.20)
        self.lstm = nn.LSTM(EMBED, HIDDEN, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(
            nn.LayerNorm(HIDDEN * 4), nn.Dropout(0.25), nn.Linear(HIDDEN * 4, len(CODES))
        )

    def forward(self, x, lengths=None):
        emb = self.drop(self.embedding(x))
        if lengths is None:
            # ONNX deployment is batch=1 without padding, avoiding pack/sort.
            out, _ = self.lstm(emb)
            pooled = torch.cat((out.mean(1), out.amax(1)), 1)
        else:
            packed = pack_padded_sequence(emb, lengths, batch_first=True, enforce_sorted=False)
            packed_out, _ = self.lstm(packed)
            out, _ = pad_packed_sequence(packed_out, batch_first=True)
            valid = x.ne(0).unsqueeze(-1)
            mean = out.sum(1) / lengths.to(out.device).unsqueeze(1)
            maximum = out.masked_fill(~valid, -1e4).amax(1)
            pooled = torch.cat((mean, maximum), 1)
        return self.head(pooled)


def chars(rows, vocab):
    return [
        torch.tensor([vocab.get(c, 1) for c in r["text"]] or [1], dtype=torch.long) for r in rows
    ]


def predict_batch(model, examples, device):
    lengths = torch.as_tensor([len(s) for s in examples], dtype=torch.long)
    return model(pad_sequence(examples, batch_first=True).to(device), lengths)


@torch.inference_mode()
def predict(model, rows, vocab, device, batch_size=64):
    model.eval()
    encoded = chars(rows, vocab)
    return torch.cat(
        [
            predict_batch(model, encoded[i : i + batch_size], device).cpu()
            for i in range(0, len(rows), batch_size)
        ]
    ).numpy()


def restore(mode, device):
    vocab = json.loads(read(RUN / "vocab.json"))
    model = Student(len(vocab) + 2)
    model.load_state_dict(load_file(str(RUN / (mode + ".safetensors"))))
    return model.eval().to(device), vocab


def soft_targets(split, rows):
    with np.load(RUN / f"teacher_{split}.npz", allow_pickle=False) as a:
        if a["lines"].tolist() != [r["line"] for r in rows]:
            raise ValueError("Teacher logits and data are out of order")
        return torch.softmax(torch.from_numpy(a["logits"]) / TEMP, 1)


def loss_fn(logits, hard, soft=None):
    ce = F.cross_entropy(logits[: len(hard)], hard)
    if soft is None:
        return ce
    kl = F.kl_div(F.log_softmax(logits / TEMP, dim=1), soft, reduction="batchmean") * TEMP**2
    return HARD_WEIGHT * ce + (1 - HARD_WEIGHT) * kl


def train(mode, init, vocab, train_rows, extra_rows, val, device, epochs):
    seed_all()
    model = Student(len(vocab) + 2)
    with torch.no_grad():
        model.embedding.weight.copy_(init)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=0.0002)
    x = chars(train_rows, vocab)
    u = chars(extra_rows, vocab)
    y = torch.tensor(targets(train_rows), dtype=torch.long, device=device)
    y_val = targets(val)
    soft = soft_targets("train", train_rows) if mode != "hard" else None
    extra = soft_targets("unlabeled", extra_rows) if mode == "distilled" else None
    fit = dict(
        seed=SEED,
        init="bert-base-chinese original embeddings, 128-D PCA",
        mode=mode,
        hidden=HIDDEN,
        temperature=TEMP if soft is not None else None,
        hard_weight=HARD_WEIGHT if soft is not None else 1.0,
        batch=BATCH,
        unlabeled_batch=EXTRA if extra is not None else 0,
        parameters=sum(p.numel() for p in model.parameters()),
        history=[],
    )
    best = -1.0
    t = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        rng = np.random.default_rng(SEED + epoch)
        order = rng.permutation(len(x))
        extra_order = rng.permutation(len(u))
        total = 0.0
        for i, start in enumerate(range(0, len(x), BATCH)):
            ids = order[start : start + BATCH]
            seq = [x[z] for z in ids]
            probs = soft[ids] if soft is not None else None
            if extra is not None:
                more = extra_order[i * EXTRA : (i + 1) * EXTRA]
                seq.extend(u[z] for z in more)
                probs = torch.cat([probs, extra[more]])
            opt.zero_grad(set_to_none=True)
            logits = predict_batch(model, seq, device)
            loss = loss_fn(logits, y[ids], probs.to(device) if probs is not None else None)
            if not torch.isfinite(loss):
                raise ArithmeticError("non-finite student loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.detach().item() * len(ids)
        schedule.step()
        predicted = predict(model, val, vocab, device).argmax(1)
        score = macro_f1(y_val, predicted)
        entry = dict(
            epoch=epoch + 1,
            loss=round(total / len(x), 6),
            validation_macro_f1=score,
            validation_accuracy=float((predicted == y_val).mean()),
            elapsed_s=round(time.perf_counter() - t, 2),
        )
        fit["history"].append(entry)
        if score > best:
            best = score
            fit.update(best_epoch=epoch + 1, best_validation_macro_f1=best)
            save_file(
                {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
                str(RUN / (mode + ".safetensors")),
            )
        save(RUN / (mode + "_fit.json"), fit)
        print(
            f"{mode:10s} {epoch + 1:2}  val F1={score:.4f}  best={best:.4f}  elapsed={entry['elapsed_s']}s",
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bert", type=Path, default=RUN / "inputs/bert")
    p.add_argument("--device", default="cpu")
    p.add_argument("--epochs", type=int, default=18)
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    args = p.parse_args()
    torch.set_num_threads(2)
    seed_all()
    train_rows, extra, val = load("train"), load("unlabeled"), load("validation")
    init, vocab = embeddings(args.bert, train_rows, extra)
    save(RUN / "vocab.json", vocab)
    for mode in args.modes:
        train(mode, init, vocab, train_rows, extra, val, torch.device(args.device), args.epochs)


if __name__ == "__main__":
    main()
