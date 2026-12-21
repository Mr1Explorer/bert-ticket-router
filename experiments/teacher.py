"""Full-parameter fine-tuning. Selection and soft targets never read the test set."""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import (
    BertForSequenceClassification,
    BertTokenizerFast,
    get_linear_schedule_with_warmup,
)

from experiments.common import MAX_LEN, RUN, SEED, load, macro_f1, save, seed_all, targets
from experiments.corpus import digest
from experiments.prepare import FILES, REV
from router.labels import CODES

BEST = RUN / "bert"


def encode(tok, rows):
    return tok(
        [r["text"] for r in rows], truncation=True, max_length=MAX_LEN, return_token_type_ids=False
    )["input_ids"]


def pack(ids, device):
    padded = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(s, dtype=torch.long) for s in ids], batch_first=True
    )
    x = padded.to(device)
    return {"input_ids": x, "attention_mask": (x != 0).long()}


@torch.inference_mode()
def predict(model, tok, rows, device, batch_size=48):
    model.eval()
    sequences = encode(tok, rows)
    result = np.empty((len(rows), len(CODES)), dtype=np.float32)
    order = sorted(range(len(rows)), key=lambda i: len(sequences[i]))
    for start in range(0, len(order), batch_size):
        block = order[start : start + batch_size]
        batch = pack([sequences[i] for i in block], device)
        result[block] = model(**batch).logits.float().cpu().numpy()
    return result


def model_from_checkpoint(device):
    tok = BertTokenizerFast.from_pretrained(str(BEST), local_files_only=True)
    model = (
        BertForSequenceClassification.from_pretrained(str(BEST), local_files_only=True)
        .to(device)
        .eval()
    )
    if [model.config.id2label[i] for i in range(len(CODES))] != list(CODES):
        raise ValueError("BERT class order mismatch")
    return model, tok


def train(base, device, epochs=5, batch_size=16, accumulate=2):
    seed_all()
    for name, checksum in FILES.items():
        if digest(base / name) != checksum:
            raise ValueError(f"Unrecognized teacher input: {name}")
    train_rows, val_rows = load("train"), load("validation")
    tok = BertTokenizerFast.from_pretrained(str(base), local_files_only=True)
    ids = encode(tok, train_rows)
    y = torch.tensor(targets(train_rows), dtype=torch.long, device=device)
    model = BertForSequenceClassification.from_pretrained(
        str(base),
        local_files_only=True,
        use_safetensors=True,
        id2label=dict(enumerate(CODES)),
        label2id={k: i for i, k in enumerate(CODES)},
    ).to(device)
    decay, no_decay = [], []
    for name, param in model.bert.named_parameters():
        (no_decay if name.endswith("bias") or "LayerNorm." in name else decay).append(param)
    opt = torch.optim.AdamW(
        [
            {"params": decay},
            {"params": no_decay, "weight_decay": 0.0},
            {"params": model.classifier.parameters(), "lr": 1e-4, "weight_decay": 0.0},
        ],
        lr=3e-5,
        weight_decay=0.01,
        foreach=False,
    )
    loader = DataLoader(
        list(range(len(ids))),
        shuffle=True,
        batch_size=batch_size,
        generator=torch.Generator().manual_seed(SEED),
        num_workers=0,
    )
    steps = math.ceil(len(loader) / accumulate) * epochs
    scheduler = get_linear_schedule_with_warmup(opt, int(steps * 0.08), steps)
    val_y = targets(val_rows)
    started = time.perf_counter()
    best = -1.0
    info = dict(
        model="google-bert/bert-base-chinese",
        revision=REV,
        epochs=epochs,
        seed=SEED,
        batch=batch_size,
        accumulate=accumulate,
        lr=3e-5,
        head_lr=1e-4,
        max_len=MAX_LEN,
        device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        torch=str(torch.__version__),
        parameters=sum(p.numel() for p in model.parameters()),
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        history=[],
    )
    print("Training", info, flush=True)
    opt.zero_grad(set_to_none=True)
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for i, ind in enumerate(loader, 1):
            batch = pack([ids[k] for k in ind.tolist()], device)
            logits = model(**batch).logits
            loss = torch.nn.functional.cross_entropy(logits, y[ind.to(device)])
            if not torch.isfinite(loss):
                raise ArithmeticError("non-finite training loss")
            loss_sum += float(loss.detach()) * len(ind)
            group_size = min(accumulate, len(loader) - ((i - 1) // accumulate) * accumulate)
            (loss / group_size).backward()
            if i % accumulate == 0 or i == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                scheduler.step()
                opt.zero_grad(set_to_none=True)
            if i % 50 == 0:
                print(
                    f"epoch {epoch}/{epochs} batch {i}/{len(loader)} elapsed {time.perf_counter() - started:.1f}s",
                    flush=True,
                )
        val = predict(model, tok, val_rows, device)
        score = macro_f1(val_y, val.argmax(1))
        entry = dict(
            epoch=epoch,
            train_loss=loss_sum / len(ids),
            validation_macro_f1=score,
            validation_accuracy=float((val.argmax(1) == val_y).mean()),
            elapsed_s=round(time.perf_counter() - started, 2),
        )
        info["history"].append(entry)
        print(entry, flush=True)
        if score > best:
            best = score
            info.update(best_epoch=epoch, best_validation_macro_f1=score)
            model.save_pretrained(str(BEST), safe_serialization=True)
            tok.save_pretrained(str(BEST))
        if device.type == "cuda":
            info["max_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        save(RUN / "teacher_fit.json", info)


def distillation_inputs(device):
    model, tok = model_from_checkpoint(device)
    for split in ("train", "validation", "unlabeled"):
        rows = load(split)
        pred = predict(model, tok, rows, device)
        np.savez_compressed(
            RUN / f"teacher_{split}.npz", logits=pred, lines=np.array([r["line"] for r in rows])
        )
        print("Teacher logits", split, pred.shape, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bert", type=Path, default=RUN / "inputs/bert")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--accumulate", type=int, default=2)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--logits-only", action="store_true")
    args = p.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(3)
    if not args.logits_only:
        train(args.bert, device, args.epochs, args.batch, args.accumulate)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    distillation_inputs(device)


if __name__ == "__main__":
    main()
