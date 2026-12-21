"""Score frozen checkpoints on the held-out split, exporting only anonymous decisions."""

from __future__ import annotations

import csv
import gc
import json
import math
from collections import Counter

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from experiments import baselines, student, teacher
from experiments.common import LABEL_HASH, RUN, load, macro_f1, read, save, targets
from router.engine import Engine
from router.labels import CODES, INTENTS, REVIEW
from router.policy import decide, rank

REPORT = RUN / "reports"


def ci(hits, n):
    if not n:
        return None
    z = 1.959964
    p = hits / n
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    mid = p + z * z / (2 * n)
    return [max(0.0, (mid - half) / (1 + z * z / n)), min(1.0, (mid + half) / (1 + z * z / n))]


def metrics(y, pred):
    stat = precision_recall_fscore_support(y, pred, labels=list(range(len(CODES))), zero_division=0)
    matrix = confusion_matrix(y, pred, labels=list(range(len(CODES))))
    per = {
        code: {
            "precision": float(stat[0][i]),
            "recall": float(stat[1][i]),
            "f1": float(stat[2][i]),
            "support": int(stat[3][i]),
        }
        for i, code in enumerate(CODES)
    }
    errors = Counter((CODES[a], CODES[b]) for a, b in zip(y, pred, strict=True) if a != b)
    hits = int((y == pred).sum())
    return dict(
        correct=hits,
        accuracy=float(accuracy_score(y, pred)),
        accuracy_ci95=ci(hits, len(y)),
        macro_f1=macro_f1(y, pred),
        per_label=per,
        confusion=matrix.tolist(),
        confusions=[
            {"actual": a, "predicted": b, "count": n} for (a, b), n in errors.most_common(8)
        ],
    )


def selective(y, labels, actions):
    auto = np.array([a == "route" for a in actions])
    n = int(auto.sum())
    matched = (labels == y) & auto
    hits = int(matched.sum())
    if (labels[auto] == CODES.index(REVIEW)).any():
        raise AssertionError("Fallback label was automatically assigned")
    return dict(
        auto=n,
        review=len(y) - n,
        correct_auto=hits,
        incorrect_auto=n - hits,
        auto_coverage=n / len(y),
        precision=hits / n if n else None,
        precision_ci95=ci(hits, n),
        unknown_routed=int(((y == CODES.index(REVIEW)) & auto).sum()),
    )


def bootstrap(y, base, new):
    """Paired, nonparametric resampling of tickets, retaining all 13 labels."""
    rng = np.random.default_rng(3407)
    n = len(CODES)

    def score(pred, idx):
        cm = np.bincount((y[idx] * n + pred[idx]), minlength=n * n).reshape(n, n)
        return (2.0 * np.diag(cm) / np.maximum(cm.sum(axis=1) + cm.sum(axis=0), 1)).mean()

    diffs = []
    for _ in range(2000):
        inds = rng.integers(0, len(y), size=len(y))
        diffs.append(score(new, inds) - score(base, inds))
    return {
        "delta": macro_f1(y, new) - macro_f1(y, base),
        "paired_bootstrap_ci95": np.quantile(diffs, [0.025, 0.975]).tolist(),
    }


def main():
    torch.set_num_threads(2)
    rows = load("test")
    y = targets(rows)
    preds = {}
    for name in ("rules", "logistic", "random_forest", "fasttext"):
        preds[name] = baselines.predict(name, baselines.restore(name), rows)
        print("Scored", name, flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tok = teacher.model_from_checkpoint(device)
    preds["bert"] = teacher.predict(model, tok, rows, device).argmax(1)
    del model, tok
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print("Scored BERT", flush=True)
    for mode in student.MODES:
        model, vocab = student.restore(mode, torch.device("cpu"))
        preds[mode] = student.predict(model, rows, vocab, torch.device("cpu")).argmax(1)
        del model
    gc.collect()
    engine = Engine(RUN / "bundle", "cascade")
    details = {}
    actions = {}
    scores = {}
    for kind, name in (("student", "student_onnx"), ("teacher", "bert_int8")):
        raw = np.vstack([engine.networks[kind](r["text"]) for r in rows])
        scores[kind] = [rank(z, engine.temperatures[kind]) for z in raw]
        preds[name] = raw.argmax(1)
        actions[kind] = [
            decide(r["text"], s, engine.thresholds[kind])["action"]
            for r, s in zip(rows, scores[kind], strict=True)
        ]
        details[kind] = selective(y, preds[name], actions[kind])
        print("Scored", name, flush=True)
    live = [engine.classify(r["text"]) for r in rows]
    preds["cascade"] = np.array([CODES.index(o["label"]) for o in live])
    if np.any(preds["distilled"] != preds["student_onnx"]):
        raise AssertionError("Student PyTorch and ONNX decisions disagree")
    actions["cascade"] = [o["action"] for o in live]
    paths = [o["path"][-1] for o in live]
    details["cascade"] = selective(y, preds["cascade"], actions["cascade"])
    details["cascade"]["teacher_calls"] = paths.count("teacher")
    details["cascade"]["early_auto"] = sum(
        o["path"] == ["student"] and o["action"] == "route" for o in live
    )
    details["cascade"]["reasons"] = dict(Counter(o["reason"] for o in live))
    for j, kind in enumerate(paths):
        expected = "student_onnx" if kind == "student" else "bert_int8"
        if preds["cascade"][j] != preds[expected][j]:
            raise ValueError("Cascade result and individual engine disagree")
    stats = {key: metrics(y, pred) for key, pred in preds.items()}
    base = json.loads(read(RUN / "baseline_fit.json"))
    selected = max(base, key=lambda key: base[key]["best_validation_macro_f1"])
    result = {
        "n": len(rows),
        "manifest_sha256": LABEL_HASH,
        "model_version": engine.version,
        "labels": {k: v.title for k, v in INTENTS.items()},
        "models": stats,
        "routing": details,
        "comparisons": {
            "best_baseline_by_validation": selected,
            "bert_minus_baseline": bootstrap(y, preds[selected], preds["bert"]),
            "distilled_minus_hard": bootstrap(y, preds["hard"], preds["distilled"]),
            "distilled_minus_soft": bootstrap(y, preds["soft"], preds["distilled"]),
            "int8_agreement_with_bert": float((preds["bert_int8"] == preds["bert"]).mean()),
        },
    }
    save(REPORT / "metrics.json", result)
    for name in (
        "audit",
        "teacher_fit",
        "baseline_fit",
        "hard_fit",
        "soft_fit",
        "distilled_fit",
        "calibration",
        "export",
    ):
        save(REPORT / (name + ".json"), json.loads(read(RUN / (name + ".json"))))
    with (REPORT / "decisions.csv").open("w", encoding="utf-8", newline="") as file:
        wr = csv.writer(file, lineterminator="\n")
        wr.writerow(
            [
                "source_line",
                "truth",
                *preds,
                "student_conf",
                "teacher_conf",
                "student_action",
                "teacher_action",
                "cascade_action",
                "last_model",
                "reason",
            ]
        )
        for i, (row, d) in enumerate(zip(rows, live, strict=True)):
            wr.writerow(
                [
                    row["line"],
                    row["label"],
                    *(CODES[p[i]] for p in preds.values()),
                    *(f"{scores[k][i].confidence:.9f}" for k in ("student", "teacher")),
                    *(actions[k][i] for k in ("student", "teacher", "cascade")),
                    paths[i],
                    d["reason"],
                ]
            )
    with (REPORT / "per_class.csv").open("w", encoding="utf-8", newline="") as file:
        wr = csv.writer(file, lineterminator="\n")
        wr.writerow(["model", "code", "name", "n", "precision", "recall", "f1"])
        for name, meta in stats.items():
            for code, m in meta["per_label"].items():
                wr.writerow(
                    [
                        name,
                        code,
                        INTENTS[code].title,
                        m["support"],
                        m["precision"],
                        m["recall"],
                        m["f1"],
                    ]
                )
    print({k: (round(v["macro_f1"], 4), v["correct"]) for k, v in stats.items()})
    print(details)
    print(result["comparisons"])


if __name__ == "__main__":
    main()
