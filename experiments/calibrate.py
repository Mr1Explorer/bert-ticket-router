"""Fit two temperatures and freeze the routing policy on the 400 calibration examples."""

import json

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from experiments.common import RUN, load, save, targets
from router.engine import Network, checksum
from router.labels import CODES, REVIEW
from router.policy import guard, probs

FOLDER = RUN / "bundle"
GRID = np.round(np.arange(0.60, 1.0, 0.005), 3)
MIN_AUTO = 40
TARGET = 0.97
EARLY_TARGET = 0.985


def nll(logits, y, t):
    a = np.asarray(logits, dtype=np.float64) / t
    return float((logsumexp(a, axis=1) - a[np.arange(len(y)), y]).mean())


def ece(logits, y, t):
    """Expected calibration error, ten fixed-width confidence bins."""
    p = probs(logits, t)
    confidence = p.max(1)
    ok = p.argmax(1) == y
    bins = np.minimum((confidence * 10).astype(int), 9)
    return float(
        sum(abs(float((confidence[bins == k] - ok[bins == k]).sum())) for k in range(10)) / len(y)
    )


def fit_temperature(logits, y):
    result = minimize_scalar(lambda t: nll(logits, y, t), method="bounded", bounds=(0.25, 5.0))
    t = float(result.x)
    return t, {
        "nll_before": nll(logits, y, 1.0),
        "nll_after": nll(logits, y, t),
        "ece_before": ece(logits, y, 1.0),
        "ece_after": ece(logits, y, t),
    }


def describe(mask, correct):
    n = int(mask.sum())
    hits = int(correct[mask].sum())
    return dict(accepted=n, correct=hits, coverage=n / len(mask), precision=hits / n if n else None)


def select(eligible, confidence, correct, target=TARGET):
    """Maximize coverage on a fixed grid, break ties using the lower threshold."""
    for t in GRID:
        mask = eligible & (confidence >= t)
        n = int(mask.sum())
        if n >= MIN_AUTO and correct[mask].mean() >= target:
            return float(t), mask
    return 1.01, np.zeros_like(eligible, dtype=bool)


def choose(student, teacher, ok, y):
    details = {}
    thresholds = {}
    valid = {}
    correct = {}
    for name, p in (("student", student), ("teacher", teacher)):
        valid[name] = ok & (p.argmax(1) != CODES.index(REVIEW))
        correct[name] = p.argmax(1) == y
        t, mask = select(valid[name], p.max(1), correct[name])
        thresholds[name] = t
        details[name] = describe(mask, correct[name])
    t, early = select(valid["student"], student.max(1), correct["student"], EARLY_TARGET)
    thresholds["early"] = t
    details["early"] = describe(early, correct["student"])
    hits = np.where(early, correct["student"], correct["teacher"])
    fallback = 1.01
    final = early.copy()
    for threshold in GRID:
        both = early | (valid["teacher"] & (teacher.max(1) >= threshold))
        if both.sum() >= MIN_AUTO and hits[both].mean() >= TARGET:
            fallback = float(threshold)
            final = both
            break
    thresholds["fallback"] = fallback
    details["cascade"] = describe(final, hits)
    details["cascade"]["teacher_calls"] = int((ok & ~early).sum())
    return thresholds, details


def main():
    rows = load("calibration")
    y = targets(rows)
    ok = np.array([guard(r["text"]) is None for r in rows], dtype=bool)
    temperatures, stats, probabilities = {}, {}, {}
    for kind in ("student", "teacher"):
        net = Network(FOLDER, kind)
        raw = np.vstack([net(r["text"]) for r in rows])
        t, fit = fit_temperature(raw, y)
        temperatures[kind] = t
        stats[kind] = fit
        probabilities[kind] = probs(raw, t)
        del net
    limits, cal = choose(probabilities["student"], probabilities["teacher"], ok, y)
    hashes = {
        name: checksum(FOLDER / name)
        for name in ("student.onnx", "vocab.json", "bert.int8.onnx", "tokenizer.json")
    }
    policy = {
        "format": 1,
        "version": "1.0-" + hashes["student.onnx"][:8] + "-" + hashes["bert.int8.onnx"][:8],
        "labels": list(CODES),
        "temperatures": temperatures,
        "thresholds": limits,
        "sha256": hashes,
    }
    save(FOLDER / "policy.json", policy)
    report = {
        "n": len(y),
        "min_auto": MIN_AUTO,
        "target": TARGET,
        "early_target": EARLY_TARGET,
        "temperature_diagnostics": stats,
        "results": cal,
        "thresholds": limits,
        "temperatures": temperatures,
    }
    save(RUN / "calibration.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
