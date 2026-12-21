"""CPU-only inference. Importing the web service never loads PyTorch or a model hub."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from router.labels import CODES, INTENTS
from router.normalize import clean
from router.policy import decide, guard, rank, review_reason

MODES = ("cascade", "student", "teacher")


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def cpu_session(path, threads=2):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    for name in ("intra_op", "inter_op"):
        opts.add_session_config_entry(f"session.{name}.allow_spinning", "0")
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


class Network:
    def __init__(self, folder, kind, threads=2):
        self.kind = kind
        folder = Path(folder)
        if kind == "student":
            self.vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
            path = folder / "student.onnx"
        elif kind in ("teacher", "fp32"):
            from tokenizers import Tokenizer

            self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
            self.tokenizer.enable_truncation(max_length=72)
            path = (
                folder / "bert.int8.onnx" if kind == "teacher" else folder.parent / "bert.fp32.onnx"
            )
        else:
            raise ValueError("Unknown model")
        self.session = cpu_session(path, threads)

    def __call__(self, text):
        if self.kind == "student":
            ids = [self.vocab.get(ch, 1) for ch in text[:70]] or [1]
            inputs = {"ids": np.asarray([ids], dtype=np.int64)}
        else:
            ids = np.asarray([self.tokenizer.encode(text).ids], dtype=np.int64)
            inputs = {"ids": ids, "mask": np.ones_like(ids)}
        return self.session.run(["logits"], inputs)[0][0]


class Engine:
    def __init__(self, folder, mode="cascade", threads=2):
        if mode not in MODES:
            raise ValueError("Unknown routing mode")
        folder = Path(folder)
        self.mode = mode
        cfg = json.loads((folder / "policy.json").read_text(encoding="utf-8"))
        if tuple(cfg["labels"]) != CODES or cfg["format"] != 1:
            raise ValueError("Model or label order mismatch")
        self.version = cfg["version"]
        self.temperatures = cfg["temperatures"]
        self.thresholds = cfg["thresholds"]
        for name in ("student", "teacher"):
            if not 0 < self.temperatures[name] < math.inf:
                raise ValueError(f"Invalid temperature: {name}")
        for name in ("student", "teacher", "early", "fallback"):
            # 1.01 is the calibration fallback when no threshold is suitable.
            if not 0 < self.thresholds[name] <= 1.01:
                raise ValueError(f"Invalid threshold: {name}")
        self.networks = {}
        for key, names in (
            ("student", ("student.onnx", "vocab.json")),
            ("teacher", ("bert.int8.onnx", "tokenizer.json")),
        ):
            if mode not in (key, "cascade"):
                continue
            for name in names:
                if checksum(folder / name) != cfg["sha256"][name]:
                    raise ValueError(f"Model integrity check failed: {name}")
            self.networks[key] = Network(folder, key, threads)

    def score(self, text, kind):
        return rank(self.networks[kind](text), self.temperatures[kind])

    def classify(self, raw_text):
        text = clean(raw_text)
        kind = "teacher" if self.mode == "teacher" else "student"
        threshold = self.thresholds["early"] if self.mode == "cascade" else self.thresholds[kind]
        prediction = self.score(text, kind)
        path = [kind]
        if (
            self.mode == "cascade"
            and not guard(text)
            and review_reason(text, prediction, threshold)
        ):
            kind = "teacher"
            path.append(kind)
            threshold = self.thresholds["fallback"]
            prediction = self.score(text, kind)
        result = decide(text, prediction, threshold)
        code = prediction.label
        return {
            **result,
            "label": code,
            "title": INTENTS[code].title,
            "queue": INTENTS[code].queue if result["action"] == "route" else "人工复核",
            "confidence": prediction.confidence,
            "threshold": threshold,
            "top3": [
                {"label": k, "title": INTENTS[k].title, "score": s} for k, s in prediction.top3
            ],
            "path": path,
            "version": self.version,
        }
