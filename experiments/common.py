"""Artifacts live outside version control. All entry points work from the repository root."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

from router.labels import CODES

ROOT = Path(__file__).resolve().parents[1]
RUN = Path(os.environ.get("ROUTER_RUN", ROOT / "runs")).resolve()
SEED = 3407
MAX_LEN = 72
LABEL_HASH = "b58a94ee5796064c94a0bef4941ec0efe5e3ce18642660412baa13818b4b4767"
PARTS = {"train": 3200, "validation": 400, "calibration": 400, "test": 800, "unlabeled": 5000}


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def read(path):
    return Path(path).read_text(encoding="utf-8")


def load(name):
    data = [json.loads(line) for line in read(RUN / "splits" / (name + ".jsonl")).splitlines()]
    if len(data) != PARTS[name]:
        raise ValueError(f"Unexpected {name} count, rerun experiments.prepare")
    return data


def targets(rows):
    import numpy as np

    return np.array([CODES.index(r["label"]) for r in rows], dtype=np.int64)


def seed_all(seed=SEED):
    import numpy as np
    import torch

    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def macro_f1(y, pred):
    from sklearn.metrics import f1_score

    return float(
        f1_score(y, pred, average="macro", labels=list(range(len(CODES))), zero_division=0)
    )
