"""Derive a reproducible pool using only source line numbers and customer text."""

from __future__ import annotations

import hashlib
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from router.normalize import canonical, clean

SOURCE = "https://raw.githubusercontent.com/SimonJYang/JDDC-Baseline-Seq2Seq/cbc12bdadd91277b09f0455b9f5c57e5b8c13462/data/chat.txt"
SOURCE_SHA = "da864d869818b55642cad0bf6c5ffd1a45333148e922cd1bb16b24a40f3bc68c"
CARD = re.compile(
    r"咨询订单号|订单编号:|下单时间:|订单金额:|顾客通过点击|[商产]品(?:id|编号):|咚咚信息发送|咨询商品|商品链接:|会话转移|咨询单号:|自动回复|[客用][户人]进线|我想要咨询的问题是",
    re.I,
)


@dataclass(frozen=True)
class Example:
    line: int
    session: str
    buyer: str
    text: str
    key: str


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_rows(path: Path):
    if digest(path) != SOURCE_SHA:
        raise ValueError("JDDC source checksum mismatch. Keep the original bytes and line endings.")
    with path.open(encoding="utf-8") as stream:
        next(stream)
        for line, row in enumerate(stream, 2):
            session, buyer, sender, _, _, _, body = row.rstrip("\r\n").split("\t", 6)
            yield line, session, buyer, sender, body


def pool(path: Path):
    counts = Counter()
    buyers, sessions, all_sessions, all_buyers = set(), set(), set(), set()
    candidates = []
    for line, session, buyer, sender, body in read_rows(path):
        counts["source_rows"] += 1
        all_sessions.add(session)
        if sender != "0":
            continue
        all_buyers.add(buyer)
        counts["customer_rows"] += 1
        if buyer in buyers or session in sessions:
            continue
        text = clean(body)
        if not text or len(text) > 70 or CARD.search(text):
            continue
        key = canonical(text)
        if not 6 <= len(key) <= 52:
            continue
        buyers.add(buyer)
        sessions.add(session)
        candidates.append(Example(line, session, buyer, text, key))
    counts.update(sessions=len(all_sessions), buyers=len(all_buyers), candidates=len(candidates))
    random.Random(2329).shuffle(candidates)
    chosen, keys, exact = [], [], set()
    for candidate in candidates:
        if candidate.key in exact:
            counts["exact_removed"] += 1
            continue
        # At least 87% normalized edit similarity to an earlier representative.
        match = process.extractOne(
            candidate.key, keys, scorer=Levenshtein.normalized_similarity, score_cutoff=0.87
        )
        if match:
            counts["near_removed"] += 1
            continue
        chosen.append(candidate)
        keys.append(candidate.key)
        exact.add(candidate.key)
    counts["pool"] = len(chosen)
    return chosen, dict(counts)
