"""Shared selective classification. The same predicates run in evaluation and the API."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from router.labels import CODES, REVIEW
from router.normalize import canonical

EXPLICIT = re.compile(r"(?:请|找|要|转|接|叫|换|给我|联系).{0,3}人工(?:客服|服务|坐席)?|^人工")
SEPARATE = re.compile(r"(?:另外|顺便|还(?:想|需要|要|得)|再问|还有个|并且)")


def guard(text: str) -> str | None:
    """Conservative overrides, not an open-world intent detector."""
    if len(text) > 70:
        return "文本超出训练长度"
    if len(canonical(text)) < 4:
        return "有效信息过短"
    if EXPLICIT.search(text):
        return "用户要求人工服务"
    if SEPARATE.search(text):
        return "可能包含多个诉求"
    return None


def probs(logits, temperature):
    a = np.asarray(logits, dtype=np.float64) / temperature
    e = np.exp(a - a.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


@dataclass(frozen=True)
class Score:
    label: str
    confidence: float
    top3: tuple[tuple[str, float], ...]


def rank(logits, temperature) -> Score:
    if np.shape(logits) != (len(CODES),) or not np.isfinite(logits).all():
        raise ValueError("Invalid classifier output")
    p = probs(logits, temperature)
    ids = np.argsort(-p, kind="stable")[:3]
    return Score(CODES[ids[0]], float(p[ids[0]]), tuple((CODES[i], float(p[i])) for i in ids))


def review_reason(text, score, threshold):
    reason = guard(text)
    if reason:
        return reason
    if score.label == REVIEW:
        return "信息不足或其他诉求"
    if score.confidence < threshold:
        return "置信度低于分流门槛"
    return None


def decide(text, score, threshold):
    reason = review_reason(text, score, threshold)
    return {"action": "review" if reason else "route", "reason": reason or "达到自动分流门槛"}
