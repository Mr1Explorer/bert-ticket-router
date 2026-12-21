"""Exercise the full decision policy with known scores; no ONNX files required."""

import json
from pathlib import Path

import numpy as np
import pytest

import run
from router.engine import Engine
from router.labels import CODES
from router.normalize import canonical, clean
from router.policy import Score, decide, guard, probs, rank

TEXT = "我的包裹今天能到吗"


def test_normalization_is_shared():
    msg = "您好请问 订单号：１２３４５６７，请查一下物流 138-0000-0000 mail@test.com https://example.org"
    masked = clean(msg)
    assert masked == "您好请问,请查一下物流"
    assert canonical(msg) == "请查一下物流"
    assert clean(masked) == masked
    assert clean("[姓名x] [地址x] [电话x] [ORDERID_12345678] #E-1") == ""
    assert clean("ＡＢＣ１２３") == "abc123"


@pytest.mark.parametrize(
    ("message", "reason"),
    [
        ("嗯", "有效信息过短"),
        ("好" * 71, "文本超出训练长度"),
        ("请帮我转人工客服", "用户要求人工服务"),
        ("我要退货，另外补一张发票", "可能包含多个诉求"),
        ("字" * 70, None),
        (TEXT, None),
    ],
)
def test_guard(message, reason):
    assert guard(clean(message)) == reason


def test_temperature_stability_and_order():
    z = np.arange(len(CODES)) + 10000.0
    a, b = rank(z, 1.0), rank(z, 2.5)
    assert a.label == b.label == CODES[-1]
    assert a.confidence > b.confidence
    assert [k for k, _ in a.top3] == list(CODES[-3:][::-1])
    assert np.isclose(probs(z, 0.5).sum(), 1)
    assert rank(np.zeros(len(CODES)), 1).label == CODES[0]
    for bad in [np.zeros(4), np.full(13, np.nan), np.full(13, np.inf)]:
        with pytest.raises(ValueError, match="classifier output"):
            rank(bad, 1.0)


def score(code, p):
    return Score(code, p, ((code, p),))


def test_cutoff_and_unknown():
    assert decide(TEXT, score("d", 0.92), 0.92)["action"] == "route"
    assert decide(TEXT, score("d", 0.91999), 0.92)["action"] == "review"
    assert decide(TEXT, score("x", 1.0), 0.92)["reason"] == "信息不足或其他诉求"
    assert decide(TEXT, score("d", 1.0), 1.01)["action"] == "review"


@pytest.mark.parametrize(
    ("mode", "msg", "left", "right", "last", "action", "limit"),
    [
        ("cascade", TEXT, ("d", 0.975), None, "student", "route", 0.975),
        ("cascade", TEXT, ("d", 0.974), ("e", 0.92), "teacher", "route", 0.92),
        ("cascade", TEXT, ("x", 0.99), ("x", 1), "teacher", "review", 0.92),
        ("cascade", TEXT, ("d", 0.96), ("s", 0.91), "teacher", "review", 0.92),
        ("cascade", "请转人工客服", ("q", 0.999), None, "student", "review", 0.975),
        ("student", TEXT, ("f", 0.945), None, "student", "route", 0.945),
        ("teacher", TEXT, None, ("g", 0.9049), "teacher", "review", 0.905),
    ],
)
def test_paths(mode, msg, left, right, last, action, limit):
    e = Engine.__new__(Engine)
    e.mode, e.version = mode, "mock"
    e.thresholds = {"student": 0.945, "teacher": 0.905, "early": 0.975, "fallback": 0.92}
    calls = []

    def scores(text, network):
        calls.append(network)
        return score(*(left if network == "student" else right))

    e.score = scores
    r = e.classify(msg)
    assert calls == r["path"] and calls[-1] == last
    assert r["action"] == action and r["threshold"] == limit
    assert (r["queue"] == "人工复核") == (action == "review")
    assert r["label"] == (left if last == "student" else right)[0]


def test_refuse_mismatch_before_loading_network(tmp_path):
    cfg = {
        "format": 1,
        "version": "test",
        "labels": list(CODES),
        "thresholds": {"student": 0.9, "teacher": 0.9, "early": 0.95, "fallback": 0.9},
        "temperatures": {"student": 1, "teacher": 1},
        "sha256": {"student.onnx": "invalid"},
    }
    (tmp_path / "student.onnx").write_bytes(b"example")
    for override, message in [
        ({"labels": list(reversed(CODES))}, "label order"),
        ({"thresholds": {"student": -1}}, "threshold"),
        ({"temperatures": {"student": 0}}, "temperature"),
        ({}, "integrity check"),
    ]:
        (tmp_path / "policy.json").write_text(json.dumps({**cfg, **override}), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            Engine(tmp_path)
    with pytest.raises(ValueError, match="routing mode"):
        Engine(tmp_path, "invalid")


def test_server_only_binds_loopback():
    with run.bind(0) as sock:
        host, port = sock.getsockname()
        assert host == "127.0.0.1" and port > 0


@pytest.fixture(scope="module")
def engine():
    folder = Path(__file__).resolve().parents[1] / "runs/bundle"
    if not folder.exists():
        pytest.skip("Optional integration tests require runs/bundle")
    return Engine(folder)


@pytest.mark.parametrize(
    ("text", "label", "action"),
    [
        ("我下错单了，麻烦帮我取消这个订单。", "c", "route"),
        ("鞋子我打算留下了，怎么取消退货申请？", "r", "route"),
        ("我不小心点了退款，能不能撤销退款申请？", "f", "route"),
        ("上次说的那个问题，后来怎么样了？", "x", "review"),
    ],
)
def test_reference_bundle(engine, text, label, action):
    if engine.version != "1.0-23bb2fa3-23d40aa9":
        pytest.skip("Fixed examples are regression tests for the published reference run")
    result = engine.classify(text)
    assert result["label"] == label and result["action"] == action
    assert result["top3"][0]["label"] == label
    assert len(result["top3"]) == 3


def test_real_model_manual_override(engine):
    pred = engine.classify("我想改一下地址，另外还要补开发票。")
    assert pred["action"] == "review" and pred["reason"] == "可能包含多个诉求"
