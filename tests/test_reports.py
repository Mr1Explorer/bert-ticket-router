"""Check that a published report can be audited without the original chats."""

import csv
import json
import shutil

import pytest

from experiments.common import ROOT, read
from experiments.showcase import assemble, render
from experiments.verify import rows, verify

REPORTS = ROOT / "reports"


def test_archived_report():
    m = verify()
    assert m["models"]["bert"]["correct"] == 709
    assert m["comparisons"]["best_baseline_by_validation"] == "logistic"
    assert m["routing"]["cascade"]["auto"] == 509
    assert m["routing"]["cascade"]["correct_auto"] == 495


@pytest.fixture
def reports(tmp_path):
    return shutil.copytree(REPORTS, tmp_path / "experiment")


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        (None, None, "test size"),
        ("truth", "x", "test membership"),
        ("bert", "x", "confusion matrix"),
        ("teacher_conf", "-1", "confidence"),
        ("cascade_action", "review", "route reason"),
        ("last_model", "student", "last model"),
    ],
)
def test_inconsistent_decisions(reports, field, value, reason):
    path = reports / "decisions.csv"
    data = rows(path)
    if field is not None:
        data[0][field] = value
    else:
        data.pop()
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    with pytest.raises(ValueError, match=reason):
        verify(reports)


def test_incomplete_timings(reports):
    path = reports / "timings_us.json"
    data = json.loads(read(path))
    data["bert_int8"].pop()
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="timing count"):
        verify(reports)


def test_changed_manifest(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "annotations.csv").write_text("source_line,label,split\n1,x,test\n", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest hash"):
        verify(REPORTS, tmp_path)


def test_standalone_reader_matches_public_results():
    data = assemble(REPORTS)
    assert len(data["samples"]) == 44
    assert sum(data["errors"].values()) == 14 and data["errors"]["e"] == 6
    assert all(r["action"] == "review" for r in data["samples"] if not r["expected"])
    page = render(REPORTS)
    assert page == read(REPORTS / "index.html")
    assert "fetch(" not in page and "<script src" not in page


def test_reader_rejects_unrelated_examples(reports):
    path = reports / "examples.json"
    result = json.loads(read(path))
    result["version"] = "wrong model"
    path.write_text(json.dumps(result), encoding="utf-8")
    with pytest.raises(ValueError, match="model version"):
        assemble(reports)
