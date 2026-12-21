"""Independent consistency checks for the public benchmark, using only Python's stdlib."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path

from experiments.common import LABEL_HASH, PARTS, ROOT, read
from router.labels import CODES, INTENTS

MODELS = (
    "rules",
    "logistic",
    "random_forest",
    "fasttext",
    "bert",
    "hard",
    "soft",
    "distilled",
    "student_onnx",
    "bert_int8",
    "cascade",
)
PATHS = {"student": "student_onnx", "teacher": "bert_int8", "cascade": "cascade"}
GUARDS = {"文本超出训练长度", "有效信息过短", "用户要求人工服务", "可能包含多个诉求"}


def check(ok, what):
    # Explicit checks also apply when Python is run with -O.
    if not ok:
        raise ValueError(f"Mismatch in {what}")


def close(actual, expected, what, tol=1e-10):
    if actual is None or expected is None:
        check(actual == expected, what)
    else:
        check(math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=tol), what)


def rows(path):
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def manifest(root, audit, metrics):
    path = root / "data/annotations.csv"
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    check(
        sha == LABEL_HASH == audit["labels_sha256"] == metrics["manifest_sha256"], "manifest hash"
    )
    data = rows(path)
    check(len({r["source_line"] for r in data}) == len(data), "duplicate source lines")
    check(Counter(r["split"] for r in data) == PARTS == audit["splits"], "splits")
    for name in PARTS:
        counts = Counter((r["label"] or "-") for r in data if r["split"] == name)
        check(counts == audit["counts"][name], f"{name} supports")
    return [(r["source_line"], r["label"]) for r in data if r["split"] == "test"]


def check_model(name, ledger, report, table):
    matrix = [[0] * len(CODES) for _ in CODES]
    for row in ledger:
        matrix[CODES.index(row["truth"])][CODES.index(row[name])] += 1
    check(matrix == report["confusion"], f"{name} confusion matrix")
    f1 = []
    hits = 0
    for i, code in enumerate(CODES):
        true_positive = matrix[i][i]
        hits += true_positive
        actual = sum(matrix[i])
        predicted = sum(line[i] for line in matrix)
        f1.append(2 * true_positive / max(1, actual + predicted))
        reference = report["per_label"][code]
        cell = table[name, code]
        check(reference["support"] == int(cell["n"]) == actual, f"{name}/{code} support")
        check(cell["name"] == INTENTS[code].title, f"{name}/{code} name")
        for key, value in [
            ("precision", true_positive / max(1, predicted)),
            ("recall", true_positive / max(1, actual)),
            ("f1", f1[-1]),
        ]:
            close(value, reference[key], f"{name}/{code} {key}")
            close(value, cell[key], f"{name}/{code} csv {key}")
    check(hits == report["correct"], f"{name} correct")
    close(hits / len(ledger), report["accuracy"], f"{name} accuracy")
    close(statistics.mean(f1), report["macro_f1"], f"{name} Macro-F1")


def decision(row, kind, threshold):
    confidence = float(row[kind + "_conf"])
    check(0 <= confidence <= 1, f"confidence at {row['source_line']}")
    if row["reason"] in GUARDS:
        return "review", row["reason"]
    if row[PATHS[kind]] == "x":
        return "review", "信息不足或其他诉求"
    if confidence < threshold:
        return "review", "置信度低于分流门槛"
    return "route", "达到自动分流门槛"


def check_paths(ledger, limits):
    for row in ledger:
        line = row["source_line"]
        check(row["student_onnx"] == row["distilled"], f"student export at {line}")
        guarded = row["reason"] in GUARDS

        for kind in ("student", "teacher"):
            check(
                decision(row, kind, limits[kind])[0] == row[kind + "_action"],
                f"{kind} action at {line}",
            )
        action, reason = decision(row, "student", limits["early"])
        selected = "student"
        if action == "review" and not guarded:
            selected = "teacher"
            action, reason = decision(row, "teacher", limits["fallback"])
        check(selected == row["last_model"], f"last model at {line}")
        check(row["cascade"] == row[PATHS[selected]], f"route label at {line}")
        check((action, reason) == (row["cascade_action"], row["reason"]), f"route reason at {line}")


def check_routing(ledger, policies):
    for kind, name in PATHS.items():
        result = policies[kind]
        auto = [r for r in ledger if r[kind + "_action"] == "route"]
        hits = sum(r["truth"] == r[name] for r in auto)
        n = len(auto)
        check(n == result["auto"] and len(ledger) - n == result["review"], f"{kind} counts")
        check(
            hits == result["correct_auto"] and n - hits == result["incorrect_auto"], f"{kind} hits"
        )
        check(sum(r["truth"] == "x" for r in auto) == result["unknown_routed"], f"{kind} unknown")
        close(n / len(ledger), result["auto_coverage"], f"{kind} coverage")
        close(hits / n if n else None, result["precision"], f"{kind} auto precision")
    c = policies["cascade"]
    check(Counter(r["reason"] for r in ledger) == c["reasons"], "review reasons")
    check(sum(r["last_model"] == "teacher" for r in ledger) == c["teacher_calls"], "teacher calls")
    check(
        sum(r["last_model"] == "student" and r["cascade_action"] == "route" for r in ledger)
        == c["early_auto"],
        "early exits",
    )


def check_latency(latency, raw):
    check(
        set(raw) == set(latency["stats"]) == {"bert_fp32", "bert_int8", "bilstm", *PATHS},
        "timing models",
    )
    for name, values in raw.items():
        ref = latency["stats"][name]
        check(
            len(values) == ref["n"] == latency["samples"] * latency["repeats"],
            f"{name} timing count",
        )
        check(all(v > 0 and math.isfinite(v) for v in values), f"{name} timings")
        ms = [v / 1000 for v in values]
        percentiles = statistics.quantiles(ms, n=100, method="inclusive")
        close(statistics.mean(ms), ref["mean_ms"], f"{name} mean", 1e-6)
        for k in (50, 95, 99):
            close(percentiles[k - 1], ref[f"p{k}_ms"], f"{name} p{k}", 1e-6)


def verify(folder=ROOT / "reports", root=ROOT):
    def get(name):
        return json.loads(read(folder / (name + ".json")))

    m, audit, latency = get("metrics"), get("audit"), get("latency")
    check(
        m["labels"] == {k: v.title for k, v in INTENTS.items()} and tuple(m["labels"]) == CODES,
        "class order",
    )
    check(set(m["models"]) == set(MODELS), "model list")
    test = manifest(root, audit, m)
    ledger = rows(folder / "decisions.csv")
    check(len(ledger) == m["n"] == PARTS["test"], "test size")
    check([(r["source_line"], r["truth"]) for r in ledger] == test, "test membership and labels")
    cells = rows(folder / "per_class.csv")
    table = {(r["model"], r["code"]): r for r in cells}
    check(len(cells) == len(table) == len(CODES) * len(MODELS), "per-class table")
    for name in MODELS:
        check_model(name, ledger, m["models"][name], table)
    check_paths(ledger, get("calibration")["thresholds"])
    check_routing(ledger, m["routing"])
    compare = m["comparisons"]
    base = get("baseline_fit")
    best = max(base, key=lambda k: base[k]["best_validation_macro_f1"])
    check(best == compare["best_baseline_by_validation"], "baseline selection")
    for key, new, old in [
        ("bert_minus_baseline", "bert", best),
        ("distilled_minus_hard", "distilled", "hard"),
        ("distilled_minus_soft", "distilled", "soft"),
    ]:
        gap = m["models"][new]["macro_f1"] - m["models"][old]["macro_f1"]
        close(gap, compare[key]["delta"], key)
    close(
        sum(r["bert"] == r["bert_int8"] for r in ledger) / len(ledger),
        compare["int8_agreement_with_bert"],
        "INT8 agreement",
    )
    export = get("export")["bert_int8"]
    eligible = [
        v
        for v in export["variants"]
        if v["validation_macro_f1"] >= export["fp32_validation_macro_f1"] - 0.005
    ]
    chosen = min(eligible, key=lambda v: v["bytes"])
    check(
        export["selected"] == chosen["file"] and chosen["bytes"] == export["bytes"],
        "quantization selection",
    )
    check(m["model_version"] == latency["model_version"], "benchmark version")
    check_latency(latency, get("timings_us"))
    return m


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    m = verify(args.reports)
    n = m["n"]
    print(f"Verified {n} anonymous test decisions across {len(MODELS)} prediction columns.")
    for name in MODELS:
        result = m["models"][name]
        print(f"{name:16} Macro-F1 {result['macro_f1']:.4f}  correct {result['correct']}/{n}")
    c = m["routing"]["cascade"]
    print(
        f"Auto {c['auto']}/{n} ({c['auto_coverage']:.1%}), correct {c['correct_auto']}/{c['auto']}, review {c['review']}."
    )
    print(
        "OK: splits, class metrics, policy counts, comparisons, quantization choice and latency summaries."
    )


if __name__ == "__main__":
    main()
