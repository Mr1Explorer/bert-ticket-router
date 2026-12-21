"""Replay the frozen decisions with the deployment engine, without exposing messages."""

import argparse
import csv
import json
from pathlib import Path

from experiments.common import ROOT, RUN, load, read
from router.engine import Engine


def replay(bundle, reports, rows):
    metrics = json.loads(read(reports / "metrics.json"))
    engine = Engine(bundle)
    if engine.version != metrics["model_version"]:
        raise ValueError("Model version mismatch. Use the report produced with this bundle.")
    with (reports / "decisions.csv").open(encoding="utf-8", newline="") as stream:
        ledger = list(csv.DictReader(stream))
    if len(rows) != len(ledger) or len(rows) != metrics["n"]:
        raise ValueError("Incomplete test split or ledger")
    mismatches = []
    for row, item in zip(rows, ledger, strict=True):
        if str(row["line"]) != item["source_line"] or row["label"] != item["truth"]:
            raise ValueError("Data and ledger out of order")
        result = engine.classify(row["text"])
        observed = result["label"], result["action"], result["path"][-1], result["reason"]
        expected = item["cascade"], item["cascade_action"], item["last_model"], item["reason"]
        if observed != expected:
            mismatches.append(row["line"])
    if mismatches:
        raise ValueError(f"{len(mismatches)} discrepancies. First source lines: {mismatches[:8]}")
    return len(ledger)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=RUN / "bundle")
    parser.add_argument("--reports", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    total = replay(args.bundle, args.reports, load("test"))
    print(f"{total}/{total} decisions match (label, action, last model, reason).")


if __name__ == "__main__":
    main()
