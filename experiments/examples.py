"""Record a replayable set of invented examples, kept separate from the test split."""

import argparse
import json
from collections import Counter
from pathlib import Path

from experiments.common import ROOT, RUN, save
from experiments.verify import rows
from router.engine import Engine, checksum
from router.labels import CODES
from router.normalize import clean
from router.policy import guard


def run(bundle):
    engine = Engine(bundle)
    fixtures = rows(ROOT / "data/examples.csv")
    required = Counter({code: 3 for code in CODES})
    if Counter(item["expected"] for item in fixtures if item["expected"]) != required:
        raise ValueError("Expected three illustrative messages per class")
    if len(set(clean(row["text"]) for row in fixtures)) != len(fixtures):
        raise ValueError("Example messages must be distinct")
    records = []
    for row in fixtures:
        output = engine.classify(row["text"])
        if not row["expected"] and (not guard(clean(row["text"])) or output["action"] != "review"):
            raise ValueError("Mandatory review check failed")
        records.append(
            {
                "label": output["label"],
                "action": output["action"],
                "path": output["path"],
                "reason": output["reason"],
                "queue": output["queue"],
                "threshold": output["threshold"],
                "top3": [[entry["label"], round(entry["score"], 6)] for entry in output["top3"]],
            }
        )
    return {
        "version": engine.version,
        "examples_sha256": checksum(ROOT / "data/examples.csv"),
        "examples": records,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, default=RUN / "bundle")
    p.add_argument("--out", type=Path, default=RUN / "reports/examples.json")
    args = p.parse_args()
    result = run(args.bundle)
    save(args.out, result)
    print(json.dumps({"version": result["version"], "count": len(result["examples"])}))


if __name__ == "__main__":
    main()
