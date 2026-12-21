"""Build a stand-alone HTML reader from verified, public-only artifacts."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from experiments.common import ROOT, read
from experiments.verify import MODELS, rows, verify
from router.labels import CODES, INTENTS


def assemble(folder):
    m = verify(folder)
    samples = json.loads(read(folder / "examples.json"))
    source = ROOT / "data/examples.csv"
    if (
        samples["version"] != m["model_version"]
        or samples["examples_sha256"] != hashlib.sha256(source.read_bytes()).hexdigest()
    ):
        raise ValueError("Example texts or model version differ from the recorded run")
    examples = []
    for example, pred in zip(rows(source), samples["examples"], strict=True):
        examples.append({**example, **pred})
    ledger = rows(folder / "decisions.csv")
    errors = Counter(
        r["truth"] for r in ledger if r["cascade_action"] == "route" and r["truth"] != r["cascade"]
    )
    latency = json.loads(read(folder / "latency.json"))
    export = json.loads(read(folder / "export.json"))
    flow = {}
    for key, name in [
        ("student", "student_onnx"),
        ("teacher", "bert_int8"),
        ("cascade", "cascade"),
    ]:
        flow[key] = {
            **m["routing"][key],
            "latency": latency["stats"][key],
            "f1": m["models"][name]["macro_f1"],
        }
    return {
        "version": m["model_version"],
        "n": m["n"],
        "labels": {code: INTENTS[code].title for code in CODES},
        "samples": examples,
        "policies": flow,
        "models": {k: m["models"][k] for k in MODELS if k != "student_onnx"},
        "errors": errors,
        "latency": latency,
        "export": export,
        "comparisons": m["comparisons"],
    }


def render(folder):
    data = json.dumps(assemble(folder), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    template = read(ROOT / "experiments/showcase.html")
    if template.count("{{DATA}}") != 1:
        raise ValueError("Cannot locate the data section")
    return template.replace("{{DATA}}", data.replace("<", r"\u003c"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=ROOT / "reports")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    target = args.out or args.reports / "index.html"
    target.write_text(render(args.reports), encoding="utf-8", newline="\n")
    print(f"Built {target.name} ({target.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
