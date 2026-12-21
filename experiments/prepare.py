"""Fetch checksummed public inputs. Neither chats nor model weights are committed."""

import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

import requests

from experiments.common import LABEL_HASH, PARTS, ROOT, RUN, save
from experiments.corpus import SOURCE, SOURCE_SHA, digest, pool
from router.labels import CODES

REV = "8f23c25b06e129b6c986331a13d8d025a92cf0ea"
BASE = f"https://huggingface.co/google-bert/bert-base-chinese/resolve/{REV}/"
FILES = {
    "config.json": "88af762cfb15fa9ce183c84dcbfdc9d635196ba635dfe81f265fdd21d67f4c4c",
    "vocab.txt": "45bbac6b341c319adc98a532532882e91a9cefc0329aa57bac9ae761c27b291c",
    "tokenizer.json": "55c5edcfb8936895e019b2d8f97dcb547734f25b29f95009155f4c8c15649aae",
    "tokenizer_config.json": "0f6d13e6f4da6f9e24f22ada6bc3be571123d858d7c0c05a8a7cd55a9c23c2e8",
    "model.safetensors": "3404a1ffd8da507042e8161013ba2a4fc49858b4e3f8fbf5ce5724f94883aec3",
}


def acquire(url: str, dest: Path, expected: str):
    if dest.is_file():
        if digest(dest) != expected:
            raise RuntimeError(f"Existing file failed integrity check: {dest.name}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(dest.suffix + ".partial")
    for attempt in range(3):
        try:
            print(f"Fetching {dest.name} ...", flush=True)
            with requests.get(url, stream=True, timeout=(15, 90)) as response:
                response.raise_for_status()
                with temp.open("wb") as f:
                    for block in response.iter_content(chunk_size=1024 * 1024):
                        f.write(block)
            if digest(temp) != expected:
                raise RuntimeError(f"Checksum mismatch: {dest.name}")
            temp.replace(dest)
            break
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def reconstruct(source: Path):
    labels = ROOT / "data/annotations.csv"
    if digest(labels) != LABEL_HASH:
        raise ValueError("The annotation manifest differs from the frozen benchmark.")
    candidates, stats = pool(source)
    by_id = {r.line: r for r in candidates}
    unique = {field: set() for field in ["line", "session", "buyer", "key"]}
    parts = {name: [] for name in PARTS}
    with labels.open(encoding="utf-8") as f:
        for entry in csv.DictReader(f):
            split, label = entry["split"], entry["label"]
            ex = by_id[int(entry["source_line"])]
            if label not in (("",) if split == "unlabeled" else CODES):
                raise ValueError("Invalid label or unexpected label in unlabeled pool.")
            for field, index in unique.items():
                value = getattr(ex, field)
                if value in index:
                    raise ValueError(f"Repeated {field} at source line {ex.line}")
                index.add(value)
            parts[split].append(dict(line=ex.line, text=ex.text, label=label))
    if {part: len(rows) for part, rows in parts.items()} != PARTS:
        raise ValueError("Unrecognized split sizes.")
    dest = RUN / "splits"
    dest.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name, rows in parts.items():
        text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        (dest / (name + ".jsonl")).write_text(text, encoding="utf-8", newline="\n")
        counts[name] = dict(Counter(row["label"] or "-" for row in rows))
    stats.update(
        source_sha256=SOURCE_SHA,
        labels_sha256=LABEL_HASH,
        splits=PARTS,
        counts=counts,
        unique={k: len(v) for k, v in unique.items()},
    )
    save(RUN / "audit.json", stats)
    print(json.dumps(stats, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=RUN / "inputs/chat.txt",
        help="Existing original JDDC file or destination",
    )
    parser.add_argument(
        "--bert",
        type=Path,
        default=RUN / "inputs/bert",
        help="Existing pinned model directory or destination",
    )
    parser.add_argument("--data-only", action="store_true")
    args = parser.parse_args()
    acquire(SOURCE, args.source, SOURCE_SHA)
    reconstruct(args.source)
    if not args.data_only:
        for name, value in FILES.items():
            acquire(BASE + name, args.bert / name, value)


if __name__ == "__main__":
    main()
