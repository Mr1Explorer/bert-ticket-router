"""Export CPU ONNX graphs. FP32 is checked before optional INT8 optimization."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from experiments.common import RUN, load, read, save
from experiments.student import restore
from experiments.teacher import BEST, model_from_checkpoint
from router.labels import CODES

BUNDLE = RUN / "bundle"


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def student_export(rows):
    model, vocab = restore("distilled", torch.device("cpu"))

    def tokens(t):
        return torch.tensor([[vocab.get(c, 1) for c in t]], dtype=torch.long)

    path = BUNDLE / "student.onnx"
    torch.onnx.export(
        model,
        (tokens("什么时候发货"),),
        str(path),
        input_names=["ids"],
        output_names=["logits"],
        dynamic_axes={"ids": {1: "tokens"}},
        opset_version=17,
        dynamo=False,
    )
    engine = session(path)
    diff = []
    with torch.inference_mode():
        for row in rows:
            ids = tokens(row["text"])
            ref = model(ids, torch.tensor([ids.shape[1]])).numpy()
            diff.append(float(np.max(np.abs(engine.run(None, {"ids": ids.numpy()})[0] - ref))))
    if max(diff) > 1e-4:
        raise ValueError(f"Student parity error {max(diff)}")
    shutil.copy2(RUN / "vocab.json", BUNDLE / "vocab.json")
    return {"n": len(diff), "max_abs_logit_error": max(diff), "bytes": path.stat().st_size}


class BertInference(torch.nn.Module):
    def __init__(self, bert):
        super().__init__()
        self.bert = bert

    def forward(self, ids, mask):
        return self.bert(input_ids=ids, attention_mask=mask, return_dict=False)[0]


def bert_export(rows):
    model, tok = model_from_checkpoint(torch.device("cpu"))
    mod = BertInference(model).eval()
    path = RUN / "bert.fp32.onnx"
    x = tok("我该怎么申请退款", return_tensors="pt", return_token_type_ids=False)
    axes = {k: {1: "tokens"} for k in ["ids", "mask"]}
    torch.onnx.export(
        mod,
        (x["input_ids"], x["attention_mask"]),
        str(path),
        input_names=["ids", "mask"],
        output_names=["logits"],
        dynamic_axes=axes,
        opset_version=17,
        dynamo=False,
    )
    engine = session(path)
    diff = []
    with torch.inference_mode():
        for row in rows:
            x = tok(row["text"], return_tensors="pt", return_token_type_ids=False)
            ref = mod(x["input_ids"], x["attention_mask"]).numpy()
            yp = engine.run(
                None, {"ids": x["input_ids"].numpy(), "mask": x["attention_mask"].numpy()}
            )[0]
            diff.append(float(np.max(np.abs(yp - ref))))
    if max(diff) > 1e-3:
        raise ValueError(f"BERT parity error {max(diff)}")
    shutil.copy2(BEST / "tokenizer.json", BUNDLE / "tokenizer.json")
    return {"n": len(diff), "max_abs_logit_error": max(diff), "bytes": path.stat().st_size}


def quantize():
    from experiments.common import macro_f1, targets
    from router.engine import Network

    output = BUNDLE / "bert.int8.onnx"
    rows = load("validation")
    y = targets(rows)
    reference = Network(BUNDLE, "fp32")
    predicted = np.array([reference(r["text"]).argmax() for r in rows])
    fp_score = macro_f1(y, predicted)
    del reference
    results = []
    # Keep activations dynamic. Reduced weight range helps older AVX2 CPUs.
    # ONNX's native path-based shape inference can lose non-ASCII Windows
    # directories. Use relative ASCII paths in a unique, short-lived folder.
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        folder = Path(tmp).resolve().relative_to(Path.cwd().resolve())
        src = folder / "fp32.onnx"
        shutil.copyfile(RUN / "bert.fp32.onnx", src)
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(BUNDLE / "tokenizer.json"))
        tokenizer.enable_truncation(max_length=72)
        for channel in (False, True):
            for gather in (False, True):
                ops = ["MatMul"] + (["Gather"] if gather else [])
                name = f"int8_{int(channel)}_{int(gather)}.onnx"
                target = folder / name
                quantize_dynamic(
                    str(src),
                    str(target),
                    weight_type=QuantType.QInt8,
                    op_types_to_quantize=ops,
                    reduce_range=True,
                    per_channel=channel,
                )
                engine = session(target)
                answers = []
                for row in rows:
                    ids = np.array([tokenizer.encode(row["text"]).ids], dtype=np.int64)
                    logits = engine.run(None, {"ids": ids, "mask": np.ones_like(ids)})[0]
                    if logits.shape != (1, len(CODES)) or not np.isfinite(logits).all():
                        raise ValueError("Invalid quantized model output")
                    answers.append(logits.argmax())
                del engine
                scores = np.array(answers)
                record = {
                    "file": name,
                    "ops": ops,
                    "per_channel": channel,
                    "reduce_range": True,
                    "bytes": target.stat().st_size,
                    "agreement": int((scores == predicted).sum()),
                    "validation_accuracy": float((scores == y).mean()),
                    "validation_macro_f1": macro_f1(y, scores),
                }
                results.append(record)
                print(record, flush=True)
        eligible = [r for r in results if r["validation_macro_f1"] >= fp_score - 0.005]
        if not eligible:
            raise ValueError("No INT8 model meets the validation F1 tolerance of 0.005")
        chosen = min(eligible, key=lambda r: r["bytes"])
        shutil.copyfile(folder / chosen["file"], output)
    return {
        "bytes": output.stat().st_size,
        "fp32_validation_macro_f1": fp_score,
        "n": len(rows),
        "variants": results,
        "selected": chosen["file"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["student", "bert", "quantize"])
    args = parser.parse_args()
    torch.set_num_threads(2)
    BUNDLE.mkdir(parents=True, exist_ok=True)
    result_path = RUN / "export.json"
    results = json.loads(read(result_path)) if result_path.exists() else {}
    rows = load("validation")[:32]
    if args.only in (None, "student"):
        results["student"] = student_export(rows)
        save(result_path, results)
    if args.only in (None, "bert"):
        results["bert"] = bert_export(rows)
        save(result_path, results)
    if args.only in (None, "quantize"):
        results["bert_int8"] = quantize()
        save(result_path, results)
    print(results)


if __name__ == "__main__":
    main()
