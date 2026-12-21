"""One request at a time. Test networks and serving policies, without HTTP or database."""

import gc
import json
import platform
import random
import time

import numpy as np
import onnxruntime as ort

from experiments.common import RUN, SEED, load, save
from router.engine import Engine, Network
from router.normalize import clean

WARMUP = 12
REPEATS = 3
SIZE = 120


def summary(ms):
    return {
        "n": len(ms),
        "mean_ms": float(np.mean(ms)),
        "p50_ms": float(np.median(ms)),
        "p95_ms": float(np.percentile(ms, 95)),
        "p99_ms": float(np.percentile(ms, 99)),
    }


def bench():
    samples = random.Random(SEED).sample(load("validation"), SIZE)
    texts = [r["text"] for r in samples]
    folder = RUN / "bundle"
    nets = {k: Network(folder, k, threads=2) for k in ("fp32", "teacher", "student")}
    policies = {k: Engine(folder, mode=k, threads=2) for k in ("cascade", "teacher", "student")}

    def single(model):
        def run(text):
            return model(clean(text))

        return run

    funcs = {
        "bert_fp32": single(nets["fp32"]),
        "bert_int8": single(nets["teacher"]),
        "bilstm": single(nets["student"]),
        **{k: v.classify for k, v in policies.items()},
    }
    print("Warming CPU sessions", flush=True)
    for fn in funcs.values():
        for text in texts[:WARMUP]:
            fn(text)
    gc.collect()
    latencies = {k: [] for k in funcs}
    orders = list(funcs)
    rng = random.Random(SEED)
    for run in range(REPEATS):
        samples_order = list(texts)
        rng.shuffle(samples_order)
        for text in samples_order:
            rng.shuffle(orders)
            for key in orders:
                begin = time.perf_counter_ns()
                funcs[key](text)
                latencies[key].append((time.perf_counter_ns() - begin) / 1e6)
        print("Round", run + 1, flush=True)
    for sample in latencies.values():
        if not np.isfinite(sample).all() or len(sample) != REPEATS * SIZE:
            raise ValueError("Incomplete latency data")
    processor = platform.processor()
    if platform.system() == "Windows":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as h:
            processor = winreg.QueryValueEx(h, "ProcessorNameString")[0].strip()
    result = dict(
        cpu=processor,
        platform=platform.system(),
        python=platform.python_version(),
        onnxruntime=ort.__version__,
        intra_op_threads=2,
        inter_op_threads=1,
        samples=SIZE,
        repeats=REPEATS,
        warmup_per_mode=WARMUP,
        batch=1,
        sample_split="validation",
        model_version=policies["cascade"].version,
        stats={key: summary(v) for key, v in latencies.items()},
    )
    save(RUN / "reports/latency.json", result)
    save(
        RUN / "reports/timings_us.json",
        {k: [round(t * 1000, 3) for t in v] for k, v in latencies.items()},
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    bench()
