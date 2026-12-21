"""Transparent rules and three text classifiers. Hyperparameters selected using validation only."""

import re
import shutil
import tempfile
import time
from pathlib import Path

import fasttext
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from experiments.common import RUN, SEED, load, macro_f1, save, targets
from router.labels import CODES

PATTERNS = [
    (k, re.compile(p))
    for k, p in [
        ("i", r"发票|专票|增票|开票|税号|抬头"),
        ("p", r"价保|保价|价格保护|降价|差价|便宜|满减|优惠|券|促销|秒杀"),
        ("f", r"退款|退钱|退费|退.{0,4}[钱款]|款.{0,5}退|钱.{0,6}退|返款|到账"),
        ("r", r"退货|退换|换货|换新|取件|上门取|上门收|换个|换一|不退了|调换"),
        ("c", r"取消|拒收|拦截|退订|拒签|退单|撤单"),
        ("a", r"收货地址|收件人|改.{0,4}(地址|电话|号码|联系)|地址.{0,4}(改|错)|电话.{0,4}错"),
        ("e", r"签收|已完成|少[了发]|漏[发送]|只收到|送错|发错|联系不到|电话.{0,3}不[接通]|丢件"),
        ("q", r"坏|保修|维修|返修|质量|故障|损坏|不能用|售后维修|用不了|失灵|不能充|充不"),
        ("r", r"售后|服务单|退[掉了]"),
        ("g", r"缺货|有货|[没无补]货|库存|安装|正品|参数|型号|区别|颜色"),
        ("s", r"发货|出库|发出|出货|什么时候发|还没发|寄出|配货|哪里发"),
        (
            "d",
            r"快递|配送|物流|自提|送|到货|站点|[几哪]天到|多久到|什么时候到|没.{0,2}收到|哪里了|能到|派件|运费",
        ),
        ("m", r"支付|付款|白条|分期|扣款|京东卡|礼品卡|e卡|余额|银行卡|提现"),
    ]
]


def keyword(text):
    return next((code for code, p in PATTERNS if p.search(text)), "x")


def char_text(text):
    return " ".join(c for c in text if not c.isspace())


def relative_file(folder, name):
    # Python 3.12+ returns absolute TemporaryDirectory paths. fastText's C++
    # Windows file routines require ASCII, even when the user profile is Chinese.
    return Path(folder).resolve().relative_to(Path.cwd().resolve()) / name


def predict(name, model, rows):
    texts = [r["text"] for r in rows]
    if name == "rules":
        return np.array([CODES.index(keyword(s)) for s in texts])
    if name == "fasttext":
        labels, _ = model.predict([char_text(s) for s in texts], k=1)
        return np.array([CODES.index(y[0].removeprefix("__label__")) for y in labels])
    return model.predict(texts)


def restore(name):
    # Only load files you trained locally. Never deserialize an untrusted joblib.
    if name == "rules":
        return None
    if name == "fasttext":
        with tempfile.TemporaryDirectory(dir=".") as folder:
            filename = relative_file(folder, "model.bin")
            shutil.copyfile(RUN / "fasttext.bin", filename)
            return fasttext.load_model(str(filename))
    return joblib.load(RUN / (name + ".joblib"))


def fit(name, rows, param):
    if name == "rules":
        return None
    if name == "fasttext":
        # A short ASCII filename also works on Windows with a non-ASCII username.
        with tempfile.TemporaryDirectory(dir=".") as folder:
            path = relative_file(folder, "train.txt")
            path.write_text(
                "".join("__label__" + r["label"] + " " + char_text(r["text"]) + "\n" for r in rows),
                encoding="utf-8",
                newline="\n",
            )
            return fasttext.train_supervised(
                input=str(path),
                lr=0.65,
                epoch=param,
                dim=64,
                wordNgrams=2,
                minCount=1,
                bucket=50000,
                thread=1,
                verbose=0,
            )
    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(1, 3),
        sublinear_tf=True,
        min_df=2 if name == "random_forest" else 1,
    )
    if name == "logistic":
        estimator = LogisticRegression(
            C=param, solver="lbfgs", max_iter=350, class_weight="balanced", random_state=SEED
        )
    else:
        estimator = RandomForestClassifier(
            n_estimators=param,
            n_jobs=2,
            random_state=SEED,
            class_weight="balanced_subsample",
            min_samples_leaf=1,
        )
    return make_pipeline(vectorizer, estimator).fit([r["text"] for r in rows], targets(rows))


def main():
    train, val = load("train"), load("validation")
    y = targets(val)
    full = {}
    for name, params in {
        "rules": [None],
        "logistic": [2.0, 6.0, 12.0],
        "fasttext": [25, 55],
        "random_forest": [240],
    }.items():
        best = -1.0
        history = []
        for param in params:
            t0 = time.perf_counter()
            model = fit(name, train, param)
            secs = time.perf_counter() - t0
            labels = predict(name, model, val)
            score = macro_f1(y, labels)
            history.append(
                dict(
                    param=param,
                    validation_macro_f1=score,
                    validation_accuracy=float((labels == y).mean()),
                    fit_seconds=round(secs, 3),
                )
            )
            print(name, history[-1], flush=True)
            if score > best:
                if name == "fasttext":
                    with tempfile.TemporaryDirectory(dir=".") as folder:
                        filename = relative_file(folder, "model.bin")
                        model.save_model(str(filename))
                        shutil.copyfile(filename, RUN / "fasttext.bin")
                elif name != "rules":
                    joblib.dump(model, RUN / (name + ".joblib"), compress=3)
                best = score
                full[name] = dict(best_param=param, best_validation_macro_f1=score, history=history)
            del model
        save(RUN / "baseline_fit.json", full)


if __name__ == "__main__":
    main()
