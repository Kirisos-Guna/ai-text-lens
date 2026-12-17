"""Evaluate the detector and run an ablation: classifier only vs. stats only vs. hybrid.

    python evaluate.py --n 200                               # Wikipedia pairs
    python evaluate.py --dataset some/hf-dataset --n 500     # any text/label dataset

Note: the published adapter was trained on 95% of the Wikipedia pairs, so scores on
that dataset are optimistic. Use a different dataset for a fair out-of-domain test.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

import numpy as np
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))


def tpr_at_fpr(y, s, target=0.01):
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.interp(target, fpr, tpr))


def report(name, y, s):
    y, s = np.array(y), np.array(s)
    return {
        "variant": name,
        "accuracy": round(accuracy_score(y, s >= 0.5), 4),
        "f1": round(f1_score(y, s >= 0.5), 4),
        "roc_auc": round(roc_auc_score(y, s), 4),
        "tpr_at_1pct_fpr": round(tpr_at_fpr(y, s), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    if args.dataset:
        ds = load_dataset(args.dataset, split="train").shuffle(seed=args.seed).select(range(args.n))
        texts, labels = list(ds["text"]), [int(x) for x in ds["label"]]
    else:
        ds = load_dataset("gouwsxander/wikipedia-human-ai", split="train")
        rows = random.Random(args.seed).sample(list(ds), args.n // 2)
        texts = [t for r in rows for t in (r["human_text"], r["ai_text"])]
        labels = [l for _ in rows for l in (0, 1)]

    from detector import Detector

    det = Detector()
    res = det.detect(texts)
    out = [report("classifier (BERT-LoRA)", labels, [r["classifier"] for r in res])]
    if res[0]["stats_score"] is not None:
        out.append(report("statistical (perplexity + burstiness)", labels, [r["stats_score"] for r in res]))
        out.append(report("hybrid (final score)", labels, [r["score"] for r in res]))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
