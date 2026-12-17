"""Fine-tune a LoRA adapter on bert-base-cased to detect AI-written paragraphs.

Changes from the reference implementation (gouwsxander/slop-detector):
  * Pair-grouped train/val/test split: a Wikipedia paragraph and its AI rewrite
    always land in the same split, so the model cannot "memorise" the topic.
  * Optional extra datasets (--extra) to cover more domains than Wikipedia.
  * Reports ROC-AUC and TPR at 1% FPR, not just accuracy.
  * Runs on CPU or GPU (fp16 only when CUDA is available).

Quick smoke run (CPU, a few minutes):
    python train.py --max-pairs 200 --epochs 1
Full run (GPU recommended, e.g. Google Colab T4):
    python train.py --epochs 5
"""

from __future__ import annotations

import argparse
import json
import random

import numpy as np
import torch
from datasets import Dataset, DatasetDict, load_dataset
from peft import LoraConfig, get_peft_model
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

BASE = "google-bert/bert-base-cased"


def tpr_at_fpr(labels: np.ndarray, scores: np.ndarray, target_fpr: float = 0.01) -> float:
    fpr, tpr, _ = roc_curve(labels, scores)
    return float(np.interp(target_fpr, fpr, tpr))


def build_splits(max_pairs: int | None, extra: list[str], seed: int) -> DatasetDict:
    raw = load_dataset("gouwsxander/wikipedia-human-ai", split="train")
    pairs = [(r["human_text"], r["ai_text"]) for r in raw if r["human_text"] and r["ai_text"]]

    # Extra datasets must have columns "text" and "label" (0 human, 1 AI).
    # They are treated as unpaired examples.
    singles: list[tuple[str, int]] = []
    for name in extra:
        ds = load_dataset(name, split="train")
        singles += [(r["text"], int(r["label"])) for r in ds if r["text"]]

    rng = random.Random(seed)
    rng.shuffle(pairs)
    rng.shuffle(singles)
    if max_pairs:
        pairs = pairs[:max_pairs]
        singles = singles[: max_pairs * 2]

    def split(items: list, frac=(0.9, 0.05)):
        a = int(len(items) * frac[0])
        b = a + int(len(items) * frac[1])
        return items[:a], items[a:b], items[b:]

    out = {}
    for name, p_part, s_part in zip(("train", "validation", "test"), split(pairs), split(singles)):
        texts, labels = [], []
        for h, a in p_part:
            texts += [h, a]
            labels += [0, 1]
        for t, l in s_part:
            texts.append(t)
            labels.append(l)
        out[name] = Dataset.from_dict({"text": texts, "label": labels}).shuffle(seed=seed)
    return DatasetDict(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="../models/ai-text-lens-bert-lora")
    ap.add_argument("--epochs", type=float, default=5)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-pairs", type=int, default=None)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--extra", nargs="*", default=[], help="Extra HF datasets with text/label columns")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cuda = torch.cuda.is_available()
    data = build_splits(args.max_pairs, args.extra, args.seed)
    print({k: len(v) for k, v in data.items()})

    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=2)
    model = get_peft_model(
        model,
        LoraConfig(
            task_type="SEQ_CLS",
            r=16,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules="all-linear",
            use_rslora=True,
            bias="none",
            modules_to_save=["classifier"],
        ),
    )
    model.print_trainable_parameters()

    data = data.map(lambda b: tok(b["text"], truncation=True, max_length=args.max_length), batched=True)

    def metrics(eval_pred):
        logits, labels = eval_pred
        if isinstance(logits, tuple):
            logits = logits[0]
        probs = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()
        preds = (probs >= 0.5).astype(int)
        return {
            "accuracy": accuracy_score(labels, preds),
            "f1": f1_score(labels, preds),
            "roc_auc": roc_auc_score(labels, probs),
            "tpr_at_1pct_fpr": tpr_at_fpr(labels, probs),
        }

    targs = TrainingArguments(
        args.output,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=0.1,
        per_device_train_batch_size=8 if cuda else 4,
        per_device_eval_batch_size=16 if cuda else 8,
        gradient_accumulation_steps=4 if cuda else 8,
        fp16=cuda,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="roc_auc",
        logging_steps=16,
        report_to="none",
        seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=data["train"],
        eval_dataset=data["validation"],
        data_collator=DataCollatorWithPadding(tok),
        compute_metrics=metrics,
    )
    trainer.train()

    test = trainer.evaluate(data["test"], metric_key_prefix="test")
    print(json.dumps(test, indent=2))
    model.save_pretrained(args.output + "/final")
    tok.save_pretrained(args.output + "/final")
    with open(args.output + "/final/test_metrics.json", "w") as f:
        json.dump(test, f, indent=2)
    print(f"Adapter saved to {args.output}/final  ->  set ADAPTER to this path for the backend")


if __name__ == "__main__":
    main()
