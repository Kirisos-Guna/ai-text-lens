"""Hybrid AI-text detector.

Two signals are combined into one score per paragraph:

1. Classifier signal - a LoRA adapter on bert-base-cased, fine-tuned on paired
   human / AI paragraphs (default: gouwsxander/slop-detector-bert, or your own
   adapter trained with training/train.py).
2. Statistical signal (optional) - perplexity and "burstiness" from a small
   causal language model (distilgpt2). AI text tends to have low perplexity
   and very even sentence-to-sentence perplexity.

The final score is a weighted blend: score = w * classifier + (1 - w) * stats, with w = 0.9 by default.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from collections import OrderedDict
from dataclasses import dataclass, asdict

import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BASE_MODEL = os.getenv("BASE_MODEL", "google-bert/bert-base-cased")
ADAPTER = os.getenv("ADAPTER", "gouwsxander/slop-detector-bert")
LM_MODEL = os.getenv("LM_MODEL", "distilbert/distilgpt2")
USE_STATS = os.getenv("USE_STATS", "1") == "1"
CLASSIFIER_WEIGHT = float(os.getenv("CLASSIFIER_WEIGHT", "0.9"))
CACHE_SIZE = int(os.getenv("CACHE_SIZE", "5000"))

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Result:
    score: float            # final blended probability that the text is AI-written
    classifier: float       # BERT-LoRA probability
    perplexity: float | None
    burstiness: float | None
    stats_score: float | None
    label: str              # "ai" | "mixed" | "human"
    sentences: list[dict]   # per-sentence classifier scores (for long paragraphs)


class Detector:
    def __init__(self) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(ADAPTER if os.path.isdir(ADAPTER) else BASE_MODEL)
        base = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=2)
        self.model = PeftModel.from_pretrained(base, ADAPTER).to(DEVICE).eval()

        self.lm = self.lm_tok = None
        if USE_STATS:
            self.lm_tok = AutoTokenizer.from_pretrained(LM_MODEL)
            self.lm = AutoModelForCausalLM.from_pretrained(LM_MODEL).to(DEVICE).eval()

        self._cache: OrderedDict[str, Result] = OrderedDict()

    # ------------------------------------------------------------------ signals
    @torch.no_grad()
    def _classify(self, texts: list[str]) -> list[float]:
        out: list[float] = []
        for i in range(0, len(texts), 16):
            batch = texts[i : i + 16]
            enc = self.tokenizer(batch, truncation=True, max_length=512, padding=True, return_tensors="pt")
            enc = {k: v.to(DEVICE) for k, v in enc.items()}
            probs = torch.softmax(self.model(**enc).logits, dim=-1)[:, 1]
            out.extend(probs.cpu().tolist())
        return out

    @torch.no_grad()
    def _perplexity(self, text: str) -> float:
        enc = self.lm_tok(text, return_tensors="pt", truncation=True, max_length=256).to(DEVICE)
        if enc["input_ids"].shape[1] < 2:
            return float("nan")
        loss = self.lm(**enc, labels=enc["input_ids"]).loss
        return math.exp(loss.item())

    def _stats(self, text: str) -> tuple[float, float, float]:
        """Returns (perplexity, burstiness, stats_score in 0..1)."""
        ppl = self._perplexity(text)
        sents = [s for s in _SENT_SPLIT.split(text) if len(s.split()) >= 4]
        sent_ppl = [self._perplexity(s) for s in sents[:8]]
        sent_ppl = [p for p in sent_ppl if not math.isnan(p)]
        if len(sent_ppl) >= 2:
            mean = sum(sent_ppl) / len(sent_ppl)
            std = (sum((p - mean) ** 2 for p in sent_ppl) / len(sent_ppl)) ** 0.5
            burst = std / mean if mean else 0.0
        else:
            burst = 0.5
        # Low perplexity and low burstiness -> more AI-like. Logistic squashes
        # centred on typical distilgpt2 values for web prose.
        ppl_ai = 1 / (1 + math.exp((math.log(max(ppl, 1.0)) - math.log(40)) * 2.5))
        burst_ai = 1 / (1 + math.exp((burst - 0.45) * 8))
        return ppl, burst, 0.6 * ppl_ai + 0.4 * burst_ai

    # ------------------------------------------------------------------- public
    def detect(self, texts: list[str], sentence_level: bool = False) -> list[dict]:
        results: list[Result | None] = [None] * len(texts)
        todo: list[int] = []
        for i, t in enumerate(texts):
            key = self._key(t, sentence_level)
            if key in self._cache:
                self._cache.move_to_end(key)
                results[i] = self._cache[key]
            else:
                todo.append(i)

        if todo:
            cls = self._classify([texts[i] for i in todo])
            for i, c in zip(todo, cls):
                text = texts[i]
                ppl = burst = stats = None
                score = c
                if self.lm is not None:
                    ppl, burst, stats = self._stats(text)
                    score = CLASSIFIER_WEIGHT * c + (1 - CLASSIFIER_WEIGHT) * stats

                sentences: list[dict] = []
                if sentence_level:
                    sents = [s for s in _SENT_SPLIT.split(text) if len(s.split()) >= 5]
                    if len(sents) > 1:
                        for s, p in zip(sents, self._classify(sents)):
                            sentences.append({"text": s, "score": round(p, 4)})

                r = Result(
                    score=round(score, 4),
                    classifier=round(c, 4),
                    perplexity=None if ppl is None or math.isnan(ppl) else round(ppl, 2),
                    burstiness=None if burst is None else round(burst, 4),
                    stats_score=None if stats is None else round(stats, 4),
                    label="ai" if score >= 0.7 else "mixed" if score >= 0.4 else "human",
                    sentences=sentences,
                )
                results[i] = r
                self._remember(self._key(text, sentence_level), r)

        return [asdict(r) for r in results]  # type: ignore[arg-type]

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _key(text: str, sentence_level: bool) -> str:
        return hashlib.sha1(f"{int(sentence_level)}|{text}".encode()).hexdigest()

    def _remember(self, key: str, r: Result) -> None:
        self._cache[key] = r
        if len(self._cache) > CACHE_SIZE:
            self._cache.popitem(last=False)
