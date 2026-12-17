# AI Text Lens

**A Chrome extension that finds AI-written paragraphs on any website, scores each one, and highlights it in place.**

M.C.A. Final-Year Project · SRM Institute of Science and Technology · Department of Computer Applications

> Scores are probabilities, not proof. Do not use a single score to accuse anyone of using AI.

---

![AI Text Lens highlighting human (green) and AI-written (red) paragraphs, with the score tooltip](docs/screenshot.jpg)

## What it does

- **Works on any website.** Scans news sites, blogs, Wikipedia, forums, documentation and online assignments.
- **Scores each paragraph.** Every paragraph of 12 or more words gets an "AI-likelihood" score from 0 to 100%.
- **Highlights in place.** Likely-AI text turns red, uncertain text turns amber, and optionally human text turns green. Each one gets an `AI 87%` label.
- **Explains its score on hover.** The tooltip shows the classifier probability, the perplexity and burstiness signals, and the blended score.
- **Shows sentence-level detail on double-click.** Double-clicking a paragraph lists a score for each sentence, so you can see which part looks generated.
- **Checks selected text from the right-click menu.**
- **Summarises the page in the popup.** It shows the % of the page's text that is likely AI, how many paragraphs were flagged, and the top 5 flagged paragraphs. Clicking one scrolls to it.
- **Handles dynamic pages.** It scores only paragraphs near the viewport and picks up content loaded later (infinite scroll, single-page apps).
- **Keeps your data on your machine.** Text goes only to your own backend (`127.0.0.1` by default). Nothing goes to a third-party API.

## Architecture

```
┌──────────────────────── Chrome (any website) ─────────────────────────┐
│ content.js  – finds paragraphs (TreeWalker + IntersectionObserver +   │
│               MutationObserver), highlights, tooltips                 │
│ background.js – service worker: API calls, context menu, badge         │
│ popup.html/js – page summary, top flagged paragraphs, settings         │
└──────────────────────────────┬─────────────────────────────────────────┘
                               │ POST /detect {paragraphs:[…]}
┌──────────────────────────────▼─────────────────────────────────────────┐
│ FastAPI backend (backend/app.py)                                       │
│  Detector (backend/detector.py)                                        │
│   1. BERT-base-cased + LoRA classifier  ─┐                             │
│   2. distilgpt2 perplexity + burstiness ─┴─► weighted blend ─► score   │
│   LRU cache · batching · min-length guard                              │
└────────────────────────────────────────────────────────────────────────┘
```

## Dataset and model

This project builds on [gouwsxander/slop-detector](https://github.com/gouwsxander/slop-detector) (MIT), explained in the video ["I used to think AI detectors couldn't work. Then I built one."](https://youtu.be/10XNXASCgNs).

| | |
|---|---|
| Dataset | [`gouwsxander/wikipedia-human-ai`](https://huggingface.co/datasets/gouwsxander/wikipedia-human-ai): about 10,000 Wikipedia paragraphs, each with a GPT-5-Nano rewrite produced in two passes (summarise, then rewrite) |
| Base model | `google-bert/bert-base-cased` with a sequence-classification head |
| Fine-tuning | LoRA (r=16, all linear layers, rsLoRA), so only about 1% of the parameters are trained |
| Pre-trained adapter | [`gouwsxander/slop-detector-bert`](https://huggingface.co/gouwsxander/slop-detector-bert), about 96% validation accuracy reported by its author |

### What this project adds

| Area | Reference project | AI Text Lens |
|---|---|---|
| Interface | Python script only | Chrome extension that works on every website, plus a REST API |
| Detection | Classifier only | **Hybrid**: classifier + perplexity + burstiness (ablation in `training/evaluate.py`) |
| Granularity | Whole paragraph | Paragraph **and** sentence level |
| Train/test split | Random over single texts, so a paragraph and its rewrite can land in different splits (leakage) | **Pair-grouped** split, so a paragraph and its rewrite stay in the same split |
| Metrics | Accuracy, F1 | Accuracy, F1, **ROC-AUC, TPR at 1% FPR** |
| Domains | Wikipedia only | `--extra` flag adds any `text`/`label` dataset to the training data |
| Hardware | CUDA required | Runs on CPU or GPU |

## First results (ablation, CPU)

`python training/evaluate.py --n 200`: 100 Wikipedia paragraphs and their 100 AI rewrites.

| Variant | Accuracy | F1 | ROC-AUC | TPR @ 1% FPR |
|---|---|---|---|---|
| Classifier only (BERT-LoRA) | 0.960 | 0.960 | 0.991 | 0.91 |
| Statistical only (perplexity + burstiness) | 0.570 | 0.456 | 0.578 | 0.01 |
| Hybrid, weight 0.8 | 0.965 | 0.965 | 0.981 | 0.43 |
| **Hybrid, weight 0.9 (default)** | **0.965** | **0.965** | **0.990** | **0.75** |

Read these numbers with care:

- **They are in-domain and optimistic.** The published adapter was trained on 95% of this dataset, so most of these paragraphs were seen during training. The next step is to retrain with `train.py`, which uses a pair-grouped split, and to test on RAID and other domains.
- **The statistical signal is weak on Wikipedia-style text.** Blending it in raises accuracy slightly but lowers TPR at a strict 1% FPR. Its value on other domains (reviews, essays, forums) is what the ablation study still has to measure, and the weight should be re-tuned after that.

## Quick start

### 1. Run the detector backend

```powershell
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
uvicorn app:app --host 127.0.0.1 --port 8000
```

The first start downloads about 450 MB of model weights. Check that it is running at <http://127.0.0.1:8000/health>. API docs are at <http://127.0.0.1:8000/docs>.

Environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `ADAPTER` | `gouwsxander/slop-detector-bert` | Hugging Face id or local path of a LoRA adapter (for example your own `models/.../final`) |
| `USE_STATS` | `1` | `0` turns off the perplexity/burstiness signal, which makes it faster |
| `CLASSIFIER_WEIGHT` | `0.9` | Weight of the classifier in the blended score |

### 2. Load the extension

1. Open `chrome://extensions` and turn on **Developer mode**.
2. Click **Load unpacked** and choose the `extension/` folder.
3. Open any page (or `demo/test-page.html`), click the AI Text Lens icon, then **Scan this page**.

### 3. (Optional) Train your own adapter

```powershell
cd training
python train.py --max-pairs 200 --epochs 1      # smoke test on CPU
python train.py --epochs 5                      # full run (GPU, e.g. Colab T4)
python evaluate.py --n 200                      # ablation: classifier vs stats vs hybrid
```

Then set `ADAPTER=../models/ai-text-lens-bert-lora/final` before starting the backend.

## API

`POST /detect`

```json
{ "paragraphs": ["text 1", "text 2"], "sentence_level": false }
```

The response has one entry per paragraph, or `null` for text shorter than 12 words:

```json
{ "results": [ { "score": 0.91, "classifier": 0.95, "perplexity": 18.4,
                 "burstiness": 0.21, "stats_score": 0.74, "label": "ai",
                 "sentences": [] } ], "elapsed_ms": 140.2 }
```

## Project structure

```
backend/     FastAPI server + hybrid detector
extension/   Chrome extension (Manifest V3)
training/    LoRA fine-tuning and evaluation scripts
demo/        Test page with known human and AI paragraphs
tools/       Icon generator
```

## UN SDG alignment

- **SDG 4.7, quality education:** helps teachers and students see where AI-written text appears, so it can be discussed openly.
- **SDG 16.10, public access to information:** helps readers recognise machine-generated content on the web.

## Limitations

- The model was trained on Wikipedia-style English and GPT-5-Nano output. Accuracy is lower on poetry, recipes, Reddit posts and text from other language models (see the RAID results in the reference repository).
- It reads at most 512 tokens per paragraph.
- It does not detect text that was human-edited after generation, or that was paraphrased to avoid detection.
- **The scores must not be used as the only evidence of misconduct.**

## Team

| Name | Register No. | Module |
|---|---|---|
| | | |

Guide: ______

## License

MIT. Dataset and base adapter by Xander Gouws (MIT / Apache-2.0).
