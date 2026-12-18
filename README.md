# LarpWare

**LarpWare** is a multimodal media-authenticity and AI-content detection backend built with **FastAPI**, **PyTorch**, and **Hugging Face Transformers**. It analyzes **images**, **videos**, **text**, and **image/video + caption pairs** through a single `/api/analyze` endpoint, combining container provenance checks, neural detectors, CLIP cross-modal consistency scoring, and input-gradient saliency heatmaps.

---

## Architecture Overview

Every `POST /api/analyze` request runs through four stages depending on the submitted payload:

1. **Layer 0 — Container Provenance (`app/provenance.py`)**

   Inspects image container metadata (such as JPEG `APP1` and PNG `caBX` chunks) for embedded C2PA/JUMBF and SynthID markers. This is a structural metadata check — **cryptographic signatures are not verified**, and missing metadata never guarantees authenticity (screenshots and social-media platforms routinely strip containers).

2. **Visual & Video Forensics (`app/inference.py` → `weights/vision_hf/`)**

   - **Images:** Scored for synthetic generation / manipulation probability with a JPEG input-gradient saliency heatmap (`heatmap_base64`).
   - **Videos (`.mp4`, `.mov`, `.webm`, `.mkv`, `.avi`):** Decoded sequentially to stay memory-safe, sampling `12` frames, aggregating the **top-3 highest-risk frames**, falling back safely on VRAM spikes, and returning both a `frame_timeline` array and a heatmap for the highest-scoring frame.

3. **AI-Generated Text Detection (`app/inference.py` → `weights/text_hf/`)**

   Auto-loads label mappings (`id2label`), optional `detector-config.json` temperature scaling, and `max_length` up to `512` tokens to separate human-written text from AI-generated text (including casual and Hinglish inputs).

4. **Cross-Modal Consistency (`openai/clip-vit-base-patch32`)**

   When both media and text are submitted, CLIP scores visual-text divergence (`image_text_mismatch`) to flag out-of-context captions.

---

## Scoring & Decision Rules (`app/main.py`)

When multiple signals are available, `fake_risk` is computed as a normalized weighted average of active signals:

| Signal | Weight | Notes |
| :--- | :---: | :--- |
| Visual / Video (`effective_visual_prob`) | `0.45` | Active for image, video, and multimodal requests |
| AI-Text (`text_prob`) | `0.35` | Excluded in multimodal mode when caption has `< 20` words |
| Cross-Modal Mismatch (`mismatch_prob`) | `0.20` | Active when both media and text are provided |

```text
authenticity_score = int(round((1.0 - fake_risk) * 100))
```

**Verdict thresholds:**

- `>= 70` → `Authentic`
- `40–69` → `Suspicious`
- `< 40` → `Likely Manipulated`

**Guardrails & flags:**

- **Short-caption exclusion:** Multimodal captions under `20` words are still scored in `breakdown.text_misinfo_prob` for transparency, but excluded from `weighted_signals` with a low-confidence flag so one-line captions do not tank real photos.
- **Text flag:** `text_prob >= 0.65` triggers `"High probability of AI-generated text detected"` (or the low-confidence note for short multimodal captions).
- **Out-of-context mismatch:** `mismatch_prob >= 0.60` triggers `"Out-of-context media: visual content diverges from accompanying claim"`; `mismatch_prob >= 0.70` caps `authenticity_score` at `69` (`Suspicious`) so a real photo paired with a contradicting claim never reports `Authentic`.
- **Upload limit (`app/config.py`):** `max_upload_mb = 100` (configurable via `MAX_UPLOAD_MB` in `.env` or environment).

---

## Models: Custom Training vs. Deployed Backbones

This project maintains **reproducible in-house training pipelines** under `training/` alongside **pretrained Hugging Face backbones** selected after empirical evaluation for production accuracy.

### Deployed Production Weights (Mirrored at `KuroSaka-Tech/LarpWare`)

| Component | Local Path | Disk Size | Upstream Model | Label Mapping / Config |
| :--- | :--- | :---: | :--- | :--- |
| **Vision & Video** | `weights/vision_hf/` | `745M` | [`haywoodsloan/ai-image-detector-deploy`](https://huggingface.co/haywoodsloan/ai-image-detector-deploy) | `id2label={0: 'artificial', 1: 'real'}`, `fake_ids=[0]` |
| **AI Text** | `weights/text_hf/` | `479M` | [`andreas122001/roberta-mixed-detector`](https://huggingface.co/andreas122001/roberta-mixed-detector) | `id2label={0: 'human-produced', 1: 'machine-generated'}`, `ai_ids=[1]`, `temp=1.0`, `max_length=512` |
| **Cross-Modal Alignment** | HF Cache | — | [`openai/clip-vit-base-patch32`](https://huggingface.co/openai/clip-vit-base-patch32) | Loaded on CUDA at startup |

All three models run concurrently on a **6 GB laptop GPU (NVIDIA GeForce RTX 3050 6GB)** using **`3,438 MiB` VRAM (`56%`)** including concurrent inference.

### In-House Training Pipelines (`training/`)

- **Custom Vision Baseline (`training/prepare_vision.py`, `training/train_vision.py`, `training/run_vision_win11.ps1`):**

  ConvNeXt-Tiny classifier training pipeline (`weights/vision_convnext_tiny.pth`, `107M`), plus dataset downloader (`training/download_vision.py`) and Hugging Face weight uploader (`training/sync_hf.py`).

- **Custom Text Baseline (`training/prepare_text.py`, `training/train_text.py`):**

  Fine-tuned `distilbert-base-uncased` (`weights/text_distilbert/`, `257M`) on a balanced `WELFake_Dataset.csv` split (`7,000` real + `7,000` fake, `max_length=256`, `batch_size=16`, `epochs=3`, `fp16` AMP on RTX 3050 6GB).

- **Why we pivoted to `vision_hf` and `text_hf`:**

  - The **WELFake DistilBERT** baseline solves *fake news vs. formal journalism*, not *AI-generated vs. human-written text*. Even after correcting Zenodo `WELFake` label polarity (`0=REAL, 1=FAKE` — the original `prepare_text.py` inverted labels by default), it scored real college notices and Hinglish messages at `0.9831–0.9981`.
  - **`haywoodsloan/ai-image-detector-deploy`** outperformed the local ConvNeXt-Tiny baseline on metadata-stripped images, achieving **`AUROC = 0.9659`** with zero false positives on our evaluation set.

The custom training pipelines are maintained separately from the deployed production backbones. The production models were selected based on comparative evaluation rather than assuming that a locally trained model would automatically perform better.

### AI-Text Model Selection Sweep (CPU Evaluation)

Candidate pretrained AI-text detectors were evaluated against real college notices, Hinglish chat text, a clean `225`-word human essay, synthetic AI snippets, and a `271`-word AI story (with terminal paste escape markers stripped before scoring):

| Candidate Model | Human FP (4-sample) | AI TP (3-sample) | Clean Human (`225w`) | Clean AI (`271w`) | Logit Gap (`AI−HUM`) | Outcome |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`andreas122001/roberta-mixed-detector`** | **0/4** | **3/3** | `0.1011` (`-2.18`) | `0.9999` (`+9.70`) | `11.88` | **Selected (9/9)** |
| `rasbt/ai-text-detector-distilbert` | 0/4 | 2/3 | `0.0017` (`-6.36`) | `0.9999` (`+9.64`) | `16.00` | Missed `AI_NOTICE` |
| `rasbt/ai-text-detector-modernbert` | 1/4 | 2/3 | `0.0011` (`-6.78`) | `0.9990` (`+6.86`) | `13.64` | FP on dev note + missed `AI_NOTICE` |
| `fakespot-ai/roberta-base-ai-text-detection-v1` | 0/4 | 3/3 | `0.9937` (`+5.06`) | `0.9998` (`+8.78`) | `3.72` | FP on clean essay |

**Evaluation note:** The small human/AI sample counts in the model-selection table represent manually inspected sanity-check examples used to compare individual predictions and identify obvious classification issues. They are not the complete automated evaluation dataset.

Larger automated evaluation runs were performed separately to assess model performance across substantially more samples, with reported accuracy results in the approximately **94–99% range**, depending on the evaluated model and test configuration.

Manual inspection and automated evaluation serve different purposes: automated evaluation measures performance across larger datasets, while manual checks help verify individual predictions and catch unexpected behaviour.

---

## Repository Layout

```text
Larpware/
├── app/
│   ├── __init__.py
│   ├── config.py        # Settings (e.g., max_upload_mb = 100, weight paths)
│   ├── database.py      # Analysis logging
│   ├── inference.py     # vision_hf, video top-3 + saliency, text_hf, CLIP
│   ├── main.py          # FastAPI routes, fusion weights, verdict & guards
│   ├── provenance.py    # Layer 0 C2PA / SynthID container inspection
│   └── security.py      # Toggleable IP whitelist & rate limiting
├── training/
│   ├── download_vision.py
│   ├── prepare_text.py  # WELFake normalization & balancing
│   ├── prepare_vision.py
│   ├── run_vision_win11.ps1
│   ├── sync_hf.py       # Hugging Face weight mirror uploader
│   ├── train_text.py   # DistilBERT FP16 fine-tuning script
│   └── train_vision.py # ConvNeXt-Tiny training script
├── weights/             # Untracked local weights (mirrored on HF Hub)
│   ├── vision_hf/
│   ├── text_hf/
│   └── vision_meta.json
├── requirements.txt
└── requirements-current.txt
```

---

## Local Setup & Running

### 1. Clone and install dependencies

```bash
git clone https://github.com/KuroSaka-Tech/LarpWare.git
cd LarpWare
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-current.txt
```

### 2. Fetch model weights from Hugging Face

Download `vision_hf/` and `text_hf/` from `KuroSaka-Tech/LarpWare` into `weights/`:

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="KuroSaka-Tech/LarpWare",
    repo_type="model",
    local_dir="weights",
    allow_patterns=["vision_hf/*", "text_hf/*", "vision_meta.json"],
)
```

### 3. Optional environment variables (`.env`)

```env
MAX_UPLOAD_MB=100
HF_TOKEN=<optional-token-for-uploading-weights>
```

### 4. Start the API server

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Startup logs confirm `vision_hf`, `text_hf`, and `CLIP` are loaded on `cuda` (or CPU if CUDA is unavailable).

---

## API Reference

### `GET /health`

Returns server readiness, device, loaded models, and security toggles:

```json
{
  "status": "ok",
  "device": "cuda",
  "models_loaded": { "vision": true, "text": true, "clip": true },
  "security": { "ip_whitelist_enabled": false, "rate_limit_enabled": true }
}
```

### `POST /api/analyze`

Accepts `multipart/form-data` with at least one of:

- `file` — image or video (`.mp4`, `.mov`, `.webm`, `.mkv`, `.avi`), up to `100 MB`
- `text` — raw text or accompanying caption

Returns `400 Bad Request` (`"Provide at least a file (image/video) or text."`) if both are empty, `413` if upload exceeds `MAX_UPLOAD_MB`, or `429` if rate limiting triggers.

#### Quick `curl` examples

```bash
# Text
curl -sS --form-string "text=Your sample paragraph here." http://127.0.0.1:8000/api/analyze

# Image or video
curl -sS -F "file=@sample.mp4" http://127.0.0.1:8000/api/analyze

# Multimodal (media + caption)
curl -sS -F "file=@photo.jpg" --form-string "text=Caption claim here." http://127.0.0.1:8000/api/analyze
```

#### Response schema

```json
{
  "media_type": "image | video | text | multimodal",
  "overall_verdict": "Authentic | Suspicious | Likely Manipulated",
  "authenticity_score": 0,
  "breakdown": {
    "visual_deepfake_prob": 0.0001,
    "text_misinfo_prob": null,
    "image_text_mismatch": null
  },
  "flags": [],
  "provenance": {
    "status": "none | ai_metadata_detected",
    "has_c2pa_container": false,
    "signature_verified": false,
    "markers": [],
    "containers": [],
    "detail": "..."
  },
  "heatmap_base64": "<base64 JPEG saliency overlay or null>",
  "frame_timeline": [0.0, 0.001, "..."]
}
```

> **Schema note:** `breakdown.text_misinfo_prob` currently carries the **AI-generated text probability** (`p_ai`) to stay backward-compatible with existing frontend/extension clients.

---

## Verified End-to-End Smoke Test (RTX 3050 6GB, CUDA)

Observed results from local `/api/analyze` integration tests:

| Case | HTTP | Latency | Score | `vis` | `txt` | `clip` | Verdict / Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `TXT_HUMAN` | `200` | `0.21s`* | `100` | — | `0.0009` | — | `Authentic` |
| `TXT_HING` | `200` | `0.03s` | `98` | — | `0.0176` | — | `Authentic` |
| `TXT_AI` | `200` | `0.02s` | `0` | — | `0.9997` | — | `Likely Manipulated` |
| `IMG_REAL` | `200` | `0.73s` | `100` | `0.0001` | — | — | `Authentic` (`jpeg:APP1`, no C2PA) |
| `IMG_FAKE` | `200` | `0.20s` | `1` | `0.9906` | — | — | `Likely Manipulated` (`png:caBX` C2PA/SynthID) |
| `VID_REAL` (`1080×1920`, `46.12 MB`) | `200` | `4.44s` | `100` | `0.001` | — | — | `Authentic` (`12` frames) |
| `VID_FAKE` (`1280×720`, `5.56 MB`) | `200` | `1.11s` | `0` | `0.9999` | — | — | `Likely Manipulated` (`12` frames) |
| `MM_REAL_CASUAL` | `200` | `0.48s` | `88` | `0.0001` | `0.9999` | `0.3977` | `Authentic` (short caption excluded) |
| `MM_MISMATCH` | `200` | `0.45s` | `69`† | `0.0001` | `0.9999` | `0.8418` | `Suspicious` (`Out-of-context media` flag) |
| `EMPTY_4XX` | `400` | `0.00s` | — | — | — | — | Validation error returned cleanly |

*\*First request after startup includes CUDA warm-up.*

*†With the `mismatch_prob >= 0.70` cap active in `app/main.py` (pre-cap weighted score was `74`).*

These are individual end-to-end smoke tests intended to verify the complete API pipeline. They are separate from the larger automated model evaluation runs described above.

---

## Re-Running Custom Training Scripts (Optional)

```bash
# Text baseline (WELFake; pass --flip-labels only for mirrors where 0=Fake, 1=Real)
python training/prepare_text.py --input raw_data/WELFake_Dataset.csv --output data/news.csv
python training/train_text.py --csv data/news.csv --save-dir weights/text_distilbert --batch-size 16 --epochs 3

# Vision baseline (ConvNeXt-Tiny)
python training/prepare_vision.py
python training/train_vision.py
```

---

## Known Limitations

- **Structural provenance only:** `app/provenance.py` detects container markers (`c2pa`, `jumb`, `synthid`, etc.) without cryptographic signature validation.
- **Short-text calibration:** Single-line captions under `20` words still misfire on paragraph-trained AI-text detectors, which is why multimodal mode excludes them from the weighted score.
- **Detector vintage:** `andreas122001/roberta-mixed-detector` was trained on GPT-3.5-era encyclopedic/abstract datasets; broaden validation before claiming general accuracy on newer LLMs or non-English scripts.
- **Smoke-test coverage:** End-to-end video validation above covers two `.mp4` samples — benchmark additional codecs (`.webm`, `.mov`) and heavily compressed messaging-app clips before wide deployment.
- **Legacy naming:** `breakdown.text_misinfo_prob` and the `503` fallback string (`"Text misinformation model is not loaded yet."`) retain earlier misinformation terminology.
- **Rate limiting:** Enabled by default (`rate_limit_enabled: true`); burst frontend/extension calls may hit `HTTP 429`.
- **Evaluation generalization:** Automated evaluation results depend on the datasets, class distribution, and test conditions used. Reported accuracy should not be interpreted as a universal guarantee of detection performance.

---

## Credits

- Vision detector: [`haywoodsloan/ai-image-detector-deploy`](https://huggingface.co/haywoodsloan/ai-image-detector-deploy)
- Text detector: [`andreas122001/roberta-mixed-detector`](https://huggingface.co/andreas122001/roberta-mixed-detector)
- Cross-modal encoder: [`openai/clip-vit-base-patch32`](https://huggingface.co/openai/clip-vit-base-patch32)
- Optional text baseline dataset: WELFake (`Zenodo 4561253`)

All third-party models and datasets remain credited to their original authors. Their respective licences and usage conditions apply.