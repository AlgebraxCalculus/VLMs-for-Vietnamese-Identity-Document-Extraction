# VLMs for Vietnamese Identity Document Extraction

## Overview

Extract structured JSON from photos of Vietnamese citizen ID cards (CCCD) using
fine-tuned Vision-Language Models.

Instead of running OCR and mapping the recognized text onto fields with rules, the model
is fine-tuned with QLoRA to emit the field JSON directly. The repository covers the full
pipeline — labeling, training, evaluation and serving — and includes traditional OCR
baselines (PaddleOCR, VietOCR) scored under identical conditions.

## Workflow

```
card photos
  → auto_label      draft labels from Qwen2.5-VL-7B
  → label_tool      human review in a Gradio UI  → ground truth
  → prepare_dataset 80/10/10 split, augment train only
  → train.py        QLoRA fine-tuning (one adapter per card side)
  → evaluate.py     Field Accuracy / CER / micro-F1 on the test split
  → app/main.py     FastAPI endpoint returning the JSON
```

## Architecture

- **`src/utils/cccd_schema.py`** — the field schema and the prompts. The card side is
  inferred from the file name, and the prompt asks only for that side's fields.
- **`src/models/vlm_registry.py`** — one place for all model configuration: shared
  settings (LoRA targets, image size, LoRA rank) and per-family differences (vision
  module names, processor kwargs, `max_length`). Adding a model means adding an entry
  here, not branching in the scripts.
- **`src/models/lora_setup.py`** — loads the base model in 4-bit NF4 and attaches LoRA.
- **`src/baselines/`** — the OCR baselines: engines behind one interface, plus a parser
  that maps OCR lines onto the same schema.
- **`app/main.py`** — serves one 4-bit base with both side adapters attached, switching
  adapter per request.

Supported models: `qwen` (Qwen2.5-VL-3B), `internvl` (InternVL3.5-2B), `llama_vision`
(Llama-3.2-11B-Vision).

## Project Structure

```text
├── src/
│   ├── data_pipeline/   # auto_label, label_tool, prepare_dataset
│   ├── models/          # vlm_registry, lora_setup
│   ├── baselines/       # ocr_engines, field_parser, ocr_registry
│   └── utils/           # cccd_schema, metrics, console
├── scripts/             # train, evaluate, eval_baseline, rescore,
│                        # compare_models, benchmark
├── app/main.py          # FastAPI service
├── notebooks/           # 01 labeling → 06 OCR baseline (Colab)
├── result_front/        # evaluation reports
├── result_back/
├── requirements.txt
└── requirements-ocr.txt
```

## Requirements

- Python 3.12+
- NVIDIA GPU with CUDA. Qwen2.5-VL-3B and InternVL3.5-2B fit a 15GB T4 in 4-bit;
  Llama-3.2-11B-Vision needs a 24GB L4.
- A Hugging Face account with the license accepted for
  `meta-llama/Llama-3.2-11B-Vision-Instruct` (gated model).

## Installation

```bash
git clone <repository-url>
cd VLMs-for-Vietnamese-Identity-Document-Extraction

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

The OCR baselines need a **separate environment** — installing `paddleocr` changes
`numpy`/`opencv` and can break a working `torch`:

```bash
pip install -r requirements-ocr.txt
pip install --no-deps "vietocr>=0.3.11"
pip install einops gdown prefetch-generator lmdb pyyaml
```

Log in for gated models with `huggingface-cli login`, or set `HF_TOKEN` in Colab Secrets.
Notebook 04 publishes the API through ngrok and reads `NGROK_TOKEN` from Colab Secrets.

## Configuration

Serving is configured with environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `MODEL_KEY` | from adapter metadata | `qwen`, `internvl` or `llama_vision` |
| `CHECKPOINT_DIR` | `checkpoints` | holds `{model_key}-cccd-lora-{front,back}` |
| `BASE_MODEL` | registry `model_id` | local base model snapshot |
| `MAX_NEW_TOKENS` | `512` | generation cap |
| `MAX_BATCH_SIZE` | `4` | images per generate call |
| `DEFAULT_SIDE` | unset | side used when it cannot be inferred |

For the OCR baselines:

| Variable | Purpose |
|---|---|
| `VIETOCR_CACHE_DIR` | directory with `base.yml`, `vgg-transformer.yml`, `vgg_transformer.pth` |
| `VIETOCR_WEIGHTS` | explicit path to the VietOCR weights |
| `PADDLE_ENABLE_MKLDNN` | set to `1` to re-enable oneDNN (off by default) |

## Usage

### 1. Label

```bash
python -m src.data_pipeline.auto_label \
    --input_dir data/Front --result_dir data/draft \
    --model_name Qwen/Qwen2.5-VL-7B-Instruct

python -m src.data_pipeline.label_tool \
    --jsonl data/draft/Front_draft.jsonl \
    --front_dir data/Front --back_dir data/Back

python -m src.data_pipeline.prepare_dataset \
    --input data/draft/Front_draft.jsonl \
    --out_dir data/dataset/Front --aug_dir data/aug/Front
```

### 2. Train

```bash
python scripts/train.py \
    --train_jsonl data/dataset/Front/train.jsonl \
    --val_jsonl   data/dataset/Front/val.jsonl \
    --image_root  data/Front \
    --output_dir  checkpoints/qwen-cccd-lora-front \
    --model_name  Qwen/Qwen2.5-VL-3B-Instruct \
    --model_key   qwen
```

### 3. Evaluate

```bash
python scripts/evaluate.py \
    --test_jsonl data/dataset/Front/test.jsonl \
    --adapter_dir checkpoints/qwen-cccd-lora-front \
    --image_root data/Front \
    --report_path result_front/eval_qwen_ft_front.json

# OCR baseline
python scripts/eval_baseline.py \
    --test_jsonl data/dataset/Front/test.jsonl \
    --image_root data/Front --engine paddle_vietocr \
    --report_path result_front/eval_paddle_vietocr_front.json

# Merge reports into comparison tables
python scripts/compare_models.py --report_dir result_front
```

### 4. Serve

```bash
export MODEL_KEY=qwen
export CHECKPOINT_DIR=checkpoints
export BASE_MODEL=models/Qwen2.5-VL-3B-Instruct
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | model served, adapters loaded |
| `POST /extract-cccd/` | one image, `side=truoc\|sau\|auto` |
| `POST /extract-cccd/batch` | several images |

```bash
curl -X POST "http://localhost:8000/extract-cccd/?side=auto" \
     -F "file=@cccd_front_1.png"
```

### Checks (no GPU needed)

```bash
python -m src.baselines.field_parser    # parser smoke test, exits non-zero on failure
python -m src.utils.metrics             # metric sanity check
```

## Notes

- The Colab notebooks in `notebooks/` are the intended workflow and run in order 01 → 06.
  Run notebook 06 in a separate session because of the PaddleOCR dependency conflict.
- VietOCR downloads its config and weights from `vocr.vn`, whose TLS certificate has
  expired. Cache the files locally and set `VIETOCR_CACHE_DIR`; notebook 06 does this.
- Card images, model weights and adapters are not in the repository.
- Per-record evaluation output (`*_preds.jsonl`, `*_ocr.jsonl`) contains real CCCD field
  values and is git-ignored. Notebook 05 needs it, so regenerate it locally.
