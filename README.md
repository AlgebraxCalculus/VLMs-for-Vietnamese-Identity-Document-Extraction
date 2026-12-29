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
  → card_split      split by physical card, synthetic images in train only
  → prepare_dataset write the splits, augment train only
  → train.py        QLoRA fine-tuning (one adapter per card side)
  → evaluate.py     Field Accuracy / CER / micro-F1 on the test split
  → compare_seeds   merge the seeds, intervals and tests by card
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
│   ├── data_pipeline/   # auto_label, label_tool, card_split, prepare_dataset
│   ├── models/          # vlm_registry, lora_setup
│   ├── baselines/       # ocr_engines, field_parser, ocr_registry
│   └── utils/           # cccd_schema, metrics, card_stats, console
├── scripts/             # train, evaluate, eval_baseline, rescore,
│                        # compare_seeds, compare_models, benchmark,
│                        # cloud_sync, kaggle_train
├── app/main.py          # FastAPI service
├── tests/               # unit tests (CPU)
├── notebooks/           # 01 labeling → 06 OCR baseline (Colab), 07 sync, 08 Kaggle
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

# Front images whose labels look wrong or contradict another photo of the same card
python -m src.data_pipeline.card_split labels \
    --front data/draft/Front_draft.jsonl --out data/label_issues.json

# Second look at just those images, card by card
python -m src.data_pipeline.label_tool --mode suspect \
    --jsonl data/draft/Front_draft.jsonl --front_dir data/Front

# Second look at the real back photos and a random sample of 100 synthetic ones
python -m src.data_pipeline.label_tool --mode back \
    --jsonl data/draft/Back_draft.jsonl --back_dir data/Back \
    --provenance result_back/provenance_back.json
```

The test set is labelled twice. After the split (section 2), once per side:

```bash
# Second annotator: empty fields, saved to Front_second.jsonl, the draft is not touched
python -m src.data_pipeline.label_tool --mode second \
    --jsonl data/draft/Front_draft.jsonl --front_dir data/Front \
    --split_manifest data/split/card_split.json

# Both annotators together: only the images they read differently
python -m src.data_pipeline.label_tool --mode settle \
    --jsonl data/draft/Front_draft.jsonl --front_dir data/Front \
    --split_manifest data/split/card_split.json

# Share of corrected labels, agreement per field, how disagreements were settled
python -m src.data_pipeline.label_report \
    --draft data/draft/Front_draft.jsonl --split_manifest data/split/card_split.json
```

Run `prepare_dataset` again after settling, with the same split manifest. The report warns when
a corrected card number puts one card in two splits. Keep the `.bak_recheck` and `.bak_settle`
files: the report compares against them.

### 2. Split by card

Photos of one physical card must stay in one split, otherwise the test set measures cards
the model has already seen. The split is made once, for both sides:

```bash
python -m src.data_pipeline.card_split make \
    --front data/draft/Front_draft.jsonl --back data/draft/Back_draft.jsonl \
    --front_dir data/Front --back_names_dir data/Back_new \
    --back_ocr result_back/eval_paddleocr_back_ocr.jsonl result_back/eval_paddle_vietocr_back_ocr.jsonl \
    --provenance result_back/provenance_back.json \
    --ratios 0.7,0.1,0.2 --back_ratios 0.5,0.1,0.4 \
    --out data/split/card_split.json

python -m src.data_pipeline.prepare_dataset \
    --input data/draft/Front_draft.jsonl --split_manifest data/split/card_split.json \
    --image_root data/Front --out_dir data/dataset_card/Front --aug_dir data/aug_card/Front

python -m src.data_pipeline.card_split audit --strict \
    --manifest data/split/card_split.json --dataset_dir data/dataset_card/Front
```

Ratios count real photographs. The back keeps more of them for the test set, because its
synthetic images, which only go to train, already make up most of the training data.

Without `--split_manifest`, `prepare_dataset` falls back to the image-level 80/10/10 split of
the first experiments. The reports in `result_front/` and `result_back/` come from that split.

### 3. Train

```bash
python scripts/train.py \
    --train_jsonl data/dataset_card/Front/train.jsonl \
    --val_jsonl   data/dataset_card/Front/val.jsonl \
    --image_root  data/Front \
    --output_dir  checkpoints/qwen-cccd-lora-front \
    --model_name  Qwen/Qwen2.5-VL-3B-Instruct \
    --model_key   qwen \
    --seed 42
```

Running the same command again after an interruption continues from the last complete
checkpoint. An `--output_dir` that holds a run with another configuration is refused, so use
one directory per seed.

### 4. Evaluate

```bash
python scripts/evaluate.py \
    --test_jsonl data/dataset_card/Front/test.jsonl \
    --adapter_dir checkpoints/qwen-cccd-lora-front \
    --image_root data/Front \
    --report_path result_card/seed42/front/eval_qwen_ft_front.json

# OCR baseline: nothing is trained, so no seed folder
python scripts/eval_baseline.py \
    --test_jsonl data/dataset_card/Front/test.jsonl \
    --image_root data/Front --engine paddle_vietocr \
    --report_path result_card/baseline/front/eval_paddle_vietocr_front.json

# Merge all seeds: mean, spread between seeds, card-level intervals and paired tests
python scripts/compare_seeds.py --side front --result_root result_card \
    --test_jsonl data/dataset_card/Front/test.jsonl --manifest data/split/card_split.json \
    --out_dir result_card/summary/front
```

`compare_seeds.py` leaves out, and names, any run made on another set of images. It also
reports accuracy with diacritics ignored, back-side accuracy without the constant `noi_cap`,
the kind of every wrong field (`src/utils/error_analysis.py`), and the labels that every
fine-tuned model contradicts with the same answer. The same tables for the image-level split:

```bash
python scripts/error_report.py --result_dir result_back --side back --real_only
```

`scripts/compare_models.py --report_dir <dir>` still builds the single-seed table of the first
experiments.

### 5. Run on Kaggle

GitHub is the source of the code and Google Drive of the data; Kaggle holds a private copy.

1. `notebooks/07_sync.ipynb` on Colab (CPU) uploads the labelled images, the labels and the
   card split to a **private** Kaggle dataset. It refuses a public one.
2. `notebooks/08_kaggle_train.ipynb` on Kaggle trains and evaluates, two runs at a time on
   GPU T4 x2. It stops before the session limit and the next session continues from there.
3. `07_sync.ipynb` copies the adapters and reports back to Drive for notebook 05.

Make the split (notebook 02, sections 1, 2 and 4, once per side, no GPU needed) before step 1: Kaggle never splits the
data itself, so every run uses the same manifest.

### 6. Serve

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
python -m unittest discover -s tests -t .   # card split, label tool, training resume, seed comparison, error kinds, sync
```

## Notes

- The Colab notebooks in `notebooks/` are the intended workflow and run in order 01 → 06.
  Run notebook 06 in a separate session because of the PaddleOCR dependency conflict.
- VietOCR downloads its config and weights from `vocr.vn`, whose TLS certificate has
  expired. Cache the files locally and set `VIETOCR_CACHE_DIR`; notebook 06 does this.
- Card images, model weights and adapters are not in the repository.
- Per-record evaluation output (`*_preds.jsonl`, `*_ocr.jsonl`) contains real CCCD field
  values and is git-ignored. Notebook 05 needs it, so regenerate it locally.
