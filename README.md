# BeyondPixels — Multimodal Medical Imaging Analysis

**Project Artishow 2025–2026 | Télécom Paris**

A collaborative research prototype investigating multilabel chest-pathology classification using chest X-rays and radiology reports from [Open-I](https://openi.nlm.nih.gov/).

## Research highlights

- **95,931,925 parameters** in the bidirectional BERT–ViT model, predicting 21 labels.
- **0.9886 mean test AUC** on the reported 968-sample test set; best validation AUC 0.9881.
- Image-only DenseNet-121 baseline: **0.780 mean AUC**.
- Interpretability experiments with attention maps, Grad-CAM and cross-modal ablation.

These are results from the project's own evaluation, not independent clinical validation.

## Architecture

```mermaid
flowchart TD
    T[Radiology report] --> B[Custom BERT encoder: 256d]
    I[Chest X-ray] --> V[ViT-B/16: 197 tokens, 768d]
    B --> P[Text projection: 512d]
    V --> Q[Image projection: 512d]
    P --> X[Bidirectional cross-attention: 8 heads]
    Q --> X
    X --> C[Text CLS pooling]
    X --> A[Learned image attention pooling]
    C --> F[Concatenate: 1024d]
    A --> F
    F --> H[Classification head: 512d]
    H --> Y[21 label logits]
```

Text queries attend to image keys/values and image queries attend to text keys/values in parallel. Each branch includes residual connections, a feed-forward network and layer normalization. See [fusion implementation](src/mmmia/multimodal_fusion/architecture_1/).

## Individual contributions — Aziz Chebil

As documented in the [team tracking log](SUIVI.md), Aziz:

- Linked image records with XML metadata and diagnostic labels.
- Fine-tuned DenseNet-121 and ViT classifiers, experimenting with multilabel stratification, augmentation and asymmetric loss.
- Implemented and trained the bidirectional cross-attention classifier using the team's text encoder and a pretrained chest X-ray ViT.
- Investigated model behavior through attention maps, Grad-CAM, blank-input ablations and representation similarity.

This was a collaborative project. The team's text models, alternative fusion architectures, DICOM processing, deployment and package refactoring are credited in the tracking log.

## Evaluation and limitations

The very high fusion AUC prompted investigation of possible dataset overlap and text-derived diagnostic shortcuts. The tracking log reports that attention frequently highlighted image borders, Grad-CAM localization was weak or inconsistent, and fused image representations were strongly sensitive to report content. Full radiology reports may contain diagnostic findings: the result is not evidence of equivalent image-only diagnostic accuracy or clinical readiness. The indication-only Q-Former experiment uses different inputs and is not a controlled head-to-head comparison. Independent validation and verification of pretraining/evaluation overlap are necessary before stronger claims.

**Public mirror:** this repository contains code; the institutional GitLab LFS server hosts the original datasets and weights. Full reproduction requires access to those assets.

---

## 📂 Repo layout

```
MM-MIA/
├── pyproject.toml              # Single Python environment for the whole project
├── requirements-lock.txt       # Pinned versions (reproducibility)
├── .gitignore / .gitattributes # Git + LFS config (datasets and models)
├── .lfsconfig                  # LFS points to GitLab ENST only
│
├── SUIVI.md                    # Team tracking log (kept at the root for visibility)
│
├── src/mmmia/                   # Python code (installable package)
│   ├── text_classification/     # NLP on radiology reports
│   │   ├── notebooks/           # Exploration and training notebooks
│   │   ├── models/              # Architectures (BERT, classifier, encoder...)
│   │   ├── data/                # Dataset, tokenizer, labeliser, splits
│   │   ├── checkpoints/         # Trained tokenizer
│   │   └── scripts/             # Pipelines (finetune, pretrain, kfold, cxr_bert)
│   ├── image_classification/    # CV on PNG images
│   │   ├── notebooks/           # cv_model_vit*, cv_model_01...
│   │   └── scripts/             # .py versions of the notebooks (cv_model_01, cv_model_vit_04)
│   ├── dicom/                   # DICOM pipeline (preprocessing, 3D volumes)
│   │   ├── notebooks/           # Preprocessing, DenseNet/3D fine-tuning...
│   │   ├── scripts/             # Preprocessing/windowing CLI
│   │   ├── labels/              # Label CSVs + mapping/filtering utilities
│   │   └── dicom_gpu_telecom/   # 3D training pipeline for the Télécom GPU cluster
│   ├── multimodal_fusion/       # Image+text fusion (ViT + BERT)
│   │   ├── architecture_1/      # Bidirectional cross-attention (AUC 0.9886)
│   │   ├── architecture_3/      # Label-aligned Q-Former + CGGM
│   │   ├── projector_llm/       # Fusion via projector + LLM (LLaVA-style, Gemma)
│   │   └── common/              # Paired dataset, leak-free splits, losses, transforms
│   └── API_BP/                  # FastAPI inference API (deployed on Railway)
│
├── data/                       # Datasets (Git LFS — see data/README.md)
│   ├── text_classification/    # Labeled CSVs
│   ├── image_classification/   # train.zip, test.zip
│   ├── dicom/
│   │   ├── raw/                # Original .dcm files
│   │   ├── preprocessed_multiwindow/
│   │   └── metadata/           # Metadata CSVs
│   └── labeling/               # NLMCXR_reports + derived datasets
│
├── models/                     # Trained weights (Git LFS — see models/README.md)
│   └── api/                    # model_full.pth (model served by the API)
│
├── docs/                       # Project documentation
│   ├── figures/                # ROC curves, training curves...
│   └── report/                 # Final report (LaTeX)
│
├── scripts/                    # Shell scripts (cluster, etc.)
└── tests/                      # Pytest tests
```

---

## 🚀 Installation

### Requirements
- **Python 3.12 recommended** (the project supports ≥ 3.10, but **avoid 3.14**: no `torch` wheels yet).
  Debian/Ubuntu: `sudo apt install python3.12 python3.12-venv`
- [Git LFS](https://git-lfs.com/) (`sudo apt install git-lfs && git lfs install`)
- CUDA (optional, for GPU training — see note below)

### Clone the repo (institutional access)

For public source inspection, clone `https://github.com/Aziz-Chebil/BeyondPixels.git`. The original LFS workflow below requires institutional access.
```bash
git clone git@gitlab.enst.fr:proj104/2025-2026/MM-MIA.git
cd MM-MIA
git lfs pull   # downloads datasets and models (can take a while)
```

### Set up the environment

The venv **is not versioned** (see `.gitignore`): everyone recreates it locally.

**Option A — `uv` (recommended, fast, manages Python for you)**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # install uv once (no sudo needed)
uv venv --python 3.12 .venv                       # creates the venv (downloads Python 3.12 if needed)
source .venv/bin/activate
uv pip install -r requirements-lock.txt           # exact reproduction of the team's versions
# … or, to develop the mmmia package:
uv pip install -e ".[all]"                        # editable + dev tools + jupyter
```

**Option B — plain `pip`**
```bash
python3.12 -m venv .venv          # ⚠️ not python3.14 (no torch wheels) ; Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-lock.txt   # exact reproduction
# … or: pip install -e ".[dev,notebook]"
```

> **`requirements-lock.txt`** = pinned versions → use this to simply run the project.
> **`pip install -e ".[all]"`** (from `pyproject.toml`) = for development (editable + dev + notebook mode).

> **GPU/CUDA**: the lock file pins `torch==2.12.0` (default CPU/portable build). For the CUDA build, install torch from the PyTorch index, e.g.:
> `pip install torch --index-url https://download.pytorch.org/whl/cu124`

---

## 🧪 Usage

### Launch a notebook
```bash
jupyter lab src/mmmia/text_classification/notebooks/
```

### Run the inference API
```bash
cd src/mmmia/API_BP
uvicorn app.main:app --reload --port 8000
```
See [`src/mmmia/API_BP/README.md`](src/mmmia/API_BP/README.md) for the required checkpoints and Railway deployment.

### Train a model (text classification)
```bash
python -m mmmia.text_classification.scripts.finetune
```

---

## 📈 Key results

| Approach | Modality | Model | Score |
|---|---|---|---|
| Image classification | Image | DenseNet-121 | Mean AUC **0.780** |
| Image classification | Image | ViT (`vit-chest-xray`) | Mean AUC **0.773** |
| Text classification | Text | Fine-tuned CXR-BERT | AUC **0.94** |
| **Multimodal fusion** (`architecture_1`) | Image + Text | Custom BERT (256d) + ViT (768d), bidirectional cross-attention | Mean AUC **0.9886** |
| Multimodal fusion (`architecture_3`) | Image + Text | Label-aligned Q-Former, image + indication only (no findings) | Macro AUC **0.70** / micro **0.76** |
| DICOM 3D | Volume | 3D ResNet-18 (Kinetics-400) | AUC **0.592** |

The near-perfect score of `architecture_1` (0.9886) motivated a dedicated interpretability analysis (attention maps, Grad-CAM, text/image ablation via cosine similarity) to investigate the contribution of the image and report and assess potential leakage — see [`src/mmmia/multimodal_fusion/architecture_1/interpretability/`](src/mmmia/multimodal_fusion/architecture_1/interpretability/).

---

## 📊 Data & models

All heavy files (`*.dcm`, `*.zip`, `*.pth`, `*.ckpt`, PNGs under `data/`) are managed via **Git LFS on GitLab ENST**.

- `git lfs pull` downloads everything
- `git lfs pull --include="data/text_classification/**"` downloads only a subset

See [`data/README.md`](data/README.md) and [`models/README.md`](models/README.md) for the full structure.

---

## 🤝 Git workflow

- One **branch per member / per feature** (`feat/<name>`, `fix/<name>`).
- Merge via **Merge Request** on GitLab after review.
- `main` is protected: no direct push except for urgent quick fixes.
- Progress tracking lives in [`SUIVI.md`](SUIVI.md).

### Remotes
- `origin` = `gitlab.enst.fr` (main remote, with LFS)
- `github` = public read-only mirror (code only, no LFS data)

---

## 👥 Team

See [`SUIVI.md`](SUIVI.md) for role distribution and progress.
