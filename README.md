<div align="center">

# Cross-view structural consensus for interpretable molecular property prediction

**M**ulti-view **A**ggregation of **G**raphs for **N**eural **E**mbedding of **T**opologies

*A multi-view molecular graph learning framework for interpretable molecular
property prediction — combining BRICS / Junction-Tree / Murcko fragmentation,
cross-view meta-graph construction, multi-objective self-supervised
pre-training, and ChemBERTa-2-augmented fine-tuning.*

</div>

## Overview

<p align="center">
  <img src="docs/Overview.png" alt="MAGNET framework overview" width="100%">
</p>

---

## Prerequisites

| Requirement | Notes |
|---|---|
| Python 3.10 | Conda recommended; the paper used 3.10.20 |
| NVIDIA GPU + CUDA | the paper used CUDA 12.8; CPU works but is slow |
| PyTorch + PyTorch Geometric | install builds matching your CUDA toolkit |
| Hugging Face Hub access | ChemBERTa weights are fetched at run time, not shipped |

---

## Setup

### 1. Environment

```bash
git clone https://github.com/sslim-aidrug/MAGNET.git
cd MAGNET

# create and activate a conda environment
conda create -n magnet python=3.10 -y
conda activate magnet

# install PyTorch for your CUDA toolkit (https://pytorch.org), then
# torch-scatter from the matching PyG wheel index, e.g. for torch 2.11 / CUDA 12.8:
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install torch-scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.11.0+cu128.html

# remaining dependencies
pip install -r requirements.txt
```

The project root defaults to the repository directory; override it by exporting
`MAGNET_BASE_DIR`. All commands below assume the `magnet` environment is active.

### 2. Dataset

The **raw inputs** and the **split indices used in the paper** are tracked:

```text
data/
├── raw/
│   ├── zinc250k.csv              # pre-training corpus (249,456 molecules)
│   └── moleculenet/              # 10 downstream benchmarks
│       ├── bbbp.csv  bace.csv  hiv.csv  sider.csv  clintox.csv
│       ├── tox21.csv  toxcast.csv
│       └── esol.csv  freesolv.csv  lipo.csv
├── filtered_data/                # molecules retained after preprocessing
└── splits/
    ├── random/<ds>-random-42.npz
    └── scaffold/<ds>-scaffold-42.npz
```

These derive from public sources — **MoleculeNet** (<https://moleculenet.org/>)
and the **ZINC250K** subset of ZINC (via the Junction-Tree VAE repository,
<https://github.com/wengong-jin/icml18-jtnn>); please cite them as well. Split
indices follow the molecule ordering after preprocessing, not original CSV rows.

---

## Run

The pipeline runs in four numbered steps (`scripts/`). Pass a GPU index as the
first argument.

```bash
# 1) Build meta-graphs from the raw CSVs (omit the names to build every dataset)
bash scripts/step1_build_metagraphs.sh 0 16 bbbp
#    -> outputs/graphs/<ds>_graphs.pkl

# 2) Generate train/val/test splits for a new seed (optional; seed 42 is shipped)
bash scripts/step2_generate_splits.sh 7

# 3) Pre-train the GraphGPS encoder on ZINC250K (optional)
bash scripts/step1_build_metagraphs.sh 0 16 zinc250k   # required input for step 3
bash scripts/step3_pretrain.sh 0
#    -> outputs/pretrain/pretrained_gps_epoch50.pt

# 4) Fine-tune on a downstream benchmark over 5 seeds (42-46)
bash scripts/step4_finetune.sh 0 BBBP random
#    DATASET in {BBBP, BACE, HIV, SIDER, ClinTox, Tox21, ToxCast, ESOL, FreeSolv, Lipo}
#    SPLIT   in {random, scaffold}
```

Step 4 defaults to the released encoder `checkpoints/pretraining/MAGNET_model.pt`
and the hyperparameters in `configs/downstream_defaults.yaml`; both can be
overridden (`--pretrained-path`, `--lr`, `--output-dir`, …).

---

## Project layout

```text
MAGNET/
├── magnet/                          # Python package (run as `python -m magnet.<module>`)
│   ├── conf.py                      #   argument / path configuration
│   ├── gps_model.py                 #   GraphGPS encoder (FragmentGPS) + projection heads
│   ├── hp_defaults.py               #   dataset-specific hyper-parameter defaults
│   ├── features.py                  #   RDKit-derived molecule and fragment features
│   ├── metagraph/                   #   ── core: meta-graph construction ──
│   │   ├── fragmentation.py         #     BRICS / JT / Murcko fragmentation
│   │   ├── graph_builder.py         #     meta-graph assembly
│   │   ├── pipeline.py              #     end-to-end preprocessing pipeline
│   │   ├── node_features.py         #     node features
│   │   └── pos_encoding.py          #     positional / structural encodings
│   ├── pretrain.py                  #   multi-objective pre-training on ZINC250K
│   ├── finetune.py                  #   fine-tuning + multi-seed evaluation
│   ├── evaluate.py                  #   test-set evaluation from a checkpoint
│   └── data_preprocessing/          #   random / scaffold splitting
├── scripts/                         # step1-4 pipeline
├── configs/                         # dataset definitions + downstream defaults
├── checkpoints/pretraining/         # released encoder + descriptor normalisation stats
├── data/                            # raw CSVs, filtered data, split indices
├── docs/Overview.png
├── requirements.txt
├── LICENSE
└── README.md
```

`outputs/` holds every generated artefact (meta-graphs, checkpoints, logs); it is
excluded from Git and regenerable from the steps above. MAGNET is released under
the MIT License; see `LICENSE` for third-party notices.
