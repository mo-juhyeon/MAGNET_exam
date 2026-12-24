<div align="center">

# Cross-view structural consensus for interpretable molecular property prediction

**M**ulti-view **A**ggregation of **G**raphs for **N**eural **E**mbedding of **T**opologies

*BRICS / Junction Tree / Murcko fragmentation → cross-view meta-graph → multi-objective
self-supervised pre-training → ChemBERTa-2-augmented fine-tuning.*

</div>

<p align="center">
  <img src="docs/Overview.png" alt="MAGNET framework overview" width="100%">
</p>

---

## Repository overview

MAGNET integrates complementary molecular fragmentation views into a unified meta-graph through
explicit fragment correspondences, enabling molecular property prediction and attention-based
fragment attribution.

This repository provides the implementation of MAGNET for molecular property prediction, including
molecular preprocessing, cross-view meta-graph construction, self-supervised pre-training, downstream
fine-tuning and evaluation.

The pre-trained MAGNET encoder, benchmark datasets, data splits and dataset-specific
hyperparameters are provided. Downstream models can be reproduced using the provided fine-tuning
scripts.

| | |
|---|---|
| Fragmentation views | BRICS, Junction Tree and Murcko, merged into one cross-view meta-graph |
| Fragment node features | 932D = 548D RDKit-derived features + 384D ChemBERTa-77M-MTR CLS embedding |
| Cross-view edge weight | Directed atom overlap normalized by the source fragment, with view-aware maximum aggregation over valid cross-view fragment pairs |
| Pre-training | Multi-objective self-supervised learning on ZINC250K: graph-graph contrastive learning, molecular descriptor regression and SMILES-graph alignment |
| Downstream model | Projection-based residual fusion of graph and whole-molecule representations, followed by concatenation and a two-layer prediction head |

---

## Setup

```bash
git clone https://github.com/sslim-aidrug/MAGNET.git
cd MAGNET

conda create -n magnet python=3.10.20 -y
conda activate magnet

pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install torch-scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.11.0+cu128.html
pip install -r requirements.txt
```

Set `MAGNET_BASE_DIR` to specify an alternative repository root.

The ChemBERTa weights are downloaded from the Hugging Face Hub at the **pinned revision**
`66b895cab8adebea0cb59a8effa66b2020f204ca`; they are not redistributed here.

The experiments were run on Linux with CUDA-enabled GPUs.

---

## Data

Shipped and version-controlled:

```text
data/raw/zinc250k.csv                      raw pre-training corpus, 249,456 molecules
data/raw/moleculenet/<ds>.csv              the 10 raw MoleculeNet benchmarks
data/splits/random/<ds>-random-42.npz      random split indices, split seed 42
data/splits/scaffold/<ds>-scaffold-42.npz  scaffold split indices, split seed 42
```

The ZINC250K pre-training corpus is derived from the ZINC database (Sterling and Irwin, 2015), and
the ten downstream benchmark datasets are obtained from MoleculeNet (Wu et al., 2018). Please cite
the original data sources when using these datasets.

The ZINC250K corpus is shipped unfiltered. The preprocessing pipeline excludes molecules that
overlap with the downstream benchmarks, matching on canonical isomeric SMILES, which leaves the
249,340 molecules the encoder was pre-trained on.

Both splitting schemes use a target ratio of 0.8 / 0.1 / 0.1. Random splitting uses label-based
stratification for classification and quantile-based stratification for regression. Scaffold
splitting follows the balanced Bemis-Murcko procedure.

The provided split indices correspond to the molecular ordering after preprocessing, rather than the
original CSV row indices.

Meta-graph bundles are not distributed and can be generated using
`scripts/step1_build_metagraphs.sh`, which writes `outputs/graphs/<ds>_graphs.pkl`. The molecule
counts after preprocessing are:

| Dataset | Raw molecules | Retained molecules | Excluded molecules |
|---|---:|---:|---:|
| ZINC250K | 249,456 | 249,340 | 116 |
| BBBP | 2,050 | 2,039 | 11 |
| BACE | 1,513 | 1,513 | 0 |
| HIV | 41,127 | 41,120 | 7 |
| SIDER | 1,427 | 1,421 | 6 |
| ClinTox | 1,484 | 1,480 | 4 |
| Tox21 | 7,831 | 7,820 | 11 |
| ToxCast | 8,597 | 8,568 | 29 |
| ESOL | 1,128 | 1,128 | 0 |
| FreeSolv | 642 | 642 | 0 |
| Lipo | 4,200 | 4,200 | 0 |

The MAGNET source code is distributed under the MIT License. Third-party code, datasets and
pretrained models remain subject to their respective licenses and terms of use.

---

## Run

### Fine-tuning with the pre-trained encoder

Build the molecular meta-graphs for the target dataset and fine-tune MAGNET using the provided
pre-trained encoder.

```bash
bash scripts/step1_build_metagraphs.sh 0 16 bbbp
bash scripts/step4_finetune.sh 0 BBBP random
```

The encoder is loaded from `checkpoints/pretraining/MAGNET_model.pt`. Dataset-specific
hyperparameters are applied automatically, with random splitting as the default evaluation protocol.

### Pre-training and fine-tuning from scratch

To pre-train the MAGNET encoder on ZINC250K and subsequently fine-tune it on a downstream dataset,
run:

```bash
bash scripts/step1_build_metagraphs.sh 0 16 zinc250k bbbp
bash scripts/step3_pretrain.sh 0

python -m magnet.finetune \
    --gpu 0 \
    --dataset BBBP \
    --split-type random \
    --pretrained-path outputs/pretrain/pretrained_gps_epoch50.pt
```

Pre-training outputs are saved under `outputs/pretrain/`. The released MAGNET encoder corresponds to
the epoch-50 checkpoint (`pretrained_gps_epoch50.pt`), which is the file that matches the shipped
`MAGNET_model.pt`. Pre-training additionally writes `pretrained_gps.pt` for the lowest
self-supervised validation loss and `rdkit_norm_stats.pt`.

### Other options

The data splits used in the paper are provided in `data/splits/`. To generate new splits for all
benchmarks, first build the corresponding meta-graph bundles; `scripts/step2_generate_splits.sh`
covers all ten benchmarks and both split types. For a single dataset:

```bash
python -m magnet.data_preprocessing.random_split \
    --dataset BBBP --seed 7 \
    --split-type random --task-type classification

python -m magnet.finetune \
    --dataset BBBP --split-seed 7 --seed 42 \
    --output-dir outputs/custom/random_split7
```

A single seed, an overridden hyper-parameter, or a test evaluation on its own:

```bash
python -m magnet.finetune --dataset BBBP --seed 42

python -m magnet.finetune --dataset BBBP --seed 42 --lr 1e-3 \
    --output-dir outputs/custom/bbbp_lr1e-3

python -m magnet.evaluate --dataset BBBP \
    --checkpoint outputs/downstream/random/ckpt/BBBP_seed42.pt
```

Use a separate `--output-dir` for experiments with different hyperparameters or data splits to avoid
overwriting existing checkpoints.

Dataset-specific hyperparameters are loaded from `configs/downstream_defaults.yaml`. Explicit
command-line arguments override the corresponding configurable defaults.

---

## Training and evaluation protocol

Models are trained on the training set, and hyperparameters and checkpoints are selected based on
validation performance. The selected checkpoints are evaluated on the held-out test set using
`magnet.evaluate`. Regression targets are standardized using training-set statistics.

The split seed is fixed at 42 and downstream experiments use five training seeds (42-46).

Test evaluation is performed automatically by default. Set `--eval-after-train 0` to disable it.

---

## Pre-training

| Setting | Value |
|---|---|
| Corpus | ZINC250K, 249,340 molecules (116 downstream-overlapping SMILES removed) |
| SSL split | 90% / 10% training / validation split, generator seeded 42 -> 224,406 training graphs |
| Encoder | 2 GPS layers, hidden 256, 4 heads, GATv2 local + Transformer global, mean pooling |
| Encodings | Laplacian positional encoding (8D) and degree encoding; `edge_dim` 1 (cross-view overlap weight) |
| Node input | 932D (548D RDKit-derived features + 384D ChemBERTa CLS embedding) |
| Dropout | 0.1, attention dropout 0.1 |
| Projection heads | 256 hidden -> 128 out |
| `L_GG` / `L_SG` / `L_P` | 0.1 / 0.3 / 0.3 |
| `L_P` target | 19 RDKit molecular descriptors |
| Node masking | 0.2 |
| Temperatures | 0.15 (`L_GG`), 0.2 (`L_SG`) |
| Optimiser | AdamW, weight decay 0.01, batch size 256, gradient clipping 1.0 |
| LR schedule | 4e-4, CosineAnnealingLR, `T_max = 100`, `eta_min = 1e-6` |
| ChemBERTa | `DeepChem/ChemBERTa-77M-MTR` at the revision pinned in `magnet/conf.py`, used as a frozen encoder with a trainable projection head |
| Pre-training epochs | 50 |
| Seed | 42 |

The scheduler horizon is `T_max = 100` while pre-training stops after 50 epochs, so the learning
rate follows the first half of the cosine schedule. Both are defaults in `magnet/conf.py` and are
what `scripts/step3_pretrain.sh` passes.

---

## Fine-tuning configurations

Dataset-specific fine-tuning configurations correspond to Supplementary Table S3.
`configs/downstream_defaults.yaml` holds the same values and is what `magnet.finetune` reads.

Common to all datasets and both splits:

- **Optimizer** AdamW with three parameter groups (GPS / ChemBERTa / head) in `FT` mode and two
  (GPS / head) in `Frozen` mode, where the ChemBERTa branch has no trainable parameters.
- **Scheduler** NoamLR, stepped per batch, warm-up 2 epochs.
- **Learning rate scaling** `max_lr = lr·0.1`, `init_lr = lr·0.01`, `final_lr = lr·0.001` for Lipo
  and `lr·0.01` otherwise.
- **Loss** classification `BCEWithLogitsLoss` with `pos_weight` from the training rows, averaged
  over labelled cells; regression `Huber(1.0)` with `StandardScaler` fitted on the training rows.
- **Other** batch size 64, 100 epochs, gradient clipping 1.0.

---

## Outputs

```text
outputs/
├── graphs/
│   ├── <ds>_graphs.pkl                       one meta-graph bundle per dataset (step1)
│   └── <ds>_whole_548d.pt                    molecule-level 548D feature cache
├── downstream/
│   ├── random/
│   │   ├── ckpt/<DATASET>_seed<N>.pt         best-validation-epoch weights (step4)
│   │   └── <DATASET>.log                     one log per dataset
│   └── scaffold/                             same structure
└── pretrain/                                 only if you pre-train yourself (step3)
```

`outputs/` is entirely regenerable and is excluded from Git. Whole-molecule RDKit-derived features
are cached to avoid redundant computations across training runs.

Training configurations and evaluation results are recorded in dataset-specific logs, with test
performance summarized as mean ± standard deviation across training seeds.

---

## Checkpoints

The pre-trained MAGNET encoder and descriptor normalization statistics are provided in:

```text
checkpoints/pretraining/
├── MAGNET_model.pt
├── rdkit_norm_stats.pt
└── pretrain_run_config.json
```

`MAGNET_model.pt` contains the pre-trained graph encoder weights used to initialize downstream
models. `rdkit_norm_stats.pt` contains the normalization statistics for the 19 molecular descriptors
estimated from the training subset of the pre-training corpus. `pretrain_run_config.json` records
the pre-training configuration of the provided checkpoint.

Fine-tuned checkpoints are not distributed but can be generated using the provided data splits and
fine-tuning scripts. Generated checkpoints and training results are saved under `outputs/`.

---

## Scope

This repository covers molecular preprocessing, cross-view meta-graph construction, self-supervised
pre-training, downstream fine-tuning and molecular property prediction evaluation.

Interpretability analyses, baseline implementations and ablation studies reported in the paper are
not included here.

---

## Reproducibility

The experiments were conducted using Python 3.10.20, CUDA 12.8, cuDNN 9.19.0 and an NVIDIA RTX PRO
6000 Blackwell GPU. Python package versions are specified in `requirements.txt`.

GPU operations may introduce numerical differences between repeated runs.

The raw datasets, data splits, pre-trained encoder and experimental hyperparameters are provided to
facilitate reproducibility. Meta-graph bundles can be reconstructed using the provided preprocessing
scripts.

---

## Acknowledgements

MAGNET incorporates or builds upon methods and implementations from the following projects:

- [JT-VAE](https://github.com/wengong-jin/icml18-jtnn)
- [HiMol](https://github.com/ZangXuan/HiMol)
- [GraphGPS](https://github.com/rampasek/GraphGPS)
- [Chemprop](https://github.com/chemprop/chemprop)
- [ChemBERTa-2](https://huggingface.co/DeepChem/ChemBERTa-77M-MTR)

See `LICENSE` for third-party code notices.

---

## Citation

```bibtex
@unpublished{mo2026magnet,
  title  = {Cross-view structural consensus for interpretable molecular property prediction},
  author = {Mo, Juhyeon and Lee, Myungjin and Lee, Seungyeon and Lim, Sangsoo},
  year   = {2026},
  note   = {Manuscript}
}
```
