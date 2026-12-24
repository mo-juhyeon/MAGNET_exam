#!/bin/bash
# Fine-tune MAGNET with the dataset-specific configurations in configs/downstream_defaults.yaml.
# Usage: bash scripts/step4_finetune.sh [GPU] [DATASET] [SPLIT]
set -e
GPU=${1:-0}; DATASET=${2:-BBBP}; SPLIT=${3:-random}
cd "$(dirname "$0")/.."

# all five seeds (42-46); add --seed 42 for a single run
python -m magnet.finetune --gpu "$GPU" --dataset "$DATASET" --split-type "$SPLIT"
