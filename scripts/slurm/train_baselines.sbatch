#!/bin/bash
#SBATCH -p compute
#SBATCH --job-name=chuad_baselines
#SBATCH --output=experiments/results/slurm_baselines_%j.out
#SBATCH --error=experiments/results/slurm_baselines_%j.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
    conda activate base || true
fi

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

for seed in 42 123 2026; do
    python -m src.training.train_classifier --model mlp --seed "$seed" --epochs 40 --patience 6 --num-workers 2
    python -m src.training.train_classifier --model cnn --seed "$seed" --epochs 40 --patience 6 --num-workers 2
    python -m src.training.train_autoencoder --seed "$seed" --epochs 40 --patience 6 --percentile 95.0 --num-workers 2
done