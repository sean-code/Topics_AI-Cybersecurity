#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --job-name=chuad_ft_transformer
#SBATCH --output=experiments/results/slurm_transformer_%j.out
#SBATCH --error=experiments/results/slurm_transformer_%j.err
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
    conda activate base || true
fi

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

for seed in 42 123 2026; do
    python -m src.training.train_classifier --model transformer --seed "$seed" --epochs 40 --patience 6 --num-workers 2
done