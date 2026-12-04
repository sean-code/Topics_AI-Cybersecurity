#!/bin/bash
#SBATCH -p compute
#SBATCH --job-name=chuad_eval_all
#SBATCH --output=experiments/results/slurm_eval_%j.out
#SBATCH --error=experiments/results/slurm_eval_%j.err
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
    conda activate base || true
fi

for seed in 42 123 2026; do
    ae_ckpt="artifacts/checkpoints/autoencoder_seed${seed}_best.pt"
    for model in mlp cnn transformer; do
        clf_ckpt="artifacts/checkpoints/${model}_seed${seed}_best.pt"
        if [[ -f "$clf_ckpt" && -f "$ae_ckpt" ]]; then
            python -m src.evaluation.run_evaluation \
                --classifier-ckpt "$clf_ckpt" \
                --ae-ckpt "$ae_ckpt" \
                --seed "$seed"
        else
            echo "Skipping ${model} seed=${seed}: missing checkpoint(s)"
        fi
    done
done