#!/bin/bash
# eX3 (Slurm) β sweep: one array task per β, run one at a time (%1).
# Same one-time setup as train_slurm.sh (uv sync, data/UKBRVLV.h5 copied over).
#
# Submit:   sbatch train_sweep_slurm.sh
# Monitor:  squeue -u $USER ; tail -f logs/ukb_vae_sweep_<jobid>_<task>.out
# Results:  uv run scripts/pick_sweep_beta.py picks the largest β whose mean
#           val_recon over the last 5 epochs is within +10% of the best (docs/PLAN.md).
# Then the final run:
#           VAE_EXPERIMENT=atlas_final VAE_BETA=<β> sbatch --export=ALL train_slurm.sh

#SBATCH --partition=dgx2q
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --job-name=ukb_vae_sweep
#SBATCH --array=0-3%1
#SBATCH --output=logs/%x_%A_%a.out

set -o errexit

BETAS=(0.01 0.05 0.1 0.2)
export VAE_BETA=${BETAS[$SLURM_ARRAY_TASK_ID]}
export VAE_EXPERIMENT=atlas_sweep

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs checkpoints

# eX3 sets a 16 GB soft virtual-memory limit; torch + CUDA + the ~6 GB cache
# exceed it (MemoryError). Raise the soft limit to the hard limit.
ulimit -v "$(ulimit -Hv)"
echo "virtual memory limit: $(ulimit -v)"

date
hostname
echo "β sweep task $SLURM_ARRAY_TASK_ID: VAE_BETA=$VAE_BETA"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# Venv built on the login node by `uv sync`; activating needs no network.
source .venv/bin/activate

# -u: unbuffered, so progress streams into the log.
python -u train.py

date
echo "All done"
