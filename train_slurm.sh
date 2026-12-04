#!/bin/bash
# eX3 (Slurm) GPU training job for ukb-shape-vae.
#
# One-time setup on the LOGIN node (compute nodes may have no internet):
#     curl -LsSf https://astral.sh/uv/install.sh | sh
#     cd ~/VAE_Simula && uv sync && mkdir -p logs data
#     # from the Mac:  scp data/UKBRVLV.h5 ex3:~/VAE_Simula/data/
#
# Submit:   sbatch train_slurm.sh
#           VAE_EXPERIMENT=chamfer_crisp_3label_b1 sbatch --export=ALL train_slurm.sh
# Monitor:  squeue -u $USER ; tail -f logs/ukb_vae_<jobid>.out
# Partition/GPU names: confirm with `sinfo -o "%P %G %l"` and edit below.

#SBATCH --partition=dgx2q
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
# The 32,768-sample cache alone is about 6 GB of RAM.
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --job-name=ukb_vae
#SBATCH --output=logs/%x_%j.out

set -o errexit

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs checkpoints

# eX3 sets a 16 GB soft virtual-memory limit; torch + CUDA + the ~6 GB cache
# exceed it (MemoryError). Raise the soft limit to the hard limit.
ulimit -v "$(ulimit -Hv)"
echo "virtual memory limit: $(ulimit -v)"

date
hostname
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# Venv built on the login node by `uv sync`; activating needs no network.
source .venv/bin/activate

export VAE_EXPERIMENT=${VAE_EXPERIMENT:-chamfer_crisp_3label}

# -u: unbuffered, so progress streams into the log.
python -u train.py

date
echo "All done"
