#!/bin/bash
# eX3 (Slurm) job: score trained checkpoints against ED→ES baselines
# (no motion, mean displacement, linear map, coarse-sampling floor).
# See scripts/eval_baselines.py. Same one-time setup as train_slurm.sh.
#
# Submit (defaults to the final run + the four β sweep runs):
#           sbatch eval_slurm.sh
# Or name checkpoints explicitly:
#           sbatch eval_slurm.sh checkpoints/<run>/best.pt [more.pt ...]
# Output:   logs/ukb_vae_eval_<jobid>.out, and eval_baselines.tsv next to each checkpoint.

#SBATCH --partition=dgx2q
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --job-name=ukb_vae_eval
#SBATCH --output=logs/%x_%j.out

set -o errexit

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

# eX3's 16 GB soft virtual-memory limit is too low for torch + CUDA.
ulimit -v "$(ulimit -Hv)"

date
hostname
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

source .venv/bin/activate

if [ "$#" -gt 0 ]; then
    CKPTS=("$@")
else
    CKPTS=(
        checkpoints/2026-12-05_040332_atlas_final_b0.2/best.pt
        checkpoints/2026-12-04_170249_atlas_sweep_b0.01/best.pt
        checkpoints/2026-12-04_175822_atlas_sweep_b0.05/best.pt
        checkpoints/2026-12-04_185401_atlas_sweep_b0.1/best.pt
        checkpoints/2026-12-04_194945_atlas_sweep_b0.2/best.pt
    )
fi

python -u scripts/eval_baselines.py --workers "${SLURM_CPUS_PER_TASK:-8}" "${CKPTS[@]}"

date
echo "All done"
