#!/bin/bash
# Quick eX3 sanity check: GPU visible, venv works, torch sees CUDA, a tensor op runs on the GPU.
# Submit from the repo root:  sbatch test_gpu_slurm.sh   (log: logs/gpu_test_<jobid>.out)
# Partition: keep in sync with train_slurm.sh (confirm with `sinfo -o "%P %G %l"`).

#SBATCH --partition=dgx2q
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:10:00
#SBATCH --job-name=gpu_test
#SBATCH --output=logs/%x_%j.out

set -o errexit

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

date
hostname
nvidia-smi

source .venv/bin/activate
which python

python -u - <<'EOF'
import torch
print("torch", torch.__version__, "cuda build", torch.version.cuda)
assert torch.cuda.is_available(), "CUDA not available: driver/torch mismatch or no GPU allocated"
print("device:", torch.cuda.get_device_name(0))
x = torch.randn(4096, 4096, device="cuda")
y = (x @ x).sum().item()
torch.cuda.synchronize()
print("matmul on GPU ok:", y)
import h5py, numpy, pandas, scipy, sklearn  # project deps import cleanly
print("deps ok")
EOF

date
echo "GPU test passed"
