# Example usage (smoke-test)

```python
import torch
from models import PointVAE, emd_loss, vae_loss

vae = PointVAE(n_points=5660, latent_dim=16, m=256)
x = torch.randn(2, 4, 5660)

dense, coarse, mu, logvar = vae(x)

# Ground-truth xyz from input, subsampled to 1024 for EMD
x_xyz = x[:, :3, :].permute(0, 2, 1)          # (2, 5660, 3)
idx = torch.randperm(5660)[:1024]
target_sub = x_xyz[:, idx, :]                  # (2, 1024, 3)
target_full = x_xyz                            # (2, 5660, 3)

# Chamfer (full target)
loss_chamfer = vae_loss(dense, target_full, mu, logvar, recon="chamfer")

# EMD (subsampled target)
loss_emd = vae_loss(dense, target_sub, mu, logvar, recon="emd")

# Standalone emd_loss
loss_emd_direct = emd_loss(dense[:, :1024, :], target_sub)

# Invalid recon raises ValueError
try:
    vae_loss(dense, target_full, mu, logvar, recon="l2")
except ValueError as e:
    print(f"ValueError: {e}")

print(f"dense:         {dense.shape}")
print(f"target_full:   {target_full.shape}")
print(f"target_sub:    {target_sub.shape}")
print(f"loss_chamfer:  {loss_chamfer.item():.4f}")
print(f"loss_emd:      {loss_emd.item():.4f}")
print(f"loss_emd_direct: {loss_emd_direct.item():.4f}")
```

## Expected output

```bash
ValueError: Unknown recon loss 'l2'. Choose 'chamfer' or 'emd'.
dense:           torch.Size([2, 4096, 3])
target_full:     torch.Size([2, 5660, 3])
target_sub:      torch.Size([2, 1024, 3])
loss_chamfer:    <positive float>
loss_emd:        <positive float>
loss_emd_direct: <positive float>
```