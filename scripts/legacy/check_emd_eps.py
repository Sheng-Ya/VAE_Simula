"""Does emd_loss's default eps=0.05 actually converge on mm-scale hearts?
Sinkhorn only works when eps is commensurate with the cost scale (here mm^2).
We check convergence via the marginal violation: a converged transport plan's
row/col sums must equal the uniform marginals (1/P, 1/Q). Big violation = the
100 iterations did NOT converge -> the EMD is degenerate at that eps.
Run from repo root, PYTHONPATH=repo root.
"""
from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from datasets.point_cloud_dataset import PointCloudDataset
from models import PointVAE
from models.loss import chamfer_distance

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def emd_diag(pred, target, eps, n_iters=100):
    B, P, _ = pred.shape
    Q = target.shape[1]
    ps = (pred**2).sum(-1, keepdim=True)
    ts = (target**2).sum(-1, keepdim=True)
    cost = (ps + ts.transpose(1, 2) - 2 * torch.bmm(pred, target.transpose(1, 2))).clamp(min=0)
    log_mu = torch.full((B, P), -torch.log(torch.tensor(float(P))), device=pred.device)
    log_nu = torch.full((B, Q), -torch.log(torch.tensor(float(Q))), device=pred.device)
    K = -cost / eps
    lu, lv = torch.zeros_like(log_mu), torch.zeros_like(log_nu)
    for _ in range(n_iters):
        lu = log_mu - torch.logsumexp(K + lv.unsqueeze(1), dim=2)
        lv = log_nu - torch.logsumexp(K + lu.unsqueeze(2), dim=1)
    T = (K + lu.unsqueeze(2) + lv.unsqueeze(1)).exp()
    cost_val = (T * cost).sum().item()
    # marginals should be uniform; measure how far off (relative to target mass)
    row_err = (T.sum(2) - log_mu.exp()).abs().max().item() / (1.0 / P)
    col_err = (T.sum(1) - log_nu.exp()).abs().max().item() / (1.0 / Q)
    return cost_val, row_err, col_err


def main():
    ds = PointCloudDataset("data/", length=64, seed=42)
    ck = torch.load("checkpoints/2026-07-21_1219_cached/best.pt", map_location=DEVICE)
    cfg = ck["config"]
    model = PointVAE(n_points=ds[0][0].shape[-1], latent_dim=cfg["latent_dim"], m=cfg["m"]).to(DEVICE)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    ed, es = next(iter(DataLoader(ds, batch_size=8, shuffle=False)))
    with torch.no_grad():
        _, dense, _, _ = model(ed.to(DEVICE))

    b, sub_idx, label = 0, 1, 2.0  # RV
    g = es[b, :3, es[b, 3, :] == label].T.unsqueeze(0).to(DEVICE)
    p = dense[b, sub_idx].unsqueeze(0)
    print(f"RV: pred {tuple(p.shape[1:])}, target {tuple(g.shape[1:])}, coords span "
          f"{g.min():.0f}..{g.max():.0f} mm")
    print(f"chamfer (mm^2 reference): {chamfer_distance(p, g).item():.1f}\n")
    print("eps      transport_cost   marginal_err(row/col; <<1 = converged)")
    for eps in [0.05, 1.0, 10.0, 50.0, 200.0]:
        c, re, ce = emd_diag(p, g, eps)
        print(f"{eps:6.2f}   {c:12.2f}     row={re:6.2f}  col={ce:6.2f}")


if __name__ == "__main__":
    main()
