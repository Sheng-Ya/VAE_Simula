"""VAE loss: per-substructure reconstruction term + KL divergence.

The combined loss is:

    L = Σᵢ[ chamfer(coarse_i, target_i) + alpha · chamfer(dense_i, target_i) ]
        + kl_weight · KL(q(z|x) ‖ p(z))

where the sum is over the 4 anatomical substructures (LV, RV, RVFW, EPI),
``coarse_i`` / ``dense_i`` are per-substructure decoder outputs with shapes
``(B, P_coarse, 3)`` / ``(B, P_dense, 3)`` (viewed per-substructure), and
``target_i`` is the corresponding ground-truth point cloud ``(B, P, 3)``.

KL divergence assumes a diagonal Gaussian posterior
``q(z|x) = N(mu, diag(exp(logvar)))``.

Standalone utilities:
- ``chamfer_distance``: symmetric Chamfer on flat ``(B, P, 3)`` tensors.
- ``substructure_chamfer``: Chamfer summed over substructures, accepts
  ``(B, 4, P, 3)`` tensors.
- ``emd_loss``: entropy-regularised Earth Mover's Distance via Sinkhorn OT.
"""

from __future__ import annotations

import torch


def _sq_dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pairwise squared distances ``(B, Pa, Pb)`` via ||a||² + ||b||² - 2a·b."""
    a_sq = (a**2).sum(dim=-1, keepdim=True)
    b_sq = (b**2).sum(dim=-1, keepdim=True)
    return (a_sq + b_sq.transpose(1, 2) - 2.0 * torch.bmm(a, b.transpose(1, 2))).clamp(min=0.0)


def _gathered_sq_dist(a: torch.Tensor, b: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """``||a_i - b_idx[i]||²`` per point of ``a``: ``(B, Pa)``, differentiable in a and b."""
    b_nn = torch.gather(b, 1, idx.unsqueeze(-1).expand(-1, -1, b.shape[-1]))
    return ((a - b_nn) ** 2).sum(dim=-1)


def chamfer_distance(
    pred: torch.Tensor,
    target: torch.Tensor,
    n_sample: int | None = None,
) -> torch.Tensor:
    """Symmetric Chamfer distance between two point clouds.

    The nearest-neighbour search runs without autograd; distances are then
    recomputed on the matched pairs only. The gradient equals that of the
    dense ``min`` formulation (up to ties), without keeping the ``(B, P, Q)``
    matrix alive for the backward pass.

    Args:
        pred: Float tensor of shape ``(B, P, 3)``.
        target: Float tensor of shape ``(B, Q, 3)``.
        n_sample: If set, each direction averages over a random subset of
            ``n_sample`` of its own points (shared across the batch), while
            still searching the *full* opposite cloud. That is an unbiased
            estimate of the exact loss, with extra variance only. (Subsampling
            the searched cloud instead would inflate the distances.) ``None``
            computes the exact loss.

    Returns:
        Scalar mean Chamfer distance averaged over the batch.
    """
    if n_sample is None:
        with torch.no_grad():
            dist2 = _sq_dist(pred, target)  # (B, P, Q)
            idx_p2t = dist2.argmin(dim=2)  # (B, P)
            idx_t2p = dist2.argmin(dim=1)  # (B, Q)
            del dist2
        p_sub, t_sub = pred, target
    else:
        p_sub = pred[:, torch.randperm(pred.shape[1], device=pred.device)[:n_sample]]
        t_sub = target[:, torch.randperm(target.shape[1], device=target.device)[:n_sample]]
        with torch.no_grad():
            idx_p2t = _sq_dist(p_sub, target).argmin(dim=2)
            idx_t2p = _sq_dist(t_sub, pred).argmin(dim=2)

    nn_pred_to_tgt = _gathered_sq_dist(p_sub, target, idx_p2t).mean(dim=1)  # (B,)
    nn_tgt_to_pred = _gathered_sq_dist(t_sub, pred, idx_t2p).mean(dim=1)  # (B,)
    return (nn_pred_to_tgt + nn_tgt_to_pred).mean()


def substructure_chamfer(
    pred: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Chamfer distance summed over 4 anatomical substructures.

    Folds the substructure dimension into the batch dimension to compute all
    4 per-substructure Chamfer distances in a single vectorised call, then
    sums over substructures and averages over the batch.

    Args:
        pred: Float tensor of shape ``(B, 4, P, 3)``.
        target: Float tensor of shape ``(B, 4, Q, 3)``.

    Returns:
        Scalar: sum of 4 batch-averaged Chamfer distances, one per substructure.
    """
    B, n_sub, P, _ = pred.shape
    Q = target.shape[2]

    # Fold substructure dim into batch: (B*4, P/Q, 3)
    pred_flat = pred.reshape(B * n_sub, P, 3)
    tgt_flat = target.reshape(B * n_sub, Q, 3)

    # Pairwise squared distances: (B*4, P, Q)
    pred_sq = (pred_flat**2).sum(dim=-1, keepdim=True)  # (B*4, P, 1)
    tgt_sq = (tgt_flat**2).sum(dim=-1, keepdim=True)  # (B*4, Q, 1)
    cross = torch.bmm(pred_flat, tgt_flat.transpose(1, 2))  # (B*4, P, Q)
    dist2 = (pred_sq + tgt_sq.transpose(1, 2) - 2.0 * cross).clamp(min=0.0)

    # Nearest-neighbour distances: (B*4,)
    nn_p2t = dist2.min(dim=2).values.mean(dim=1)
    nn_t2p = dist2.min(dim=1).values.mean(dim=1)

    # Symmetric Chamfer per (batch, substructure): (B, 4)
    per_sub = (nn_p2t + nn_t2p).reshape(B, n_sub)

    # Sum over 4 substructures, mean over batch
    return per_sub.sum(dim=1).mean()


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL divergence KL(N(mu, diag(exp(logvar))) || N(0, I)).

    Args:
        mu: Mean tensor of shape ``(B, D)``.
        logvar: Log-variance tensor of shape ``(B, D)``.

    Returns:
        Scalar mean KL divergence averaged over the batch.
    """
    # -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
    kl = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1)
    return kl.mean()


def emd_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    eps: float = 0.05,
    n_iters: int = 100,
) -> torch.Tensor:
    """Earth Mover's Distance via entropy-regularised Sinkhorn OT.

    Uses the Sinkhorn algorithm in log-space for numerical stability.  The
    regularisation parameter ``eps`` trades accuracy for smoothness:
    smaller values approach the true EMD but require more iterations and
    may be less stable.

    Computational cost scales as O(B * P * Q) memory and O(n_iters * B *
    P * Q) FLOPs — consider subsampling large point clouds before calling
    this function.

    Args:
        pred: Float tensor of shape ``(B, P, 3)``.
        target: Float tensor of shape ``(B, Q, 3)``.
        eps: Entropy regularisation strength. Must scale with the squared-
            distance cost: the default 0.05 assumes unit-scaled point clouds,
            but for mm-scale hearts (cost ~mm^2, spanning 0..~1e4) it needs to
            be ~40, or the Sinkhorn will not converge. See
            ``scripts/check_emd_eps.py``.
        n_iters: Number of Sinkhorn iterations. Defaults to 100.

    Returns:
        Scalar mean transport cost averaged over the batch.
    """
    B, P, _ = pred.shape
    Q = target.shape[1]

    # Pairwise squared Euclidean cost matrix (B, P, Q)
    pred_sq = (pred**2).sum(dim=-1, keepdim=True)  # (B, P, 1)
    tgt_sq = (target**2).sum(dim=-1, keepdim=True)  # (B, Q, 1)
    cross = torch.bmm(pred, target.transpose(1, 2))  # (B, P, Q)
    cost = (pred_sq + tgt_sq.transpose(1, 2) - 2.0 * cross).clamp(min=0.0)

    # Uniform marginals in log-space
    log_mu = torch.full(
        (B, P), -torch.log(torch.tensor(float(P))), device=pred.device, dtype=pred.dtype
    )
    log_nu = torch.full(
        (B, Q), -torch.log(torch.tensor(float(Q))), device=pred.device, dtype=pred.dtype
    )

    # Solve the entropic-OT plan WITHOUT autograd through the Sinkhorn loop.
    # Unrolling n_iters would retain n_iters (B, P, Q) tensors (tens-hundreds of
    # GB at these point counts) and OOM. Instead use the standard *fixed-plan*
    # gradient: treat the transport plan as constant and backprop only through
    # the explicit cost(pred) term. This is exact at the OT optimum (envelope
    # theorem) and caps backward memory at ~one (B, P, Q) matrix.
    with torch.no_grad():
        K = -cost / eps  # log-kernel (B, P, Q)
        log_u = torch.zeros_like(log_mu)  # (B, P)
        log_v = torch.zeros_like(log_nu)  # (B, Q)
        for _ in range(n_iters):
            log_u = log_mu - torch.logsumexp(K + log_v.unsqueeze(1), dim=2)
            log_v = log_nu - torch.logsumexp(K + log_u.unsqueeze(2), dim=1)
        plan = (K + log_u.unsqueeze(2) + log_v.unsqueeze(1)).exp()  # (B, P, Q)

    transport_cost = (plan * cost).sum(dim=(1, 2))  # grad flows via cost only
    return transport_cost.mean()


def density_weighted_chamfer_distance(
    pred: torch.Tensor,
    target: torch.Tensor,
    radius: float = 5.0,
    power: float = 1.0,
) -> torch.Tensor:
    """Chamfer distance with the coverage term re-weighted by inverse GT density.

    Plain Chamfer's coverage term (GT -> pred) is a *mean* over target points,
    so densely-sampled regions (chamber-wall bulk) dominate the gradient and the
    optimiser under-serves sparse/thin structures (the RV outflow tract / RVOT, the
    thin RVFW). This up-weights each GT point by ``1 / density^power`` where
    ``density`` is the number of GT neighbours within ``radius`` mm, so sparse
    points contribute in proportion to the *area* they represent rather than
    their point count. Weights are normalised to sum to 1 per cloud, so the term
    stays on the same scale as a plain mean (β / α schedules unchanged). The
    precision term (pred -> GT) is left as a plain mean.

    Unlike DCD (:func:`density_aware_chamfer_distance`), whose distance term is
    *bounded* (its gradient decays with distance, which caused the deflated
    heart), this keeps plain Chamfer's distance-growing gradient and only changes
    *where* the coverage budget is spent — targeting the sparse-region bias
    directly, without EMD's global blur. See memory ``reconstruction-diagnosis``.

    Args:
        pred: Float tensor of shape ``(B, P, 3)``.
        target: Float tensor of shape ``(B, Q, 3)``.
        radius: Neighbourhood radius (mm) for the local GT density estimate.
        power: Exponent on inverse density. ``1.0`` = full inverse-density
            weighting; ``0.0`` reduces to plain Chamfer; ``0<power<1`` softens it.

    Returns:
        Scalar mean loss averaged over the batch.
    """
    # Pairwise squared distances pred<->target: (B, P, Q)
    pred_sq = (pred**2).sum(dim=-1, keepdim=True)
    tgt_sq = (target**2).sum(dim=-1, keepdim=True)
    cross = torch.bmm(pred, target.transpose(1, 2))
    dist2 = (pred_sq + tgt_sq.transpose(1, 2) - 2.0 * cross).clamp(min=0.0)

    min_p2t = dist2.min(dim=2).values  # (B, P) precision direction
    min_t2p = dist2.min(dim=1).values  # (B, Q) coverage direction

    # Local GT density: number of GT neighbours within `radius`. Depends only on
    # the (grad-free) target, so it acts as a constant per-point weight.
    with torch.no_grad():
        tt = (tgt_sq + tgt_sq.transpose(1, 2) - 2.0 * torch.bmm(
            target, target.transpose(1, 2)
        )).clamp(min=0.0)  # (B, Q, Q)
        density = (tt < radius * radius).sum(dim=2).float()  # (B, Q), >=1 (self)
        w = density.pow(-power)
        w = w / w.sum(dim=1, keepdim=True)  # normalise -> weighted mean scale

    coverage = (w * min_t2p).sum(dim=1)   # (B,) inverse-density-weighted
    precision = min_p2t.mean(dim=1)       # (B,) plain
    return (coverage + precision).mean()


def density_aware_chamfer_distance(
    pred: torch.Tensor,
    target: torch.Tensor,
    alpha: float = 0.10,  # This is set based on the scale of the point cloud
) -> torch.Tensor:
    """Density-aware Chamfer distance between two point clouds.

    Penalizes uneven distributions by weighting the distance with the inverse
    frequency of the nearest-neighbor assignments. Based on Wu et al. (2021):
    https://github.com/wutong16/Density_aware_Chamfer_Distance

    Args:
        pred: Float tensor of shape ``(B, P, 3)``.
        target: Float tensor of shape ``(B, Q, 3)``.
        alpha: Temperature parameter for exponential distance scaling.
            Defaults to 1000.0 (standard for unit-scaled point clouds).

    Returns:
        Scalar mean DCD averaged over the batch.
    """
    B, P, _ = pred.shape
    Q = target.shape[1]

    # 1. Pairwise squared distances: (B, P, Q)
    pred_sq = (pred**2).sum(dim=-1, keepdim=True)  # (B, P, 1)
    tgt_sq = (target**2).sum(dim=-1, keepdim=True)  # (B, Q, 1)
    cross = torch.bmm(pred, target.transpose(1, 2))  # (B, P, Q)
    dist2 = (pred_sq + tgt_sq.transpose(1, 2) - 2.0 * cross).clamp(min=0.0)

    # 2. Nearest-neighbour distances and indices
    min_dist_p2t, idx_p2t = dist2.min(dim=2)  # (B, P)
    min_dist_t2p, idx_t2p = dist2.min(dim=1)  # (B, Q)

    # 3. Calculate frequencies (n_y and n_x) in a vectorized manner
    # n_y: number of points in `pred` mapping to each `target` point
    ones_p = torch.ones_like(idx_p2t, dtype=pred.dtype)
    counts_t = torch.zeros(B, Q, dtype=pred.dtype, device=pred.device)
    counts_t.scatter_add_(1, idx_p2t, ones_p)

    # n_x: number of points in `target` mapping to each `pred` point
    ones_q = torch.ones_like(idx_t2p, dtype=pred.dtype)
    counts_p = torch.zeros(B, P, dtype=pred.dtype, device=pred.device)
    counts_p.scatter_add_(1, idx_t2p, ones_q)

    # Gather the mapping frequencies for each point's specific nearest neighbour
    n_y = torch.gather(counts_t, 1, idx_p2t).clamp(min=1.0)  # (B, P)
    n_x = torch.gather(counts_p, 1, idx_t2p).clamp(min=1.0)  # (B, Q)

    # 4. Compute density-aware weighting terms
    term_p2t = 1.0 - (1.0 / n_y) * torch.exp(-alpha * min_dist_p2t)
    term_t2p = 1.0 - (1.0 / n_x) * torch.exp(-alpha * min_dist_t2p)

    # 5. Sum the directions, and average over the batch
    return (term_p2t.mean(dim=1) + term_t2p.mean(dim=1)).mean()


def vae_loss(
    coarse: torch.Tensor,
    dense: torch.Tensor,
    target: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    alpha: float = 1.0,
    kl_weight: float = 1.0,
) -> torch.Tensor:
    """Per-substructure VAE loss: coarse + dense reconstruction + KL divergence.

    Loss formula::

        L_recon = Σᵢ[ chamfer(coarse_i, target_i)
                       + alpha · chamfer(dense_i, target_i) ]
        L = L_recon + kl_weight · KL(q(z|x) ‖ p(z))

    where the sum is over the 4 anatomical substructures.

    Args:
        coarse: Per-substructure coarse point cloud of shape ``(B, 4, m, 3)``.
        dense: Per-substructure dense point cloud of shape ``(B, 4, m*16, 3)``.
        target: Per-substructure ground-truth of shape ``(B, 4, P, 3)``.
        mu: Encoder mean of shape ``(B, D)``.
        logvar: Encoder log-variance of shape ``(B, D)``.
        alpha: Weight for the dense reconstruction term. Defaults to 1.0.
        kl_weight: Scalar weight applied to the KL term. Set to 0 to compute
            reconstruction loss only. Defaults to 1.0.

    Returns:
        Scalar combined loss.
    """
    recon_coarse = substructure_chamfer(coarse, target)
    recon_dense = substructure_chamfer(dense, target)
    recon_loss = recon_coarse + alpha * recon_dense
    kl = kl_divergence(mu, logvar)
    return recon_loss + kl_weight * kl
