from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from datasets.point_cloud_dataset import PointCloudDataset
from models import PointVAE
from models.loss import chamfer_distance, density_aware_chamfer_distance, vae_loss
from utils.helpers import (
    plot_losses,
    plot_reconstruction_comparison,
    split_by_substructure,
)

# device = torch.device("mps")
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")


def get_nearest_neighbor_indices(
    gt: torch.Tensor, pred: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Finds the nearest neighbor indices for both directions:
    from ground truth to prediction and from prediction to ground truth.

    Args:
        gt: Ground truth tensor of shape (N, 3).
        pred: Predicted tensor of shape (M, 3).

    Returns:
        A tuple containing:
            - pred_indices (torch.Tensor): Index of the closest point in `pred` for each point in `gt`.
            - gt_indices (torch.Tensor): Index of the closest point in `gt` for each point in `pred`.
    """
    # Convert to tensors if they are numpy arrays
    if not isinstance(gt, torch.Tensor):
        gt = torch.as_tensor(gt, dtype=torch.float32)
    if not isinstance(pred, torch.Tensor):
        pred = torch.as_tensor(pred, dtype=torch.float32)

    # Calculate the pairwise Euclidean distance matrix
    dist_matrix = torch.cdist(gt, pred)

    # Direction A: Closest predicted point for every ground truth point
    pred_indices_for_gt = dist_matrix.argmin(dim=1)

    # Direction B: Closest ground truth point for every predicted point
    gt_indices_for_pred = dist_matrix.argmin(dim=0)

    return pred_indices_for_gt, gt_indices_for_pred


def get_pts(tensor: torch.Tensor, batch_idx: int, label: float) -> torch.Tensor:
    """
    Extracts the points for a specific patient and substructure label.
    Returns shape (1, P, 3) to satisfy chamfer_distance's required batch dimension.
    """
    return tensor[batch_idx, :3, tensor[batch_idx, 3, :] == label].T.unsqueeze(0)


def calculate_baselines(dataset, batch_size=4):
    print("Calculating baselines... This might take a minute.")

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    # ---------------------------------------------------------
    # Baseline #1: "No Motion" Baseline (ED -> ES)
    # What is the error if the heart didn't move at all?
    # ---------------------------------------------------------
    no_motion_loss = 0.0
    n_samples = 0

    with torch.no_grad():
        for ed, es in loader:
            ed, es = ed.to(device), es.to(device)
            B = ed.shape[0]
            for b in range(B):
                patient_loss = 0.0
                for label in [1.0, 2.0, 3.0, 4.0]:
                    ed_pts = get_pts(ed, b, label)
                    es_pts = get_pts(es, b, label)
                    patient_loss += density_aware_chamfer_distance(
                        ed_pts, es_pts
                    ).item()
                    patient_loss += density_aware_chamfer_distance(
                        ed_pts, es_pts
                    ).item()
                no_motion_loss += patient_loss
                n_samples += 1

    avg_no_motion = no_motion_loss / max(n_samples, 1)
    print(f"\n[Baseline #1] No Motion (ED vs ES) Chamfer Loss: {avg_no_motion:.4f}")
    print(
        " -> Your model's reconstruction loss MUST be lower than this value to be useful."
    )

    # ---------------------------------------------------------
    # Baseline #2: "Static Template" Baseline
    # What is the error if the model just predicts the same average/template heart?
    # ---------------------------------------------------------
    # First pass: compute the mean ES shape across all samples
    loader_avg = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    ref_es_sum = None
    n_total = 0
    for _, es in loader_avg:
        es = es.to(device)
        B = es.shape[0]
        if ref_es_sum is None:
            ref_es_sum = es.sum(dim=0)
        else:
            ref_es_sum += es.sum(dim=0)
        n_total += B
    ref_es = ref_es_sum / n_total

    template_loss = 0.0
    n_samples = 0

    with torch.no_grad():
        for _, es in loader:
            es = es.to(device)
            B = es.shape[0]
            for b in range(B):
                patient_loss = 0.0
                for label in [1.0, 2.0, 3.0, 4.0]:
                    template_pts = ref_es[:3, ref_es[3, :] == label].T.unsqueeze(0)
                    target_pts = get_pts(es, b, label)
                    patient_loss += density_aware_chamfer_distance(
                        template_pts, target_pts
                    ).item()
                    patient_loss += density_aware_chamfer_distance(
                        template_pts, target_pts
                    ).item()
                template_loss += patient_loss
                n_samples += 1

    avg_template_shape = template_loss / max(n_samples, 1)
    print(
        f"\n[Baseline #2] Static Template Shape Chamfer Loss: {avg_template_shape:.4f}"
    )
    print(
        " -> If your model's loss is higher than this, it is likely experiencing mode collapse"
    )
    print("    (e.g., memorizing one single generic shape and ignoring the input ED).")


def calculate_reconstruction_error(
    dataset: PointCloudDataset,
    checkpoint_dir: Path,
    batch_size: int = 4,
    plot_it: bool = False,
):
    # 1. Initialize dataset and dataloader for test cases
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    # 2. Initialize and load the trained VAE model (use the latest checkpoint)
    ckpt_files = sorted(checkpoint_dir.glob("checkpoint_epoch_*.pt"))
    if not ckpt_files:
        raise FileNotFoundError(f"No checkpoint_epoch_*.pt found in {checkpoint_dir}")
    checkpoint = torch.load(ckpt_files[-1])
    saved_config = checkpoint.get("config", {})
    latent_dim = saved_config.get("latent_dim", 16)
    m = saved_config.get("m", 256)

    # 2. Now initialize the model with the correct dynamic parameters
    n_points = dataset[0][0].shape[-1]
    model = PointVAE(n_points=n_points, latent_dim=latent_dim, m=m)

    # Load the trained weights from the checkpoint
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    model = model.to(device)
    model.eval()

    if plot_it:
        plot_reconstruction(loader, model, checkpoint_dir)
    total_recon_error = 0.0
    n_batches = 0

    # Calculate error on test cases
    with torch.no_grad():
        for ed, es in loader:
            ed, es = ed.to(device), es.to(device)

            # Forward pass: input the ED shape to get the coarse and dense point clouds
            coarse, dense, mu, logvar = model(ed)

            # Extract full point clouds per substructure (LV=1, RV=2, RVFW=3, EPI=4)
            targets = []
            for label in [1.0, 2.0, 3.0, 4.0]:
                batch_pts = [
                    es[b, :3, es[b, 3, :] == label].T for b in range(es.shape[0])
                ]
                targets.append(torch.stack(batch_pts, dim=0))

            # Calculate the reconstruction error using only chamfer distance
            recon_error = 0.0
            for i in range(4):
                recon_error += density_aware_chamfer_distance(
                    coarse[:, i, :, :], targets[i]
                )
                recon_error += 1.0 * density_aware_chamfer_distance(
                    dense[:, i, :, :], targets[i]
                )

            total_recon_error += recon_error.item()
            n_batches += 1

    print(
        f"[Test set] Distance for sampled shapes: \n\t{total_recon_error / max(n_batches, 1):.4f}"
    )


def plot_reconstruction(loader: DataLoader, model: PointVAE, save_dir: Path):

    # 1. Grab the first batch from the loader
    ed_sample, es_sample = next(iter(loader))

    # 2. Send ED to the model to generate the predicted ES point cloud
    ed_sample = ed_sample[:1].to(next(model.parameters()).device)
    _, dense_sample, _, _ = model(ed_sample)

    # 3. Extract the target ES shape
    # Slice the first 3 rows (X,Y,Z coordinates), remove the label channel,
    # transpose to (N, 3), and move to CPU numpy
    gt_points = es_sample[0][:3, :].T.detach().cpu()

    # 4. Extract Prediction: Flatten the 4 substructures together safely into an (N, 3) numpy array
    pred_points = dense_sample.reshape(1, -1, 3)[0].detach().cpu()

    # Filter to only the points that match to the ground truth using nearest-neighbor
    (pred_indices_for_gt, gt_indices_for_pred) = get_nearest_neighbor_indices(
        gt_points, pred_points
    )
    matched_pred_points = pred_points[pred_indices_for_gt]

    # --- Side-by-Side 3D Comparison Plot ---
    fig = plt.figure(figsize=(12, 6))

    # Subplot 1: True Target Shape (ES Ground Truth)
    ax1 = fig.add_subplot(131, projection="3d")
    ax1.scatter(
        gt_points[:, 0], gt_points[:, 1], gt_points[:, 2], s=2, c="tab:blue", alpha=0.5
    )
    ax1.set_title(f"Ground Truth (ES)\n{gt_points.shape[0]} points")

    # Subplot 2: Model Prediction (Generated ES Shape)
    ax2 = fig.add_subplot(132, projection="3d")
    ax2.scatter(
        matched_pred_points[:, 0],
        matched_pred_points[:, 1],
        matched_pred_points[:, 2],
        s=2,
        c="tab:orange",
        alpha=0.5,
    )
    ax2.set_title(
        f"Reconstruction (Generated ES)\n{matched_pred_points.shape[0]} points"
    )

    # Subplot 3: Overlay
    ax3 = fig.add_subplot(133, projection="3d")
    ax3.scatter(
        matched_pred_points[:, 0],
        matched_pred_points[:, 1],
        matched_pred_points[:, 2],
        s=1,
        c="tab:orange",
        alpha=0.75,
    )
    ax3.scatter(
        gt_points[:, 0],
        gt_points[:, 1],
        gt_points[:, 2],
        s=1,
        c="tab:blue",
        alpha=0.5,
    )

    ax3.set_title("Overlay")

    # Standardize axes and labels
    for ax in [ax1, ax2, ax3]:
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")

    # Path(save_dir).mkdir(exist_ok=True)
    plt.savefig(save_dir / "full_reconstruction.png", bbox_inches="tight", dpi=200)
    # plt.show()
    plt.close()

    print("Plot saved successfully!")
    print(f" -> Ground Truth ES Shape: {gt_points.shape}")
    print(f" -> Predicted ES Shape:     {pred_points.shape}")


def main():
    n_samples = 384
    data_dir = Path("data/")
    checkpoint_dir = Path("checkpoints/2026-07-16_2028")
    dataset = PointCloudDataset(data_dir=data_dir, length=n_samples, seed=42)

    calculate_baselines(dataset, batch_size=32)
    calculate_reconstruction_error(
        dataset, checkpoint_dir=checkpoint_dir, batch_size=32, plot_it=True
    )


if __name__ == "__main__":
    main()
