import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader

# Add the project root directory to Python's system path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from datasets.point_cloud_dataset import PointCloudDataset
from models import PointVAE
from utils.helpers import split_by_substructure


def extract_latent_vectors(model, dataloader, device):
    """
    Passes the dataset through the encoder to extract the mean (mu)
    of the latent distribution for each shape.
    """
    model.eval()
    latent_vectors = []

    print("Extracting latent vectors from the dataset...")
    with torch.no_grad():
        for ed, _ in dataloader:
            ed = ed.to(device)
            # Use the encoder to get the latent representations
            mu, _ = model.encoder(ed)
            latent_vectors.append(mu.cpu().numpy())

    # Concatenate all batches into a single (N_samples, latent_dim) array
    return np.concatenate(latent_vectors, axis=0)


def plot_explained_variance(pca, save_dir):
    """
    Plots the explained variance ratio for each Principal Component.
    """
    plt.figure(figsize=(8, 5))
    bars = plt.bar(
        range(1, len(pca.explained_variance_ratio_) + 1),
        pca.explained_variance_ratio_ * 100,
        color="tab:blue",
        alpha=0.7,
    )
    plt.xlabel("Principal Component")
    plt.ylabel("Explained Variance (%)")
    plt.title("Latent Space PCA: Explained Variance per Component")
    plt.xticks(range(1, len(pca.explained_variance_ratio_) + 1))

    # Add percentage text on top of bars
    for bar in bars:
        yval = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            yval + 0.5,
            f"{yval:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    plt.tight_layout()
    plt.savefig(save_dir / "pca_explained_variance.png", dpi=300)
    plt.close()
    print(f"Saved variance plot to {save_dir / 'pca_explained_variance.png'}")


def traverse_and_plot_pc(
    model, pca, mean_latent, pc_idx, std_range, num_steps, device, save_dir
):
    """
    Traverses a specific Principal Component, generates the 3D shapes, and plots them.
    """
    model.eval()

    # Extract the direction vector and the standard deviation of this component
    pc_direction = pca.components_[pc_idx]
    pc_std = np.sqrt(pca.explained_variance_[pc_idx])

    # Create steps from -std_range to +std_range
    steps = np.linspace(-std_range, std_range, num_steps)

    fig = plt.figure(figsize=(4 * num_steps, 5))
    fig.suptitle(f"Latent Traversal: Morphing along PC{pc_idx + 1}", fontsize=16)

    print(f"Generating shapes along PC{pc_idx + 1}...")

    with torch.no_grad():
        for i, step in enumerate(steps):
            # 1. Calculate the new latent vector: z = mean + (step * std * direction)
            z_stepped = mean_latent + (step * pc_std * pc_direction)

            # 2. Convert to tensor and shape (1, latent_dim)
            z_tensor = (
                torch.tensor(z_stepped, dtype=torch.float32).unsqueeze(0).to(device)
            )

            # 3. Decode the latent vector into an ES shape
            _, dense_pts = model.decoder(z_tensor)

            # 4. Extract points for plotting and reshape to (N, 3)
            pred_points = dense_pts.reshape(-1, 3).cpu().numpy()

            # 5. Plot the 3D point cloud
            ax = fig.add_subplot(1, num_steps, i + 1, projection="3d")
            ax.scatter(
                pred_points[:, 0],
                pred_points[:, 1],
                pred_points[:, 2],
                s=0.5,
                c="tab:orange",
                alpha=0.5,
            )

            # Format the plot
            title = "Mean Shape" if step == 0 else f"{step:+.1f} Std Dev"
            ax.set_title(title)
            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.set_zlabel("Z")

            # Fix axes limits so the camera doesn't zoom in/out between frames,
            # which ruins the morphing effect
            ax.set_xlim([-60, 60])
            ax.set_ylim([-60, 60])
            ax.set_zlim([-60, 60])
            ax.view_init(elev=20, azim=45)

    plt.tight_layout()
    plt.savefig(
        save_dir / f"traversal_PC{pc_idx + 1}.png", dpi=300, bbox_inches="tight"
    )
    plt.close()
    print(
        f"Saved PC{pc_idx + 1} traversal plot to {save_dir / f'traversal_PC{pc_idx + 1}.png'}"
    )


def main():
    # --- Configurations ---
    data_dir = Path("data/")
    checkpoint_path = Path("checkpoints/2026-06-16_1546/best.pt")
    save_dir = Path("assets/")
    save_dir.mkdir(exist_ok=True)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Using device: {device}")

    # --- Load Data & Model ---
    # Using 2000 samples for PCA to get a robust distribution
    dataset = PointCloudDataset(data_dir=data_dir, length=2000, seed=0)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4)

    n_points = dataset[0][0].shape[-1]

    # Initialize model with the updated m=128
    model = PointVAE(n_points=n_points, latent_dim=16, m=256).to(device)

    # Load weights
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)

    # --- Execute PCA Pipeline ---
    # 1. Get latents
    latent_data = extract_latent_vectors(model, loader, device)

    # 2. Fit PCA
    print("Fitting PCA model...")
    pca = PCA(n_components=16)
    pca.fit(latent_data)

    # 3. Plot Variance
    plot_explained_variance(pca, save_dir)

    # 4. Traverse PC1 & PC2
    mean_latent = np.mean(latent_data, axis=0)

    traverse_and_plot_pc(
        model=model,
        pca=pca,
        mean_latent=mean_latent,
        pc_idx=0,  # PC1 (index 0)
        std_range=2.5,  # [-2.5, 2.5]
        num_steps=5,  # Generate 5 shapes along the path
        device=device,
        save_dir=save_dir,
    )

    traverse_and_plot_pc(
        model=model,
        pca=pca,
        mean_latent=mean_latent,
        pc_idx=1,  # PC2 (index 1)
        std_range=2.5,
        num_steps=5,
        device=device,
        save_dir=save_dir,
    )

    print("\nPCA Analysis Complete! Check the 'assets/' folder for your plots.")


if __name__ == "__main__":
    main()
