"""Point cloud model package.

Exports:
    ConvBlock: Shared Conv1d -> BatchNorm1d -> ReLU building block.
    PointCloudEncoder: PointNet-style encoder producing (mu, logvar).
    PointCloudDecoder: Patch-based decoder producing coarse and dense outputs.
    PointVAE: Full VAE combining encoder, reparameterization, and decoder.
    vae_loss: Per-substructure Chamfer + KL divergence loss function.
    substructure_chamfer: Per-substructure Chamfer distance utility.
    LinearSchedule: Linear alpha annealing schedule.
    SigmoidSchedule: Sigmoid alpha annealing schedule.
    StepSchedule: Step alpha annealing schedule.
    CyclicalSchedule: Fu et al. (2019) cyclical beta schedule.
"""

from models.blocks import ConvBlock
from models.decoder import PointCloudDecoder
from models.encoder import PointCloudEncoder
from models.loss import emd_loss, substructure_chamfer, vae_loss
from models.schedules import CyclicalSchedule, LinearSchedule, SigmoidSchedule, StepSchedule
from models.vae import PointVAE

__all__ = [
    "ConvBlock",
    "CyclicalSchedule",
    "LinearSchedule",
    "PointCloudDecoder",
    "PointCloudEncoder",
    "PointVAE",
    "SigmoidSchedule",
    "StepSchedule",
    "emd_loss",
    "substructure_chamfer",
    "vae_loss",
]
