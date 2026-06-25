from typing import List, TypedDict


class TrainingHistory(TypedDict):
    train_epochs: List[int]
    train_recon: List[float]
    train_kl: List[float]
    train_loss: List[float]
    val_epochs: List[int]
    val_recon: List[float]
    val_kl: List[float]
    val_loss: List[float]
