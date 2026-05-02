"""
training/trainer.py
Training loops for:
  1. Hard-label pretraining (CIFAR-10 standard classification)
  2. Soft-label fine-tuning  (CIFAR-10H disagreement prediction)
"""

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR

from models.model import HardLabelPretrainer, DisagreementPredictor
from losses.losses import get_loss


# ── Utilities ─────────────────────────────────────────────────────────────────

def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    return (logits.argmax(dim=1) == targets).float().mean().item()


# ── 1. Hard-label pretraining ─────────────────────────────────────────────────

def pretrain_on_hard_labels(
    train_loader: DataLoader,
    val_loader: DataLoader | None = None,
    epochs: int = 100,
    lr: float = 0.1,
    save_path: str = "checkpoints/backbone_hard.pt",
    log_every: int = 10,
) -> HardLabelPretrainer:
    """
    Train a standard CIFAR-10 classifier. Save the backbone weights.
    Returns the trained model.
    """
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    device = _device()
    model  = HardLabelPretrainer().to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr,
                          momentum=0.9, weight_decay=5e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc = 0.0
    history = {"train_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = running_acc = n = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss   = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            running_acc  += (logits.argmax(1) == labels).sum().item()
            n            += images.size(0)

        scheduler.step()
        train_loss = running_loss / n
        train_acc  = running_acc  / n
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)

        # Validation
        val_acc = 0.0
        if val_loader is not None:
            val_acc = _eval_hard(model, val_loader, device)
            history["val_acc"].append(val_acc)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                model.save_backbone(save_path)

        if epoch % log_every == 0 or epoch == 1:
            print(f"[Pretrain] Epoch {epoch:3d}/{epochs}  "
                  f"loss={train_loss:.4f}  train_acc={train_acc:.3f}  "
                  f"val_acc={val_acc:.3f}")

    print(f"\nPretraining done. Best val acc: {best_val_acc:.4f}")
    return model, history


def _eval_hard(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            correct += (model(images).argmax(1) == labels).sum().item()
            total   += images.size(0)
    return correct / total


# ── 2. Soft-label fine-tuning ─────────────────────────────────────────────────

def train_soft_labels(
    train_loader: DataLoader,
    val_loader:   DataLoader,
    loss_name:    str  = "kl",
    head_type:    str  = "linear",
    backbone_ckpt: str | None = None,
    pretrained_imagenet: bool = False,
    epochs:       int  = 150,
    lr:           float = 1e-3,
    save_dir:     str  = "checkpoints",
    log_every:    int  = 10,
    early_stop_patience: int = 20,
    loss_kwargs:  dict | None = None,
) -> tuple[DisagreementPredictor, dict]:
    """
    Fine-tune or train from scratch on CIFAR-10H soft labels.

    Args:
        loss_name  : 'kl' | 'jsd' | 'composite' | 'emd'
        head_type  : 'linear' | 'mlp' | 'temperature'
        backbone_ckpt : path to pretrained backbone (.pt)
        pretrained_imagenet : load ImageNet weights into backbone

    Returns:
        model, training history dict
    """
    os.makedirs(save_dir, exist_ok=True)
    device = _device()

    model = DisagreementPredictor(
        head_type=head_type,
        pretrained_imagenet=pretrained_imagenet,
        backbone_ckpt=backbone_ckpt,
    ).to(device)

    criterion = get_loss(loss_name, **(loss_kwargs or {}))
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    save_path = os.path.join(
        save_dir, f"best_{loss_name}_{head_type}.pt"
    )
    best_val_loss = float("inf")
    patience_counter = 0
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, epochs + 1):
        # ── Train ────────────────────────────────────────────────────────
        model.train()
        running_loss = n = 0

        for images, soft_labels, _, _ in train_loader:
            images      = images.to(device)
            soft_labels = soft_labels.to(device)

            optimizer.zero_grad()
            q    = model(images)
            loss = criterion(q, soft_labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            n            += images.size(0)

        scheduler.step()
        train_loss = running_loss / n

        # ── Validate ─────────────────────────────────────────────────────
        val_loss = _eval_soft(model, val_loader, criterion, device)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        # Early stopping + checkpointing
        if val_loss < best_val_loss:
            best_val_loss    = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), save_path)
        else:
            patience_counter += 1

        if epoch % log_every == 0 or epoch == 1:
            print(f"[{loss_name.upper()}|{head_type}] "
                  f"Epoch {epoch:3d}/{epochs}  "
                  f"train={train_loss:.5f}  val={val_loss:.5f}  "
                  f"patience={patience_counter}/{early_stop_patience}")

        if patience_counter >= early_stop_patience:
            print(f"Early stopping at epoch {epoch}.")
            break

    # Load best weights
    model.load_state_dict(torch.load(save_path, map_location=device))
    print(f"Best val loss: {best_val_loss:.5f}  (saved to {save_path})")
    return model, history


def _eval_soft(model, loader, criterion, device):
    model.eval()
    running_loss = n = 0
    with torch.no_grad():
        for images, soft_labels, _, _ in loader:
            images      = images.to(device)
            soft_labels = soft_labels.to(device)
            q           = model(images)
            loss        = criterion(q, soft_labels)
            running_loss += loss.item() * images.size(0)
            n            += images.size(0)
    return running_loss / n


# ── Plotting helpers ──────────────────────────────────────────────────────────

import matplotlib.pyplot as plt

def plot_loss_curves(histories: dict[str, dict], save_path: str = "loss_curves.png"):
    """
    histories: { 'kl': {'train_loss':[], 'val_loss':[]}, ... }
    """
    fig, axes = plt.subplots(1, len(histories), figsize=(5 * len(histories), 4))
    if len(histories) == 1:
        axes = [axes]

    for ax, (name, h) in zip(axes, histories.items()):
        ax.plot(h["train_loss"], label="train", color="steelblue")
        ax.plot(h["val_loss"],   label="val",   color="tomato")
        ax.set_title(f"Loss: {name.upper()}")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
        ax.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")
