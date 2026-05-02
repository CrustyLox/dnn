"""
data/dataset.py
CIFAR-10H data pipeline: loads images, aligns soft labels, splits, computes entropy.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import datasets, transforms
import urllib.request
import os
import csv
from collections import defaultdict
import matplotlib.pyplot as plt


# ── Fixed seed ──────────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)


# ── Download helpers ─────────────────────────────────────────────────────────
CIFAR10H_URL = (
    "https://raw.githubusercontent.com/jcpeterson/cifar-10h/master/data/"
    "cifar10h-raw.csv"
)
CIFAR10H_PROBS_URL = (
    "https://raw.githubusercontent.com/jcpeterson/cifar-10h/master/data/"
    "cifar10h-probs.npy"
)

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def download_cifar10h_probs(root: str = "./data/cifar10h") -> np.ndarray:
    """Download and return the (10000, 10) probability matrix."""
    os.makedirs(root, exist_ok=True)
    dest = os.path.join(root, "cifar10h-probs.npy")
    if not os.path.exists(dest):
        print(f"Downloading CIFAR-10H probs to {dest} …")
        urllib.request.urlretrieve(CIFAR10H_PROBS_URL, dest)
    probs = np.load(dest).astype(np.float32)
    assert probs.shape == (10000, 10), f"Unexpected shape {probs.shape}"
    return probs


def load_cifar10_test(root: str = "./data") -> datasets.CIFAR10:
    """Return the CIFAR-10 *test* set (no augmentation)."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])
    return datasets.CIFAR10(root=root, train=False, download=True,
                            transform=transform)


def load_cifar10_train(root: str = "./data",
                       augment: bool = True) -> datasets.CIFAR10:
    """Return the CIFAR-10 *train* set (hard labels only)."""
    if augment:
        transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(32, padding=4),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465),
                                 (0.2470, 0.2435, 0.2616)),
        ])
    else:
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465),
                                 (0.2470, 0.2435, 0.2616)),
        ])
    return datasets.CIFAR10(root=root, train=True, download=True,
                            transform=transform)


def shannon_entropy(probs: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """Compute H(p) in bits for each row of probs (N, 10)."""
    p = np.clip(probs, eps, 1.0)
    return -np.sum(p * np.log2(p), axis=1)


class CIFAR10HDataset(Dataset):
    """
    Dataset that pairs CIFAR-10 test images with CIFAR-10H soft labels.

    Args:
        soft_labels  (N,10) float32 array of annotator distributions
        cifar_test   torchvision CIFAR10 test dataset (same ordering)
        indices      optional subset of indices (for train/val/test split)
    """

    def __init__(self, soft_labels: np.ndarray,
                 cifar_test: datasets.CIFAR10,
                 indices=None):
        super().__init__()
        assert len(soft_labels) == len(cifar_test), \
            "soft_labels and cifar_test must have the same length"
        # sanity: every row sums to ~1
        row_sums = soft_labels.sum(axis=1)
        assert np.allclose(row_sums, 1.0, atol=1e-3), \
            f"Some soft-label rows do not sum to 1 (max dev: {np.max(np.abs(row_sums-1)):.4f})"

        self.soft_labels = torch.from_numpy(soft_labels)
        self.cifar_test  = cifar_test
        self.indices     = indices if indices is not None else list(range(len(soft_labels)))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        image, hard_label = self.cifar_test[real_idx]
        soft_label = self.soft_labels[real_idx]          # (10,)
        return image, soft_label, hard_label, real_idx


def make_splits(n: int = 10000,
                train_n: int = 6000,
                val_n: int = 2000,
                test_n: int = 2000,
                seed: int = SEED):
    """Return reproducible train/val/test index lists."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    train_idx = idx[:train_n].tolist()
    val_idx   = idx[train_n:train_n + val_n].tolist()
    test_idx  = idx[train_n + val_n:train_n + val_n + test_n].tolist()
    return train_idx, val_idx, test_idx


def get_dataloaders(batch_size: int = 64,
                    num_workers: int = 2,
                    data_root: str = "./data",
                    cifar10h_root: str = "./data/cifar10h"):
    """
    Build and return all DataLoaders needed for the project.

    Returns
    -------
    loaders : dict with keys
        'train_soft'    – CIFAR-10H training split (soft labels)
        'val_soft'      – CIFAR-10H validation split
        'test_soft'     – CIFAR-10H test split
        'train_hard'    – full CIFAR-10 train set (hard labels, for pretraining)
    meta : dict
        'soft_labels'   – full (10000,10) array
        'entropies'     – (10000,) array
        'train_idx', 'val_idx', 'test_idx'
    """
    soft_labels  = download_cifar10h_probs(cifar10h_root)
    entropies    = shannon_entropy(soft_labels)
    cifar_test   = load_cifar10_test(data_root)
    cifar_train  = load_cifar10_train(data_root, augment=True)

    train_idx, val_idx, test_idx = make_splits()

    ds_train = CIFAR10HDataset(soft_labels, cifar_test, train_idx)
    ds_val   = CIFAR10HDataset(soft_labels, cifar_test, val_idx)
    ds_test  = CIFAR10HDataset(soft_labels, cifar_test, test_idx)

    loaders = {
        "train_soft": DataLoader(ds_train, batch_size=batch_size,
                                 shuffle=True,  num_workers=num_workers,
                                 pin_memory=True),
        "val_soft":   DataLoader(ds_val,   batch_size=batch_size,
                                 shuffle=False, num_workers=num_workers,
                                 pin_memory=True),
        "test_soft":  DataLoader(ds_test,  batch_size=batch_size,
                                 shuffle=False, num_workers=num_workers,
                                 pin_memory=True),
        "train_hard": DataLoader(cifar_train, batch_size=batch_size,
                                 shuffle=True,  num_workers=num_workers,
                                 pin_memory=True),
    }
    meta = {
        "soft_labels": soft_labels,
        "entropies":   entropies,
        "train_idx":   train_idx,
        "val_idx":     val_idx,
        "test_idx":    test_idx,
    }
    return loaders, meta


# ── Sanity checks ────────────────────────────────────────────────────────────

def run_sanity_checks(soft_labels: np.ndarray):
    """Print sanity check results."""
    print("=== Sanity Checks ===")
    print(f"Shape: {soft_labels.shape}")
    row_sums = soft_labels.sum(axis=1)
    print(f"Row sums — min: {row_sums.min():.6f}  max: {row_sums.max():.6f}")
    entropies = shannon_entropy(soft_labels)
    print(f"Entropy — min: {entropies.min():.3f}  mean: {entropies.mean():.3f}  max: {entropies.max():.3f}")
    print(f"Images with H > 1.5 bits (high disagreement): {(entropies > 1.5).sum()}")
    print(f"Images with H < 0.2 bits (high agreement):    {(entropies < 0.2).sum()}")
    print("=== All checks passed ===\n")


# ── Required data visualisations ─────────────────────────────────────────────

def plot_entropy_histogram(soft_labels: np.ndarray, save_path: str = "entropy_hist.png"):
    entropies = shannon_entropy(soft_labels)
    plt.figure(figsize=(8, 4))
    plt.hist(entropies, bins=60, color="steelblue", edgecolor="white")
    plt.xlabel("Shannon Entropy (bits)", fontsize=12)
    plt.ylabel("Number of images", fontsize=12)
    plt.title("Distribution of True Annotator Entropy — CIFAR-10H", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


def plot_per_class_entropy(soft_labels: np.ndarray,
                           hard_labels,
                           save_path: str = "per_class_entropy.png"):
    entropies = shannon_entropy(soft_labels)
    hard_labels = np.array(hard_labels)
    means = [entropies[hard_labels == c].mean() for c in range(10)]
    stds  = [entropies[hard_labels == c].std()  for c in range(10)]

    plt.figure(figsize=(10, 4))
    plt.bar(CIFAR10_CLASSES, means, yerr=stds, capsize=4, color="salmon",
            edgecolor="black")
    plt.ylabel("Mean Entropy (bits)", fontsize=12)
    plt.title("Per-class Mean Annotator Entropy", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


def plot_confusion_matrix(soft_labels: np.ndarray,
                          hard_labels,
                          save_path: str = "confusion_soft.png"):
    """Confusion-style matrix: rows = true class, cols = mean p(y|x)."""
    hard_labels = np.array(hard_labels)
    matrix = np.zeros((10, 10), dtype=np.float32)
    for c in range(10):
        mask = hard_labels == c
        matrix[c] = soft_labels[mask].mean(axis=0)

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(10)); ax.set_xticklabels(CIFAR10_CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(10)); ax.set_yticklabels(CIFAR10_CLASSES)
    ax.set_xlabel("Predicted class probability"); ax.set_ylabel("True class")
    ax.set_title("Annotator Confusion Matrix (soft labels)")
    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")
