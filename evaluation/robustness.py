"""
evaluation/robustness.py
Compulsory robustness checks (Section 6.3):
  A – Annotator subsampling
  B – Out-of-distribution corruptions
  C – Class-conditional performance
"""

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
import matplotlib.pyplot as plt

from evaluation.metrics import (
    collect_predictions, evaluate_all, shannon_entropy,
    kl_divergence, cosine_similarity
)
from data.dataset import CIFAR10_CLASSES


# ── A: Annotator subsampling ──────────────────────────────────────────────────

def robustness_annotator_subsampling(
    model,
    loader,           # full test DataLoader
    raw_annotations,  # (N_test, 10) integer count matrix (each row = votes per class)
    annotator_counts: list[int] = [5, 10, 20, 50],
    seed: int = 42,
) -> dict:
    """
    Resample `k` annotators per image and measure prediction stability.

    raw_annotations: integer count matrix where raw_annotations[i,c] is the
    number of annotators who chose class c for image i.
    (Derived from the CIFAR10H raw CSV if downloaded.)

    Returns dict: {k: mean KL between full-distribution predictions and k-subsample preds}
    """
    rng = np.random.default_rng(seed)
    device = next(model.parameters()).device

    # Collect model predictions (fixed — we do NOT re-train)
    q_full, p_full, _ = collect_predictions(model, loader, device)

    results_kl  = {}
    results_cos = {}

    for k in annotator_counts:
        sub_probs = []
        for i in range(len(raw_annotations)):
            counts = raw_annotations[i]
            total  = counts.sum()
            # build per-annotator label array
            labels_i = np.repeat(np.arange(10), counts)
            if total < k:
                sampled = labels_i   # not enough annotators, use all
            else:
                sampled = rng.choice(labels_i, size=k, replace=False)
            sub_prob = np.bincount(sampled, minlength=10).astype(np.float32)
            sub_prob /= sub_prob.sum()
            sub_probs.append(sub_prob)

        sub_probs = np.array(sub_probs)
        # KL between subsampled distribution and full distribution
        kl  = kl_divergence(p_full, sub_probs)
        results_kl[k]  = kl.mean()
        results_cos[k] = cosine_similarity(p_full, sub_probs).mean()
        print(f"  k={k:2d}  KL(p_full||p_sub)={results_kl[k]:.4f}  "
              f"cos={results_cos[k]:.4f}")

    return {"kl": results_kl, "cos": results_cos}


# ── B: OOD corruptions ────────────────────────────────────────────────────────

def _apply_corruption(images_tensor: torch.Tensor,
                      corruption: str,
                      severity: float) -> torch.Tensor:
    """Apply a single corruption with given severity to a batch of tensors."""
    if corruption == "gaussian_noise":
        noise = torch.randn_like(images_tensor) * severity
        return (images_tensor + noise).clamp(-3, 3)
    elif corruption == "gaussian_blur":
        k = max(3, int(severity * 10) | 1)   # odd kernel size
        blurred = transforms.functional.gaussian_blur(images_tensor, kernel_size=k,
                                                       sigma=severity)
        return blurred
    elif corruption == "contrast":
        factor = max(0.1, 1.0 - severity)
        mean   = images_tensor.mean(dim=(2, 3), keepdim=True)
        return ((images_tensor - mean) * factor + mean).clamp(-3, 3)
    else:
        raise ValueError(f"Unknown corruption: {corruption}")


@torch.no_grad()
def robustness_ood_corruptions(
    model,
    loader,
    corruptions: list[str]    = ["gaussian_noise", "gaussian_blur", "contrast"],
    severities:  list[float]  = [0.1, 0.3, 0.5, 0.7, 1.0],
) -> dict:
    """
    Measure how predicted entropy changes as corruption severity increases.
    Expected: predicted entropy should generally increase with severity.

    Returns:
        { corruption_name : { severity : mean_predicted_entropy } }
    """
    device = next(model.parameters()).device
    model.eval()

    # Baseline predicted entropy (no corruption)
    q_clean, _, _ = collect_predictions(model, loader, device)
    base_entropy  = shannon_entropy(q_clean).mean()
    print(f"  Baseline mean predicted entropy: {base_entropy:.4f} bits")

    results = {}
    for corr in corruptions:
        results[corr] = {0.0: base_entropy}
        for sev in severities:
            all_q = []
            for images, soft_labels, _, _ in loader:
                images_c = _apply_corruption(images.to(device), corr, sev)
                q = model(images_c).cpu().numpy()
                all_q.append(q)
            q_arr = np.concatenate(all_q)
            mean_h = shannon_entropy(q_arr).mean()
            results[corr][sev] = mean_h
        print(f"  {corr}: {results[corr]}")

    return results


def plot_corruption_response(results: dict, save_path: str = "corruption_response.png"):
    fig, ax = plt.subplots(figsize=(8, 4))
    for corr, sev_dict in results.items():
        sevs  = sorted(sev_dict.keys())
        enths = [sev_dict[s] for s in sevs]
        ax.plot(sevs, enths, marker="o", label=corr)
    ax.set_xlabel("Corruption severity")
    ax.set_ylabel("Mean predicted entropy (bits)")
    ax.set_title("OOD Corruption vs Predicted Entropy")
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


# ── C: Class-conditional performance ─────────────────────────────────────────

def robustness_class_conditional(
    q: np.ndarray,
    p: np.ndarray,
    hard_labels: np.ndarray,   # (N,) true CIFAR-10 hard labels for test split
) -> dict:
    """
    Compute per-class KL divergence and cosine similarity.
    """
    per_class_kl  = {}
    per_class_cos = {}
    for c in range(10):
        mask = hard_labels == c
        if mask.sum() == 0:
            continue
        kl  = kl_divergence(p[mask], q[mask]).mean()
        cos = cosine_similarity(p[mask], q[mask]).mean()
        per_class_kl[CIFAR10_CLASSES[c]]  = kl
        per_class_cos[CIFAR10_CLASSES[c]] = cos
    return {"per_class_kl": per_class_kl, "per_class_cos": per_class_cos}


def plot_per_class_performance(results: dict, save_path: str = "per_class_perf.png"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    classes = list(results["per_class_kl"].keys())
    kl_vals  = [results["per_class_kl"][c]  for c in classes]
    cos_vals = [results["per_class_cos"][c] for c in classes]

    axes[0].bar(classes, kl_vals,  color="salmon",   edgecolor="black")
    axes[0].set_title("Per-class KL Divergence (lower=better)")
    axes[0].tick_params(axis="x", rotation=45)
    axes[0].set_ylabel("Mean KL")

    axes[1].bar(classes, cos_vals, color="seagreen",  edgecolor="black")
    axes[1].set_title("Per-class Cosine Similarity (higher=better)")
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].set_ylabel("Mean Cosine Similarity")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")
