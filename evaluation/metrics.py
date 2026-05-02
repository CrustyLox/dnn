"""
evaluation/metrics.py
All compulsory evaluation metrics from Section 6.1:
  - KL Divergence
  - Jensen-Shannon Divergence
  - Cosine Similarity
  - Entropy Pearson / Spearman correlation
  - Precision@K
  - Summary table
"""

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from scipy.spatial.distance import jensenshannon
import matplotlib.pyplot as plt
import pandas as pd
from torch.utils.data import DataLoader

EPS = 1e-10


# ── Collect predictions ───────────────────────────────────────────────────────

@torch.no_grad()
def collect_predictions(model, loader, device=None):
    """
    Run model over loader and return:
        q_all  : (N, 10) predicted distributions  (numpy)
        p_all  : (N, 10) true human distributions (numpy)
        idx_all: (N,)    dataset indices           (numpy)
    """
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    qs, ps, idxs = [], [], []

    for images, soft_labels, _, real_idxs in loader:
        images = images.to(device)
        q = model(images).cpu().numpy()
        qs.append(q)
        ps.append(soft_labels.numpy())
        idxs.append(real_idxs.numpy())

    return np.concatenate(qs), np.concatenate(ps), np.concatenate(idxs)


# ── Per-image metrics ─────────────────────────────────────────────────────────

def kl_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """KL(p||q) per image. Returns (N,)."""
    p = np.clip(p, EPS, 1.0)
    q = np.clip(q, EPS, 1.0)
    return np.sum(p * np.log(p / q), axis=1)


def jsd_array(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Jensen-Shannon divergence per image (base-2 bits). Returns (N,)."""
    results = np.array([
        jensenshannon(p[i], q[i], base=2.0) ** 2  # scipy returns sqrt(JSD)
        for i in range(len(p))
    ])
    return results


def cosine_similarity(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Cosine similarity per image. Returns (N,)."""
    num   = np.sum(p * q,                 axis=1)
    denom = np.linalg.norm(p, axis=1) * np.linalg.norm(q, axis=1) + EPS
    return num / denom


def shannon_entropy(dist: np.ndarray, eps: float = EPS) -> np.ndarray:
    """H(dist) in bits per image. Returns (N,)."""
    d = np.clip(dist, eps, 1.0)
    return -np.sum(d * np.log2(d), axis=1)


# ── Aggregate metrics ─────────────────────────────────────────────────────────

def evaluate_distribution_matching(p: np.ndarray, q: np.ndarray) -> dict:
    """
    Metric 1: Distribution matching.
    Returns mean ± std for KL, JSD, Cosine.
    """
    kl  = kl_divergence(p, q)
    jsd = jsd_array(p, q)
    cos = cosine_similarity(p, q)

    return {
        "KL_mean":  kl.mean(),  "KL_std":  kl.std(),
        "JSD_mean": jsd.mean(), "JSD_std": jsd.std(),
        "Cos_mean": cos.mean(), "Cos_std": cos.std(),
    }


def evaluate_entropy_prediction(p: np.ndarray, q: np.ndarray) -> dict:
    """
    Metric 2: Entropy prediction quality.
    Reports Pearson and Spearman correlation between true and predicted entropy.
    """
    h_true = shannon_entropy(p)
    h_pred = shannon_entropy(q)
    pearson_r,  pearson_pval  = pearsonr(h_true, h_pred)
    spearman_r, spearman_pval = spearmanr(h_true, h_pred)

    return {
        "H_pearson_r":  pearson_r,  "H_pearson_p":  pearson_pval,
        "H_spearman_r": spearman_r, "H_spearman_p": spearman_pval,
        "h_true": h_true,
        "h_pred": h_pred,
    }


def precision_at_k(p: np.ndarray, q: np.ndarray, k: int) -> float:
    """
    Metric 3: Precision@K.
    Fraction of top-K highest-true-entropy images that also appear
    in the top-K highest-predicted-entropy images.
    """
    h_true = shannon_entropy(p)
    h_pred = shannon_entropy(q)
    top_k_true = set(np.argsort(h_true)[-k:])
    top_k_pred = set(np.argsort(h_pred)[-k:])
    return len(top_k_true & top_k_pred) / k


def evaluate_all(p: np.ndarray, q: np.ndarray,
                 name: str = "model") -> dict:
    """Run all metrics and return a flat dict."""
    dist_m = evaluate_distribution_matching(p, q)
    ent_m  = evaluate_entropy_prediction(p, q)
    pak    = {f"P@{k}": precision_at_k(p, q, k) for k in (100, 200, 500)}

    result = {"name": name}
    result.update(dist_m)
    result.update({k: v for k, v in ent_m.items()
                   if not k.startswith("h_")})  # skip arrays
    result.update(pak)
    # keep raw entropy arrays for plotting
    result["_h_true"] = ent_m["h_true"]
    result["_h_pred"] = ent_m["h_pred"]
    return result


# ── Summary table ─────────────────────────────────────────────────────────────

def print_summary_table(results: list[dict]):
    """
    Metric 4: Print a markdown-style comparison table.
    results: list of dicts returned by evaluate_all().
    """
    cols = ["name", "KL_mean", "KL_std", "JSD_mean", "JSD_std",
            "Cos_mean", "Cos_std", "H_pearson_r", "H_spearman_r",
            "P@100", "P@200", "P@500"]
    rows = []
    for r in results:
        rows.append({c: r.get(c, float("nan")) for c in cols})
    df = pd.DataFrame(rows).set_index("name")
    print("\n=== Summary Table ===")
    print(df.to_string(float_format=lambda x: f"{x:.4f}"))
    print()
    return df


# ── Required visualisations ───────────────────────────────────────────────────

def plot_entropy_scatter(results: list[dict], save_path: str = "entropy_scatter.png"):
    """Scatter plot predicted vs true entropy for each model."""
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), sharey=True)
    if n == 1:
        axes = [axes]

    for ax, res in zip(axes, results):
        h_t = res["_h_true"]
        h_p = res["_h_pred"]
        ax.scatter(h_t, h_p, alpha=0.2, s=8, color="steelblue")
        lim = max(h_t.max(), h_p.max()) + 0.1
        ax.plot([0, lim], [0, lim], "r--", linewidth=1)
        ax.set_xlabel("True entropy (bits)")
        ax.set_ylabel("Predicted entropy (bits)")
        ax.set_title(f"{res['name']}  (r={res['H_pearson_r']:.3f})")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


def plot_grouped_comparison(results: list[dict],
                            save_path: str = "grouped_comparison.png"):
    """Bar chart of KL_mean, JSD_mean, Cos_mean across models."""
    names  = [r["name"] for r in results]
    kl     = [r["KL_mean"]  for r in results]
    jsd    = [r["JSD_mean"] for r in results]
    cos    = [r["Cos_mean"] for r in results]

    x = np.arange(len(names))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(x - w, kl,  width=w, label="KL",  color="steelblue")
    ax.bar(x,     jsd, width=w, label="JSD", color="salmon")
    ax.bar(x + w, cos, width=w, label="Cos", color="seagreen")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel("Score"); ax.set_title("Distribution Matching Metrics by Model")
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


def plot_qualitative_examples(cifar_test, soft_labels, predictions_dict,
                              n_low: int = 4, n_high: int = 4,
                              save_path: str = "qualitative_examples.png"):
    """
    Show low- and high-entropy images with their true + predicted distributions.
    predictions_dict: {model_name: (N,10) predicted probs for the test split}
    soft_labels      : (N,10) true probs for the test split
    """
    from data.dataset import CIFAR10_CLASSES
    entropies = shannon_entropy(soft_labels)
    low_idx  = np.argsort(entropies)[:n_low]
    high_idx = np.argsort(entropies)[-n_high:]
    selected = list(low_idx) + list(high_idx)
    labels   = ["Low H"] * n_low + ["High H"] * n_high

    n_models = len(predictions_dict)
    fig, axes = plt.subplots(len(selected), 2 + n_models,
                             figsize=(4 * (2 + n_models), 3 * len(selected)))

    classes = CIFAR10_CLASSES
    for row, (idx, lbl) in enumerate(zip(selected, labels)):
        # Image (un-normalise for display)
        img_t, _, _ = cifar_test[idx][:3]       # skip extra items if any
        # inverse normalise
        mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(3,1,1)
        std  = torch.tensor([0.2470, 0.2435, 0.2616]).view(3,1,1)
        img  = (img_t * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()

        axes[row, 0].imshow(img)
        axes[row, 0].axis("off")
        axes[row, 0].set_title(f"{lbl}\nH={entropies[idx]:.2f}", fontsize=8)

        # True distribution
        axes[row, 1].bar(range(10), soft_labels[idx], color="steelblue")
        axes[row, 1].set_title("True", fontsize=8)
        axes[row, 1].set_xticks(range(10))
        axes[row, 1].set_xticklabels(classes, rotation=90, fontsize=6)

        # Predicted distributions
        for col, (mname, preds) in enumerate(predictions_dict.items(), start=2):
            axes[row, col].bar(range(10), preds[idx], color="tomato")
            axes[row, col].set_title(mname, fontsize=8)
            axes[row, col].set_xticks(range(10))
            axes[row, col].set_xticklabels(classes, rotation=90, fontsize=6)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")
