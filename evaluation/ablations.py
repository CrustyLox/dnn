"""
evaluation/ablations.py
Compulsory ablation studies (Section 6.2):
  A – Backbone initialisation
  B – Loss function comparison
  C – Training data strategy
  D – Prediction head architecture
"""

import torch
import numpy as np
import matplotlib.pyplot as plt

from training.trainer   import train_soft_labels, pretrain_on_hard_labels
from evaluation.metrics import collect_predictions, evaluate_all, print_summary_table


def ablation_A_backbone_init(loaders, epochs=150, save_dir="checkpoints"):
    """
    Compare three backbone init strategies on the same head / loss.
    Returns a list of metric dicts.
    """
    configs = [
        {"name": "Random init",        "backbone_ckpt": None,                         "pretrained_imagenet": False},
        {"name": "CIFAR-10 pretrained","backbone_ckpt": f"{save_dir}/backbone_hard.pt","pretrained_imagenet": False},
        {"name": "ImageNet pretrained","backbone_ckpt": None,                         "pretrained_imagenet": True},
    ]
    results = []
    for cfg in configs:
        model, _ = train_soft_labels(
            train_loader=loaders["train_soft"],
            val_loader=loaders["val_soft"],
            loss_name="kl",
            head_type="linear",
            backbone_ckpt=cfg["backbone_ckpt"],
            pretrained_imagenet=cfg["pretrained_imagenet"],
            epochs=epochs,
            save_dir=save_dir,
        )
        q, p, _ = collect_predictions(model, loaders["test_soft"])
        res = evaluate_all(p, q, name=cfg["name"])
        results.append(res)
        print(f"[Ablation A] {cfg['name']}  KL={res['KL_mean']:.4f}")
    return results


def ablation_B_loss_comparison(loaders, backbone_ckpt=None, epochs=150, save_dir="checkpoints"):
    """
    Compare all three (+ optional EMD) loss functions under the same model/setup.
    """
    losses = ["kl", "jsd", "composite"]
    results = []
    for loss_name in losses:
        model, _ = train_soft_labels(
            train_loader=loaders["train_soft"],
            val_loader=loaders["val_soft"],
            loss_name=loss_name,
            head_type="linear",
            backbone_ckpt=backbone_ckpt,
            epochs=epochs,
            save_dir=save_dir,
        )
        q, p, _ = collect_predictions(model, loaders["test_soft"])
        res = evaluate_all(p, q, name=f"Loss:{loss_name.upper()}")
        results.append(res)
    return results


def ablation_C_training_strategy(loaders, epochs=150, save_dir="checkpoints"):
    """
    Compare:
      1. Soft-label training only (random init)
      2. Hard-label pretraining → soft-label fine-tuning
    """
    # Strategy 1: soft only
    m1, _ = train_soft_labels(
        loaders["train_soft"], loaders["val_soft"],
        loss_name="kl", backbone_ckpt=None,
        epochs=epochs, save_dir=save_dir,
    )
    q1, p1, _ = collect_predictions(m1, loaders["test_soft"])
    r1 = evaluate_all(p1, q1, name="Soft-only")

    # Strategy 2: pretrain then fine-tune
    m2, _ = train_soft_labels(
        loaders["train_soft"], loaders["val_soft"],
        loss_name="kl",
        backbone_ckpt=f"{save_dir}/backbone_hard.pt",
        epochs=epochs, save_dir=save_dir,
    )
    q2, p2, _ = collect_predictions(m2, loaders["test_soft"])
    r2 = evaluate_all(p2, q2, name="Pretrain→FT")

    return [r1, r2]


def ablation_D_head_architecture(loaders, backbone_ckpt=None, epochs=150, save_dir="checkpoints"):
    """
    Compare LinearHead vs MLPHead vs TemperatureScaledHead.
    """
    heads = ["linear", "mlp", "temperature"]
    results = []
    for head in heads:
        model, _ = train_soft_labels(
            loaders["train_soft"], loaders["val_soft"],
            loss_name="kl",
            head_type=head,
            backbone_ckpt=backbone_ckpt,
            epochs=epochs,
            save_dir=save_dir,
        )
        q, p, _ = collect_predictions(model, loaders["test_soft"])
        res = evaluate_all(p, q, name=f"Head:{head}")
        results.append(res)
    return results


def plot_ablation_summary(results_list: list[list[dict]],
                          ablation_names: list[str],
                          metric: str = "KL_mean",
                          save_path: str = "ablation_summary.png"):
    """
    One chart with grouped bars: each group = one ablation study.
    """
    fig, axes = plt.subplots(1, len(results_list),
                             figsize=(5 * len(results_list), 4))
    if len(results_list) == 1:
        axes = [axes]

    for ax, results, title in zip(axes, results_list, ablation_names):
        names  = [r["name"] for r in results]
        values = [r[metric]  for r in results]
        ax.bar(names, values, color="steelblue", edgecolor="black")
        ax.set_title(title)
        ax.set_ylabel(metric)
        ax.tick_params(axis="x", rotation=20)

    plt.suptitle(f"Ablation Studies — {metric}", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")
