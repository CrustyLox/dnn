"""
main.py
End-to-end pipeline for the CIFAR-10H project.

Usage:
    python main.py [--quick]   # --quick runs fewer epochs for testing

Stages:
    0. Data pipeline + sanity checks + data visualisations
    1. Hard-label pretraining
    2. Soft-label training with KL, JSD, Composite losses
    3. Core evaluation (Section 6.1)
    4. Ablation studies (Section 6.2) — choose any 3
    5. Robustness checks (Section 6.3) — choose any 2
    6. Explainability (Section 6.4)
"""

import argparse
import os
import sys
import numpy as np
import torch

# Make sure imports work from project root
sys.path.insert(0, os.path.dirname(__file__))

from data.dataset      import (get_dataloaders, run_sanity_checks,
                                plot_entropy_histogram, plot_per_class_entropy,
                                plot_confusion_matrix)
from models.model      import print_param_table, DisagreementPredictor
from training.trainer  import pretrain_on_hard_labels, train_soft_labels, plot_loss_curves
from evaluation.metrics import (collect_predictions, evaluate_all,
                                 print_summary_table,
                                 plot_entropy_scatter, plot_grouped_comparison,
                                 plot_qualitative_examples, shannon_entropy)
from evaluation.ablations  import (ablation_A_backbone_init,
                                    ablation_B_loss_comparison,
                                    ablation_C_training_strategy,
                                    ablation_D_head_architecture,
                                    plot_ablation_summary)
from evaluation.robustness import (robustness_ood_corruptions,
                                    robustness_class_conditional,
                                    plot_corruption_response,
                                    plot_per_class_performance)
from explainability.explain import (plot_gradcam, find_failure_cases,
                                     plot_failure_cases,
                                     export_high_entropy_images)


# ── Argument parsing ──────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--quick",      action="store_true",
                   help="Run with very few epochs (smoke test)")
    p.add_argument("--data_root",  default="./data")
    p.add_argument("--save_dir",   default="./checkpoints")
    p.add_argument("--fig_dir",    default="./figures")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--skip_pretrain", action="store_true",
                   help="Skip hard-label pretraining (use existing checkpoint)")
    return p.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args     = parse_args()
    epochs   = 5 if args.quick else 150
    pre_ep   = 5 if args.quick else 100

    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.fig_dir,  exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")
    print(f"Epochs (soft): {epochs}  |  Pretrain epochs: {pre_ep}\n")

    # ────────────────────────────────────────────────────────────────────────
    # STAGE 0: Data
    # ────────────────────────────────────────────────────────────────────────
    print("=" * 60)
    print("STAGE 0: Data pipeline")
    print("=" * 60)
    loaders, meta = get_dataloaders(
        batch_size=args.batch_size, data_root=args.data_root
    )
    soft_labels = meta["soft_labels"]
    # Hard labels for the CIFAR-10 test set (needed for some plots)
    from torchvision import datasets
    from data.dataset import load_cifar10_test, SEED
    cifar_test  = load_cifar10_test(args.data_root)
    hard_labels = np.array([cifar_test[i][1] for i in range(10000)])

    run_sanity_checks(soft_labels)

    plot_entropy_histogram(soft_labels,
                           save_path=os.path.join(args.fig_dir, "entropy_hist.png"))
    plot_per_class_entropy(soft_labels, hard_labels,
                           save_path=os.path.join(args.fig_dir, "per_class_entropy.png"))
    plot_confusion_matrix(soft_labels, hard_labels,
                          save_path=os.path.join(args.fig_dir, "confusion_soft.png"))

    # Parameter table
    print("\n=== Model Parameter Counts ===")
    print_param_table([
        {"name": "ResNet-18 + Linear head",      "head_type": "linear"},
        {"name": "ResNet-18 + MLP head",          "head_type": "mlp"},
        {"name": "ResNet-18 + Temperature head",  "head_type": "temperature"},
    ])

    # ────────────────────────────────────────────────────────────────────────
    # STAGE 1: Hard-label pretraining
    # ────────────────────────────────────────────────────────────────────────
    backbone_ckpt = os.path.join(args.save_dir, "backbone_hard.pt")
    print("\n" + "=" * 60)
    print("STAGE 1: Hard-label pretraining")
    print("=" * 60)

    if args.skip_pretrain and os.path.exists(backbone_ckpt):
        print(f"Skipping pretraining — using existing {backbone_ckpt}")
    else:
        # Use the CIFAR-10 hard-label training set; validate on a small slice
        # (full CIFAR-10 test split used for soft-label training, not for hard val)
        from torch.utils.data import DataLoader, Subset
        cifar_train_full = datasets.CIFAR10(
            root=args.data_root, train=True, download=True,
            transform=loaders["train_hard"].dataset.transform
        )
        train_hard_sub = Subset(cifar_train_full, range(45000))
        val_hard_sub   = Subset(cifar_train_full, range(45000, 50000))
        pretrain_loader = DataLoader(train_hard_sub, batch_size=args.batch_size,
                                     shuffle=True, num_workers=2)
        val_hard_loader = DataLoader(val_hard_sub,   batch_size=args.batch_size,
                                     shuffle=False,  num_workers=2)
        _, pre_hist = pretrain_on_hard_labels(
            pretrain_loader, val_hard_loader,
            epochs=pre_ep, save_path=backbone_ckpt, log_every=10
        )

    # ────────────────────────────────────────────────────────────────────────
    # STAGE 2: Soft-label training (3 losses)
    # ────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STAGE 2: Soft-label fine-tuning")
    print("=" * 60)

    trained_models  = {}
    train_histories = {}

    for loss_name in ["kl", "jsd", "composite"]:
        print(f"\n--- Training with loss: {loss_name.upper()} ---")
        model, hist = train_soft_labels(
            train_loader=loaders["train_soft"],
            val_loader=loaders["val_soft"],
            loss_name=loss_name,
            head_type="linear",
            backbone_ckpt=backbone_ckpt if os.path.exists(backbone_ckpt) else None,
            epochs=epochs,
            save_dir=args.save_dir,
            log_every=10,
        )
        trained_models[loss_name]  = model
        train_histories[loss_name] = hist

    plot_loss_curves(train_histories,
                     save_path=os.path.join(args.fig_dir, "loss_curves.png"))

    # ────────────────────────────────────────────────────────────────────────
    # STAGE 3: Core evaluation (Section 6.1)
    # ────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STAGE 3: Core evaluation")
    print("=" * 60)

    all_results     = []
    predictions_map = {}

    for loss_name, model in trained_models.items():
        q, p, _ = collect_predictions(model, loaders["test_soft"], device)
        res = evaluate_all(p, q, name=f"Loss:{loss_name.upper()}")
        all_results.append(res)
        predictions_map[f"Loss:{loss_name.upper()}"] = q
        print(f"  [{loss_name.upper()}] KL={res['KL_mean']:.4f}  "
              f"JSD={res['JSD_mean']:.4f}  "
              f"Cos={res['Cos_mean']:.4f}  "
              f"Pearson_r={res['H_pearson_r']:.4f}  "
              f"P@100={res['P@100']:.3f}")

    df_summary = print_summary_table(all_results)
    df_summary.to_csv(os.path.join(args.fig_dir, "summary_table.csv"))

    # Test split true distributions (for visualisations)
    _, p_test, _ = collect_predictions(
        list(trained_models.values())[0], loaders["test_soft"], device
    )

    plot_entropy_scatter(all_results,
                         save_path=os.path.join(args.fig_dir, "entropy_scatter.png"))
    plot_grouped_comparison(all_results,
                             save_path=os.path.join(args.fig_dir, "grouped_comparison.png"))
    plot_qualitative_examples(
        cifar_test, p_test, predictions_map,
        save_path=os.path.join(args.fig_dir, "qualitative_examples.png")
    )

    # ────────────────────────────────────────────────────────────────────────
    # STAGE 4: Ablation studies (3 of 4 compulsory)
    # ────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STAGE 4: Ablation studies (B, C, D)")
    print("=" * 60)

    res_B = ablation_B_loss_comparison(loaders,
                                        backbone_ckpt=backbone_ckpt if os.path.exists(backbone_ckpt) else None,
                                        epochs=epochs, save_dir=args.save_dir)
    res_C = ablation_C_training_strategy(loaders, epochs=epochs, save_dir=args.save_dir)
    res_D = ablation_D_head_architecture(loaders,
                                          backbone_ckpt=backbone_ckpt if os.path.exists(backbone_ckpt) else None,
                                          epochs=epochs, save_dir=args.save_dir)

    plot_ablation_summary(
        [res_B, res_C, res_D],
        ablation_names=["B: Loss function", "C: Training strategy", "D: Head architecture"],
        metric="KL_mean",
        save_path=os.path.join(args.fig_dir, "ablation_summary.png")
    )

    # ────────────────────────────────────────────────────────────────────────
    # STAGE 5: Robustness (B + C compulsory)
    # ────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STAGE 5: Robustness checks (B + C)")
    print("=" * 60)

    best_model = trained_models["kl"]  # use best model

    # B: OOD corruptions
    corr_results = robustness_ood_corruptions(best_model, loaders["test_soft"])
    plot_corruption_response(corr_results,
                              save_path=os.path.join(args.fig_dir, "corruption_response.png"))

    # C: Class-conditional performance
    q_test, p_test2, test_raw_idxs = collect_predictions(
        best_model, loaders["test_soft"], device
    )
    hard_labels_test = np.array([cifar_test[i][1] for i in test_raw_idxs])
    cc_results = robustness_class_conditional(q_test, p_test2, hard_labels_test)
    plot_per_class_performance(cc_results,
                                save_path=os.path.join(args.fig_dir, "per_class_perf.png"))

    # ────────────────────────────────────────────────────────────────────────
    # STAGE 6: Explainability
    # ────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STAGE 6: Explainability")
    print("=" * 60)

    h_true = shannon_entropy(p_test2)
    test_indices_list = meta["test_idx"]

    # Grad-CAM: 4 low + 4 high entropy images
    low_local  = np.argsort(h_true)[:4].tolist()
    high_local = np.argsort(h_true)[-4:].tolist()
    gradcam_local_idx = low_local + high_local
    gradcam_real_idx  = [test_indices_list[i] for i in gradcam_local_idx]

    plot_gradcam(best_model.to(device), cifar_test,
                 gradcam_real_idx, p_test2,
                 save_path=os.path.join(args.fig_dir, "gradcam.png"))

    # Failure cases
    fail_local = find_failure_cases(q_test, p_test2, n=6)
    plot_failure_cases(cifar_test, q_test, p_test2,
                       test_indices_list, fail_local,
                       save_path=os.path.join(args.fig_dir, "failure_cases.png"))

    # High-entropy grid for manual analysis
    export_high_entropy_images(cifar_test, p_test2, test_indices_list, n=30,
                                save_path=os.path.join(args.fig_dir, "high_entropy_grid.png"))

    print("\n" + "=" * 60)
    print("All stages complete.")
    print(f"Figures saved in: {args.fig_dir}")
    print(f"Checkpoints in:   {args.save_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
