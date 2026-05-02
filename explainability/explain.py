"""
explainability/explain.py
Section 6.4 — Explainability and Analysis:
  1. Grad-CAM heatmaps
  2. Failure case analysis
  3. Manual disagreement source analysis
"""

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from data.dataset import CIFAR10_CLASSES
from evaluation.metrics import shannon_entropy, kl_divergence


# ── 1. Grad-CAM ───────────────────────────────────────────────────────────────

class GradCAM:
    """
    Grad-CAM for a DisagreementPredictor.

    We compute the gradient of the *entropy* of the output distribution
    with respect to the last conv feature map — this highlights regions
    the model uses when deciding how uncertain to be.

    Alternatively, pass target_class to get the standard class-activation map.
    """

    def __init__(self, model, target_layer=None):
        self.model = model
        # Default: last conv layer before avg-pool (layer4[-1].conv2 in ResNet-18)
        if target_layer is None:
            target_layer = model.backbone.features[-3][-1].conv2  # layer4[-1].conv2

        self.target_layer = target_layer
        self._activations  = None
        self._gradients    = None

        self._hook_handles = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, module, input, output):
        self._activations = output.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self._gradients = grad_out[0].detach()

    def __call__(self, image_tensor: torch.Tensor,
                 target_class: int | None = None) -> np.ndarray:
        """
        Args:
            image_tensor : (1, 3, H, W)
            target_class : if None, use entropy as scalar target
        Returns:
            cam : (H, W) heatmap in [0, 1]
        """
        self.model.eval()
        image_tensor = image_tensor.requires_grad_(True)
        q = self.model(image_tensor)   # (1, 10)

        if target_class is not None:
            scalar = q[0, target_class]
        else:
            # Entropy of predicted distribution as scalar target
            q_c   = q.clamp(min=1e-10)
            scalar = -(q_c * q_c.log()).sum()

        self.model.zero_grad()
        scalar.backward()

        # Pool gradients over spatial dims
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = (weights * self._activations).sum(dim=1, keepdim=True)   # (1, 1, h, w)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=image_tensor.shape[-2:],
                            mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        if cam.max() > 0:
            cam /= cam.max()
        return cam

    def remove_hooks(self):
        for h in self._hook_handles:
            h.remove()


def plot_gradcam(model, cifar_test, indices, soft_labels,
                 save_path: str = "gradcam.png"):
    """
    Plot Grad-CAM overlays for the given test indices.
    Expects model on the appropriate device.
    """
    device = next(model.parameters()).device
    gcam   = GradCAM(model)
    mean   = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
    std    = torch.tensor([0.2470, 0.2435, 0.2616]).view(3, 1, 1)

    entropies = shannon_entropy(soft_labels)
    n = len(indices)
    fig, axes = plt.subplots(n, 2, figsize=(5, 2.5 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    for row, idx in enumerate(indices):
        img_t, hard_label = cifar_test[idx][:2]
        img_show = (img_t * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()

        inp = img_t.unsqueeze(0).to(device)
        cam = gcam(inp)                      # (H, W)

        axes[row, 0].imshow(img_show)
        axes[row, 0].axis("off")
        axes[row, 0].set_title(
            f"{CIFAR10_CLASSES[hard_label]}\nH={entropies[idx]:.2f} bits", fontsize=8
        )

        # Overlay
        axes[row, 1].imshow(img_show)
        axes[row, 1].imshow(cam, cmap="jet", alpha=0.45)
        axes[row, 1].axis("off")
        axes[row, 1].set_title("Grad-CAM", fontsize=8)

    plt.suptitle("Grad-CAM: Regions driving uncertainty", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    gcam.remove_hooks()
    print(f"Saved: {save_path}")


# ── 2. Failure case analysis ──────────────────────────────────────────────────

def find_failure_cases(q: np.ndarray, p: np.ndarray,
                       n: int = 6) -> list[int]:
    """
    Return indices where predicted entropy is furthest from true entropy.
    These are the worst failure cases.
    """
    h_true = shannon_entropy(p)
    h_pred = shannon_entropy(q)
    error  = np.abs(h_true - h_pred)
    return np.argsort(error)[-n:].tolist()


def plot_failure_cases(cifar_test, q: np.ndarray, p: np.ndarray,
                       test_indices: list[int],
                       failure_local_indices: list[int],
                       save_path: str = "failure_cases.png"):
    """
    For each failure case show: image | true distribution | predicted distribution.
    failure_local_indices: positions within the test split arrays q, p.
    """
    from evaluation.metrics import shannon_entropy
    h_true = shannon_entropy(p)
    h_pred = shannon_entropy(q)
    mean   = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
    std    = torch.tensor([0.2470, 0.2435, 0.2616]).view(3, 1, 1)

    n = len(failure_local_indices)
    fig, axes = plt.subplots(n, 3, figsize=(9, 2.8 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    for row, loc_idx in enumerate(failure_local_indices):
        real_idx = test_indices[loc_idx]
        img_t, hard_label = cifar_test[real_idx][:2]
        img_show = (img_t * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()

        axes[row, 0].imshow(img_show)
        axes[row, 0].axis("off")
        axes[row, 0].set_title(f"True: {CIFAR10_CLASSES[hard_label]}\n"
                               f"H_true={h_true[loc_idx]:.2f}  "
                               f"H_pred={h_pred[loc_idx]:.2f}", fontsize=8)

        axes[row, 1].bar(range(10), p[loc_idx], color="steelblue")
        axes[row, 1].set_xticks(range(10))
        axes[row, 1].set_xticklabels(CIFAR10_CLASSES, rotation=90, fontsize=6)
        axes[row, 1].set_title("True distribution", fontsize=8)

        axes[row, 2].bar(range(10), q[loc_idx], color="tomato")
        axes[row, 2].set_xticks(range(10))
        axes[row, 2].set_xticklabels(CIFAR10_CLASSES, rotation=90, fontsize=6)
        axes[row, 2].set_title("Predicted distribution", fontsize=8)

    plt.suptitle("Failure Case Analysis", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


# ── 3. Manual disagreement source analysis ────────────────────────────────────

DISAGREEMENT_CATEGORIES = [
    "ambiguous_object_identity",
    "poor_image_quality",
    "multi_object_multi_label",
    "boundary_case_between_classes",
    "other",
]


def export_high_entropy_images(cifar_test, p: np.ndarray,
                               test_indices: list[int],
                               n: int = 30,
                               save_path: str = "high_entropy_grid.png"):
    """
    Export a grid of the top-n highest-entropy images for manual inspection.
    Each team member should manually assign a disagreement category.
    """
    h_true    = shannon_entropy(p)
    top_local = np.argsort(h_true)[-n:][::-1]
    mean      = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
    std       = torch.tensor([0.2470, 0.2435, 0.2616]).view(3, 1, 1)

    cols = 6
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2.2))
    axes = axes.flatten()

    for i, loc_idx in enumerate(top_local):
        real_idx = test_indices[loc_idx]
        img_t, hard_label = cifar_test[real_idx][:2]
        img_show = (img_t * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
        axes[i].imshow(img_show)
        axes[i].axis("off")
        axes[i].set_title(
            f"H={h_true[loc_idx]:.2f}\n{CIFAR10_CLASSES[hard_label]}", fontsize=7
        )

    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    plt.suptitle(f"Top-{n} Highest-Entropy Images (for manual analysis)", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")
    print("\nDisagreement categories to assign manually:")
    for cat in DISAGREEMENT_CATEGORIES:
        print(f"  {cat}")
