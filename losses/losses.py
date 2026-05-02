"""
losses/losses.py
Loss functions for disagreement distribution prediction.

Implements:
  1. KL Divergence            (mandatory baseline)
  2. Jensen-Shannon Divergence (mandatory second standard loss)
  3. Custom composite loss     (KL + entropy-error penalty + focal weighting)
  4. EMD / Wasserstein-1       (bonus)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


EPS = 1e-10


# ── 1. KL Divergence ─────────────────────────────────────────────────────────

class KLDivLoss(nn.Module):
    """
    KL(p_human || q_model)  — forward KL.

    Plain English:
        Measures how many extra bits are needed to encode human responses
        using the model's distribution. Penalises putting zero mass where
        humans place non-zero mass heavily.

    Mathematical form:
        L = Σ_y  p(y) · log[ p(y) / q(y) ]

    Suitability:
        Natural for distribution matching; standard for soft-label training.
        Asymmetric: mode-seeking if q is the reference, mode-covering here.
    """

    def __init__(self, reduction: str = "mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """
        Args:
            q : (B, C) predicted distribution  (sums to 1 per row)
            p : (B, C) target human distribution (sums to 1 per row)
        Returns:
            scalar loss
        """
        p = p.clamp(min=EPS)
        q = q.clamp(min=EPS)
        kl = (p * (p.log() - q.log())).sum(dim=-1)   # (B,)
        return kl.mean() if self.reduction == "mean" else kl


# ── 2. Jensen-Shannon Divergence ──────────────────────────────────────────────

class JSDivLoss(nn.Module):
    """
    Jensen-Shannon Divergence: symmetric, bounded in [0, log2].

    Plain English:
        Average of KL(p||m) and KL(q||m) where m = (p+q)/2.
        Unlike KL, it is symmetric and always finite, making optimisation
        more stable near the boundary of the probability simplex.

    Mathematical form:
        m = (p + q) / 2
        JSD = 0.5 · KL(p||m) + 0.5 · KL(q||m)

    Suitability:
        Better behaved than KL when distributions have non-overlapping support.
        Suitable when model outputs near-zero for some classes.
    """

    def __init__(self):
        super().__init__()

    def forward(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        p = p.clamp(min=EPS)
        q = q.clamp(min=EPS)
        m = 0.5 * (p + q)
        kl_pm = (p * (p.log() - m.log())).sum(dim=-1)
        kl_qm = (q * (q.log() - m.log())).sum(dim=-1)
        jsd   = 0.5 * (kl_pm + kl_qm)
        return jsd.mean()


# ── 3. Custom composite loss ──────────────────────────────────────────────────

class CustomCompositeLoss(nn.Module):
    """
    Custom loss: KL + entropy-error penalty + focal weighting.

    Motivation:
        Standard KL treats all images equally. But the research goal is to
        predict *disagreement*, so:
          (a) Penalise entropy mis-estimation explicitly.
          (b) Up-weight high-disagreement images (focal idea) because they
              carry the most information about ambiguity.

    Components:
        L_KL    = KL(p || q)            — distribution matching
        L_ent   = (H(p) - H(q))²        — entropy prediction error
        L_focal = down-weight easy (low H) examples; up-weight hard ones

        L = (1 + γ·H(p)) · L_KL  +  α · L_ent

    Plain English:
        We want the model to be correct about *how much* disagreement exists
        (entropy term), and we care more about getting high-disagreement images
        right (focal weighting).

    Args:
        alpha : weight for entropy penalty term
        gamma : controls how strongly high-entropy images are up-weighted
    """

    def __init__(self, alpha: float = 0.5, gamma: float = 0.3):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def _entropy(self, dist: torch.Tensor) -> torch.Tensor:
        d = dist.clamp(min=EPS)
        return -(d * d.log()).sum(dim=-1)          # nats; (B,)

    def forward(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        p_c = p.clamp(min=EPS)
        q_c = q.clamp(min=EPS)

        # Per-sample KL
        kl = (p_c * (p_c.log() - q_c.log())).sum(dim=-1)   # (B,)

        # Entropy error
        h_p   = self._entropy(p_c)
        h_q   = self._entropy(q_c)
        l_ent = (h_p - h_q).pow(2)                          # (B,)

        # Focal weighting: scale KL by (1 + γ·H_true)
        weights = 1.0 + self.gamma * h_p                    # (B,)
        weighted_kl = weights * kl                          # (B,)

        loss = weighted_kl.mean() + self.alpha * l_ent.mean()
        return loss


# ── 4. Bonus: Earth Mover's Distance (Wasserstein-1) ─────────────────────────

class EMDLoss(nn.Module):
    """
    Earth Mover's Distance (Wasserstein-1) with a supplied cost matrix.

    Plain English:
        Measures the minimum 'work' (probability mass × distance) needed to
        transform q into p. Uses a class-distance matrix C where C[i,j]
        reflects the semantic distance between class i and class j.
        This is more informative than KL when classes have meaningful
        relationships (e.g., 'cat' ↔ 'dog' is closer than 'cat' ↔ 'truck').

    Mathematical form:
        EMD(p, q) = min_{T≥0} Σ_{i,j} T[i,j] · C[i,j]
        subject to: T·1 = p, Tᵀ·1 = q

    Note: exact linear-programming EMD is expensive; we use the 1-D CDF
    approximation (ordering classes by their WordNet similarity) which is
    fast and differentiable.

    Class ordering used here (ascending animal/vehicle groups):
        airplane(0), automobile(1), ship(8), truck(9),   <- vehicles
        bird(2), deer(4), frog(6), horse(7),             <- animals
        cat(3), dog(5)                                   <- pets
    """

    # Semantic ordering of CIFAR-10 classes for 1-D EMD
    _ORDER = [0, 1, 8, 9, 2, 4, 6, 7, 3, 5]

    def forward(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        # Reorder both distributions by semantic order
        order = torch.tensor(self._ORDER, device=q.device)
        p_ord = p[:, order]
        q_ord = q[:, order]

        # 1-D Wasserstein via CDF difference
        cdf_p = torch.cumsum(p_ord, dim=-1)
        cdf_q = torch.cumsum(q_ord, dim=-1)
        emd   = (cdf_p - cdf_q).abs().sum(dim=-1)
        return emd.mean()


# ── Loss registry ─────────────────────────────────────────────────────────────

LOSS_REGISTRY = {
    "kl":       KLDivLoss,
    "jsd":      JSDivLoss,
    "composite": CustomCompositeLoss,
    "emd":      EMDLoss,           # bonus
}


def get_loss(name: str, **kwargs) -> nn.Module:
    if name not in LOSS_REGISTRY:
        raise ValueError(f"Unknown loss '{name}'. Options: {list(LOSS_REGISTRY)}")
    return LOSS_REGISTRY[name](**kwargs)
