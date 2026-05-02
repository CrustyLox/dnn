"""
models/model.py
CNN backbone (ResNet-18 adapted for 32x32) + configurable prediction head.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18


# ── Backbone ─────────────────────────────────────────────────────────────────

class CIFAR10Backbone(nn.Module):
    """
    ResNet-18 adapted for CIFAR-10 (32×32 input).
    Modifications vs the ImageNet version:
      - first conv: 3×3, stride 1, no padding change  (ImageNet uses 7×7 s=2)
      - remove the first MaxPool                       (would kill 32px feature maps)
    These changes are standard for CIFAR-10 ResNets in the literature.
    """

    def __init__(self, pretrained_imagenet: bool = False):
        super().__init__()
        base = resnet18(weights="IMAGENET1K_V1" if pretrained_imagenet else None)

        # Patch stem for small images
        base.conv1   = nn.Conv2d(3, 64, kernel_size=3, stride=1,
                                 padding=1, bias=False)
        base.maxpool = nn.Identity()          # remove maxpool

        # Remove the final FC — we provide our own head
        self.features  = nn.Sequential(
            base.conv1, base.bn1, base.relu,
            base.maxpool,                     # now Identity
            base.layer1, base.layer2,
            base.layer3, base.layer4,
            base.avgpool,
        )
        self.feature_dim = 512                # ResNet-18 final channels

    def forward(self, x):
        x = self.features(x)
        return torch.flatten(x, 1)           # (B, 512)


# ── Prediction heads ─────────────────────────────────────────────────────────

class LinearHead(nn.Module):
    """Single linear layer + softmax."""
    def __init__(self, in_dim: int = 512, num_classes: int = 10,
                 temperature: float = 1.0):
        super().__init__()
        self.fc   = nn.Linear(in_dim, num_classes)
        self.temp = temperature

    def forward(self, x):
        return F.softmax(self.fc(x) / self.temp, dim=-1)


class MLPHead(nn.Module):
    """Two-layer MLP + softmax."""
    def __init__(self, in_dim: int = 512, hidden_dim: int = 256,
                 num_classes: int = 10, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return F.softmax(self.net(x), dim=-1)


class TemperatureScaledHead(nn.Module):
    """Linear head with a *learnable* temperature parameter."""
    def __init__(self, in_dim: int = 512, num_classes: int = 10,
                 init_temp: float = 1.5):
        super().__init__()
        self.fc   = nn.Linear(in_dim, num_classes)
        self.log_temp = nn.Parameter(torch.tensor(float(init_temp)).log())

    @property
    def temperature(self):
        return self.log_temp.exp()

    def forward(self, x):
        return F.softmax(self.fc(x) / self.temperature, dim=-1)


# ── Full model ────────────────────────────────────────────────────────────────

HEAD_REGISTRY = {
    "linear":      LinearHead,
    "mlp":         MLPHead,
    "temperature": TemperatureScaledHead,
}


class DisagreementPredictor(nn.Module):
    """
    Full model: backbone + prediction head.

    Args:
        head_type          : 'linear' | 'mlp' | 'temperature'
        pretrained_imagenet: use ImageNet weights for backbone
        backbone_ckpt      : path to CIFAR-10 pretrained backbone checkpoint
    """

    def __init__(self,
                 head_type: str = "linear",
                 pretrained_imagenet: bool = False,
                 backbone_ckpt: str | None = None):
        super().__init__()
        self.backbone = CIFAR10Backbone(pretrained_imagenet=pretrained_imagenet)

        if backbone_ckpt is not None:
            state = torch.load(backbone_ckpt, map_location="cpu")
            # strip classifier weights if present
            state = {k: v for k, v in state.items()
                     if not k.startswith("classifier")}
            self.backbone.load_state_dict(state, strict=False)
            print(f"Loaded backbone from {backbone_ckpt}")

        head_cls = HEAD_REGISTRY[head_type]
        self.head = head_cls(in_dim=self.backbone.feature_dim)

    def forward(self, x):
        feats = self.backbone(x)              # (B, 512)
        return self.head(feats)               # (B, 10) — sums to 1


# ── Hard-label pretraining model ─────────────────────────────────────────────

class HardLabelPretrainer(nn.Module):
    """
    ResNet-18 used for standard CIFAR-10 classification (hard labels).
    After pretraining, its backbone weights are saved and used to initialise
    DisagreementPredictor.
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.backbone   = CIFAR10Backbone(pretrained_imagenet=False)
        self.classifier = nn.Linear(self.backbone.feature_dim, num_classes)

    def forward(self, x):
        return self.classifier(self.backbone(x))

    def save_backbone(self, path: str):
        torch.save(self.backbone.state_dict(), path)
        print(f"Backbone saved to {path}")


# ── Convenience: parameter count ─────────────────────────────────────────────

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_param_table(configs: list[dict]):
    """
    configs: list of dicts with keys 'name', 'head_type', 'pretrained_imagenet'
    Prints a markdown-style summary table.
    """
    print(f"{'Model':<35} {'Params':>12}")
    print("-" * 50)
    for cfg in configs:
        m = DisagreementPredictor(
            head_type=cfg.get("head_type", "linear"),
            pretrained_imagenet=cfg.get("pretrained_imagenet", False),
        )
        p = count_parameters(m)
        print(f"{cfg['name']:<35} {p:>12,}")
