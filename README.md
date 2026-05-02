# CIFAR-10H: Predicting Human Annotator Disagreement

Deep Neural Networks — 3rd Year Project

## Quick Start

```bash
pip install -r requirements.txt

# Full run (GPU recommended, ~2–4 hours)
python main.py

# Fast smoke test (5 epochs, CPU-friendly)
python main.py --quick
```

## Project Structure

```
cifar10h_project/
├── data/
│   └── dataset.py          Stage 0 — data pipeline, sanity checks, visualisations
├── models/
│   └── model.py            ResNet-18 backbone + 3 prediction heads
├── losses/
│   └── losses.py           KL, JSD, Custom Composite, (bonus) EMD
├── training/
│   └── trainer.py          Hard-label pretraining + soft-label fine-tuning
├── evaluation/
│   ├── metrics.py          Core metrics (Section 6.1)
│   ├── ablations.py        Ablation studies (Section 6.2)
│   └── robustness.py       Robustness checks (Section 6.3)
├── explainability/
│   └── explain.py          Grad-CAM, failure cases, disagreement analysis (Section 6.4)
├── main.py                 Orchestrates all stages end-to-end
└── requirements.txt
```

## What each file covers

| File | Assignment sections |
|------|---------------------|
| `data/dataset.py` | §4 Dataset, §5.1 Data pipeline |
| `models/model.py` | §5.2 Model architecture |
| `losses/losses.py` | §5.3 Loss function design |
| `training/trainer.py` | §5.4 Training protocol |
| `evaluation/metrics.py` | §6.1 Core performance evaluation |
| `evaluation/ablations.py` | §6.2 Ablation studies |
| `evaluation/robustness.py` | §6.3 Robustness checks |
| `explainability/explain.py` | §6.4 Explainability and analysis |

## Losses

| Name | Class | Notes |
|------|-------|-------|
| `kl` | `KLDivLoss` | KL(p_human ‖ q_model) — mandatory baseline |
| `jsd` | `JSDivLoss` | Jensen-Shannon — mandatory second standard loss |
| `composite` | `CustomCompositeLoss` | KL + entropy-error penalty + focal weighting — custom |
| `emd` | `EMDLoss` | Wasserstein-1 via semantic ordering — bonus |

## Key design decisions (justify in report)

- **Backbone:** ResNet-18 with 3×3 stem conv (stride 1) and no maxpool,  
  so 32×32 inputs are not over-downsampled (ImageNet config uses 7×7 stride-2).
- **Head:** Linear → MLP → Temperature-scaled softmax (ablation D compares them).
- **Initialisation:** Random / CIFAR-10 hard-label pretrained / ImageNet pretrained (ablation A).
- **Training strategy:** Pretrain on 50k hard-label images → fine-tune on 6k soft-label images (ablation C).
- **Custom loss:** Focal weighting upweights high-disagreement images during training.

## Reproducibility

All splits use `SEED = 42`. Document this in your report.
