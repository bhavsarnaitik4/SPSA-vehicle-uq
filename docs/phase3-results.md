# Phase 3: Calibration and Model Comparison

**Status:** Complete
**Evaluation date:** 2026-12-13
**Data:** Stanford Cars seven-class subset; 6,308 train, 1,114 validation, 7,330 test
**Seed:** 42; all model variants use the same split and three-epoch training budget

## Method

Calibration uses 15 equal-width top-label confidence bins over [0,1], with
confidence 1 included in the final bin. ECE is the sample-weighted absolute
difference between bin accuracy and mean confidence. The multiclass Brier
score is the mean over examples of the sum over classes of squared probability
errors (range 0–2). NLL is mean negative log probability of the true class.

For each backbone, ImageNet pretrained features were frozen and the new
seven-class head was trained for three epochs with weighted cross entropy,
AdamW, learning rate 2e-4, batch size 16, and seed 42. The common schedule and
dataset split make this a controlled linear-probe comparison within the
available 3.6 GB GPU. This comparison is distinct from the Phase 1, fully
fine-tuned 15-epoch ResNet-50 checkpoint.

One positive scalar temperature was fit by minimizing NLL on each model's
clean validation logits only. It was then applied unchanged to clean test
logits and the ResNet-50 perturbed test logits. The primary ResNet-50 was
evaluated on clean images, blur sigma 1.5, resolution 56, and a two-sided SPSA
input ensemble. For the latter, logits are averaged across `x + epsilon*delta`
and `x - epsilon*delta` for K=2 seeded directions, then converted to
probabilities. Validation and test examples are evaluated separately.

Run the workflow with:

```bash
MLFLOW_TRACKING_URI=sqlite:///mlflow_phase3.db python run_phase3.py --epochs 3 --batch_size 16 --seed 42
```

Full metrics, validation fit diagnostics, and reliability-bin data:
[phase3_calibration_results.json](../artifacts/phase3_calibration_results.json).
Model comparison plot: [phase3_calibration_comparison.png](../artifacts/phase3_calibration_comparison.png).
Reliability diagrams: [phase3_reliability_diagrams.png](../artifacts/phase3_reliability_diagrams.png).
MLflow database: `mlflow_phase3.db`, run ID `bb0721f15056449d9ef3487fe268f4c0`.

## Clean test model comparison

| Backbone | Test accuracy | Macro F1 | Temperature | ECE before | ECE after | Brier before | Brier after | NLL before | NLL after |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ResNet-50 | 0.6216 | 0.6368 | 0.5021 | 0.1729 | 0.0144 | 0.5317 | 0.4854 | 1.0694 | 0.9311 |
| ResNet-18 | 0.5529 | 0.5486 | 0.5396 | 0.1404 | 0.0264 | 0.6042 | 0.5752 | 1.2255 | 1.1368 |
| MobileNetV3-Small | 0.5656 | 0.5725 | 0.6437 | 0.0957 | 0.0316 | 0.5767 | 0.5652 | 1.1497 | 1.1054 |

Temperature scaling improved ECE, Brier score, and NLL for all three models
without changing accuracy. ResNet-50 had the best accuracy under this shared
three-epoch head-training budget; MobileNetV3-Small had the lowest unscaled
ECE.

## ResNet-50 calibration under image perturbations

| Test condition | Accuracy | ECE before | ECE after clean-val temperature | Brier before | Brier after | NLL before | NLL after |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clean | 0.6216 | 0.1729 | 0.0144 | 0.5317 | 0.4854 | 1.0694 | 0.9311 |
| Blur sigma 1.5 | 0.5971 | 0.1672 | 0.0204 | 0.5620 | 0.5172 | 1.1311 | 1.0063 |
| Resolution 56 | 0.3441 | 0.1100 | 0.3031 | 0.7324 | 0.8484 | 1.5584 | 1.8302 |
| SPSA two-sided input ensemble | 0.6210 | 0.1724 | 0.0140 | 0.5315 | 0.4849 | 1.0687 | 0.9299 |

The clean-validation temperature transfers well to mild blur and SPSA-perturbed
inputs, but is harmful under strong resolution loss. Accuracy under resolution
56 also falls sharply, while its unscaled ECE looks lower; this illustrates
why calibration must be read alongside accuracy, Brier score, and NLL.

## Limits

The model comparison is a three-epoch frozen-feature linear probe, not a full
backbone fine-tuning comparison; its accuracy is not directly comparable to
the Phase 1 checkpoint. Calibration testing covers one blur severity, one
resolution severity, and one SPSA ensemble scale. Temperature scaling is
global and fit on clean validation data. More corruptions, bins, model seeds,
and calibration methods remain possible extensions.
