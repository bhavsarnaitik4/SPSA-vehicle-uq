# Phase 2: Perturbation-Based Reliability Results

**Status:** Complete
**Evaluation date:** 2026-12-13
**Data:** 7,330 Stanford Cars test images, same examples for every condition
**Model:** Existing ResNet-50 seven-class checkpoint
**SPSA:** epsilon 0.005 selected on validation data, K=2, seed 42

## Protocol

The evaluation includes the unmodified images, Gaussian blur with sigma 0.5,
1.5, and 3.0 pixels, and resolution reduction to 112, 56, and 28 pixels before
bilinear upscaling to 224x224. Degradations are applied in RGB [0,1] after
undoing ImageNet normalization, clamped to the valid pixel range, and
normalized again. Every condition is deterministic.

For each condition, the same degraded images are evaluated with SPSA margin
sensitivity (`s_dir` and `s_grad`) and the single-pass MSP and predictive
entropy baselines. Misclassification AUROC/AUPRC use the same predictions and
labels. The SPSA estimator applies its own input perturbations to each clean or
degraded image. No settings were selected from test outcomes.

Run the analysis with:

```bash
MLFLOW_TRACKING_URI=sqlite:///mlflow_phase2.db python run_phase2.py --split test --batch_size 32
```

Metrics and run ID: [phase2_test_results.json](../artifacts/phase2_test_results.json).
Summary plot: [phase2_test_reliability.png](../artifacts/phase2_test_reliability.png).
MLflow database: `mlflow_phase2.db` (experiment `SPSA-Vehicle-Uncertainty`).
Validation split metrics: [phase2_val_results.json](../artifacts/phase2_val_results.json).

## Results

| Input condition | Top-1 accuracy | Macro F1 | SPSA `s_dir` AUROC | MSP AUROC | Entropy AUROC |
|---|---:|---:|---:|---:|---:|
| Clean | 0.8705 | 0.8702 | 0.6048 | 0.8575 | 0.8574 |
| Blur sigma 0.5 | 0.8682 | 0.8690 | 0.6045 | 0.8677 | 0.8670 |
| Blur sigma 1.5 | 0.7754 | 0.7830 | 0.5564 | 0.7961 | 0.7955 |
| Blur sigma 3.0 | 0.4936 | 0.5021 | 0.4931 | 0.6823 | 0.6825 |
| Resolution 112 | 0.8181 | 0.8219 | 0.5919 | 0.8291 | 0.8280 |
| Resolution 56 | 0.5587 | 0.5745 | 0.5397 | 0.7166 | 0.7216 |
| Resolution 28 | 0.2336 | 0.2186 | 0.4924 | 0.5967 | 0.6134 |

Validation split also shows the degradation pattern. Accuracy was 0.8698
clean, 0.4928 at blur sigma 3.0, and 0.2451 at resolution 28. In those two
strongest conditions, `s_dir` AUROC was 0.4753 and 0.4700, while MSP AUROC was
0.6922 and 0.6050 and entropy AUROC was 0.6896 and 0.6188.

The complete JSON also includes `s_grad` AUROC, all methods' AUPRC, and
overall/correct/incorrect uncertainty score means.

## Interpretation and limits

The model's accuracy falls as blur and resolution loss become severe. MSP and
entropy remain better at ranking test errors than SPSA sensitivity for every
condition. Under the strongest blur and lowest resolution, SPSA AUROC is near
chance (about 0.49), while MSP/entropy remain above chance. Mild blur leaves
classification accuracy nearly unchanged and slightly raises MSP/entropy
error-detection AUROC.

This experiment shows that SPSA sensitivity does not provide a stronger
misclassification ranking under these degradations. It does not test
calibration (ECE/Brier), confidence intervals, other camera corruptions, or
multiple model backbones; those are assigned to later phases.
