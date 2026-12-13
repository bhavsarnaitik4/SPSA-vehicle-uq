# Group 6: SPSA for Vehicle Classifier — Final Technical Synthesis

**Technical status:** Phases 0–5 complete. The student-wise presentation is
outside this deliverable and remains deferred.

## Research question and scope

This project asks whether SPSA estimates of input sensitivity provide useful
uncertainty information for a seven-class vehicle image classifier, how that
signal behaves under image degradation and calibration, and what runtime cost
it adds. The 2018 paper *SPSA for Layer-Wise Training of Deep Networks* supplies
the estimator motivation. This repository adapts SPSA to predicted-class
logit-margin sensitivity at inference; it does not implement layer-wise SPSA
training.

The classifier maps Stanford Cars fine labels to Sedan, SUV, Coupe,
Convertible, Pickup, Van/Minivan, and Hatchback/Wagon. The project uses a
stratified 85/15 train/validation split and the supplied test split. The
Phase 1 ResNet-50 checkpoint was fine-tuned for 15 epochs. Phase 3 compares
ResNet-50, ResNet-18, and MobileNetV3-Small using a separate, controlled
three-epoch frozen-feature linear-probe schedule.

`s_dir` is the average absolute finite-difference slope of the top-two logit
margin over K random perturbation pairs. `s_grad` is the RMS-normalized size of
the averaged SPSA gradient estimate. Both use epsilon in ImageNet-normalized
tensor coordinates. MSP uncertainty (`1 - max probability`) and predictive
entropy are single-pass comparison methods. Error-detection AUROC/AUPRC treat
misclassified examples as positive cases and larger uncertainty as an error
signal.

## Cross-phase results

### Clean baseline and error detection

The Phase 1 model achieved 87.05% test accuracy and 0.8702 macro F1. SPSA
scores differed significantly between correct and incorrect predictions, but
ranked errors less well than the single-pass baselines.

| Error score | AUROC | AUPRC |
|---|---:|---:|
| SPSA `s_dir` | 0.6048 | 0.1783 |
| SPSA `s_grad` | 0.6057 | 0.1786 |
| MSP uncertainty | 0.8575 | 0.4194 |
| Predictive entropy | 0.8574 | 0.4201 |

The `s_dir` correct/incorrect comparison had Mann–Whitney p = 1.70e-25. That
supports an association in this test run; the lower AUROC shows it is a weaker
ranking signal than MSP and entropy. Full score distributions and the ROC,
margin, and confusion-matrix plots are linked from the
[Phase 1 tracker section](progress-tracker.md#phase-1--baseline-uncertainty-and-spsa-margin-sensitivity).

### Reliability as input quality falls

Phase 2 applies deterministic Gaussian blur and resolution reduction to the
same 7,330 test examples. Accuracy and error-detection AUROC both decline as
degradation gets severe. MSP and entropy rank errors above SPSA `s_dir` at
every listed severity.

| Test input | Accuracy | Macro F1 | `s_dir` AUROC | MSP AUROC | Entropy AUROC |
|---|---:|---:|---:|---:|---:|
| Clean | 0.8705 | 0.8702 | 0.6048 | 0.8575 | 0.8574 |
| Blur sigma 0.5 | 0.8682 | 0.8690 | 0.6045 | 0.8677 | 0.8670 |
| Blur sigma 1.5 | 0.7754 | 0.7830 | 0.5564 | 0.7961 | 0.7955 |
| Blur sigma 3.0 | 0.4936 | 0.5021 | 0.4931 | 0.6823 | 0.6825 |
| Resolution 112 | 0.8181 | 0.8219 | 0.5919 | 0.8291 | 0.8280 |
| Resolution 56 | 0.5587 | 0.5745 | 0.5397 | 0.7166 | 0.7216 |
| Resolution 28 | 0.2336 | 0.2186 | 0.4924 | 0.5967 | 0.6134 |

Validation results show the same severe-degradation pattern. The complete
test/validation matrices, AUPRC, score summaries, and plots are in
[Phase 2 results](phase2-results.md) and the corresponding
`artifacts/phase2_*` files.

### Calibration and controlled backbone comparison

The model comparison uses the same split, seed, and three-epoch frozen-feature
training budget. Temperature is fit only on clean validation logits. ResNet-50
has the highest accuracy in this controlled comparison; MobileNetV3-Small has
the lowest unscaled clean ECE.

| Backbone | Test accuracy | Macro F1 | Unscaled ECE | Scaled ECE | Unscaled Brier | Scaled Brier |
|---|---:|---:|---:|---:|---:|---:|
| ResNet-50 | 0.6216 | 0.6368 | 0.1729 | 0.0144 | 0.5317 | 0.4854 |
| ResNet-18 | 0.5529 | 0.5486 | 0.1404 | 0.0264 | 0.6042 | 0.5752 |
| MobileNetV3-Small | 0.5656 | 0.5725 | 0.0957 | 0.0316 | 0.5767 | 0.5652 |

For ResNet-50, the clean-validation temperature improves ECE on clean, mild
blur, and the SPSA input ensemble. It raises resolution-56 ECE from 0.1100 to
0.3031; Brier score and NLL also worsen under that condition. This demonstrates
that a temperature calibrated on clean data may not transfer to a different
corruption. Accuracy, ECE, Brier score, NLL, temperatures, and reliability-bin
data are in [Phase 3 results](phase3-results.md).

### Inference cost at K=2

Phase 4 times one clean forward against the complete SPSA path (clean forward,
random direction generation, and four perturbed examples). On the AMD Ryzen 5
5600H CPU host, the measured ratios were 4.10× at batch size 1 and 5.75× at
batch size 4. CUDA and MPS were unavailable, so these measurements include no
GPU latency or GPU-memory result. The benchmark used synthetic normalized
tensors and excludes image loading and dataset input overhead.

| Batch size | Single-pass batch latency | Full SPSA batch latency | SPSA / single-pass | SPSA throughput |
|---:|---:|---:|---:|---:|
| 1 | 51.79 ± 12.13 ms | 212.40 ± 10.34 ms | 4.10× | 4.71 images/s |
| 4 | 173.04 ± 14.58 ms | 995.11 ± 22.28 ms | 5.75× | 4.02 images/s |

The per-phase benchmark matrix and protocol are in
[Phase 4 results](phase4-results.md). A CPU Docker image and single-image
inference command were built and smoke-tested. Container and host outputs
matched exactly on the supplied synthetic fixture. The 1.49 GiB image mounts
the model checkpoint at runtime and records benchmark/inference data in the
local MLflow database.

## Overall conclusion

The observed results do not support SPSA sensitivity as a replacement for
single-pass MSP or entropy for ranking classification errors in this setup.
SPSA sensitivity is associated with clean errors, while its ranking power is
weak and approaches chance under the most severe corruptions. Temperature
scaling improves clean test calibration for the Phase 3 models, with transfer
failure under resolution loss. K=2 SPSA also adds substantial CPU latency. Its
practical value here is as a gradient-free sensitivity measurement that
requires no separately trained uncertainty model; deployment decisions should
weigh that measurement against its forward-pass cost.

## Requirement, implementation, test, and evidence map

| Requested work | Implementation | Verification | Main evidence |
|---|---|---|---|
| Estimate predicted-class margin sensitivity and compare correct/incorrect vehicle predictions | `src/spsa.py`, `src/evaluate_spsa.py`, `src/metrics.py` | `tests/test_spsa.py`, `tests/test_metrics.py`; full Phase 1 evaluation | `artifacts/phase1_2_results.json`, `artifacts/spsa_sensitivity_distribution.png`, `artifacts/misclassification_roc.png`; tracker Phase 1 |
| Compare uncertainty under blur/resolution perturbations | `src/degradations.py`, `src/evaluate_perturbations.py` | `tests/test_degradations.py`, `tests/test_metrics.py`; validation and test runs | `artifacts/phase2_test_results.json`, `artifacts/phase2_val_results.json`, reliability plots; [Phase 2 report](phase2-results.md) |
| Calculate ECE/Brier/NLL and investigate temperature scaling | `src/calibration.py`, `src/phase3.py` | `tests/test_calibration.py`; full validation-fit/test-evaluation workflow | `artifacts/phase3_calibration_results.json`, reliability diagrams; [Phase 3 report](phase3-results.md) |
| Compare ResNet-50, ResNet-18, and MobileNetV3-Small | `src/model.py`, `src/phase3.py` | Synthetic shared seven-logit contract test plus controlled three-epoch experiment | Model comparison matrix in `artifacts/phase3_calibration_results.json` |
| Measure the K=2 latency trade-off | `src/benchmark.py`, `run_phase4.py` | `tests/test_benchmark.py`; synchronized host benchmark | `artifacts/phase4_benchmark_matrix.csv`, `artifacts/phase4_benchmark_results.json`, runtime plot |
| Package classifier and uncertainty inference with Docker | `Dockerfile`, `requirements-container.txt`, `run_inference.py`, `src/inference.py` | Docker build and host/container output comparison on a fixed fixture | `artifacts/phase4_container_prediction.json`, Phase 4 MLflow run and [Phase 4 report](phase4-results.md) |
| Track the experiments with MLflow | Phase runners log their parameters, metrics, and selected artifacts | Host MLflow client retrieved benchmark and container outputs from the shared SQLite store | `mlflow_phase1.db` through `mlflow_phase4.db`; Phase 4 run IDs in [Phase 4 report](phase4-results.md) |
| Consolidate methods, findings, limits, and evidence | This report and `SPSA PE project Explanation.md` | `tests/test_final_synthesis.py` validates the cross-phase result matrix and summary figure | `artifacts/final_synthesis_summary.png` |

## Reproduction and checks

Run commands from the repository root in the `torch_gpu` Conda environment:

```bash
python run_phase1_2.py --skip_training --batch_size 32
MLFLOW_TRACKING_URI=sqlite:///mlflow_phase2.db python run_phase2.py --split test --batch_size 32
MLFLOW_TRACKING_URI=sqlite:///mlflow_phase3.db python run_phase3.py --epochs 3 --batch_size 16 --seed 42
python run_phase4.py --batch-sizes 1 4 --warmup 2 --repetitions 10
python scripts/generate_final_summary.py
python -m pytest -q
```

The complete current suite passes 41 tests. The Phase 4 container workflow is
documented in [Phase 4 results](phase4-results.md). The final figure can be
regenerated from the Phase 2–4 JSON results with
`scripts/generate_final_summary.py`.

## Limitations and interpretation boundaries

- The seven-class labels are created by keyword mapping Stanford Cars classes;
  unmatched and ambiguous fine labels are discarded.
- The saved Phase 1 checkpoint lacks the exact original dataset revision and
  source revision provenance. Phase 4 records a checkpoint digest and code
  revision for its benchmark.
- Phase 3 is a frozen-feature, three-epoch comparison. Its test accuracy is not
  directly comparable to Phase 1's separately fine-tuned 15-epoch checkpoint.
- Results use one data split and one seed. The reports do not provide
  multi-seed confidence intervals.
- Corruptions cover Gaussian blur and resolution reduction. Calibration
  conditions cover clean, one blur severity, one resolution severity, and one
  SPSA input ensemble.
- Runtime data are CPU-only, synthetic-input measurements with 10 repetitions.
  Other CPUs, GPUs, serving batch patterns, and image preprocessing can change
  latency and throughput.
- MLflow is configured as local SQLite plus local filesystem artifacts; no
  remote tracking server is configured.
- The task-based student-wise contribution map is in
  [student-wise-contributions.md](student-wise-contributions.md). It maps
  workstreams for explanation and is not an audit of individual commit
  authorship. The presentation itself remains deferred.
