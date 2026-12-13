# Student-Wise Contribution Map

## Purpose and attribution note

This document maps the four student workstreams supplied for Group 6 to the
completed implementation, tests, results, and material each student can
explain. Implementation was completed as shared project work, without dividing
coding ownership by student. The map below is therefore a presentation and
explanation allocation based on the original task descriptions, not a claim
about individual commit authorship.

## Student 1 — Baseline uncertainty and SPSA margin sensitivity

**Assigned focus:** Estimate how sensitive the predicted-class logit margin is
to image perturbations and compare the scores on correct and incorrect
predictions.

**What this means:** For each image, compare the top-class logit with the
runner-up logit. SPSA evaluates that margin at paired positive and negative
random perturbations. `s_dir` averages the absolute directional slopes and
`s_grad` summarizes the RMS-normalized SPSA gradient estimate. AUROC/AUPRC
then measure whether each score ranks misclassified examples above correct
ones. MSP uncertainty and predictive entropy provide single-pass baselines.

**Implementation and checks:** `src/spsa.py`, `src/evaluate_spsa.py`, and
`src/metrics.py`; tests in `tests/test_spsa.py` and `tests/test_metrics.py`.

**Result to explain:** The clean test accuracy was 87.05% with macro F1 0.8702.
`s_dir` AUROC was 0.6048 and `s_grad` AUROC was 0.6057, compared with 0.8575
for MSP and 0.8574 for entropy. `s_dir` differed significantly between correct
and incorrect examples (Mann–Whitney p = 1.70e-25), while its error ranking was
weaker than the single-pass baselines.

**Evidence:** `artifacts/phase1_2_results.json`, the clean confusion matrix,
sensitivity distribution, margin scatter and error-detection ROC in
`artifacts/`; Phase 1 verification in [progress-tracker.md](progress-tracker.md).

## Student 2 — Perturbation-based reliability

**Assigned focus:** Test reliability after image degradations such as blur and
resolution reduction, comparing SPSA-based uncertainty with single-pass
uncertainty.

**What this means:** Apply each deterministic degradation at several severity
levels to the same images, then measure classification performance and how
well the uncertainty scores rank errors. This shows whether an uncertainty
signal remains informative as image quality worsens.

**Implementation and checks:** `src/degradations.py` and
`src/evaluate_perturbations.py`; tests in `tests/test_degradations.py` and
`tests/test_metrics.py`.

**Result to explain:** On the 7,330-image test split, accuracy decreased from
0.8705 clean to 0.4936 at blur sigma 3 and 0.2336 at 28-pixel resolution.
Under those strongest degradations, `s_dir` AUROC was 0.4931 and 0.4924,
respectively, while MSP and entropy remained higher. SPSA sensitivity did not
become the strongest error signal as image quality fell.

**Evidence:** `artifacts/phase2_test_results.json`,
`artifacts/phase2_val_results.json`, reliability plots, and the protocol and
interpretation in [phase2-results.md](phase2-results.md).

## Student 3 — Calibration and model comparison

**Assigned focus:** Compute ECE and Brier score, investigate temperature
scaling, compare model backbones, and evaluate calibration under image and SPSA
perturbations.

**What this means:** Calibration checks whether predicted probabilities match
observed correctness. Temperature scaling fits one positive scalar to clean
validation logits, then applies it unchanged to test predictions. The
backbones are compared with the same split, seed, and training budget. SPSA
input-ensemble calibration averages logits over the two-sided perturbed inputs
before computing probabilities; it is distinct from treating `s_dir` or
`s_grad` as probabilities.

**Implementation and checks:** `src/calibration.py`, `src/phase3.py`, and
`src/model.py`; tests in `tests/test_calibration.py`, including the shared
seven-logit contract for all three backbones.

**Result to explain:** Temperature scaling improved clean-test ECE for all
three backbones. ResNet-50 had the highest accuracy (0.6216) in the controlled
three-epoch frozen-feature comparison, while MobileNetV3-Small had the lowest
unscaled ECE (0.0957). For ResNet-50, temperature scaling reduced clean ECE
from 0.1729 to 0.0144, but increased resolution-56 ECE from 0.1100 to 0.3031.
Calibration improvement depended on the input condition. These linear-probe
accuracies are not directly comparable to the Phase 1 15-epoch fine-tuned
ResNet-50.

**Evidence:** `artifacts/phase3_calibration_results.json`,
`artifacts/phase3_calibration_comparison.png`,
`artifacts/phase3_reliability_diagrams.png`, and [phase3-results.md](phase3-results.md).

## Student 4 — Runtime overhead and MLOps packaging

**Assigned focus:** Measure SPSA overhead for K=2 perturbation pairs, package
the classifier and uncertainty pipeline in Docker, and track experiments with
MLflow.

**What this means:** Benchmark a single clean model pass against the full SPSA
path, including its clean forward, random directions, and four perturbed
examples. Package single-image prediction and SPSA sensitivity output in a
container, with checkpoint and image supplied through mounts. Record
configuration, measurements, and output artifacts in MLflow.

**Implementation and checks:** `src/benchmark.py`, `run_phase4.py`,
`src/inference.py`, `run_inference.py`, `Dockerfile`, and
`requirements-container.txt`; tests in `tests/test_benchmark.py` and
`tests/test_inference.py`; Docker build and host/container inference comparison.

**Result to explain:** On the available CPU, the full K=2 SPSA path took 4.10×
the single-pass latency at batch size 1 and 5.75× at batch size 4. These
measurements are CPU-specific; CUDA and MPS were unavailable. The CPU image
built successfully and its prediction matched host inference on the supplied
fixture. MLflow stores the benchmark and container prediction runs in
`mlflow_phase4.db`.

**Evidence:** `artifacts/phase4_benchmark_matrix.csv`,
`artifacts/phase4_benchmark_results.json`,
`artifacts/phase4_runtime_comparison.png`,
`artifacts/phase4_container_prediction.json`, and [phase4-results.md](phase4-results.md).

## Shared project foundation

All four workstreams rely on the common dataset mapping, classifier/checkpoint,
reproducible splits and configuration in `src/dataset.py`, `src/model.py`, and
`src/config.py`. The full suite, shared result tables, integration evidence,
and conclusions are summarized in [final-synthesis.md](final-synthesis.md).

## Presentation sequence

The four sections above provide a clear order for explaining the project:
baseline sensitivity, degradation reliability, calibration/model comparison,
then runtime and delivery. Close with the combined conclusion: SPSA sensitivity
was associated with clean errors but did not outperform MSP or entropy at
ranking errors, its ranking approached chance under severe degradation, and
K=2 adds measurable inference cost. The final synthesis provides the complete
matrices and limitations.
