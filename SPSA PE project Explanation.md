# SPSA Vehicle Classifier Project Explanation

## Project goal

This project studies uncertainty for a seven-class vehicle body-type image
classifier. The main question is whether **SPSA input sensitivity** can signal
when a prediction is unreliable, and how that signal compares with inexpensive
single-pass confidence measures. We also examine image-quality changes,
probability calibration, model choice, and the engineering cost of using the
method.

The idea is inspired by the 2018 paper *SPSA for Layer-Wise Training of Deep
Networks*. The paper motivates SPSA as a way to estimate effects without
computing a full gradient. Our project adapts SPSA to **inference-time input
sensitivity**. It does not implement the paper's layer-wise training method.
The approach avoids training a separate uncertainty model, but it still adds
inference computation; Phase 4 measured that cost.

## The classifier and its data

The classifier predicts one of seven body types: Sedan, SUV, Coupe,
Convertible, Pickup, Van/Minivan, or Hatchback/Wagon. It uses images from the
Stanford Cars dataset, mapped from its fine-grained car labels into these
broader types. Ambiguous or unmatched fine labels are discarded. The supplied
training split is divided into stratified training and validation subsets; the
separate test split is reserved for final evaluation.

The classifier returns **logits**, one unnormalized score per body type. For
each image, the top predicted class and runner-up define the margin

`M(x) = logit(top class) - logit(runner-up class)`.

A large margin means the winning logit is far ahead of its nearest competitor;
a small margin means the top two classes are close. A logit margin is a model
score, not a probability.

## What SPSA measures

SPSA samples random Rademacher image directions `delta` whose elements are
`-1` or `+1`. For a small scale `epsilon`, it evaluates the margin at both
`x + epsilon*delta` and `x - epsilon*delta`, then estimates the directional
change with a finite difference. The implementation uses K direction pairs
and returns two summaries:

- **`s_dir`** is the average absolute margin slope across directions. It
  measures how quickly the predicted-versus-runner-up margin changes when the
  image is perturbed.
- **`s_grad`** is the RMS-normalized size of the SPSA gradient estimate. It
  summarizes the estimated sensitivity across image dimensions.

Inputs are ImageNet-normalized tensors; the epsilon scale is therefore in
normalized-tensor coordinates. With K=2, the estimator evaluates four
perturbed images per source image, in a batched forward pass. It reuses the
already computed clean logits when provided. This is cheaper than forming a
full input gradient, but its runtime overhead must still be measured.

## Project parts and why they matter

### 1. Clean baseline and margin sensitivity — complete

First we establish how well the classifier works on unmodified test images.
We compare `s_dir` and `s_grad` for correctly and incorrectly classified
images and measure whether each score can rank errors above correct
predictions. AUROC and AUPRC evaluate ranking quality; score distributions
and a Mann–Whitney test show how the groups differ.

We also compute two single-pass baselines:

- **MSP uncertainty:** `1 - max(softmax(logits))`. Lower maximum class
  probability means greater uncertainty.
- **Predictive entropy:** `-sum(p * log(p))`. A more spread-out class
  distribution has higher entropy.

These baselines matter because they require one model pass and set a practical
reference for SPSA. In the completed clean test run, accuracy was 87.05% and
macro F1 was 0.8702. `s_dir` AUROC was 0.6048; MSP and entropy AUROCs were
0.8575 and 0.8574. SPSA sensitivity was statistically associated with errors,
but ranked them less effectively than the single-pass baselines.

### 2. Reliability under image degradation — complete

Real images may be blurred or captured at low resolution. We apply controlled,
deterministic Gaussian blur and resolution reduction, then compare accuracy,
macro F1, SPSA scores, MSP, and entropy on the same examples at every severity.
This tests whether uncertainty signals track errors as image quality worsens.

On the test set, accuracy fell from 87.05% on clean images to 49.36% at blur
sigma 3 and 23.36% at 28-pixel resolution. SPSA `s_dir` AUROC approached
chance in the strongest corruptions (0.4931 and 0.4924), while MSP and entropy
remained higher. The complete validation and test tables are in
[Phase 2 results](docs/phase2-results.md).

### 3. Calibration and model comparison — complete

Classification accuracy does not say whether a stated confidence is
trustworthy. We therefore measure:

- **ECE (Expected Calibration Error):** compares average confidence with
  actual accuracy inside confidence bins. Lower is better.
- **Multiclass Brier score:** mean squared difference between the predicted
  class-probability vector and the one-hot true label. Lower is better.
- **NLL (Negative Log-Likelihood):** penalizes low probability assigned to the
  true class. Lower is better.

**Temperature scaling** divides logits by one positive scalar before
softmax. A temperature greater than one softens probabilities; below one
sharpens them. We fit the scalar by minimizing NLL on clean validation logits
only, then apply it unchanged to test data. This avoids using test labels to
calibrate the model.

We compared ResNet-50, ResNet-18, and MobileNetV3-Small using the same data
split, seed, and three-epoch training budget. Because the available GPU has
3.6 GB memory, each pretrained feature extractor was frozen and only its new
seven-class classifier head was trained. This is a controlled linear-probe
comparison, not full backbone fine-tuning. The Phase 1 15-epoch ResNet-50 is a
separate, stronger model and its accuracy should not be compared as if it used
the same training budget.

For the primary ResNet-50, calibration was also evaluated on blurred images,
reduced-resolution images, and a **two-sided SPSA input ensemble**. The
ensemble averages logits from `x + epsilon*delta` and `x - epsilon*delta`
across K=2 directions, then computes probabilities. This tests calibration
under SPSA-scale input variation; it does not treat `s_dir` or `s_grad` as
probabilities. The fitted temperature improved clean and mild-blur ECE, but
hurt calibration under resolution loss, showing why calibration is
condition-dependent. Full tables and reliability diagrams are in
[Phase 3 results](docs/phase3-results.md).

### 4. Runtime and delivery — complete

We measured a clean model forward against the complete K=2 SPSA pipeline,
including random perturbation creation and the 2K perturbed images. On the
available CPU, SPSA took 4.10 times as long as a single pass at batch size 1
and 5.75 times as long at batch size 4. Each result uses two warm-ups and ten
timed repetitions. These are host-specific timings; no CUDA/MPS device was
available and CPU peak memory is not reported. Full rows and the comparison
figure are in [Phase 4 results](docs/phase4-results.md).

We added a single-image CLI that returns class probabilities, the predicted
class, runner-up class, clean logit margin, `s_dir`, and `s_grad`. The CPU
Docker image takes an image and checkpoint through bind mounts, keeping the
91 MB checkpoint outside the image. Optional MLflow logging records the
benchmark and inference metadata; the benchmark run and container smoke run
are stored in `mlflow_phase4.db`.

## Final technical conclusion — Phase 5 complete

Across the saved results, SPSA sensitivity was statistically associated with
clean classification errors, but single-pass MSP and entropy ranked errors
better. SPSA error-ranking performance approached chance under severe blur and
resolution loss. Clean-validation temperature scaling improved clean and
mild-blur calibration but worsened calibration under resolution loss. At K=2,
the measured CPU SPSA path took 4.10× and 5.75× the single-pass latency at batch
sizes 1 and 4. These findings make inference cost relevant to whether SPSA is
useful in a deployment. The complete result matrix, evidence links, and
limitations are in the [final technical synthesis](docs/final-synthesis.md);
the cross-phase figure is `artifacts/final_synthesis_summary.png`.

## Explaining the results across phases

Read the results as tests of different properties. Accuracy measures correct
classification; error-detection AUROC measures whether an uncertainty score
ranks mistakes above correct predictions (0.5 is chance ranking). ECE, Brier,
and NLL measure probability quality, where lower is better. Runtime ratios
compare the complete K=2 SPSA path with one clean model pass.

| Part | Main result | What it tells us |
|---|---|---|
| Clean baseline | 87.05% accuracy; `s_dir` AUROC 0.6048 vs. MSP 0.8575 and entropy 0.8574 | SPSA sensitivity tracks some clean errors, but it is a weaker error-ranking signal than single-pass confidence. |
| Blur/resolution reliability | At blur sigma 3, accuracy is 49.36% and `s_dir` AUROC 0.4931; at resolution 28, accuracy is 23.36% and `s_dir` AUROC 0.4924 | Severe image degradation hurts classification, and SPSA error ranking approaches chance while MSP and entropy stay higher. |
| Calibration/model comparison | Clean ResNet-50 ECE drops from 0.1729 to 0.0144 after scaling; resolution-56 ECE rises from 0.1100 to 0.3031 | Clean-data temperature scaling helps matching confidence to accuracy on similar inputs but can transfer poorly to a different corruption. |
| Runtime/delivery | Full K=2 SPSA latency is 4.10× single pass at batch 1 and 5.75× at batch 4 on the tested CPU | SPSA avoids training another uncertainty model, but its inference cost is substantial on this host. These CPU measurements do not establish GPU latency. |

The model comparison uses a three-epoch frozen-feature head-training budget.
Its ResNet-50 accuracy (0.6216) is not directly comparable to the separate
Phase 1 fine-tuned checkpoint (0.8705). The full matrices, conditions, and
method details are in [final-synthesis.md](docs/final-synthesis.md) and the
linked phase reports. The [student-wise contribution map](docs/student-wise-contributions.md)
organizes these results around the four original assignment areas.

## How to run the completed phases

Install the project dependencies with `python -m pip install -r
requirements.txt`; for tests, also install `requirements-dev.txt`. The
repository's dataset loader downloads Stanford Cars from Hugging Face and
model construction may download pretrained weights.

```bash
# Phase 1: use the saved ResNet-50 checkpoint, select epsilon on validation,
# then evaluate the clean test set.
python run_phase1_2.py --skip_training --batch_size 32

# Phase 2: deterministic blur/resolution reliability analysis.
MLFLOW_TRACKING_URI=sqlite:///mlflow_phase2.db python run_phase2.py --split test --batch_size 32

# Phase 3: equal-budget backbone comparison and calibration analysis.
MLFLOW_TRACKING_URI=sqlite:///mlflow_phase3.db python run_phase3.py --epochs 3 --batch_size 16 --seed 42

# Tests
python -m pytest -q

# Regenerate the Phase 5 cross-phase matrix figure
python scripts/generate_final_summary.py
```

## File guide

### Entry points and setup

| File | Purpose |
|---|---|
| `README.md` | Short project introduction and links to the plan, tracker, and phase reports. |
| `.gitignore` | Excludes Python caches, local datasets, generated MLflow artifacts, and Phase 3 training checkpoints. |
| `requirements.txt` | Runtime Python dependencies. |
| `requirements-dev.txt` | Includes runtime dependencies and pytest for development checks. |
| `run_phase1_2.py` | Preflight, optional training, clean validation epsilon sweep, and clean test evaluation. |
| `run_phase2.py` | Command-line entry point for blur/resolution reliability evaluation. |
| `run_phase3.py` | Command-line entry point for backbone comparison and calibration. |
| `run_phase4.py` | Measures clean and full K-pair SPSA runtime and logs benchmark evidence to MLflow. |
| `scripts/generate_final_summary.py` | Regenerates the cross-phase figure from saved Phase 2–4 result JSON files. |
| `run_inference.py` | Predicts one image and estimates SPSA sensitivity; optionally logs prediction metrics to MLflow. |

### Source modules

| File | Purpose |
|---|---|
| `src/__init__.py` | Marks `src` as the importable project package. |
| `src/config.py` | Shared labels, seeds, hyperparameters, device selection, paths, and MLflow URI. The URI can be overridden with `MLFLOW_TRACKING_URI`. |
| `src/dataset.py` | Loads Stanford Cars, maps labels, creates train/validation/test datasets and image transforms, and builds data loaders. |
| `src/model.py` | Builds ResNet-50, ResNet-18, or MobileNetV3-Small with a seven-class output layer. |
| `src/train.py` | Phase 1 model fine-tuning, validation selection, checkpoint saving, and training MLflow logging. |
| `src/spsa.py` | Vectorized finite-difference estimator returning `s_dir`, `s_grad`, clean margin, and predicted class pair. |
| `src/metrics.py` | Classification metrics, MSP/entropy, score distributions, AUROC/AUPRC, ROC points, and correct/incorrect significance testing. |
| `src/evaluate_spsa.py` | Phase 1 clean evaluation, validation epsilon sweep, test metrics, plots, and MLflow logging. |
| `src/degradations.py` | Deterministic RGB-space Gaussian blur and downsample/upscale transforms used by Phase 2. |
| `src/evaluate_perturbations.py` | Runs Phase 2 conditions, summarizes classification/error-detection metrics, creates plots, and logs results. |
| `src/calibration.py` | ECE, multiclass Brier score, NLL, reliability-bin data, and validation-only temperature fitting. |
| `src/phase3.py` | Phase 3 equal-budget head training, model comparison, calibration on test conditions, SPSA ensemble, diagrams, and MLflow logging. |
| `src/benchmark.py` | Synchronized repeated timing for clean inference and full SPSA, plus overhead ratios. |
| `src/inference.py` | Loads the saved classifier, preprocesses images, returns predictions and SPSA scores, and logs optional prediction runs. |

### Tests

| File | What it checks |
|---|---|
| `tests/test_spsa.py` | Finite-difference correctness, shapes, deterministic seeded directions, and invalid arguments. |
| `tests/test_metrics.py` | Correct-versus-incorrect score orientation and degenerate ROC behavior. |
| `tests/test_degradations.py` | Image shape/range behavior, identity, determinism, severity effects, summaries, and plots. |
| `tests/test_calibration.py` | Hand-computed ECE/Brier, bin edges, temperature behavior, input validation, SPSA averaging, and reliability diagrams. |
| `tests/test_benchmark.py` | Benchmark configuration validation, finite timing outputs, K metadata, and overhead calculations. |
| `tests/test_inference.py` | Prediction schema, normalized probabilities, nonnegative sensitivities, and seeded repeatability. |
| `tests/test_final_synthesis.py` | Saved phase-matrix coverage and summary-figure generation. |

### Documentation

| File | Purpose |
|---|---|
| `docs/implementation-plan.md` | Whole-project phase sequence and completion state. |
| `docs/progress-tracker.md` | Requirement coverage, phase checklists, tests, evidence, and progress history. |
| `docs/phase2-results.md` | Phase 2 degradation protocol, results, interpretation, and limitations. |
| `docs/phase3-results.md` | Phase 3 calibration definitions, model comparison, results, and limitations. |
| `docs/phase4-results.md` | Runtime protocol and measurements, Docker usage, MLflow tracking, verification, and limitations. |
| `docs/final-synthesis.md` | Cross-phase findings, result matrices, limitations, reproducibility commands, and requirement-to-evidence map. |
| `docs/student-wise-contributions.md` | Maps the four original student workstreams to implementation, tests, findings, and evidence for explanation. |
| `docs/project-report-review.md` | Records the calibration wording correction and cover-field check for the submitted report PDF. |
| `SPSA_Vehicle_Uncertainty_Project_Report.pdf` | Formatted 23-page group report covering requirements, methods, results, discussion, references, and appendices. |
| `SPSA PE project Explanation.md` | This project overview and file guide; update it whenever a new phase is completed. |

### Checkpoints, generated outputs, and experiment records

| Path | Purpose |
|---|---|
| `checkpoints/resnet50_7class_best.pt` | Phase 1 ResNet-50 checkpoint selected by validation macro F1. |
| `artifacts/preflight_sanity_check.json` | Saved preflight sample-level sanity-check output. |
| `artifacts/phase1_2_results.json` | Clean baseline, validation epsilon sweep, and test uncertainty metrics. |
| `artifacts/confusion_matrix_clean.png` | Clean test confusion matrix. |
| `artifacts/spsa_sensitivity_distribution.png` | Correct-versus-incorrect SPSA score distributions. |
| `artifacts/margin_vs_sensitivity_scatter.png` | Clean logit margin versus SPSA sensitivity. |
| `artifacts/misclassification_roc.png` | Clean-set error-detection ROC curves for SPSA and single-pass baselines. |
| `artifacts/phase2_test_results.json`, `artifacts/phase2_val_results.json` | Per-condition Phase 2 metrics for test and validation splits. |
| `artifacts/phase2_test_reliability.png`, `artifacts/phase2_val_reliability.png` | Accuracy and error-detection AUROC plots by degradation condition. |
| `artifacts/phase3_calibration_results.json` | Phase 3 model comparison, calibration metrics, temperatures, and reliability-bin values. |
| `artifacts/phase3_calibration_comparison.png` | Clean model comparison and ECE comparison across primary conditions. |
| `artifacts/phase3_reliability_diagrams.png` | ResNet-50 reliability curves before/after scaling under perturbations. |
| `artifacts/phase4_benchmark_results.json` | Hardware/software provenance and precise per-condition Phase 4 benchmark measurements. |
| `artifacts/phase4_benchmark_matrix.csv` | Runtime matrix with per-batch latency, throughput, variability, and SPSA overhead. |
| `artifacts/phase4_runtime_comparison.png` | Phase 4 latency-per-image and throughput figure. |
| `artifacts/final_synthesis_summary.png` | Three-panel summary of degradation error ranking, calibration transfer, and K=2 runtime overhead. |
| `artifacts/phase4_sample.png` | Small synthetic RGB input used to smoke-test container prediction; not a Stanford Cars evaluation sample. |
| `artifacts/phase4_container_prediction.json` | Prediction and SPSA scores produced by the Docker smoke run. |
| `mlflow_phase4.db` | Phase 4 benchmark and container inference run metadata and metrics. |
| `mlruns/1/b7a830d52cdb47518a6c8335e969ff15/artifacts/phase4/phase4_benchmark_results.json` | Benchmark protocol, host/checkpoint provenance, and all measured rows logged to MLflow. |
| `mlruns/1/b7a830d52cdb47518a6c8335e969ff15/artifacts/phase4/phase4_benchmark_matrix.csv` | CSV matrix logged with the benchmark run. |
| `mlruns/1/b7a830d52cdb47518a6c8335e969ff15/artifacts/phase4/phase4_runtime_comparison.png` | Runtime plot logged with the benchmark run. |
| `mlruns/1/a93102819f014b618987e399e7ba5fdf/artifacts/prediction.json` | Single-image prediction artifact logged by the container smoke run. |
| `.dockerignore` | Keeps repository history, checkpoints, datasets, generated artifacts, and tests out of the Docker build context. |
| `Dockerfile` | Builds the Python 3.11 CPU inference image with the Phase 4 CLI. |
| `requirements-container.txt` | Minimal container runtime dependencies with pinned CPU PyTorch/torchvision and MLflow tracking support. |
| `checkpoints/phase3/` | Locally generated linear-probe model checkpoints; ignored by Git because these are large reproducible outputs. |
| `mlflow.db` | Original local MLflow store from the initial work. |
| `mlflow_phase1.db` | Current-schema MLflow tracking record for the Phase 1 reproduction. |
| `mlflow_phase2.db` | MLflow runs for Phase 2 validation and test degradation evaluations. |
| `mlflow_phase3.db` | MLflow run for Phase 3 training, calibration metrics, and plots. |
| `mlartifacts/0057b4b9965541aca5656ea07a3422b8/artifacts/plots/confusion_matrix_clean.png` | Phase 1 reproduction copy of the clean confusion matrix logged in MLflow. |
| `mlartifacts/0057b4b9965541aca5656ea07a3422b8/artifacts/plots/margin_vs_sensitivity_scatter.png` | Phase 1 reproduction copy of the margin/sensitivity scatter plot logged in MLflow. |
| `mlartifacts/0057b4b9965541aca5656ea07a3422b8/artifacts/plots/misclassification_roc.png` | Phase 1 reproduction copy of the error-detection ROC plot logged in MLflow. |
| `mlartifacts/0057b4b9965541aca5656ea07a3422b8/artifacts/plots/spsa_sensitivity_distribution.png` | Phase 1 reproduction copy of sensitivity distributions logged in MLflow. |
| `mlartifacts/0057b4b9965541aca5656ea07a3422b8/artifacts/results/phase1_2_results.json` | Phase 1 reproduction result JSON logged to MLflow. |
| `mlartifacts/2e91e257015b433697c8e954fe0f4271/artifacts/plots/confusion_matrix_clean.png` | Clean confusion matrix from an earlier SPSA evaluation run. |
| `mlartifacts/2e91e257015b433697c8e954fe0f4271/artifacts/plots/margin_vs_sensitivity_scatter.png` | Margin/sensitivity plot from an earlier SPSA evaluation run. |
| `mlartifacts/2e91e257015b433697c8e954fe0f4271/artifacts/plots/misclassification_roc.png` | Error-detection ROC plot from an earlier SPSA evaluation run. |
| `mlartifacts/2e91e257015b433697c8e954fe0f4271/artifacts/plots/spsa_sensitivity_distribution.png` | Sensitivity distributions from an earlier SPSA evaluation run. |
| `mlartifacts/2e91e257015b433697c8e954fe0f4271/artifacts/results/phase1_2_results.json` | Results from that earlier evaluation run. |
| `mlartifacts/3495051516214a99a0230ea37479842c/artifacts/sanity_check/preflight_sanity_check.json` | Earlier preflight sanity-check record logged to MLflow. |
| `mlartifacts/c573a26aef124a1f8cb44378cd81513d/artifacts/checkpoints/resnet50_7class_best.pt` | Checkpoint copy logged by the original training run. |

## Keeping this explanation current

At the end of each phase, update this file's project status, methods, findings,
file guide, and run instructions. Update `docs/implementation-plan.md` and
`docs/progress-tracker.md` at the same time so this explanation stays aligned
with the acceptance checklist and saved evidence.
