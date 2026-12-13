# Group 6 Project Progress Tracker

This file is the working checklist for implementation and verification. The
project plan and technical sequencing are in
[implementation-plan.md](implementation-plan.md). Update this tracker as work
lands; mark an item complete only when its listed evidence exists and its
checks pass.

**Overall status:** Technical Phases 0–5 complete; student-wise presentation
deferred per user instruction.
**Last reviewed:** 2026-12-13
**Test policy:** Checks are marked complete only when implemented and run.

## Status legend

- `[x]` Complete and supported by recorded evidence.
- `[ ]` Not complete.
- `In progress` Work has started but acceptance evidence is outstanding.

## Requirement coverage

| Requested work | Planned phase | Tracker items |
|---|---|---|
| Use SPSA to estimate sensitivity of predicted-class logit margin to image perturbations | 1 | 1.1–1.3 |
| Compare margin sensitivity on correctly and incorrectly classified vehicle images | 1 | 1.4 |
| Generate blur and resolution degradations | 2 | 2.1–2.2 |
| Compare perturbation-based uncertainty with single-pass uncertainty | 2 | 2.3–2.4 |
| Calculate ECE and Brier score | 3 | 3.1–3.2 |
| Investigate temperature scaling | 3 | 3.3 |
| Compare reliability and calibration under image perturbations, including SPSA input perturbations | 2–3 | 2.4, 3.4 |
| Compare classifier models | 3 | 3.5 |
| Measure SPSA computational/latency overhead, including K=2 perturbation pairs | 4 | 4.1–4.3 |
| Package classifier and uncertainty pipeline with Docker | 4 | 4.4 |
| Track experiments using MLflow | 1–4 | 1.5, 2.5, 3.6, 4.5 |
| Relate the project to *SPSA for Layer-Wise Training of Deep Networks* (2018) | 0, final synthesis | 0.2, 5.1 |
| Consolidate results and map requested work to evidence | 5 | 5.1–5.3 |

The paper is the inspiration for SPSA as an inexpensive estimator. This
project's implementation estimates input sensitivity at inference; it does
not claim to implement layer-wise SPSA training. SPSA avoids a separate
training procedure for uncertainty, while its inference-time perturbation
forwards still have measurable computational cost. Phase 4 measures that
trade-off instead of assuming it is free.

## Phase 0 — Understanding, plan, and current-state documentation

**Status: Complete.**

- [x] Inspect the repository's source, checkpoint, outputs, requirements, and
  existing MLflow files.
- [x] Record implemented baseline training and clean-set SPSA evaluation.
- [x] Record known missing analyses and sequence remaining implementation.
- [x] Document initial saved results as existing artifacts, not newly rerun
  results.
- [x] Link the implementation plan from the README.

**Evidence:** [implementation-plan.md](implementation-plan.md), README, current
source and artifacts. No tests were run during Phase 0.

## Phase 1 — Baseline uncertainty and SPSA margin sensitivity

**Status: Complete.** Estimator changes, test suite and clean-data evaluation
are complete; evidence is recorded below.

- [x] **1.1 Definition and input semantics:** Document predicted top-1 versus
  runner-up logit margin, SPSA finite difference, `s_dir` and `s_grad`, epsilon,
  K, image normalization coordinates, and score direction.
- [x] **1.2 Reproducibility:** Make SPSA direction generation controllable and
  record seeds/configuration; verify identical results for identical seeds.
- [x] **1.3 Epsilon selection protocol:** Tune epsilon on validation data only
  and reserve the test split for final results.
- [x] **1.4 Correct/incorrect comparison:** Evaluate clean accuracy and compare
  the logit margin and SPSA sensitivity distributions on correctly and
  incorrectly classified vehicle images. Report AUROC/AUPRC against MSP and
  entropy, distribution summaries, and statistical significance.
- [x] **1.5 MLflow evidence:** Log run configuration, code/model/dataset
  provenance, metrics and plots.

**Planned tests**

- [x] Unit test: hand-constructed logits produce the expected top-1 and
  runner-up margin.
- [x] Unit test: a deterministic linear toy model yields the expected finite
  difference and sensitivity for fixed Rademacher directions.
- [x] Unit test: output keys, shapes, finite values and non-negative
  sensitivities hold for batches, including batch size one and supported
  perturbation-pair counts.
- [x] Unit test: a model with constant logits produces zero margin sensitivity
  (within numerical tolerance).
- [x] Data/metric test: correct-versus-incorrect labels and uncertainty score
  orientation are handled as intended; degenerate all-correct/all-incorrect
  inputs return documented behavior.
- [x] Integration test: the full dataset evaluation produces the expected
  metrics and logs MLflow parameters/metrics/artifacts.
- [x] Reproducibility check: identical model, data, epsilon, K and seed produce
  identical results on the same supported backend.

**Acceptance evidence:** test output, documented estimator conventions,
versioned experiment config, results table/plots, and MLflow run link or run ID.

**Verification note (2026-12-13):** All 11 tests passed in the pre-existing
`torch_gpu` Conda environment. The end-to-end command
`python run_phase1_2.py --skip_training --batch_size 32` completed using the
existing checkpoint and Stanford Cars dataset. MLflow used a fresh temporary
database because the repository's `mlflow.db` has an older schema than the
installed MLflow version; the original database was left unchanged. The run
used seed 42, K=2, selected epsilon 0.005 using validation `s_dir` AUROC, and
logged to temporary run ID `0057b4b9965541aca5656ea07a3422b8`.
The new tracking database is preserved as `mlflow_phase1.db`; the existing
older-schema `mlflow.db` was not migrated or overwritten. To inspect the new
run, launch MLflow with `MLFLOW_TRACKING_URI=sqlite:///mlflow_phase1.db`.

Final clean test results: 87.05% top-1 accuracy, 0.8702 macro F1, `s_dir`
AUROC 0.6048/AUPRC 0.1783, `s_grad` AUROC 0.6057/AUPRC 0.1786, MSP AUROC
0.8575, and entropy AUROC 0.8574. The Mann–Whitney p-value for `s_dir`
correct/incorrect score distributions was 1.70e-25. This supports a
statistical difference, but SPSA is weaker than single-pass baselines for
clean-set error detection. Results and plots are in `artifacts/`.

## Phase 2 — Perturbation-based reliability

**Status: Complete.** Full seven-condition evaluations ran on the validation
and test splits. See [Phase 2 results](phase2-results.md).

- [x] **2.1 Degradation definitions:** Implement deterministic blur and
  resolution degradation with explicit severity settings; document transform
  order and image value range. Add other degradations only as a named,
  reproducible extension.
- [x] **2.2 Evaluation matrix:** Apply each degradation/severity consistently
  to validation and test images. Keep validation for choices and test for final
  reporting.
- [x] **2.3 Uncertainty comparison:** Compare SPSA uncertainty to single-pass
  MSP and entropy under clean and degraded inputs; report classification
  accuracy/macro F1 and error-detection AUROC/AUPRC.
- [x] **2.4 Reliability analysis:** Check whether uncertainty changes with
  degradation severity and tracks errors. Include the comparison between
  degraded-image single-pass uncertainty and SPSA-based perturbation
  uncertainty, clearly describing each input protocol.
- [x] **2.5 MLflow evidence:** Track degradation types/severity, metrics,
  configuration and plots.

**Planned tests**

- [x] Unit test: degradation functions preserve image shape, channel count,
  dtype/range and labels, and do not mutate their inputs.
- [x] Unit test: same severity and seed reproduce the same degraded image;
  increasing blur/downsampling severity has the documented effect.
- [x] Integration test: clean and degraded evaluation uses matching sample
  IDs/labels and emits a result for every configured severity and metric.
- [x] Regression test: severity zero or identity mode matches clean input and
  clean evaluation outputs.
- [x] MLflow integration test: degradation parameters and result artifacts are
  logged and retrievable.

**Acceptance evidence:** degradation unit/integration checks, severity
configuration, per-severity results and plots, and MLflow run evidence.

**Verification (2026-12-13):** The complete suite passes 21 tests. Both splits
were evaluated at K=2, epsilon 0.005, seed 42 with all seven conditions.
Test-run ID: `55fec817b6a64eb7a02773f9bd348e6f`; validation-run ID:
`3bd20a3536b74ff29accb20dd5760ccc`; both are in `mlflow_phase2.db`. Test
metrics, validation metrics, and plots are in `artifacts/phase2_*`.

Test accuracy dropped from 0.8705 clean to 0.4936 under sigma-3 blur and 0.2336
at 28-pixel resolution. Under those two strongest corruptions, `s_dir` AUROC
was 0.4931 and 0.4924, while MSP was 0.6823 and 0.5967 and entropy was 0.6825
and 0.6134. SPSA sensitivity approached chance as the images degraded;
single-pass MSP/entropy remained stronger error-ranking signals.

## Phase 3 — Calibration and model comparison

**Status: Complete.** Calibration metrics, validation-only scaling,
three-backbone comparison, perturbed calibration, tests, and MLflow tracking
are complete. See [Phase 3 results](phase3-results.md).

- [x] **3.1 ECE:** Implement expected calibration error with an explicitly
  documented binning strategy, class-confidence definition, and empty-bin
  handling.
- [x] **3.2 Brier score:** Implement multiclass Brier score with a documented
  normalization convention; report accuracy and NLL alongside calibration
  metrics.
- [x] **3.3 Temperature scaling:** Fit one scalar temperature on validation
  logits only; preserve the unscaled model and evaluate both on the untouched
  test set.
- [x] **3.4 Calibration under perturbation:** Report ECE/Brier (and selected
  supporting metrics) on clean and degraded images, before/after scaling. Add a
  defined SPSA input-perturbation calibration protocol and state whether
  calibration scores come from clean, degraded, or perturbed logits.
- [x] **3.5 Model comparison:** Compare supported backbones under controlled
  split, training budget and calibration procedure; report performance and
  reliability metrics.
- [x] **3.6 MLflow evidence:** Log binning/scaling/model/degradation settings,
  fitted temperature, metrics and reliability diagrams.

**Planned tests**

- [x] Unit test: ECE and multiclass Brier match hand-computed toy examples,
  including perfect and confidently wrong predictions.
- [x] Unit test: ECE bin boundary, probability normalization, and empty-bin
  conventions are stable and documented.
- [x] Unit test: temperature scaling preserves class argmax for positive
  temperatures and fitting reduces or does not increase validation NLL within
  optimizer tolerance on a known synthetic case.
- [x] Leakage test: temperature fitting receives validation data only; test
  labels/logits are not used by fit code.
- [x] Integration test: all supported model heads produce compatible logits
  and calibration metrics for a shared synthetic batch.
- [x] Integration test: clean/degraded/SPSA-perturbed calibration evaluation
  emits the full configured metric set and diagrams.
- [x] MLflow integration test: temperature and calibration configuration,
  metrics and diagrams are recorded.

**Acceptance evidence:** passing metric tests, validation-only fitted
temperature, clean and perturbed calibration results/diagrams, model table,
and MLflow run evidence.

**Verification (2026-12-13):** Full suite passes 30 tests. Run ID
`bb0721f15056449d9ef3487fe268f4c0` is in `mlflow_phase3.db`; metrics and
artifact logging were verified. Three models were compared using frozen
pretrained feature extractors and 3 equal epochs of head training at batch 16,
seed 42. Temperature was fit to each model's clean validation logits only.
The ResNet-50 clean test ECE decreased from 0.1729 to 0.0144 after scaling;
under resolution 56 the same temperature raised ECE from 0.1100 to 0.3031.
SPSA input-ensemble ECE was 0.1724 before and 0.0140 after scaling. Full
metrics and reliability-bin data are in `artifacts/phase3_calibration_results.json`.

## Phase 4 — Runtime overhead, Docker, and end-to-end MLOps

**Status: Complete.** See [Phase 4 results](phase4-results.md), benchmark
artifacts in `artifacts/phase4_*`, and experiment records in
`mlflow_phase4.db`.

- [x] **4.1 Benchmark protocol:** Define warm-up, repetitions, batch sizes,
  synchronization, hardware/software versions, and peak memory reporting.
- [x] **4.2 K=2 comparison:** Measure single-pass latency/throughput against the
  full SPSA pipeline with K=2 perturbation pairs, including its clean forward
  pass and 2K perturbed inputs. Report per-image and per-batch absolute and
  relative overhead with variability.
- [x] **4.3 Benchmark validation:** Verify benchmark timing boundaries and
  results are finite, positive and correctly labeled by device, batch size and
  K.
- [x] **4.4 Docker package:** Build a container for classifier inference and
  uncertainty estimation; document build/run steps, checkpoint/data access,
  outputs, CPU usage and GPU requirements where supported.
- [x] **4.5 MLflow workflow:** Ensure experiments are discoverable and carry
  code revision, configurations, dataset/model provenance, metrics and
  artifacts. Document local tracking and any configured remote tracking.
- [x] **4.6 End-to-end run:** Run the documented container or environment from
  input through prediction/uncertainty output and experiment logging.

**Planned tests**

- [x] Unit test: benchmark runner reports expected metadata and rejects
  invalid warm-up/repetition/batch settings.
- [x] Benchmark smoke test: both baseline and K=2 SPSA paths return valid
  predictions and finite timings; do not assert hardware-specific speed
  thresholds in unit CI.
- [x] Docker build test: image builds from a clean context with pinned or
  documented dependencies.
- [x] Container smoke test: a small supplied/sample input produces
  classification and uncertainty outputs matching the host pipeline within
  documented numeric tolerance.
- [x] MLflow integration test: a container or documented end-to-end run logs
  params, metrics and artifacts to the configured backend.
- [x] Reproducibility check: documented command and configuration recreate the
  expected output schema and run metadata.

**Acceptance evidence:** benchmark report with K=2, Dockerfile and run guide,
successful build/smoke evidence, MLflow run, and documented end-to-end command.

**Verification:** Full suite passes 38 tests. On the CPU host (AMD Ryzen 5
5600H, PyTorch 2.5.1, Python 3.10.20), 2 warm-ups and 10 repetitions gave
single-pass/K=2 SPSA overhead ratios 4.10× at batch 1 and 5.75× at batch 4.
CUDA/MPS were unavailable, so GPU memory and GPU timings are not reported.
`docker build -t spsa-vehicle-uq:phase4 .` built the CPU image with pinned
PyTorch 2.5.1+cpu/torchvision 0.20.1+cpu and MLflow Skinny 3.16.1 to match the
host. The mounted-sample container
prediction and MLflow logging completed after adding Alembic to the minimal
tracking dependencies; its output and run ID are recorded in the Phase 4
results note and project artifacts. Exact benchmark rows and provenance are
in `artifacts/phase4_benchmark_results.json` and
`artifacts/phase4_benchmark_matrix.csv`.

## Phase 5 — Final synthesis

**Status: Complete for technical synthesis.** The final report is
[final-synthesis.md](final-synthesis.md); the student-wise presentation is
deferred as requested. The assignment-to-workstream mapping is in
[student-wise-contributions.md](student-wise-contributions.md).

- [x] Consolidate methods, results, statistical evidence, limitations and
  conclusions across phases.
- [x] Confirm each requirement in the coverage table maps to completed code,
  passing checks and report evidence.
- [x] Include the relationship to the 2018 base paper accurately and explain
  the inference-time cost trade-off.
- [x] Generate and test a cross-phase evidence figure at
  `artifacts/final_synthesis_summary.png`.
- [x] Update the project explanation and README to link to the final report.

**Final checks**

- [x] Documentation audit: every reported metric links to a saved result matrix
  and specifies data split/configuration.
- [x] Traceability audit: every requested work item in the coverage table has
  implementation, test and evidence references.
- [x] Setup audit: documented requirements and commands were checked; the CPU
  Docker build/inference workflow is a clean-context, reproducible package.

**Verification (2026-12-13):** All 41 tests pass. The final report's artifact
matrix test confirms seven Phase 2 test conditions, three Phase 3 model
variants and four calibration conditions, plus the Phase 4 runtime rows. A
shared-contract test confirms each supported model backbone produces seven
logits accepted by the calibration metrics. The summary figure was regenerated
from saved JSON and checked as a nonempty output file. See
[`final-synthesis.md`](final-synthesis.md) and
`artifacts/final_synthesis_summary.png`.

## Progress log

| Date | Phase | Change/evidence | Status |
|---|---|---|---|
| 2026-12-13 | 0 | Reviewed source, checkpoint, saved results, plots and MLflow artifacts; wrote [implementation plan](implementation-plan.md). | Complete |
| 2026-12-13 | Tracker | Added this requirements map, progress checklist, and phase-specific planned tests. | Complete |
| 2026-12-13 | 1 | Reused `torch_gpu` Conda environment; installed only missing `datasets` and `seaborn`; all 11 tests passed; preflight, validation sweep, clean test evaluation and MLflow logging completed and preserved in `mlflow_phase1.db`. | Complete |
| 2026-12-13 | 2 | Added deterministic blur/resolution corruption evaluation, tests, plots and result documentation; all seven conditions completed on validation and test splits; runs stored in `mlflow_phase2.db`. | Complete |
| 2026-12-13 | 3 | Added ECE/Brier/NLL, validation-only temperature scaling, controlled three-backbone linear-probe comparison, corruption/SPSA calibration analysis, tests, reliability figure and MLflow run. | Complete |
| 2026-12-13 | Project guide | Added the root project explanation and file-by-file guide; update its current-status, methods, results, and inventory sections after every completed phase. | Current through Phase 5 |
| 2026-12-13 | 4 | Added synchronized single-pass/K=2 benchmark, latency matrix and plot, image inference CLI, CPU Docker package, MLflow runs and Phase 4 documentation. Full suite passes 38 tests; Docker build and container tracking smoke test completed. | Complete |
| 2026-12-13 | Project guide | Updated the explanation, file inventory, and current results through Phase 4. | Current through Phase 4 |
| 2026-12-13 | 5 | Added final technical synthesis, requirement-to-code/test/evidence map, cross-phase summary matrix, and backbone/result-artifact audit tests. Full suite passes 41 tests. Student-wise presentation deferred per user instruction. | Complete |
| 2026-12-13 | Project guide | Updated the explanation and README with final technical conclusions and Phase 5 file/artifact references. | Current through Phase 5 |
| 2026-12-13 | Contribution map | Mapped the original four student assignments to implementation, tests, results and evidence; clarified this is a task-based explanation split, not commit authorship. Added a cross-phase result interpretation to the project guide. | Complete |
