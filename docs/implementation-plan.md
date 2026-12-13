# SPSA Vehicle Classifier: Implementation Plan and Phase 0 Assessment

**Status:** Technical Phases 0–5 complete; student-wise presentation deferred.
**Scope:** Complete the research and MLOps work for Group 6. The eventual
student-wise presentation split is deliberately deferred.

## 1. Project objective

Study whether SPSA estimates of the predicted-class logit-margin sensitivity
provide useful and affordable uncertainty information for a seven-class
vehicle classifier. Compare SPSA with single-pass uncertainty measures,
evaluate on clean and degraded images, assess probability calibration, and
package and track the end-to-end pipeline.

The cited 2018 paper, *SPSA for Layer-Wise Training of Deep Networks*, is a
motivation for SPSA as a low-cost estimator. This project applies SPSA to
input-perturbation sensitivity at inference; it does not currently implement
the paper's layer-wise training method.

## 2. Repository inventory and work already present

| Area | Present in repository | Phase 0 assessment |
|---|---|---|
| Dataset and labels | `src/dataset.py` loads Stanford Cars from Hugging Face, maps retained fine labels into seven body types, drops labels with zero or ambiguous matches, makes a stratified 85/15 train/validation split, and uses the provided test split. | Implemented; document exact dataset revision/provenance and retained/dropped class mapping in experiment records. |
| Classifier | `src/model.py` supports ResNet-50, ResNet-18, and MobileNetV3-Small with a seven-logit head. `checkpoints/resnet50_7class_best.pt` is present. | Initial model/checkpoint exists; checkpoint provenance and reproducibility need confirmation. |
| Training | `src/train.py` fine-tunes a pretrained backbone using weighted cross entropy, AdamW, cosine scheduling, and selects the checkpoint by validation macro F1. | Initial training path implemented. |
| SPSA estimator | `src/spsa.py` computes top-1 versus runner-up logit margin finite differences for K Rademacher perturbation pairs, returning mean absolute directional sensitivity (`s_dir`) and an RMS-normalized SPSA gradient estimate (`s_grad`). Perturbed inputs are evaluated in a vectorized batch. | Core estimator implemented. Perturbation scale/normalization semantics and estimator stability should be made explicit and studied. |
| Clean evaluation | `src/evaluate_spsa.py` runs an epsilon sweep, clean classification metrics, SPSA scores, MSP and entropy baselines, misclassification detection metrics, and plots. | Initial evaluation implemented. Saved result reports 87.12% top-1 accuracy and 0.8715 macro F1; for clean-set misclassification detection at epsilon 0.02, K=2, `s_dir` AUROC is 0.589 versus MSP 0.857 and entropy 0.857. These are existing artifact values, not independently rerun in Phase 0. |
| Orchestration and sanity check | `run_phase1_2.py` runs a preflight check, training (unless skipped), evaluation and a console summary. A preflight JSON and MLflow artifact directories exist. | Initial end-to-end path present; CLI currently offers no dedicated preflight-only mode. |
| Experiment tracking | Training, preflight and evaluation code log parameters, metrics and artifacts to local SQLite MLflow (`mlflow.db`, `mlartifacts/`). | Local tracking exists. Central/shared tracking, clean setup instructions and full run provenance are not established. |
| Documentation | README had only a title before Phase 0. | This plan now serves as the project map; usage/setup documentation remains a future task. |
| Perturbation robustness | No blur, resolution, noise or other degradation evaluation was found. | Not implemented. |
| Calibration | No ECE, Brier score or temperature scaling implementation was found. | Not implemented. |
| Runtime cost | `src/benchmark.py` and `run_phase4.py` compare synchronized single-pass and K=2 SPSA inference, emitting latency, throughput, variability, overhead ratios, and supported peak-memory measurements. | Implemented and CPU-measured; host-specific results in `docs/phase4-results.md`. |
| Container delivery | `Dockerfile`, `requirements-container.txt`, and `run_inference.py` provide CPU image inference with optional MLflow logging. | Built and smoke-tested; usage and limitations in `docs/phase4-results.md`. |

### Existing result interpretation

`artifacts/phase1_2_results.json` records the clean evaluation and epsilon
sweep. SPSA sensitivity is statistically associated with incorrect
predictions in that run, but its AUROC is substantially below MSP and entropy.
Treat this as an initial baseline, not evidence that SPSA outperforms existing
uncertainty measures. The best epsilon recorded by the validation sweep is
0.02. `artifacts/preflight_sanity_check.json` records a four-image MPS sanity
run. Generated plots are in `artifacts/`; MLflow run artifacts are in
`mlartifacts/`.

## 3. Full implementation plan

### Phase 0 — Understand, plan, and document current work (complete)

- Inventory source, checkpoint, outputs, requirements and tracking artifacts.
- Separate implemented functionality from planned work.
- Record a project-level implementation sequence and initial results.
- Make the README point to the plan.

### Phase 1 — Reproducible baseline and SPSA margin sensitivity (complete)

- Establish a reproducible environment and run command; record dependency,
  dataset and checkpoint provenance.
- Confirm train/validation/test separation and prevent test-set use for tuning.
- Define the exact sensitivity quantities, input coordinate system, epsilon
  values, random seed policy, and aggregation across SPSA directions.
- Reproduce clean-set classification and misclassification detection for
  `s_dir`, `s_grad`, MSP and entropy. Report AUROC, AUPRC, score distributions,
  a correct/incorrect significance comparison, and the SPSA random seed.
- Preserve the validation-only epsilon selection; use the test set once for
  final reporting.
- Investigate the initial weak SPSA AUROC and ensure comparison score
  direction and thresholds are consistent.

**Completed run (2026-12-13):** With the existing ResNet-50 checkpoint,
validation selected epsilon 0.005 at K=2 (seed 42). Clean test top-1 accuracy
was 87.05%, macro F1 0.8702, `s_dir` AUROC/AUPRC 0.6048/0.1783, and `s_grad`
AUROC/AUPRC 0.6057/0.1786. MSP and entropy AUROC were 0.8575 and 0.8574.
Correct/incorrect `s_dir` distributions differed (Mann–Whitney p=1.70e-25),
but SPSA performed worse than single-pass uncertainty for clean-set error
detection. Full metrics and plots are in `artifacts/`.

**Deliverables:** baseline result table, reproducible run configuration,
figures, and updated MLflow records.

### Phase 2 — Perturbation-based reliability (complete)

- Define deterministic image degradations and severity levels, including blur
  and reduced resolution; consider noise/compression only if scope and time
  permit.
- Apply identical degraded inputs to all uncertainty methods and record clean
  and degraded accuracy, macro F1, uncertainty scores, and error-detection
  performance.
- Compare SPSA uncertainty under degradation against clean-input single-pass
  MSP/entropy and degraded-input MSP/entropy; state the comparison protocol
  clearly.
- Evaluate whether uncertainty tracks increased errors or severity, including
  per-class results and repeated-seed variability where feasible.

**Deliverables:** degradation configuration, per-severity metrics and plots,
tracked artifacts, and a concise reliability analysis.

**Completed:** deterministic Gaussian blur (sigma 0.5/1.5/3.0 pixels) and
resolution reductions (112/56/28 pixels) were evaluated on all 1,114 validation
and 7,330 test images. Full results, conclusions and the plot are in
[`phase2-results.md`](phase2-results.md); MLflow runs are in
`mlflow_phase2.db`.

### Phase 3 — Calibration and model comparison (complete)

- Implement multiclass ECE with documented binning and multiclass Brier score;
  report accuracy and NLL alongside them.
- Fit scalar temperature scaling on validation logits only, then evaluate the
  unscaled and scaled models on untouched test data.
- Evaluate calibration on clean and degraded images, before and after
  temperature scaling.
- Compare available backbones (ResNet-50, ResNet-18, MobileNetV3-Small) under
  a controlled data split, training budget, and calibration procedure.
- Apply SPSA perturbations to inputs for the stated perturbation-calibration
  analysis. Do not describe SPSA margin sensitivity itself as a calibrated
  probability unless a defined probability mapping is fitted and evaluated.

**Deliverables:** calibration metrics, reliability diagrams, temperature
scaling parameters fit on validation data, and model comparison tables.

**Completed:** Three supported backbones were compared under the same split,
seed, and three-epoch frozen-feature/head-training budget. Temperature scaling
was fit on clean validation logits only. The ResNet-50 was also evaluated for
clean, blur, reduced-resolution, and two-sided SPSA-input calibration on
validation and test data. See [`phase3-results.md`](phase3-results.md); run
metadata and metrics are in `mlflow_phase3.db`.

### Phase 4 — Computational overhead and MLOps packaging

**Status: Complete.** Runtime benchmark artifacts, CPU Docker image, container
prediction smoke run, and MLflow tracking evidence are recorded in
[`phase4-results.md`](phase4-results.md).

- [x] Benchmark clean single-pass inference and the complete SPSA path at K=2,
  including the clean forward pass and 2K perturbed examples. Report latency
  per image and batch, throughput, device, warm-up, batch size, repetitions,
  and peak memory where supported.
- [x] Compare vectorized SPSA execution with the clean baseline under identical
  conditions; report overhead ratios and measurement variability.
- [x] Add a Docker image and documented build/run workflow, including checkpoint
  and dataset access expectations and a practical CPU/GPU note.
- [x] Log benchmark code revision/configuration, checkpoint digest, model
  metadata, metrics and artifacts in MLflow; optional container predictions log
  prediction configuration, confidence and SPSA metrics. The local database
  is `mlflow_phase4.db`.
- [x] Document local MLflow tracking, persistent container mounts, and
  reproducible invocation.

**Deliverables:** benchmark script and report, Dockerfile and usage guide,
MLflow-tracked runs, and an end-to-end reproducibility guide.

### Phase 5 — Final technical synthesis (complete)

- [x] Consolidate methods, limitations, results and conclusions across phases.
- [x] Map each requested work item to implementation, tests and saved evidence.
- [x] Generate a cross-phase summary matrix figure from saved Phase 2–4 results.

**Completed:** [`final-synthesis.md`](final-synthesis.md) contains the
conclusions and traceability matrix; `artifacts/final_synthesis_summary.png`
shows error-ranking, calibration, and runtime evidence. The student-wise
workstream map is in [`student-wise-contributions.md`](student-wise-contributions.md).
The presentation is deferred per the user's instruction and is not part of this
phase's deliverable.

## 4. Phase 0 completion and open questions

Phase 0 is complete: current code and artifacts have been inventoried, the
initial measured results have been summarized with their limitations, missing
work has been identified, and the remaining project is sequenced above.

Remaining provenance limitation: the original saved checkpoint's precise
dataset revision and training source revision were not captured with the
initial model. New Phase 4 benchmark runs record the checkpoint digest and code
revision. Tracking is local SQLite plus local files; no remote MLflow server is
configured.

## 5. Completion criteria

Technical acceptance criteria are met: each analysis has a documented
command/configuration and saved metrics/figures; validation data is used for
model selection/calibration; test results are reported without tuning on them;
Docker execution is documented and smoke-tested; and runtime is compared
against a defined clean-inference baseline. The final report states mixed and
negative findings alongside positive results.
