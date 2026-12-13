# Phase 4: Runtime overhead, Docker, and MLflow

## Purpose

Phase 4 measures the inference-time cost of the project's SPSA uncertainty
score and packages the classifier plus uncertainty calculation for repeatable
single-image use. The benchmark compares a clean model forward with the full
K=2 path: one clean forward, random perturbation generation, and four
perturbed images evaluated in one vectorized forward. It measures wall-clock
time on the selected device; no speed threshold is assumed across hardware.

## Benchmark protocol

`run_phase4.py` uses ImageNet-normalized synthetic tensors with shape
`(batch, 3, 224, 224)`, so model execution is measured without dataset download,
image decoding, or data-loader overhead. It warms each path, then records
repeated synchronized timings. Results include average and standard deviation
of batch latency, latency per image, throughput, SPSA/clean latency ratio, and
CUDA peak allocated memory when CUDA is active. CPU and MPS memory are marked
unavailable. The JSON captures device, host, Python/PyTorch versions, git
revision, checkpoint SHA-256, seed, epsilon, K, batch sizes, and repetition
settings.

Run the default benchmark from the repository root:

```bash
conda run -n torch_gpu python run_phase4.py \
  --batch-sizes 1 4 8 --warmup 5 --repetitions 30 --k 2
```

For a quick smoke run, reduce warm-up and repetitions. Main artifacts:

- `artifacts/phase4_benchmark_results.json`: protocol, provenance, and
  per-condition results.
- `artifacts/phase4_benchmark_matrix.csv`: one row per path and batch size,
  including SPSA overhead.
- `artifacts/phase4_runtime_comparison.png`: latency and throughput figure.

The tracked benchmark records use only CPU because CUDA and MPS were not
available on the execution host. Throughput/latency numbers therefore describe
this host and should not be generalized to GPU deployment.

## Classifier inference and Docker

`run_inference.py` accepts an image, loads the Phase 1 checkpoint, applies the
same resize/center-crop/ImageNet normalization used at evaluation, and returns
class probabilities, predicted and runner-up labels, clean logit margin,
`s_dir`, and `s_grad`. Defaults use K=2 and epsilon 0.005. `--mlflow` logs
prediction metadata and uncertainty metrics as an MLflow run; the image itself
is not uploaded.

Build the CPU container from the repository root:

```bash
docker build -t spsa-vehicle-uq:phase4 .
docker run --rm \
  -v "$PWD/checkpoints:/app/checkpoints:ro" \
  -v "$PWD/artifacts:/input:ro" \
  -v "$PWD/artifacts:/output" \
  -v "$PWD/mlflow_phase4_container.db:/tracking/mlflow.db" \
  -v "$PWD/mlruns:$PWD/mlruns" \
  spsa-vehicle-uq:phase4 /input/phase4_sample.png \
  --checkpoint /app/checkpoints/resnet50_7class_best.pt \
  --device cpu --output /output/phase4_container_prediction.json --mlflow
```

The checkpoint and image are mounted at runtime and are not copied into the
image. The container dependency file pins CPU PyTorch 2.5.1 and torchvision
0.20.1 and uses MLflow Skinny 3.16.1 plus SQLAlchemy/Alembic for local
experiment logging. The MLflow release is pinned to match the host environment
so both can safely share the SQLite store.
The SQLite tracking database and MLflow artifact directory are mounted so the
container's MLflow records persist and remain visible to the host client. The
host artifact path must be mounted at the same absolute path stored in the
experiment metadata. The default image is CPU-only at
runtime. GPU use requires a compatible host, NVIDIA Container Toolkit, a CUDA
enabled PyTorch image, and passing the GPU through to Docker; those conditions
were not available for validation here. Python is based on `python:3.11-slim`.

## Results and verification

Benchmark results from `artifacts/phase4_benchmark_matrix.csv`:

| Device | Batch | Path | Mean batch latency (ms) | Std dev (ms) | Throughput (images/s) | SPSA overhead ratio | Peak memory (MB) |
|---|---:|---|---:|---:|---:|---:|---:|
| CPU | 1 | Single pass | 51.79 | 12.13 | 19.31 | 1.00× | N/A |
| CPU | 1 | SPSA K=2 | 212.40 | 10.34 | 4.71 | 4.10× | N/A |
| CPU | 4 | Single pass | 173.04 | 14.58 | 23.12 | 1.00× | N/A |
| CPU | 4 | SPSA K=2 | 995.11 | 22.28 | 4.02 | 5.75× | N/A |

These measurements used 2 warm-up calls and 10 timed repetitions per row on an
AMD Ryzen 5 5600H with Radeon Graphics, epsilon 0.005, seed 42, and the
ResNet-50 checkpoint SHA-256
`2659a7e3ee8062ccb429c3148265f0fbc867020f6dc94341b471169378cd6932`, and
PyTorch 2.5.1 on Python 3.10.20. The source revision was
`b2827bca9bf5653dbb6905c1a0fe4762aba30708`; the working tree contained Phase 4
changes at measurement time. Batch-1 clean latency varied across independent
runs; these are the values from the final tracked MLflow run. Treat all ratios
as host-specific measurements. The JSON/CSV contain full precision.

Unit/integration checks cover invalid benchmark settings, output metadata,
positive finite timings, K=2 labeling, overhead calculation, prediction
probability normalization, output schema, and seeded repeatability. The full
test command is `conda run -n torch_gpu python -m pytest -q` (38 passed).
The image `spsa-vehicle-uq:phase4` built successfully. Its CPU smoke run on the
synthetic fixture returned valid seven-class probabilities, predicted `Coupe`,
and produced finite margin/SPSA metrics. Host MLflow 3.16.1 can retrieve the
container's `prediction.json` artifact from the shared volume. The benchmark
run ID is `b7a830d52cdb47518a6c8335e969ff15`; the artifact-backed container run
ID is `a93102819f014b618987e399e7ba5fdf` in `mlflow_phase4.db`. The inference
output is also saved as `artifacts/phase4_container_prediction.json`.
The host and container predictions matched exactly for all class probabilities,
confidence, clean margin, `s_dir`, and `s_grad` on the smoke fixture.
The CPU image occupies 1.49 GiB locally; model weights remain outside the
image and are mounted at run time.

Inspect the local tracking runs with
`MLFLOW_TRACKING_URI=sqlite:///mlflow_phase4.db mlflow ui`.
