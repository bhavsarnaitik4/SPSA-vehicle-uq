# SPSA Vehicle Uncertainty Estimation

Research project on SPSA-based uncertainty estimation for a seven-class vehicle
body-type classifier. Completed work covers clean-set sensitivity, image
degradation reliability, probability calibration, model comparison, runtime
overhead, Docker inference, and local MLflow tracking.

See [the implementation plan](docs/implementation-plan.md) for the project
scope, implementation sequence, completion status, and known limitations.
Track phase progress and verification evidence in the
[progress tracker](docs/progress-tracker.md).
For the project's motivation, methods, current results, and file-by-file guide,
see [SPSA PE project Explanation.md](SPSA%20PE%20project%20Explanation.md).
For the combined findings, requirement-to-evidence map, and final technical
conclusion, see the [final synthesis](docs/final-synthesis.md).

Run the Phase 2 blur and resolution reliability experiment with
`python run_phase2.py --split test --batch_size 32`. See
[Phase 2 results](docs/phase2-results.md) for the protocol and findings.

Run the Phase 3 calibration and backbone comparison with
`python run_phase3.py --epochs 3 --batch_size 16 --seed 42`. See
[Phase 3 results](docs/phase3-results.md) for the metrics and limitations.

Run the Phase 4 runtime benchmark with
`python run_phase4.py --batch-sizes 1 4 8 --warmup 5 --repetitions 30`.
Run single-image prediction and SPSA sensitivity with
`python run_inference.py IMAGE.jpg --checkpoint checkpoints/resnet50_7class_best.pt`.
See [Phase 4 results and Docker instructions](docs/phase4-results.md).
