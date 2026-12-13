# SPSA Vehicle Uncertainty Estimation

Research project on SPSA-based uncertainty estimation for a seven-class vehicle
body-type classifier. The repository currently contains the initial model,
training pipeline, clean-set SPSA sensitivity evaluation, and local MLflow
tracking setup.

See [the implementation plan](docs/implementation-plan.md) for the project
scope, work already present, known results, remaining phases, and Phase 0
assessment. Track phase progress and planned verification in the
[progress tracker](docs/progress-tracker.md).

Run the Phase 2 blur and resolution reliability experiment with
`python run_phase2.py --split test --batch_size 32`. See
[Phase 2 results](docs/phase2-results.md) for the protocol and findings.

Run the Phase 3 calibration and backbone comparison with
`python run_phase3.py --epochs 3 --batch_size 16 --seed 42`. See
[Phase 3 results](docs/phase3-results.md) for the metrics and limitations.
