# SPSA Vehicle Uncertainty Estimation

Research project exploring whether Simultaneous Perturbation Stochastic
Approximation (SPSA) can estimate uncertainty for a seven-class vehicle
classifier. The project compares SPSA input sensitivity with single-pass
confidence measures, studies image degradation and probability calibration,
and measures the runtime cost of the uncertainty pipeline.

The classifier maps Stanford Cars labels to Sedan, SUV, Coupe, Convertible,
Pickup, Van/Minivan, and Hatchback/Wagon. SPSA estimates how perturbing an
ImageNet-normalized image changes the margin between its predicted class and
runner-up. See the project guide for the method and interpretation of results.

## Quickstart

Install dependencies with `python -m pip install -r requirements.txt`. To run
the test suite, install `requirements-dev.txt` as well:

```bash
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q
```

For single-image prediction, provide an image and the saved classifier
checkpoint:

```bash
python run_inference.py IMAGE.jpg \
  --checkpoint checkpoints/resnet50_7class_best.pt
```

The evaluation scripts may download the Stanford Cars dataset and pretrained
model weights when those files are not already available locally. The
inference command uses the saved checkpoint and does not need the dataset.

## Documentation

- [Project explanation](SPSA%20PE%20project%20Explanation.md): goals, methods,
  results interpretation, and file guide.
- [Final technical synthesis](docs/final-synthesis.md): combined findings,
  limitations, and requirement-to-evidence map.
- [Student-wise contribution map](docs/student-wise-contributions.md): maps the
  original workstreams to implementation, results, and evidence.
- [Project report](SPSA_Vehicle_Uncertainty_Project_Report.pdf): the formatted
  group report.
- [Project report review notes](docs/project-report-review.md): two items to
  resolve before treating the PDF as a final submission copy.
- [Reliability analysis](docs/phase2-results.md).
- [Calibration and model comparison](docs/phase3-results.md).
- [Runtime, container, and experiment tracking](docs/phase4-results.md).
- [Implementation plan](docs/implementation-plan.md) and
  [progress tracker](docs/progress-tracker.md).
