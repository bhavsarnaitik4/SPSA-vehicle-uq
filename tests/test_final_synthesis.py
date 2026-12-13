import json
from pathlib import Path

from scripts.generate_final_summary import generate_summary


def test_final_summary_figure_uses_phase_results(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    result = generate_summary(tmp_path / "summary.png", repo_root)
    assert result.is_file()
    assert result.stat().st_size > 10_000


def test_saved_phase_artifacts_cover_the_reported_matrices():
    root = Path(__file__).resolve().parents[1]
    phase2 = json.loads((root / "artifacts/phase2_test_results.json").read_text())
    phase3 = json.loads((root / "artifacts/phase3_calibration_results.json").read_text())
    phase4 = json.loads((root / "artifacts/phase4_benchmark_results.json").read_text())

    assert len(phase2["conditions"]) == 7
    for result in phase2["conditions"].values():
        assert {"s_dir", "s_grad", "msp_uncertainty", "entropy"} <= set(result["error_detection"])
        assert "top1_accuracy" in result["classification"]

    assert set(phase3["model_comparison"]) == {"resnet50", "resnet18", "mobilenet_v3_small"}
    assert set(phase3["primary_model_conditions"]) == {
        "clean", "blur_sigma_1.5", "resolution_56", "spsa_input_ensemble"
    }
    assert len(phase4["measurements"]) == 4
    assert all(row["mode"] in {"single_pass", "spsa"} for row in phase4["measurements"])
