import torch
from torch import nn

from src.inference import predict_image


class TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Linear(3, 7)

    def forward(self, inputs):
        return self.head(self.pool(inputs).flatten(1))


def test_prediction_schema_probabilities_and_seed_reproducibility():
    torch.manual_seed(3)
    model = TinyClassifier()
    image = torch.randn(1, 3, 8, 8)
    first = predict_image(model, image, torch.device("cpu"), k=2, seed=11)
    second = predict_image(model, image, torch.device("cpu"), k=2, seed=11)
    assert first == second
    assert first["predicted_class"]
    assert first["runner_up_class"]
    assert len(first["probabilities"]) == 7
    assert abs(sum(first["probabilities"].values()) - 1) < 1e-6
    assert first["s_dir"] >= 0
    assert first["s_grad"] >= 0
