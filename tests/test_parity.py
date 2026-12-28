import numpy as np
import pytest
import torch

from funet.checkpoint import Settings, load, save, to_input
from funet.model import FUSIONS, FuNet
from funet.numpy_runner import NumpyFuNet
from funet.predictor import Predictor


@pytest.mark.parametrize("fusion", FUSIONS)
def test_numpy_agrees_with_pytorch(fusion):
    torch.manual_seed(0)
    model = FuNet(fusion).eval()
    x = torch.randn(3, 96, 96)
    real, fake = model(x[None])[0].tolist()
    weights = {k: v.numpy() for k, v in model.state_dict().items()}
    ours = NumpyFuNet(weights, Settings(fusion, 96, (0, 0, 0), (1, 1, 1)))(x.numpy())
    assert ours == pytest.approx(fake - real, abs=1e-4)


def test_shipped_model_gives_the_same_answer_on_both_engines(photo):
    a = Predictor(engine="torch").image(photo)
    b = Predictor(engine="numpy").image(photo)
    assert len(a.faces) == len(b.faces) == 1
    assert a.fake == pytest.approx(b.fake, abs=1e-4)


def test_checkpoint_round_trip(tmp_path):
    settings = Settings("add", 224, (0.1, 0.2, 0.3), (1.0, 1.0, 1.0), 0.7, -0.2)
    save(tmp_path / "m.safetensors", {"a": np.float32([[1.5, 2]]), "bn.num_batches_tracked": np.int64(3)}, settings)
    weights, back = load(tmp_path / "m.safetensors")
    assert back == settings and list(weights) == ["a"] and weights["a"].dtype == np.float32
    assert back.probability(0.2 / 0.7) == pytest.approx(0.5)


def test_input_is_rgb_and_normalised():
    blue = np.zeros((10, 10, 3), np.uint8)
    blue[:, :, 0] = 255  # OpenCV stores blue first
    x = to_input(blue, Settings("add", 32, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)))
    assert x.shape == (3, 32, 32)
    assert x[:, 0, 0].tolist() == [-1, -1, 1]
