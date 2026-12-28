"""One safetensors file holds the weights (half precision) and everything needed to use them."""
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

DEFAULT = Path(__file__).resolve().parent.parent / "models" / "funet.safetensors"


@dataclass(frozen=True)
class Settings:
    fusion: str
    size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    # P(fake) = sigmoid(scale * (fake logit - real logit) + bias), fitted on the validation split
    scale: float = 1.0
    bias: float = 0.0

    def probability(self, difference):
        return 1 / (1 + np.exp(-(self.scale * np.asarray(difference, np.float64) + self.bias)))


def save(path: Path, weights: dict[str, np.ndarray], settings: Settings):
    half = {
        name: np.ascontiguousarray(w).astype(np.float16) if w.dtype == np.float32 else np.ascontiguousarray(w)
        for name, w in weights.items()
        if not name.endswith("num_batches_tracked")
    }
    save_file(half, str(path), metadata={"settings": json.dumps(asdict(settings))})


def load(path: Path = DEFAULT) -> tuple[dict[str, np.ndarray], Settings]:
    with safe_open(str(path), "np") as file:
        raw = json.loads(file.metadata()["settings"])
        weights = {name: file.get_tensor(name).astype(np.float32) for name in file.keys()}
    raw["mean"], raw["std"] = tuple(raw["mean"]), tuple(raw["std"])
    return weights, Settings(**raw)


def to_input(crop_bgr: np.ndarray, settings: Settings) -> np.ndarray:
    """A face crop as the [3, size, size] array the network was trained on."""
    import cv2

    shrinking = min(crop_bgr.shape[:2]) > settings.size
    image = cv2.resize(crop_bgr, (settings.size,) * 2, interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR)
    x = image[:, :, ::-1].astype(np.float32) / 255
    return ((x - np.float32(settings.mean)) / np.float32(settings.std)).transpose(2, 0, 1)
