"""The same forward pass written in NumPy alone, so the app also runs without PyTorch.

It is an independent implementation: tests/test_parity.py checks that it agrees with PyTorch.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from funet.checkpoint import Settings

PATCH, NEIGHBOURS = 32, 9


def conv2d(x, weight, stride, padding):
    """x: [C, H, W], weight: [out, C, k, k]"""
    k = weight.shape[2]
    x = np.pad(x, ((0, 0), (padding, padding), (padding, padding)))
    windows = sliding_window_view(x, (k, k), (1, 2))[:, ::stride, ::stride]  # [C, H', W', k, k]
    h, w = windows.shape[1:3]
    columns = windows.transpose(1, 2, 0, 3, 4).reshape(h * w, -1)
    return (columns @ weight.reshape(len(weight), -1).T).T.reshape(-1, h, w)


def max_pool(x):
    x = np.pad(x, ((0, 0), (1, 1), (1, 1)), constant_values=-np.inf)
    return sliding_window_view(x, (3, 3), (1, 2))[:, ::2, ::2].max((3, 4))


def relu(x):
    return np.maximum(x, 0)


class NumpyFuNet:
    def __init__(self, weights: dict[str, np.ndarray], settings: Settings):
        self.w, self.fusion = weights, settings.fusion

    def norm(self, x, name):
        w = self.w
        shape = (-1, 1, 1) if x.ndim == 3 else (-1,)
        scale = w[f"{name}.weight"] / np.sqrt(w[f"{name}.running_var"] + 1e-5)
        return x * scale.reshape(shape) + (w[f"{name}.bias"] - w[f"{name}.running_mean"] * scale).reshape(shape)

    def linear(self, x, name):
        return x @ self.w[f"{name}.weight"].T + self.w[f"{name}.bias"]

    def block(self, x, name):
        shortcut, stride = x, 1
        if f"{name}.downsample.0.weight" in self.w:
            stride = 2
            shortcut = self.norm(conv2d(x, self.w[f"{name}.downsample.0.weight"], 2, 0), f"{name}.downsample.1")
        x = relu(self.norm(conv2d(x, self.w[f"{name}.conv1.weight"], stride, 1), f"{name}.bn1"))
        return relu(self.norm(conv2d(x, self.w[f"{name}.conv2.weight"], 1, 1), f"{name}.bn2") + shortcut)

    def cnn(self, image):
        root = "cnn.feature_extractor"
        x = relu(self.norm(conv2d(image, self.w[f"{root}.0.weight"], 2, 3), f"{root}.1"))
        x = max_pool(x)
        for stage in (4, 5, 6, 7):
            for i in (0, 1):
                x = self.block(x, f"{root}.{stage}.{i}")
        return self.linear(x.mean((1, 2)), "cnn.fc")

    def gnn(self, image):
        c, h, w = image.shape
        x = image.reshape(c, h // PATCH, PATCH, w // PATCH, PATCH).transpose(1, 3, 0, 2, 4).reshape(-1, c * PATCH**2)
        n = len(x)
        unit = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        similarity = unit @ unit.T
        np.fill_diagonal(similarity, -np.inf)
        k = min(NEIGHBOURS, n - 1)
        a = np.eye(n, dtype=np.float32)
        np.put_along_axis(a, np.argsort(-similarity, 1, kind="stable")[:, :k], 1, 1)
        d = 1 / np.sqrt(a.sum(1))
        a = d[:, None] * a * d
        for i in range(4):
            x = relu(self.linear(relu(self.linear(x, f"gnn.mlps.{i}.0")), f"gnn.mlps.{i}.3"))
            x = a @ (x @ self.w[f"gnn.convs.{i}.lin.weight"].T) + self.w[f"gnn.convs.{i}.bias"]
            x = relu(self.norm(x, f"gnn.norms.{i}"))
        return x.max(0)

    def __call__(self, image: np.ndarray) -> float:
        """[3, size, size] -> fake logit minus real logit."""
        c = self.cnn(image) if self.fusion != "gnn" else None
        g = self.gnn(image) if self.fusion != "cnn" else None
        fused = {
            "add": lambda: c + g, "mul": lambda: c * g, "cat": lambda: np.concatenate([c, g]),
            "cnn": lambda: c, "gnn": lambda: g,
        }[self.fusion]()
        real, fake = self.linear(fused, "fc")
        return float(fake - real)
