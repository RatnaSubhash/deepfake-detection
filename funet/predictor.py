"""Media in, per-face scores out. Used by the web server and usable from Python directly."""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from funet import checkpoint
from funet.faces import Face, FaceDetector, sample_frames

# Between these the app says "unsure" rather than picking a side.
UNSURE = (0.3, 0.7)


@dataclass
class FaceResult:
    face: Face
    fake: float  # calibrated probability
    seconds: float | None = None  # position in the video
    heatmap: np.ndarray | None = None  # Grad-CAM for the "fake" score, 0..1


@dataclass
class Result:
    faces: list[FaceResult] = field(default_factory=list)
    frames: int = 1
    fake: float | None = None  # None when no face was found

    @property
    def verdict(self) -> str:
        if self.fake is None:
            return "no_face"
        return "fake" if self.fake >= UNSURE[1] else "real" if self.fake <= UNSURE[0] else "unsure"


class Predictor:
    def __init__(self, path: Path = checkpoint.DEFAULT, engine: str = "auto"):
        weights, self.settings = checkpoint.load(path)
        self.detector = FaceDetector()
        if engine == "auto":
            try:
                import torch  # noqa: F401

                engine = "torch"
            except ImportError:
                engine = "numpy"
        self.engine = engine
        if engine == "torch":
            import torch

            from funet.model import FuNet

            self.model = FuNet(self.settings.fusion)
            state = {k: torch.from_numpy(v) for k, v in weights.items()}
            missing, unexpected = self.model.load_state_dict(state, strict=False)
            if unexpected or any(not k.endswith("num_batches_tracked") for k in missing):
                raise ValueError(f"{path} does not fit a FuNet '{self.settings.fusion}' model")
            self.model.eval()
        else:
            from funet.numpy_runner import NumpyFuNet

            self.model = NumpyFuNet(weights, self.settings)

    def score(self, crop: np.ndarray, explain: bool = False) -> tuple[float, np.ndarray | None]:
        x = checkpoint.to_input(crop, self.settings)
        if self.engine == "numpy":
            return float(self.settings.probability(self.model(x))), None
        import torch

        images = torch.from_numpy(x.copy())[None]
        if not explain or self.model.cnn is None:
            with torch.inference_mode():
                out = self.model(images)[0]
            return float(self.settings.probability((out[1] - out[0]).item())), None
        difference, heatmap = grad_cam(self.model, images)
        return float(self.settings.probability(difference)), heatmap

    def image(self, image: np.ndarray, explain: bool = True) -> Result:
        faces = [FaceResult(f, *self._scored(f, explain)) for f in self.detector(image)]
        # One manipulated face is enough to make a picture fake.
        return Result(faces, 1, max((f.fake for f in faces), default=None))

    def _scored(self, face, explain):
        fake, heatmap = self.score(face.crop, explain)
        return fake, None, heatmap

    def video(self, path: str | Path, frames: int = 16) -> Result:
        faces, used = [], 0
        for seconds, frame in sample_frames(path, frames):
            used += 1
            for face in self.detector(frame):
                faces.append(FaceResult(face, self.score(face.crop)[0], seconds))
        # Single frames are noisy, so a video is judged by the average over its faces.
        return Result(faces, used, float(np.mean([f.fake for f in faces])) if faces else None)


def grad_cam(model, images):
    """Where the last CNN layer pushed the score towards "fake". Returns (logit difference, map)."""
    import torch

    kept = {}
    hook = model.cnn.feature_extractor[7].register_forward_hook(lambda _m, _i, out: kept.update(maps=out))
    try:
        with torch.enable_grad():
            out = model(images)[0]
            difference = out[1] - out[0]
            (gradient,) = torch.autograd.grad(difference, kept["maps"])
    finally:
        hook.remove()
    cam = torch.relu((gradient.mean((2, 3), keepdim=True) * kept["maps"]).sum(1))[0]
    return difference.item(), (cam / cam.max().clamp_min(1e-6)).detach().numpy()
