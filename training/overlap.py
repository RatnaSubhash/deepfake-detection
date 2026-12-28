"""Find real photos of the StyleGAN test set that are also in the training data.

Both take their real faces from FFHQ, framed differently. Every real face is cropped with the app's
own detector, shrunk to a small normalised grey thumbnail and compared with every training one.

    python -m training.overlap        # writes data/stylegan_overlap.npy (indices to leave out)
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from funet.faces import FaceDetector
from training.dataset import PackedFaces

SIDE = 24
# In pairs checked by eye, all were the same photo at 0.90, about half at 0.83 and one in six at 0.80.
# Cutting at 0.80 also drops photos that only look alike, which is the safe side to err on.
THRESHOLD = 0.80


def thumbnail(image: np.ndarray, detector: FaceDetector) -> np.ndarray:
    # A border lets the detector see faces that fill the whole frame.
    pad = image.shape[0] // 3
    framed = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(127, 127, 127))
    faces = detector(framed, min_score=0.3)
    if faces:
        x0, y0, x1, y1 = max(faces, key=lambda f: f.score).box
        image = framed[y0:y1, x0:x1]
    small = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    small = small.astype(np.float32).ravel()
    small -= small.mean()
    return small / (np.linalg.norm(small) + 1e-6)


def thumbnails(data: PackedFaces, indices, threads: int = 5) -> torch.Tensor:
    def work(part):  # one detector per thread: cv2.dnn networks are not thread-safe
        detector = FaceDetector()
        return [thumbnail(data.image(i), detector) for i in part]

    with ThreadPoolExecutor(threads) as pool:
        parts = list(pool.map(work, np.array_split(indices, threads)))
    return torch.tensor(np.array([t for part in parts for t in part]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data"))
    args = ap.parse_args()
    train, gan = PackedFaces(args.data / "train", 224), PackedFaces(args.data / "stylegan", 224)
    seen = np.flatnonzero((train.labels == 0) & (train.sources == "DF40_FF_EFS"))  # the FFHQ part
    candidates = np.flatnonzero(gan.labels == 0)
    a, b = thumbnails(gan, candidates), thumbnails(train, seen)
    best, where = (a @ b.T).max(1)
    np.savez(args.data / "stylegan_nearest.npz", candidates=candidates, best=best, where=seen[where])
    overlap = candidates[(best > THRESHOLD).numpy()]
    np.save(args.data / "stylegan_overlap.npy", overlap)
    print(f"{len(overlap)} of {len(candidates)} real StyleGAN-set photos match or resemble a training photo")


if __name__ == "__main__":
    main()
