"""Score the unseen StyleGAN portraits exactly as the app does: detect the face, crop it, score it.

    python -m training.evaluate_app      # writes results/app_stylegan.json
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from funet.predictor import Predictor
from training.dataset import PackedFaces
from training.evaluate import summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--per-class", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    data = PackedFaces(args.data / "stylegan", 224)
    keep = np.setdiff1d(np.arange(len(data)), np.load(args.data / "stylegan_overlap.npy"))
    rng = np.random.default_rng(0)
    chosen = np.concatenate([rng.choice(keep[data.labels[keep] == y], args.per_class, replace=False) for y in (0, 1)])

    def work(part):  # one predictor per thread: cv2.dnn networks are not thread-safe
        predictor = Predictor()
        return [predictor.image(data.image(i), explain=False).fake for i in part]

    with ThreadPoolExecutor(args.threads) as pool:
        scores = [s for part in pool.map(work, np.array_split(chosen, args.threads)) for s in part]
    found = np.array([s is not None for s in scores])
    p = np.array([s for s in scores if s is not None])
    report = {"sampled": len(chosen), "no_face_found": int((~found).sum()), **summary(data.labels[chosen][found], p)}
    Path("results/app_stylegan.json").write_text(json.dumps(report, indent=1) + "\n", newline="\n")
    print(report)


if __name__ == "__main__":
    main()
