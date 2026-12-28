"""Calibrate on validation, then score the test splits and write results/<name>.json.

    python -m training.evaluate --run runs/add-s0 --export models/funet.safetensors
    python -m training.evaluate --original funet_a_full.pth       # the model this project started from
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from funet import checkpoint
from funet.model import FuNet
from funet.predictor import UNSURE
from training.dataset import PackedFaces, ThreadLoader
from training.train import MEAN, STD, predict_logits


def calibration_error(p, y, bins=15):
    """Expected calibration error: average gap between the stated probability and the share of fakes."""
    which = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[which == b].mean() - y[which == b].mean()) * (which == b).mean() for b in np.unique(which)))


def interval(y, p, metric, rounds=300, seed=0):
    rng, values = np.random.default_rng(seed), []
    for _ in range(rounds):
        i = rng.integers(0, len(y), len(y))
        values.append(metric(y[i], p[i]))
    return [round(float(v), 4) for v in np.percentile(values, [2.5, 97.5])]


def summary(y, p):
    fake = p > 0.5
    sure = (p <= UNSURE[0]) | (p >= UNSURE[1])
    return {
        "images": len(y),
        "auc": round(float(roc_auc_score(y, p)), 4),
        "auc_95": interval(y, p, roc_auc_score),
        "accuracy": round(float((fake == y).mean()), 4),
        "fakes_caught": round(float(fake[y == 1].mean()), 4),
        "reals_flagged": round(float(fake[y == 0].mean()), 4),
        "calibration_error": round(calibration_error(p, y), 4),
        "answered": round(float(sure.mean()), 4),
        "accuracy_when_answered": round(float((fake == y)[sure].mean()), 4) if sure.any() else None,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--run", type=Path)
    group.add_argument("--original", type=Path)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--export", type=Path)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.run:
        saved = torch.load(args.run / "best.pt", map_location="cpu", weights_only=True)
        name, fusion, size, mean, std = args.run.name, saved["config"]["fusion"], saved["config"]["size"], MEAN, STD
        state = saved["state"]
        settings_used = {k: v for k, v in saved["config"].items() if k not in ("data", "runs", "threads", "max_steps")}
        extra = {"config": settings_used, "best_epoch": saved["epoch"]}
    else:  # it was used with 64x64 crops and no mean/std normalisation
        name, fusion, size, mean, std = "original", "add", 64, (0.0,) * 3, (1.0,) * 3
        state, extra = torch.load(args.original, map_location="cpu", weights_only=True), {}
    model = FuNet(fusion)
    model.load_state_dict(state)
    model.to(device)

    def logits(split):
        data = PackedFaces(args.data / split, size)
        return *predict_logits(model, ThreadLoader(data, 256), device, mean, std), data

    val_logits, val_y, _ = logits("val")
    if args.run:
        fit = LogisticRegression(C=1e6).fit(val_logits[:, None], val_y)
        scale, bias = float(fit.coef_[0, 0]), float(fit.intercept_[0])
    else:
        scale, bias = 1.0, 0.0  # as it was shipped
    settings = checkpoint.Settings(fusion, size, mean, std, scale, bias)

    test_logits, y, data = logits("test")
    p = settings.probability(test_logits)
    report = {"name": name, **extra, "scale": scale, "bias": bias, "val_auc": round(float(roc_auc_score(val_y, val_logits)), 4)}
    report["test"] = summary(y, p)
    report["test_by_source"] = {s: summary(y[data.sources == s], p[data.sources == s]) for s in np.unique(data.sources)}

    gan_logits, gan_y, _ = logits("stylegan")
    keep = np.ones(len(gan_y), bool)
    keep[np.load(args.data / "stylegan_overlap.npy")] = False
    report["stylegan_unseen"] = summary(gan_y[keep], settings.probability(gan_logits[keep]))

    args.out.mkdir(exist_ok=True)
    (args.out / f"{name}.json").write_text(json.dumps(report, indent=1) + "\n", newline="\n")
    print(json.dumps({k: report[k] for k in ("name", "val_auc", "test", "stylegan_unseen")}, indent=1))
    if args.export:
        checkpoint.save(args.export, {k: v.cpu().numpy() for k, v in state.items()}, settings)
        print(f"{args.export}: {args.export.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
