"""Train one FuNet variant.

    python -m training.train --fusion add --seed 0

The epoch with the best validation AUC is kept, and an interrupted run continues from its last
finished epoch when the same command is given again. The test splits are never read here.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torchvision.models import ResNet18_Weights

from funet.model import FUSIONS, FuNet
from training.dataset import PackedFaces, ThreadLoader

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def to_input(batch, device, mean=MEAN, std=STD):
    x = batch.to(device, non_blocking=True).float().div_(255)
    m, s = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in (mean, std))
    return (x - m) / s


@torch.inference_mode()
def predict_logits(model, loader, device, mean=MEAN, std=STD):
    """Returns the fake-minus-real logit for every image, and the labels."""
    model.eval()
    out, labels = [], []
    for images, y in loader:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(to_input(images, device, mean, std))
        out.append((logits[:, 1] - logits[:, 0]).float().cpu())
        labels.append(y)
    return torch.cat(out).numpy(), torch.cat(labels).numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--fusion", choices=FUSIONS, default="add")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=0, help="stop each epoch early (for quick checks)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    train_set = PackedFaces(args.data / "train", args.size, train=True, seed=args.seed)
    val_set = PackedFaces(args.data / "val", args.size)
    val_loader = ThreadLoader(val_set, 256, threads=args.threads)

    model = FuNet(args.fusion, args.dropout, ResNet18_Weights.IMAGENET1K_V1).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    steps = args.max_steps or len(train_set) // args.batch
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, args.lr, total_steps=steps * args.epochs, pct_start=0.1)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    run = args.runs / f"{args.fusion}-s{args.seed}"
    run.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    history, best, last = [], -1.0, run / "last.pt"
    if last.exists():
        saved = torch.load(last, map_location=device, weights_only=True)
        if saved["config"] != config:
            raise SystemExit(f"{last} was made with other settings. Use another --runs folder.")
        for part, name in ((model, "model"), (optimiser, "optimiser"), (schedule, "schedule"), (scaler, "scaler")):
            part.load_state_dict(saved[name])
        history = saved["history"]
        best = max(row["val_auc"] for row in history)
    for epoch in range(len(history), args.epochs):
        train_set.epoch = epoch
        loader = ThreadLoader(train_set, args.batch, shuffle=True, drop_last=True, threads=args.threads)
        model.train()
        start, total, done = time.time(), 0.0, 0
        for images, y in loader:
            if done == steps:
                break
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = F.cross_entropy(model(to_input(images, device)), y.to(device), label_smoothing=0.05)
            optimiser.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimiser)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimiser)
            scaler.update()
            schedule.step()
            total += loss.detach()
            done += 1
        logits, labels = predict_logits(model, val_loader, device)
        row = {
            "epoch": epoch + 1,
            "loss": round(float(total) / done, 4),
            "val_auc": round(float(roc_auc_score(labels, logits)), 5),
            "val_acc": round(float(((logits > 0) == labels).mean()), 5),
            "seconds": round(time.time() - start, 1),
        }
        history.append(row)
        print(args.fusion, args.seed, row, flush=True)
        if row["val_auc"] > best:
            best = row["val_auc"]
            torch.save({"state": model.state_dict(), "config": config, "epoch": epoch + 1}, run / "best.pt")
        torch.save(
            {
                "model": model.state_dict(), "optimiser": optimiser.state_dict(), "schedule": schedule.state_dict(),
                "scaler": scaler.state_dict(), "history": history, "config": config,
            },
            last,
        )
        (run / "history.json").write_text(json.dumps({"config": config, "history": history}, indent=1))


if __name__ == "__main__":
    main()
