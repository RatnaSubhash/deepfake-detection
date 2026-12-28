"""Print the README's results tables from results/*.json, so that no number is typed by hand.

    python -m training.summarise
"""
import json
import sys
from pathlib import Path

import numpy as np

NAMES = {"add": "FuNet-A (CNN + graph)", "cnn": "CNN branch only", "gnn": "Graph branch only"}
SOURCES = {
    "DF40_FF_EFS": "Whole face generated (GANs, diffusion)",
    "DF40_CDF_FS": "Face swaps, Celeb-DF videos",
    "DF40_FF_FS": "Face swaps, FaceForensics++ videos",
    "OpenFake": "Recent image generators (OpenFake)",
}


def percent(x):
    return f"{100 * x:.1f}%"


def spread(values, form="{:.4f}"):
    text = form.format(np.mean(values))
    return text if len(values) == 1 else f"{text} ± {form.format(np.std(values, ddof=1))}"


def main(folder=Path("results"), shipped="add-s2"):
    sys.stdout.reconfigure(encoding="utf-8")
    reports = {p.stem: json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))}
    print("| Model | Runs | Validation AUC | Test AUC | Test accuracy | Unseen StyleGAN AUC |\n|---|---|---|---|---|---|")
    groups = {"original": [reports["original"]]}
    for key in NAMES:
        groups[key] = [r for name, r in reports.items() if name.startswith(f"{key}-s")]
    for key, runs in groups.items():
        if runs:
            cells = [
                NAMES.get(key, "Original weights"), str(len(runs)),
                spread([r["val_auc"] for r in runs]), spread([r["test"]["auc"] for r in runs]),
                spread([100 * r["test"]["accuracy"] for r in runs], "{:.1f}") + "%",
                spread([r["stylegan_unseen"]["auc"] for r in runs]),
            ]
            print("| " + " | ".join(cells) + " |")

    ours = reports[shipped]
    print("\n| Test images | Images | AUC | Fakes caught | Real photos flagged |\n|---|---|---|---|---|")
    rows = [("**All**", ours["test"])] + [(SOURCES[s], r) for s, r in ours["test_by_source"].items()]
    rows.append(("StyleGAN, never trained on, cropped by the app", reports["app_stylegan"]))
    for name, r in rows:
        print(f"| {name} | {r['images']:,} | {r['auc']:.3f} | {percent(r['fakes_caught'])} | {percent(r['reals_flagged'])} |")


if __name__ == "__main__":
    main()
