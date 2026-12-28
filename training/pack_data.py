"""Download the labelled face sets and pack each split into one flat file of JPEG bytes.

    python -m training.pack_data                 # about 2.9 GB of downloads

Training, validation and test come from ThinothW/Deepfake-Identity-Isolated-Dataset-PreP, whose
splits share no person. The StyleGAN set is never trained on: it is the unseen-generator test.
Real photos in it that also appear in the training data (both use FFHQ) are removed later, by
training.overlap.
"""
import argparse
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HUB = "https://huggingface.co/datasets"
MAIN = f"{HUB}/ThinothW/Deepfake-Identity-Isolated-Dataset-PreP/resolve/main/data"
GAN = f"{HUB}/TheKernel01/140k-Real-and-Fake-Faces/resolve/main/data"
# split: (parquet files, label value that means "fake" in that dataset)
SPLITS = {
    "train": ([f"{MAIN}/train-0000{i}-of-00004.parquet" for i in range(4)], 0),
    "val": ([f"{MAIN}/validation-00000-of-00001.parquet"], 0),
    "test": ([f"{MAIN}/test-00000-of-00001.parquet"], 0),
    "stylegan": ([f"{GAN}/test-0000{i}-of-00002.parquet" for i in range(2)], 1),
}


def download(url: str, file: Path, tries: int = 30):
    """curl's own --retry gives up when a transfer breaks half way, so resume in a loop."""
    part = file.with_suffix(".part")
    for _ in range(tries):
        command = ["curl", "-fsSL", "--speed-limit", "1000", "--speed-time", "30", "-C", "-", "-o", str(part), url]
        if subprocess.run(command).returncode == 0:
            part.replace(file)
            return
        time.sleep(3)
    raise RuntimeError(f"could not download {url}")


def source_of(name: str) -> str:
    """'DF40_FF_FS_6082b7d8_simswap_...' -> 'DF40_FF_FS'."""
    return re.sub(r"_[0-9a-f]{8}_.*", "", name)


def pack(files, fake_value, out: Path):
    labels, offsets, names = [], [0], []
    with open(out.with_suffix(".bin"), "wb") as blob:
        for file in files:
            for batch in pq.ParquetFile(file).iter_batches(1000, columns=["image", "label"]):
                image = batch.column("image")
                for data in image.field("bytes"):
                    offsets.append(offsets[-1] + blob.write(data.as_buffer()))
                names += [p.as_py() for p in image.field("path")]
                labels.append((batch.column("label").to_numpy() == fake_value).astype(np.int64))
    np.savez(out.with_suffix(".npz"), labels=np.concatenate(labels), offsets=np.array(offsets), names=np.array(names))
    print(out.stem, len(names), "images")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--splits", nargs="+", default=list(SPLITS), choices=list(SPLITS))
    args = ap.parse_args()
    raw = args.data / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        urls, fake_value = SPLITS[split]
        files = [raw / f"{split}-{i}.parquet" for i in range(len(urls))]
        for url, file in zip(urls, files):
            if not file.exists():
                download(url, file)
        pack(files, fake_value, args.data / split)


if __name__ == "__main__":
    main()
