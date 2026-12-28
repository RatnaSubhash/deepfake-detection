"""Random access to a packed split, plus the training augmentation."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from training.pack_data import source_of

cv2.setNumThreads(0)


def augment(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Things that happen to real uploads: mirroring, reframing, rescaling, recompression, blur."""
    if rng.random() < 0.5:
        image = image[:, ::-1]
    h, w = image.shape[:2]
    keep = rng.uniform(0.8, 1.0)
    ch, cw = int(h * keep), int(w * keep)
    y, x = rng.integers(0, h - ch + 1), rng.integers(0, w - cw + 1)
    image = np.ascontiguousarray(image[y : y + ch, x : x + cw])
    if rng.random() < 0.3:
        s = rng.uniform(0.35, 1.0)
        image = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    if rng.random() < 0.15:
        image = cv2.GaussianBlur(image, (0, 0), rng.uniform(0.3, 1.5))
    if rng.random() < 0.4:
        quality = int(rng.integers(40, 96))
        image = cv2.imdecode(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], cv2.IMREAD_COLOR)
    if rng.random() < 0.5:
        image = np.clip(image * rng.uniform(0.8, 1.2) + rng.uniform(-20, 20), 0, 255).astype(np.uint8)
    return image


def resize(image: np.ndarray, size: int) -> np.ndarray:
    shrinking = image.shape[0] > size
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR)


class PackedFaces:
    """Yields (uint8 RGB image [3, size, size], label); label 1 means fake."""

    def __init__(self, path: Path, size: int, train: bool = False, seed: int = 0):
        meta = np.load(Path(path).with_suffix(".npz"))
        self.labels, self.offsets, self.names = meta["labels"], meta["offsets"], meta["names"]
        self.blob = np.memmap(Path(path).with_suffix(".bin"), np.uint8, "r")
        self.size, self.train, self.seed, self.epoch = size, train, seed, 0

    @property
    def sources(self) -> np.ndarray:
        return np.array([source_of(n) for n in self.names])

    def __len__(self):
        return len(self.labels)

    def image(self, i: int) -> np.ndarray:
        return cv2.imdecode(self.blob[self.offsets[i] : self.offsets[i + 1]], cv2.IMREAD_COLOR)

    def __getitem__(self, i):
        image = self.image(i)
        if self.train:
            image = augment(image, np.random.default_rng((self.seed, self.epoch, i)))
        image = cv2.cvtColor(resize(image, self.size), cv2.COLOR_BGR2RGB)
        return torch.from_numpy(image).permute(2, 0, 1), int(self.labels[i])


class ThreadLoader:
    """Batches decoded by threads. OpenCV releases the GIL, so this keeps up with a DataLoader
    without the half minute that starting worker processes takes on Windows."""

    def __init__(self, data: PackedFaces, batch: int, shuffle: bool = False, drop_last: bool = False, threads: int = 10):
        self.data, self.batch, self.shuffle, self.drop_last, self.threads = data, batch, shuffle, drop_last, threads

    def __len__(self):
        n = len(self.data)
        return n // self.batch if self.drop_last else -(-n // self.batch)

    def load(self, indices):
        items = [self.data[i] for i in indices]
        images = torch.stack([image for image, _ in items])
        return images.pin_memory() if torch.cuda.is_available() else images, torch.tensor([y for _, y in items])

    def __iter__(self):
        order = np.arange(len(self.data))
        if self.shuffle:
            np.random.default_rng((self.data.seed, self.data.epoch)).shuffle(order)
        batches = (order[i * self.batch : (i + 1) * self.batch] for i in range(len(self)))
        with ThreadPoolExecutor(self.threads) as pool:
            waiting = deque()
            try:
                for indices in batches:
                    waiting.append(pool.submit(self.load, indices))
                    if len(waiting) >= 2 * self.threads:
                        yield waiting.popleft().result()
                while waiting:
                    yield waiting.popleft().result()
            finally:
                for job in waiting:
                    job.cancel()
