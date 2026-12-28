"""Web app: python server.py, then open http://127.0.0.1:8000

Uploads are analysed on this machine and deleted straight afterwards.
"""
import base64
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles

from funet.faces import UnreadableMedia, decode_image
from funet.numpy_runner import NEIGHBOURS, PATCH
from funet.predictor import UNSURE, FaceResult, Predictor, Result

ROOT = Path(__file__).resolve().parent
MAX_BYTES = 100 * 1024 * 1024
VIDEO_TYPES = {".mp4", ".mov", ".avi", ".webm", ".mkv"}
PREVIEW = 224

predictor: Predictor | None = None
busy = threading.Lock()  # the OpenCV detector is not thread-safe


@asynccontextmanager
async def lifespan(_app):
    global predictor
    predictor = Predictor()
    yield


app = FastAPI(title="Deepfake detection", lifespan=lifespan)


def jpeg(image: np.ndarray) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", image)[1]).decode()


def graph_edges(crop: np.ndarray, size: int) -> list[list[int]]:
    """The neighbour graph the network builds for this face, as pairs of patch numbers."""
    from funet.checkpoint import to_input

    x = to_input(crop, predictor.settings)
    side = size // PATCH
    patches = x.reshape(3, side, PATCH, side, PATCH).transpose(1, 3, 0, 2, 4).reshape(side * side, -1)
    unit = patches / np.maximum(np.linalg.norm(patches, axis=1, keepdims=True), 1e-12)
    similarity = unit @ unit.T
    np.fill_diagonal(similarity, -np.inf)
    nearest = np.argsort(-similarity, 1, kind="stable")[:, :NEIGHBOURS]
    return [[i, int(j)] for i, row in enumerate(nearest) for j in row]


def describe(item: FaceResult, with_graph: bool) -> dict:
    preview = cv2.resize(item.face.crop, (PREVIEW, PREVIEW))
    out = {"fake": round(item.fake, 4), "detector": round(item.face.score, 3), "image": jpeg(preview)}
    if item.seconds is not None:
        out["seconds"] = round(item.seconds, 2)
    if item.heatmap is not None:
        heat = cv2.resize(item.heatmap.astype(np.float32), (PREVIEW, PREVIEW), interpolation=cv2.INTER_CUBIC)
        coloured = cv2.applyColorMap((np.clip(heat, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        out["heatmap"] = jpeg(cv2.addWeighted(preview, 0.5, coloured, 0.5, 0))
    if with_graph and predictor.settings.fusion != "cnn":
        out["graph"] = {"side": predictor.settings.size // PATCH, "edges": graph_edges(item.face.crop, predictor.settings.size)}
    return out


@app.get("/api/info")
def info():
    s = predictor.settings
    return {"engine": predictor.engine, "fusion": s.fusion, "size": s.size, "unsure": UNSURE, "max_mb": MAX_BYTES >> 20}


@app.post("/api/detect")
def detect(file: UploadFile):
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"The file is larger than {MAX_BYTES >> 20} MB.")
    is_video = Path(file.filename or "").suffix.lower() in VIDEO_TYPES or (file.content_type or "").startswith("video/")
    try:
        with busy:
            result = analyse_video(data, file.filename) if is_video else predictor.image(decode_image(data))
    except UnreadableMedia as error:
        raise HTTPException(422, str(error)) from None
    return {
        "filename": file.filename,
        "kind": "video" if is_video else "image",
        "verdict": result.verdict,
        "fake": None if result.fake is None else round(result.fake, 4),
        "frames": result.frames,
        "faces": [describe(f, not is_video) for f in result.faces],
    }


def analyse_video(data: bytes, name: str | None) -> Result:
    # OpenCV reads videos from disk only
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"upload{Path(name or '').suffix.lower()}"
        path.write_bytes(data)
        return predictor.video(path)


app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
