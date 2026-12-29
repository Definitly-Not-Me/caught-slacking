import json
from pathlib import Path
from typing import Any

import numpy as np

SEED = 3


def label(video: dict, seconds: int) -> np.ndarray:
    y = np.zeros(seconds, dtype=int)
    for start, end in video["segments"]:
        y[int(start) : int(np.ceil(end))] = 1

    return y


def load_train(
    skip: set[str] | None = set(),
    embeddings_path: str | Path = Path("train/embeddings.npz"),
    vidinfo_path: str | Path = Path("train/train.json"),
) -> tuple[list[dict[str, Any]], list[np.ndarray], list[int]]:
    embeddings = np.load(embeddings_path)
    videos_dataset = json.loads(Path(vidinfo_path).read_text())

    videos, xs, ys = [], [], []
    for vid in videos_dataset:
        x = embeddings[vid["id"]]

        if vid["id"] in skip or len(x) < 3:
            continue
        xs.append(x.astype(np.float32))
        ys.append(label(vid, len(x)))
        videos.append(vid)

    return videos, xs, ys


def shrink(
    x: np.ndarray, y: np.ndarray, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    unfocused = np.flatnonzero(y == 1)
    focused = rng.choice(
        np.flatnonzero(y == 0),
        size=(
            3
            * len(
                unfocused,
            )
        ),
        replace=False,
    )
    keep = np.concat([unfocused, focused])

    return x[keep], y[keep]
