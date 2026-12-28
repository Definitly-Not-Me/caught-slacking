import csv

import numpy as np
from scipy.ndimage import uniform_filter1d
from sklearn.linear_model import LogisticRegression

from data import load_train, shrink


def streches(
    chance: list[float] | np.ndarray,
    threshold: float = 0.4,
    width: int = 3,
    min_seconds: int = 5,
    gap_size: int = 0,
) -> list[tuple[int, int]] | np.ndarray:
    chance = uniform_filter1d(chance, size=width, mode="nearest")
    found, start = [], None

    for i, p in enumerate(list(chance) + [0]):
        if p >= threshold and start is None:
            start = i
        if p < threshold and start is not None:
            if i - start >= min_seconds:
                found.append((start, i))

            start = None

    merged = []

    for start, end in found:
        if merged and start - merged[-1][1] >= gap_size:
            merged[-1][1] = end
        else:
            merged.append([start, end])

    return [(start, end) for start, end in merged if end - start >= min_seconds]


if __name__ == "__main__":
    test = np.load("test/embeddings.npz")
    videos = list(csv.DictReader(open("test/videos.csv")))
    _, xs, ys = load_train(skip={row["id"] for row in videos})
    x, y = shrink(np.concat(xs), np.concat(ys))
    model = LogisticRegression(max_iter=300).fit(x, y)

    with open("predictions.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["id", "start", "end"])
        for row in videos:
            seconds = test[row["id"]].astype(np.float32)
            if len(seconds):
                for start, end in streches(model.predict_proba(seconds)[:, -1]):
                    out.writerow([row["id"], start, min(end, float(row["duration"]))])
