import csv

import numpy as np
from sklearn.linear_model import LogisticRegression

from data import load_train, shrink

THRESOLD = 0.4
MIN_SECONDS = 3


def streches(chance: list[float]) -> list[tuple[int, int]]:
    found, start = [], None

    for i, p in enumerate(list(chance) + [0]):
        if p >= THRESOLD and start is None:
            start = i
        if p < THRESOLD and start is not None:
            if i - start >= MIN_SECONDS:
                found.append((start, i))

            start = None
    return found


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
