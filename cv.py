import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, GridSearchCV

from data import load_train, shrink
from predict import streches
from scoring import f1

videos, xs, ys, _ = load_train()
people = np.array([v["person"] for v in videos])


def out_of_fold_chances(num_split: int = 5) -> list[float]:
    chances = [None for _ in range(len(videos))]

    for train, valid in GroupKFold(num_split).split(
        np.arange(len(videos)), groups=people
    ):
        x, y = np.concat([xs[i] for i in train]), np.concat([ys[i] for i in train])

        groups_train = np.repeat([people[i] for i in train], [len(xs[i]) for i in train])
        print("Group train", groups_train)
        model = GridSearchCV(
            LogisticRegression(max_iter=300),
            param_grid={"C": np.logspace(-4, 4, 10)},
            cv=GroupKFold(num_split - 1),
            scoring="f1",
        ).fit(x, y, groups=groups_train).best_estimator_


        for i in valid:
            chances[i] = model.predict_proba(xs[i])[:, 1]

    return chances


def score(chances: np.ndarray, which: None | np.ndarray | list[int] = None, **settings):
    selected = range(len(videos)) if which is None else which
    actual = [videos[i]["segments"] for i in selected]
    predicted = [streches(chances[i], **settings) for i in selected]

    return f1(actual, predicted, [videos[i]["duration"] for i in selected])


if __name__ == "__main__":
    chances = out_of_fold_chances()
    print("default", round(score(chances), 3))

    half = set(sorted(set(people))[::2])  # every second person
    tune = [i for i, p in enumerate(people) if p in half]
    check = [i for i, p in enumerate(people) if p not in half]

    grid = [(t, m, w)
        for t in np.arange(0.2, 0.8, 0.02)
        for m in (1, 2, 3, 5, 8, 12)
        for w in range(1, 7)]
    best = max(
        grid, key=lambda g: score(chances, tune, threshold=g[0], min_seconds=g[1], width=g[2])
    )
    print(
        "best",
        best,
        round(score(chances, tune, threshold=best[0], min_seconds=best[1], width=best[2]), 3),
    )
    print(
        "same settings, other people",
        round(score(chances, check, threshold=best[0], min_seconds=best[1], width=best[2]), 3),
    )
    print("default settings, other people", round(score(chances, check), 3))
