"""Fit movie classifiers with training-only feature and label transformations."""

from collections import Counter

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL, INFLATION_NUMERIC, MOVIE_NUMERIC, TARGET, genre_lists, primary_genres

FEATURES = (*CATEGORICAL, *MOVIE_NUMERIC, *INFLATION_NUMERIC)


def train_and_evaluate(
    movies: pd.DataFrame,
    *,
    model: str,
    seed: int,
    test_size: float,
    neighbors: int,
    max_depth: int | None,
) -> tuple[Pipeline, dict]:
    """Reduce multi-tag labels and evaluate the chosen model on separate movie rows."""
    train, test = train_test_split(movies, test_size=test_size, random_state=seed)
    tags = genre_lists(train[TARGET])
    counts = Counter(tag for labels in tags for tag in labels)
    y_train = primary_genres(tags, counts)
    y_test = primary_genres(genre_lists(test[TARGET]), counts)
    if len(set(y_train)) < 2:
        raise ValueError("The training split must contain at least two primary genres")
    if model == "knn":
        if not 1 <= neighbors <= len(train):
            raise ValueError("Choose a neighbor count between one and the training row count")
        classifier = KNeighborsClassifier(n_neighbors=neighbors)
    elif model == "random-forest":
        classifier = RandomForestClassifier(max_depth=max_depth, random_state=seed)
    else:
        raise ValueError(f"Unknown classifier: {model}")
    features = ColumnTransformer([
        ("categories", OneHotEncoder(handle_unknown="ignore"), list(CATEGORICAL)),
        ("numeric", StandardScaler(), [*MOVIE_NUMERIC, *INFLATION_NUMERIC]),
    ])
    x_train, x_test = train.loc[:, list(FEATURES)], test.loc[:, list(FEATURES)]
    pipeline = Pipeline([("features", features), ("classifier", classifier)]).fit(x_train, y_train)
    predictions = pipeline.predict(x_test)
    baseline = DummyClassifier(strategy="most_frequent").fit(x_train, y_train)
    return pipeline, {
        "model": model,
        "seed": seed,
        "train_rows": len(train),
        "test_rows": len(test),
        "accuracy": accuracy_score(y_test, predictions),
        "macro_f1": f1_score(y_test, predictions, average="macro", zero_division=0),
        "majority_baseline_accuracy": accuracy_score(y_test, baseline.predict(x_test)),
    }
