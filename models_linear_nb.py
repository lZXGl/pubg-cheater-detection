"""Studied linear and Naive Bayes classifier builders + GridSearchCV parameter grids."""

from __future__ import annotations

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE
from src.features import CATEGORICAL_FEATURES, FULL_NUMERIC_FEATURES, build_preprocessor


def get_linear_and_nb_specs() -> list[dict]:
    """Return LogisticRegression (+SMOTE), GaussianNB, and BernoulliNB pipelines & CV grids."""
    return [
        {
            "name": "LogisticRegression",
            "category": "studied",
            "pipeline": ImbPipeline([
                ("preprocessor", build_preprocessor(FULL_NUMERIC_FEATURES, CATEGORICAL_FEATURES, scale_numeric=True)),
                ("smote", SMOTE(sampling_strategy=0.10, random_state=RANDOM_STATE)),
                ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]),
            "param_grid": {"clf__C": [0.1, 1.0, 10.0]},
        },
        {
            "name": "GaussianNB",
            "category": "studied",
            "pipeline": Pipeline([
                ("preprocessor", build_preprocessor(FULL_NUMERIC_FEATURES, CATEGORICAL_FEATURES, scale_numeric=True)),
                ("clf", GaussianNB()),
            ]),
            "param_grid": {"clf__var_smoothing": np.logspace(0, -9, 10).tolist()},
        },
        {
            "name": "BernoulliNB",
            "category": "studied",
            "pipeline": Pipeline([
                ("preprocessor", build_preprocessor(FULL_NUMERIC_FEATURES, CATEGORICAL_FEATURES, scale_numeric=True)),
                ("clf", BernoulliNB()),
            ]),
            "param_grid": {"clf__alpha": [0.01, 0.1, 1.0, 10.0]},
        },
    ]
