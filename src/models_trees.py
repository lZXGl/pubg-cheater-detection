"""Studied Decision Tree (Entropy & CART/Gini + ccp_alpha post-pruning) builders."""

from __future__ import annotations

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import RANDOM_STATE
from src.features import CATEGORICAL_FEATURES, FULL_NUMERIC_FEATURES, build_preprocessor


def get_decision_tree_specs() -> list[dict]:
    """Return DecisionTree (Entropy) and DecisionTree (CART/Gini + SMOTE + ccp_alpha) pipelines & grids."""
    return [
        {
            "name": "DecisionTree (Entropy)",
            "category": "studied",
            "pipeline": Pipeline([
                ("preprocessor", build_preprocessor(FULL_NUMERIC_FEATURES, CATEGORICAL_FEATURES, scale_numeric=False)),
                ("clf", DecisionTreeClassifier(criterion="entropy", class_weight="balanced", random_state=RANDOM_STATE)),
            ]),
            "param_grid": {
                "clf__max_depth": [8, 14, 20],
                "clf__min_samples_leaf": [1, 5],
            },
        },
        {
            "name": "DecisionTree (CART / Gini)",
            "category": "studied",
            "pipeline": ImbPipeline([
                ("preprocessor", build_preprocessor(FULL_NUMERIC_FEATURES, CATEGORICAL_FEATURES, scale_numeric=False)),
                ("smote", SMOTE(sampling_strategy=0.10, random_state=RANDOM_STATE)),
                ("clf", DecisionTreeClassifier(criterion="gini", random_state=RANDOM_STATE)),
            ]),
            "param_grid": {
                "clf__max_depth": [12, 20],
                "clf__ccp_alpha": [0.0, 1e-4, 1e-3],
            },
        },
    ]
