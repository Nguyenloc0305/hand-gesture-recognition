"""TRAIN-only diagnostics and deterministic greedy selection used by P14."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict


SEED = 42
PRIORITY_NAMES = ("C", "Five", "Point", "V")
PRIORITY_PAIRS = (("C", "Five"), ("Point", "V"), ("B", "Five"), ("A", "C"))


def normalize(values: np.ndarray) -> np.ndarray:
    values = np.nan_to_num(np.asarray(values, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    span = values.max() - values.min()
    return np.zeros_like(values) if span <= 1e-12 else (values - values.min()) / span


def pairwise_separation(x: np.ndarray, labels: np.ndarray, classes: list[str],
                        feature_names: list[str]) -> pd.DataFrame:
    rows = []
    for first, second in combinations(classes, 2):
        a, b = x[labels == first], x[labels == second]
        score = (a.mean(0) - b.mean(0)) ** 2 / (a.var(0) + b.var(0) + 1e-6)
        for name, value in zip(feature_names, score):
            rows.append({"class_pair": f"{first}_vs_{second}", "feature": name,
                         "separation_score": float(value),
                         "priority_pair": (first, second) in PRIORITY_PAIRS})
    return pd.DataFrame(rows)


def score_features(x: np.ndarray, labels: np.ndarray, classes: list[str],
                   feature_names: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    y = np.asarray([classes.index(label) for label in labels], dtype=np.int64)
    anova, _ = f_classif(x, y)
    mi = mutual_info_classif(x, y, random_state=SEED)
    tree = ExtraTreesClassifier(n_estimators=300, class_weight="balanced", random_state=SEED,
                                n_jobs=-1, min_samples_leaf=2).fit(x, y).feature_importances_
    pairs = pairwise_separation(x, labels, classes, feature_names)
    priority = pairs[pairs.priority_pair].groupby("feature").separation_score.mean().reindex(feature_names).to_numpy()
    components = [normalize(anova), normalize(mi), normalize(tree), normalize(priority)]
    composite = sum(components) / 4.0
    frame = pd.DataFrame({"feature": feature_names, "anova": anova, "mutual_info": mi,
                          "tree_importance": tree, "priority_pair_score": priority,
                          "anova_score_norm": components[0], "mi_score_norm": components[1],
                          "tree_importance_norm": components[2],
                          "pairwise_priority_score_norm": components[3],
                          "composite_score": composite})
    return frame, pairs, y


def cv_subset_metrics(x: np.ndarray, y: np.ndarray, indices: list[int],
                      classes: list[str]) -> dict[str, float]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    classifier = LogisticRegression(max_iter=1200, class_weight="balanced", solver="lbfgs")
    predicted = cross_val_predict(classifier, x[:, indices], y, cv=cv, method="predict", n_jobs=-1)
    recalls = recall_score(y, predicted, labels=np.arange(len(classes)), average=None, zero_division=0)
    macro = float(f1_score(y, predicted, labels=np.arange(len(classes)), average="macro", zero_division=0))
    priority = float(np.mean([recalls[classes.index(name)] for name in PRIORITY_NAMES]))
    minimum = float(recalls.min())
    return {"cv_macro_f1": macro, "cv_priority_mean": priority, "cv_min_recall": minimum,
            "selection_score": .70 * macro + .20 * priority + .10 * minimum}


def greedy_forward(x: np.ndarray, y: np.ndarray, candidate_indices: list[int],
                   feature_names: list[str], classes: list[str], target: int = 15
                   ) -> tuple[list[int], pd.DataFrame]:
    selected, rows = [], []
    for step in range(1, target + 1):
        trials = []
        for candidate in candidate_indices:
            if candidate in selected:
                continue
            metrics = cv_subset_metrics(x, y, selected + [candidate], classes)
            trials.append((metrics["selection_score"], metrics["cv_macro_f1"],
                           metrics["cv_priority_mean"], metrics["cv_min_recall"],
                           -candidate, candidate, metrics))
        winner = max(trials)
        chosen, metrics = winner[-2], winner[-1]
        selected.append(chosen)
        rows.append({"step": step, "selected_feature": feature_names[chosen], **metrics})
        print(f"Greedy {step:02d}/15: {feature_names[chosen]} score={metrics['selection_score']:.6f}", flush=True)
    return selected, pd.DataFrame(rows)
