"""Rank 30 candidates and select exactly 15 with TRAIN-only 5-fold CV."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.feature_selection import greedy_forward, score_features
from src.geometric_features_pool import FEATURE_POOL_NAMES
from src.utils import CLASS_NAMES


OUT = Path("outputs/p14")


def main() -> int:
    pool = pd.read_csv(OUT / "feature_pool_30.csv")
    if set(pool.split.astype(str)) != {"train", "val"}:
        raise RuntimeError("Pool leakage guard failed.")
    scaler = json.loads((OUT / "feature_pool_scaler_30.json").read_text(encoding="utf-8"))
    if scaler["fit_split"] != "train" or scaler["validation_used"] or scaler["test_used"] or scaler["p13_used"]:
        raise RuntimeError("Scaler leakage metadata failed.")
    train = pool[pool.split.eq("train")].reset_index(drop=True)
    raw = train[FEATURE_POOL_NAMES].to_numpy(np.float64)
    mean, std = np.asarray(scaler["mean"]), np.asarray(scaler["std"])
    x = (raw - mean) / (std + float(scaler["epsilon"]))
    labels = train.class_name.astype(str).to_numpy()
    scores, pairwise, y = score_features(x, labels, list(CLASS_NAMES), FEATURE_POOL_NAMES)

    univariate = scores[["feature", "anova", "mutual_info"]].copy()
    univariate["anova_rank"] = univariate.anova.rank(method="min", ascending=False).astype(int)
    univariate["mi_rank"] = univariate.mutual_info.rank(method="min", ascending=False).astype(int)
    univariate.rename(columns={"anova": "anova_f"}).to_csv(OUT / "univariate_feature_scores.csv", index=False, encoding="utf-8-sig")
    scores[["feature", "tree_importance"]].to_csv(OUT / "multivariate_feature_importance.csv", index=False, encoding="utf-8-sig")
    pairwise.to_csv(OUT / "pairwise_feature_separation.csv", index=False, encoding="utf-8-sig")

    corr = pd.read_csv(OUT / "feature_pool_correlation.csv", index_col=0).astype(float)
    partners = []
    for name in FEATURE_POOL_NAMES:
        hits = [other for other in FEATURE_POOL_NAMES if other != name and abs(corr.loc[name, other]) >= .95]
        partners.append(";".join(hits))
    ranking = scores.copy()
    ranking["source"] = ranking.feature.map(lambda value: "OLD" if value.startswith("old_") else "NEW")
    ranking["high_corr_partner"] = partners
    ranking = ranking.sort_values(["composite_score", "feature"], ascending=[False, True]).reset_index(drop=True)
    ranking.insert(0, "rank", np.arange(1, 31))
    ranking.to_csv(OUT / "feature_ranking_30.csv", index=False, encoding="utf-8-sig")
    top20 = ranking.head(20).feature.tolist()
    (OUT / "top20_candidates.json").write_text(json.dumps({"candidate_feature_names": top20,
        "candidate_pool_size": 20, "basis": "TRAIN-only composite score",
        "correlation_policy": "diagnostic; correlated candidates retained when potentially additive",
        "validation_used": False, "test_used": False, "p13_used": False}, indent=2) + "\n", encoding="utf-8")
    candidate_indices = [FEATURE_POOL_NAMES.index(name) for name in top20]
    selected, history = greedy_forward(x, y, candidate_indices, FEATURE_POOL_NAMES, list(CLASS_NAMES), 15)
    history.to_csv(OUT / "greedy_selection_history.csv", index=False, encoding="utf-8-sig")
    names = [FEATURE_POOL_NAMES[i] for i in selected]
    last = history.iloc[-1]
    payload = {"selected_feature_names": names, "selected_indices_in_pool30": selected,
               "old_feature_count": sum(n.startswith("old_") for n in names),
               "new_feature_count": sum(n.startswith("new_") for n in names),
               "selection_method": "equal-weight composite top20 + 5-fold TRAIN-only greedy LogisticRegression",
               "selection_score_formula": "0.70*macro_f1 + 0.20*priority_mean + 0.10*min_recall",
               "composite_weights": {"anova": .25, "mutual_info": .25, "tree_importance": .25, "priority_pair_score": .25},
               "cv_score": float(last.selection_score), "cv_macro_f1": float(last.cv_macro_f1),
               "cv_priority_mean": float(last.cv_priority_mean), "cv_min_recall": float(last.cv_min_recall),
               "test_used": False, "validation_used_for_selection": False, "p13_used_for_selection": False,
               "seed": 42}
    (OUT / "selected_features_15.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    report = ["P14 FEATURE SELECTION REPORT", "", "Candidates: 30 (15 OLD + 15 NEW)",
              "All statistics and every CV fold use TRAIN only.",
              "Composite weights: ANOVA=.25, MI=.25, ExtraTrees=.25, priority pairs=.25 (engineering choice).",
              "Priority pairs: C/Five, Point/V, B/Five, A/C.", "Correlation >= .95 is diagnostic, not blind deletion.",
              "", "TOP 20"] + [f"{i}. {n}" for i, n in enumerate(top20, 1)] + ["", "GREEDY STEPS"]
    report += [f"{int(r.step)}. {r.selected_feature}: macro={r.cv_macro_f1:.6f}, priority={r.cv_priority_mean:.6f}, min={r.cv_min_recall:.6f}, score={r.selection_score:.6f}" for r in history.itertuples()]
    report += ["", "FINAL SELECTED 15"] + [f"{i}. {n}" for i, n in enumerate(names, 1)]
    report += ["", f"OLD selected: {payload['old_feature_count']}", f"NEW selected: {payload['new_feature_count']}",
               f"CV Macro F1: {payload['cv_macro_f1']:.6f}", f"CV priority recall: {payload['cv_priority_mean']:.6f}",
               f"CV minimum recall: {payload['cv_min_recall']:.6f}", "Validation used for selection: NO", "Test used: NO", "P13 used: NO"]
    (OUT / "feature_selection_report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Selected exactly 15: OLD={payload['old_feature_count']} NEW={payload['new_feature_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
