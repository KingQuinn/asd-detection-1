import json
import os

import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

from train import (AQ_ITEMS, CLEANED_PATH, FEATURES, HEADLINE, REPORT_DIR, SEED, THRESHOLD, TODDLER_MAX_AGE,
                   base_searches, best_model, make_stack, metrics_for, plt, save_fig)

SPLIT_SEEDS = [10, 11, 12]
FOLDS = 5
MODELS = ["SVM", "k-NN", "Decision Tree", "XGBoost Stacking"]


def folds(X, y, k, seed):
    return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(X, y))


def evaluate_split(X, y, meta_params, seed, train_idx, test_idx):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    searches = base_searches(folds(X_train, y_train, 3, 7))
    models = {name: best_model(search.fit(X_train, y_train)) for name, search in searches.items()}
    models["XGBoost Stacking"] = make_stack(models, meta_params, folds(X_train, y_train, 5, SEED))
    rows = []
    for name, model in models.items():
        proba = model.fit(X_train, y_train).predict_proba(X_test)[:, 1]
        m = metrics_for(y_test, proba)
        (tn, fp), (fn, tp) = m.pop("confusion_matrix")
        rows.append({"model": name, "seed": seed, **m, "missed": fn, "false_alarms": fp})
    people = pd.DataFrame({"score": X.iloc[test_idx][AQ_ITEMS].sum(axis=1), "age": X.iloc[test_idx]["Age"],
                           "asd": y_test, "flagged": proba >= THRESHOLD})
    return rows, people


def summarise(rows):
    df = pd.DataFrame(rows)
    means = df.groupby("model")[HEADLINE].mean().loc[MODELS]
    counts = df.groupby(["model", "seed"])[["missed", "false_alarms"]].sum().groupby("model").mean().loc[MODELS]
    return means.join(counts)


def main():
    df = pd.read_csv(CLEANED_PATH)
    X, y = df[FEATURES], df["Class"]
    with open(os.path.join(REPORT_DIR, "metrics.json")) as f:
        meta_params = json.load(f)["best_params"]["XGBoost meta"]
    jobs = [(seed, *split) for seed in SPLIT_SEEDS for split in folds(X, y, FOLDS, seed)]
    out = Parallel(n_jobs=min(6, os.cpu_count() or 1))(delayed(evaluate_split)(X, y, meta_params, *job) for job in jobs)
    rows = [{**row, "split": i} for i, (split_rows, _) in enumerate(out) for row in split_rows]
    table = summarise(rows)
    wins = {}
    for metric in HEADLINE:
        scores = pd.DataFrame(rows).pivot(index="split", columns="model", values=metric)
        diff = scores["XGBoost Stacking"] - scores["SVM"]
        wins[metric] = {"higher": int((diff > 0).sum()), "equal": int((diff == 0).sum()), "lower": int((diff < 0).sum())}
    people = pd.concat([p for _, p in out], ignore_index=True)
    age_groups = pd.cut(people["age"], [0, TODDLER_MAX_AGE, 11, 17, 30, 50, 66, 80])
    toddlers = people["age"] <= TODDLER_MAX_AGE
    by_score = people[~toddlers].groupby("score")["flagged"].mean()
    toddlers_by_score = people[toddlers].groupby("score")["flagged"].mean()
    missed_by_age = 1 - people[people["asd"] == 1].groupby(age_groups, observed=True)["flagged"].mean()

    print(f"{len(jobs)} splits, cut-off {THRESHOLD}\n{table.round(4).to_string()}")
    print("\nEnsemble, share flagged by score, ages 4 and up\n", by_score.round(3).to_dict())
    print("\nEnsemble, share flagged by score, toddlers\n", toddlers_by_score.round(3).to_dict())
    print("\nEnsemble, share of ASD cases missed by age\n", {str(k): round(v, 3) for k, v in missed_by_age.items()})
    print("\nEnsemble compared with the SVM, by split\n", wins)

    table[HEADLINE].plot(kind="bar", figsize=(10, 5), ylim=(0.7, 1.0), rot=0)
    plt.title(f"Model performance (average of {len(jobs)} splits, cut-off {THRESHOLD})")
    plt.xlabel("")
    plt.legend(loc="upper left", bbox_to_anchor=(1, 1))
    save_fig("model_performance_comparison.png")
    with open(os.path.join(REPORT_DIR, "evaluation.json"), "w") as f:
        json.dump({
            "threshold": THRESHOLD, "repeats": len(SPLIT_SEEDS), "folds": FOLDS, "records": len(df),
            "standard": table.T.to_dict(),
            "ensemble_flagged_by_score": {str(k): v for k, v in by_score.items()},
            "ensemble_missed_by_age": {str(k): v for k, v in missed_by_age.items()},
            "ensemble_flagged_by_score_toddlers": {str(k): v for k, v in toddlers_by_score.items()},
            "ensemble_vs_svm_splits": wins,
        }, f, indent=2)


if __name__ == "__main__":
    main()
