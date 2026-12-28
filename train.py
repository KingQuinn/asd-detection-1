import json
import os
import pickle
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
import xgboost
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

ROOT = os.path.dirname(os.path.abspath(__file__))
BACKEND = os.path.join(ROOT, "asd-backend")
sys.path.insert(0, BACKEND)
from asd_core import AQ_ITEMS, ENCODINGS, FEATURES

DATA_PATH = os.path.join(ROOT, "Autism_Dataset_Combined.csv")
CLEANED_PATH = os.path.join(ROOT, "cleaned_dataset.csv")
MODEL_PATHS = [os.path.join(BACKEND, "asd_detection2.pkl")]
REPORT_DIR = os.path.join(ROOT, "reports")
FIG_DIR = os.path.join(REPORT_DIR, "figures")
SEED = 42
SCORING = "average_precision"
THRESHOLD = 0.2
TODDLER_MAX_AGE = 3
TODDLER_CUTOFF = 3  # Q-CHAT-10: a score above 3 means ASD traits
HEADLINE = ["recall", "pr_auc", "specificity", "precision", "f2", "accuracy"]


def encode(df):
    df = df.copy()
    for col in ["Sex", "Jauundice", "Family_ASD", "Class"]:
        df[col] = df[col].astype(str).str.strip().str.lower()
    df["Class"] = df["Class"].map({"no": 0, "yes": 1})
    for col, mapping in ENCODINGS.items():
        df[col] = df[col].map(mapping)
    if df.isna().any().any():
        raise ValueError("Unexpected categorical values in dataset")
    return df


def preprocess(df):
    df = encode(df)
    n0 = len(df)
    toddlers = df["Age"] <= TODDLER_MAX_AGE
    if df.loc[toddlers, "Class"].any():
        raise ValueError("Toddler labels are no longer all NO, so the label correction should be reviewed")
    df.loc[toddlers, "Class"] = (df.loc[toddlers, AQ_ITEMS].sum(axis=1) > TODDLER_CUTOFF).astype(int)
    n_fixed = int(df.loc[toddlers, "Class"].sum())
    df = df.drop_duplicates()
    print(f"Rows: {n0} raw, {n_fixed} toddler labels corrected, {n0 - len(df)} duplicates removed, {len(df)} kept")
    return df.reset_index(drop=True)


def scaled(estimator):
    pre = ColumnTransformer([("age", StandardScaler(), ["Age"])], remainder="passthrough")
    return Pipeline([("scale", pre), ("clf", estimator)])


def metrics_for(y_true, y_proba, threshold=THRESHOLD):
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "recall": recall_score(y_true, y_pred),
        "pr_auc": average_precision_score(y_true, y_proba),
        "specificity": recall_score(y_true, y_pred, pos_label=0),
        "precision": precision_score(y_true, y_pred),
        "f2": fbeta_score(y_true, y_pred, beta=2),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "accuracy": accuracy_score(y_true, y_pred),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def save_fig(name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, name), dpi=150)
    plt.close()


def base_searches(cv, n_jobs=None):
    models = {
        "SVM": (scaled(SVC(random_state=SEED)),
                [{"clf__C": [1, 10, 100], "clf__kernel": ["rbf"]}, {"clf__C": [1], "clf__kernel": ["linear"]}]),
        "k-NN": (scaled(KNeighborsClassifier()), {"clf__n_neighbors": [3, 5, 7, 9, 15, 25]}),
        "Decision Tree": (DecisionTreeClassifier(random_state=SEED),
                          {"max_depth": [3, 5, 10], "min_samples_split": [2, 10, 30]}),
    }
    return {name: GridSearchCV(model, grid, scoring=SCORING, cv=cv, n_jobs=n_jobs)
            for name, (model, grid) in models.items()}


def best_model(search):
    model = clone(search.estimator).set_params(**search.best_params_)
    if "clf__probability" in model.get_params():
        model.set_params(clf__probability=True)
    return model


def make_stack(base, meta_params, cv, n_jobs=None):
    return StackingClassifier(
        [(name.replace(" ", "_").replace("-", ""), clone(model)) for name, model in base.items()],
        XGBClassifier(random_state=SEED, eval_metric="logloss", n_jobs=1, **meta_params),
        cv=cv, stack_method="predict_proba", n_jobs=n_jobs)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    df = preprocess(pd.read_csv(DATA_PATH))
    df.to_csv(CLEANED_PATH, index=False)

    plt.figure(figsize=(11, 9))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", square=True, annot_kws={"size": 7})
    plt.title("Correlation matrix of ASD features")
    save_fig("correlation_matrix.png")

    X, y = df[FEATURES], df["Class"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    print(f"Train {X_train.shape}, test {X_test.shape}")

    rf = RandomForestClassifier(random_state=SEED).fit(X_train, y_train)
    order = np.argsort(rf.feature_importances_)
    plt.figure(figsize=(8, 6))
    plt.barh(np.array(FEATURES)[order], rf.feature_importances_[order], color="teal")
    plt.title("Feature importance (Random Forest, training set)")
    save_fig("feature_importance.png")

    cv =StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    searches = base_searches(cv, n_jobs=-1)
    base = {}
    for name, search in searches.items():
        search.fit(X_train, y_train)
        base[name] = best_model(search).fit(X_train, y_train)
        print(f"{name}: best {search.best_params_} (CV PR-AUC {search.best_score_:.4f})")

    # New training set: out-of-fold probabilities
    oof = pd.DataFrame({
        name: cross_val_predict(est, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        for name, est in base.items()
    })

    xgb_search = GridSearchCV(
        XGBClassifier(random_state=SEED, eval_metric="logloss"),
        {"n_estimators": [100, 200], "learning_rate": [0.01, 0.1], "max_depth": [3, 5],
        "gamma": [0, 0.1], "subsample": [0.7, 1.0]},
        scoring=SCORING, cv=cv, n_jobs=-1)
    xgb_search.fit(oof, y_train)
    print(f"XGBoost meta-model: best {xgb_search.best_params_} (CV PR-AUC {xgb_search.best_score_:.4f})")

    stack = make_stack(base, xgb_search.best_params_, cv, n_jobs=-1)
    stack_oof = cross_val_predict(stack, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    threshold_analysis = {str(t): metrics_for(y_train, stack_oof, t) for t in (0.5, 0.4, 0.3, 0.2, 0.1)}
    print("\nCut-off trade-off (stack, cross-validated on the training set)")
    for t, m in threshold_analysis.items():
        print(f"  {t}: recall {m['recall']:.4f}, precision {m['precision']:.4f}, confusion {m['confusion_matrix']}")
    stack.fit(X_train, y_train)

    models ={**base, "XGBoost Stacking": stack}
    results, probas = {}, {}
    for name, model in models.items():
        probas[name] = model.predict_proba(X_test)[:, 1]
        pred = (probas[name] >= THRESHOLD).astype(int)
        results[name] = metrics_for(y_test, probas[name])
        results[name]["train_pr_auc"] = average_precision_score(y_train, model.predict_proba(X_train)[:, 1])
        print(f"\n===== {name} =====\n{classification_report(y_test, pred, digits=3)}")

        plt.figure(figsize=(5, 4.5))
        sns.heatmap(results[name]["confusion_matrix"], annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=["Non-ASD", "ASD"], yticklabels=["Non-ASD", "ASD"])
        plt.title(f"Confusion matrix: {name}")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        save_fig(f"confusion_matrix_{name.lower().replace(' ', '_').replace('-', '')}.png")

    plt.figure(figsize=(7, 6))
    for name, p in probas.items():
        fpr, tpr, _ = roc_curve(y_test, p)
        plt.plot(fpr, tpr, label=f"{name} (AUC {auc(fpr, tpr):.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC curves (test set)")
    plt.legend()
    save_fig("roc_curves.png")

    plt.figure(figsize=(7, 6))
    for name, p in probas.items():
        prec, rec, _ = precision_recall_curve(y_test, p)
        plt.plot(rec, prec, label=f"{name} (PR-AUC {average_precision_score(y_test, p):.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-recall curves (test set)")
    plt.legend()
    save_fig("precision_recall_curves.png")

    summary = pd.DataFrame(results).T[HEADLINE].astype(float)
    print("\n", summary.round(4).to_string())

    report = {
        "dataset": {"rows_after_cleaning": len(df), "train": len(X_train), "test": len(X_test),
                    "asd": int(y.sum()), "non_asd": int((y == 0).sum()), "asd_rate": float(y.mean())},
        "threshold": THRESHOLD,
        "threshold_analysis_train_cv": threshold_analysis,
        "best_params": {**{n: s.best_params_ for n, s in searches.items()}, "XGBoost meta": xgb_search.best_params_},
        "test_metrics": results,
    }
    with open(os.path.join(REPORT_DIR, "metrics.json"), "w") as f:
        json.dump(report, f, indent=2)

    bundle = {
        "model": stack,
        "features": FEATURES,
        "encodings": ENCODINGS,
        "threshold": THRESHOLD,
        "metrics": results["XGBoost Stacking"],
        "versions": {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__},
    }
    for path in MODEL_PATHS:
        with open(path, "wb") as f:
            pickle.dump(bundle, f)
        print(f"Saved model to {path}")


if __name__ == "__main__":
    main()
