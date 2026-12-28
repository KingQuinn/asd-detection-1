import json
import os

import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
REPORT_DIR = os.path.join(ROOT, "reports")


def show_explore_page():
    st.title("ASD Detection System")
    st.write(
        "This app uses a stacking ensemble (SVM, k-NN and Decision Tree base models "
        "with an XGBoost meta-model) to screen for Autism Spectrum Disorder (ASD) traits."
    )

    metrics_path = os.path.join(REPORT_DIR, "metrics.json")
    evaluation_path = os.path.join(REPORT_DIR, "evaluation.json")
    if not (os.path.exists(metrics_path) and os.path.exists(evaluation_path)):
        st.info("Run `python train.py` and then `python evaluate.py` to generate model metrics and figures.")
        return

    with open(metrics_path) as f:
        data = json.load(f)["dataset"]
    with open(evaluation_path) as f:
        report = json.load(f)
    st.subheader(f"Model performance (average of {report['repeats'] * report['folds']} train/test splits)")
    st.write(
        f"Recall and PR-AUC are the main metrics. Results use a cut-off of {report['threshold']}: "
        "a probability at or above it is flagged as ASD traits. "
        f"The data is {data['asd_rate']:.1%} ASD ({data['asd']:,}) and "
        f"{1 - data['asd_rate']:.1%} non-ASD ({data['non_asd']:,})."
    )
    st.warning(
        "The labels are calculated from the questionnaire answers, so these scores show how well the "
        "model reproduces the questionnaire result. They do not measure clinical diagnostic accuracy."
    )
    table = pd.DataFrame(report["standard"]).T[["recall", "pr_auc", "specificity", "precision", "f2", "accuracy"]]
    st.dataframe(table.astype(float).style.format("{:.3f}"))

    figures = os.path.join(REPORT_DIR, "figures")
    for name, caption in [
        ("model_performance_comparison.png", "Model comparison"),
        ("precision_recall_curves.png", "Precision-recall curves (single test set)"),
        ("roc_curves.png", "ROC curves (single test set)"),
        ("confusion_matrix_xgboost_stacking.png", "Confusion matrix: stacked model (single test set)"),
        ("feature_importance.png", "Feature importance"),
        ("correlation_matrix.png", "Correlation matrix"),
    ]:
        path = os.path.join(figures, name)
        if os.path.exists(path):
            st.image(path, caption=caption)
