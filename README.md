# ASD Detection System Using Stacking Ensemble Learning

A screening tool that estimates the likelihood of Autism Spectrum Disorder (ASD)
traits from the AQ-10 behavioural questionnaire and a few demographic fields.
It uses a two-level stacking ensemble: **SVM, k-NN and a Decision Tree** as base
learners, with an **XGBoost** meta-model. The project includes a
Streamlit web app.

**Live app:** https://asd-detection-1-vd6fj3buv9eabjedhengnd.streamlit.app/

Screening results are stored only when the user ticks the consent box
("stored anonymously … used for research"). Without consent, nothing is saved.

> **Disclaimer:** This is an academic project and a screening aid only. Its
> results are based on the AQ-10 questionnaire and are **not a clinical
> diagnosis**. The app covers ages 5 to 80, and refers anyone with a positive
> result to a qualified professional.

This is the implementation for my final-year project *"Design and
Implementation of an Autism Spectrum Disorder (ASD) Detection System Using
Ensemble Learning"*.

---

## Contents

1. [Results at a glance](#results-at-a-glance)
2. [System architecture](#system-architecture)
3. [Dataset](#dataset)
4. [Methodology](#methodology)
5. [Evaluation](#evaluation)
6. [Project structure](#project-structure)
7. [Getting started](#getting-started)
8. [Deployment](#deployment)
9. [Bug fixes in this revision](#bug-fixes-in-this-revision)
10. [Limitations and future work](#limitations-and-future-work)

---

## Results at a glance

These are average scores over 15 stratified train/test splits (5-fold
cross-validation repeated 3 times), with a cut-off of **0.2** for every model:

| Model | Recall | PR-AUC | Specificity | Precision | F2 | Accuracy |
|---|---|---|---|---|---|---|
| SVM | 0.984 | 0.993 | 0.945 | 0.923 | 0.971 | 0.960 |
| k-NN | **0.996** | 0.978 | 0.726 | 0.711 | 0.922 | 0.835 |
| Decision Tree | 0.961 | 0.944 | 0.827 | 0.790 | 0.921 | 0.881 |
| **XGBoost stacking ensemble** | 0.983 | **0.994** | **0.953** | **0.935** | **0.973** | **0.965** |

**Recall and PR-AUC are the main metrics as missed cases are considered more costly than false alarms for this use-case.** The others support them (see
[Evaluation](#evaluation)). In one full pass over the 5,228 records, the ensemble
misses about 36 of the 2,107 ASD cases and raises about 145 false alarms.

**Conclusion.** The stacking ensemble performed best overall. It has the
highest PR-AUC, specificity, precision, F2 and accuracy. k-NN has higher recall,
but it raises about 854 false alarms against the ensemble's 145. The lead over the
SVM, the best single model, is small but fairly consistent with the ensemble having the
higher PR-AUC in 12 of the 15 splits and the higher precision in 14, although heir recall
is about the same.

The high performance of the model i fear doesn't speak much on its reliability or the models stability in real application

Run `python train.py` and then `python evaluate.py` to reproduce these numbers.
They are written to [`reports/evaluation.json`](reports/evaluation.json).

![Model comparison](reports/figures/model_performance_comparison.png)

## System architecture

![System architecture](reports/figures/architecture.png)

```
 Streamlit app (app.py)       ──in-process────►  asd_core.predict()
                                                     │
                                                     ▼
                                     asd_detection2.pkl  (StackingClassifier)
                                     ├─ SVM  (Age scaling + SVC)
                                     ├─ k-NN (Age scaling + KNN)
                                     ├─ Decision Tree
                                     └─ XGBoost meta-model
                                                     │
                                                     ▼
                                     Supabase "predictions" table (optional)
```

## Dataset

`Autism_Dataset_Combined.csv` has **6,075 records**. It combines the UCI ASD
screening datasets (children, adolescents and adults) with a Kaggle autism
screening dataset.

| Column | Description |
|---|---|
| `A1` – `A10` | AQ-10 item scores (0/1). A point is scored for "agree" on items 1, 7, 8, 10 and for "disagree" on items 2, 3, 4, 5, 6, 9 |
| `Age` | Age in years (1–80) |
| `Sex` | `m` / `f` |
| `Jauundice` | Born with jaundice (`yes` / `no`). The misspelling is kept from the source data |
| `Family_ASD` | Family member with ASD (`yes` / `no`) |
| `Class` | Target: `YES` (ASD traits) / `NO` |


**Class balance.** After cleaning there are about 1.5 non-ASD records for every
ASD record:

| | ASD | Non-ASD | Total |
|---|---|---|---|
| Raw data | 1,804 (29.7%) | 4,271 (70.3%) | 6,075 |
| After removing duplicates | 2,107 (40.3%) | 3,121 (59.7%) | 5,228 |
| Training set | 1,685 (40.3%) | 2,497 (59.7%) | 4,182 |
| Test set | 422 (40.3%) | 624 (59.7%) | 1,046 |

The split and cross-validation folds are stratified, so each keeps the same balance. Because of the imbalance, the model could score well on accuracy while
missing every ASD case, so accuracy is not really a reliable metric in this case.

## Methodology


1. **Data preprocessing**
   - *Type conversion and categorical processing:* text values are lower-cased
     and stripped. `Sex`, `Jauundice`, `Family_ASD` and `Class` are mapped to 0/1.
   - *Toddler labels:* the labels of the 1,054 records aged 1–3 are recalculated,
     which changes 728 of them to ASD (see [Dataset](#dataset)).
   - *Duplicate handling:* 847 exact duplicate rows are then removed, **before**
     the split.
   - *Outlier handling:* the Age outliers are kept. They are 17 real people aged
     67 to 80, and removing them would leave the model with nothing to learn from
     at those ages.
2. **Bivariate analysis:** a correlation matrix and Random Forest feature
   importances (see `reports/figures/`).
3. **Train/test split:** 80/20, stratified on `Class`.
4. **Features:** all ten AQ answers, plus age, sex, jaundice and family history.
5. **First stack (base learners):** each model is tuned with 5-fold stratified
   `GridSearchCV`, scored by PR-AUC (average precision).
   - SVM: RBF kernel with `C ∈ {1, 10, 100}`, or linear kernel with `C = 1`
   - k-NN: `k ∈ {3, 5, 7, 9, 15, 25}`
   - Decision Tree: `max_depth ∈ {3, 5, 10}`, `min_samples_split ∈ {2, 10, 30}`
   - *Feature scaling:* `Age` is standardised **inside** the SVM and k-NN
     pipelines. The tree needs no scaling. Because scaling lives inside each
     pipeline, every model gets the same input at prediction time as it did in
     training.
6. **New training set:** 5-fold *out-of-fold* `predict_proba` outputs of the
   three base learners. The meta-model therefore never learns from a prediction
   that a base model made on its own training rows, which avoids leakage.
7. **Second stack (meta-model):** XGBoost is tuned on those stacked
   probabilities (`n_estimators`, `learning_rate`, `max_depth`, `gamma`,
   `subsample`), also scored by PR-AUC. Best: 100 trees, learning rate 0.1,
   depth 3, gamma 0, subsample 0.7.
8. **Cut-off:** a probability of 0.2 or more is flagged as ASD traits. See
   [Choice of cut-off](#choice-of-cut-off).
9. **Repeated evaluation:** `evaluate.py` compares the four models over 15
   train/test splits, so the results do not depend on one split. The base models
   are re-tuned in every split, using that split's training data only. The
   meta-model keeps the settings from step 7.


## Evaluation

### Choice of metrics

| Metric | What it answers |
|---|---|---|
| Recall (sensitivity) | Of the people labelled ASD, how many are flagged? |
| PR-AUC | How well does the model separate the ASD class across all cut-offs? |
| Specificity | Of the people labelled non-ASD, how many are correctly not flagged? |
| Precision | Of the people flagged, how many are labelled ASD? |
| F2 | Recall and precision combined, with more weight on recall |

Although the ensemble reaches 96.5% accuracy, that
figure does not show how flexible the model is or what kind of mistakes it makes.
In a medical setting like this one, I consider a missed case more serious than
a false alarm, because it can delay assessment and support. This led to a
fuller evaluation built around recall and PR-AUC since recall shows how many cases are
missed and PR-AUC, which is calculated as average precision, shows how well the model
balances finding cases against raising false alarms at every cut-off, and it
suits the imbalanced data. I consider a missed case as the more serious error, but a wrong positive result also does harm. Finding a threshold that balances that was paramount.

I used **0.2**. Compared with 0.5 it misses 31 fewer cases for 59 more false
alarms. Going down to 0.1 would've cost another 48 false alarms to find 8 more cases.
This judgement was about the two kinds of error, and not neccesarily a clinically validated
cut-off.

### Why are the scores so high?

The labels are calculated from the same answers the models are given, a score of
7 or more for ages 4 and up, and above 3 for toddlers. The models mostly have to
learn to add up the answers and to use the right rule for the person's age. 

High scores are therefore a property of the data, not evidence of diagnostic
accuracy. [Published
work](https://www.researchgate.net/publication/419034191_The_Sum_Is_the_Diagnosis_Deterministic_Target_Construction_in_the_Thabtah_AQ-10_Autism_Screening_Datasets_and_Its_Consequences_for_Machine-Learning_Interpretability)
found the same rule in the UCI AQ-10 datasets, and [a 2026
study](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2026.1955714/full)
also warns against reading such scores as diagnostic accuracy.


### Figures

The ROC curves, precision–recall curves and confusion matrices come from the
single held-out test set (1,046 records) in `train.py`, so their numbers
differ slightly from the averages above.

| Figure | File |
|---|---|
| ROC curves | `reports/figures/roc_curves.png` |
| Precision–recall curves | `reports/figures/precision_recall_curves.png` |
| Confusion matrices (one per model) | `reports/figures/confusion_matrix_*.png` |
| Correlation matrix | `reports/figures/correlation_matrix.png` |
| Feature importance | `reports/figures/feature_importance.png` |

![ROC curves](reports/figures/roc_curves.png)

![Precision-recall curves](reports/figures/precision_recall_curves.png)


## Project structure

```
ASD DETECTION/
├── train.py                  # Full training / evaluation pipeline (run this first)
├── evaluate.py               # Repeated evaluation (run after train.py)
├── app.py                    # Streamlit main app (Home + Predict pages)
├── explore_page.py           # Streamlit: metrics and figures
├── predict_page.py           # Streamlit: questionnaire and prediction
├── requirements.txt          # Training + Streamlit dependencies (Streamlit Cloud)
├── packages.txt              # System packages for Streamlit Cloud
├── Autism_Dataset_Combined.csv
├── cleaned_dataset.csv       
├── reports/
│   ├── metrics.json          
│   ├── evaluation.json       
│   └── figures/              
└── asd-backend/
    ├── asd_core.py           # Shared feature definitions and inference
    └── asd_detection2.pkl    # Trained model 
```

`train.csv` and `test.csv` are a separate Kaggle adult dataset. The current
pipeline does not use them.

## Getting started

Requires **Python 3.11 or 3.12**.

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

On macOS, XGBoost also needs OpenMP:

```bash
brew install libomp
```

### 1. Train the model 

```bash
python train.py
```

Then run the repeated evaluation (about a minute):

```bash
python evaluate.py
```

### 2. Run the app

```bash
streamlit run app.py
```



## Limitations and future work

- **Not a clinical diagnosis:** the system screens for traits using the AQ-10.
  Only a qualified clinician can diagnose ASD.
- **Corrected labels:** the toddler labels were restored with the published
  scoring rule, not copied from the original file.
- **Label circularity:** the labels come from the AQ-10 score, and the model's
  inputs are part of that score. External validation against clinical diagnoses
  is needed before any claim of diagnostic accuracy.
- **Few older people:** only 17 records are aged 67 to 80, and none are over 80.
- **Mixed populations:** child, adolescent and adult questionnaires use
  different items and cut-offs, but they are merged under the same
  `A1`–`A10` columns. Toddler answers come from
  the Q-CHAT-10, whose questions are different. 
- **Self-report bias:** the answers are self-reported or reported by a parent.
- **Future work:** clinical and multi-modal data, local-language versions for
  the Nigerian context, a mobile app, probability calibration, and SHAP
  explanations for individual predictions.

## Acknowledgements

Datasets: UCI Machine Learning Repository (Thabtah, F., *Autism Screening
Adult / Child / Adolescent*) and the Kaggle autism screening datasets.
Supervisor: Dr (Mrs) Tope Oke.
