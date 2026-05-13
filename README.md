# Predicting 12-month survival in glioblastoma

UC Berkeley ML/AI Capstone, Module 24.1
Tiana Todosiychuk, updated 2026-05-21

## TL;DR

I built a model that predicts whether a newly-diagnosed glioblastoma patient will live at least 12 months. It uses 511 patients from the public TCGA dataset. On a held-out test set the model lands at ROC-AUC 0.71, which beats chance but isn't sharp enough to drive clinical decisions on its own. The four strongest survival features (younger age, higher Karnofsky score, IDH1 mutation, MGMT methylation) match what the GBM literature predicts. That's the most important sanity check the project passes.

I also stress-tested the model in two ways and both findings sharpen the story:

- The model doesn't transfer. On the CPTAC cohort, AUC drops to 0.53 (basically random), mostly because CPTAC has no Karnofsky score and KPS is the model's second-strongest feature.
- Reframing the same problem as a survival model on a bigger cohort (TCGA LGG+GBM, n=1,047) gets C-index 0.80. That's the architecture I'd build the next version on.

## Why I built this

My dad was diagnosed with glioblastoma and didn't make it past the first year. When you're the family in that room, the only question that matters is "what are the odds?" I wanted to know whether a model trained on public data could answer that question honestly. So I built one, and then I tried to break it, because a model that families might lean on shouldn't be allowed to look better than it is.

## The question

Glioblastoma kills roughly half of patients within the first year, even with the standard surgery-radiation-chemo treatment. The model takes only what's known on the day of diagnosis (age, performance status, sex, race, surgical method, and a handful of molecular markers from the biopsy) and predicts:

```
survived_12mo = 1   if the patient lived at least 12 months from diagnosis
              = 0   if they died sooner
```

I picked a binary outcome because it's the way patients and families actually ask the question. "Will I make it a year?" lands. "What's your expected hazard ratio?" doesn't. I revisited that choice later, see "the better architecture" below.

## Data

511 patients after cleanup. All from TCGA-GBM (Firehose Legacy) via the public cBioPortal API.

| Source | Records | What it gives |
|---|---|---|
| Clinical | 606 patients | Age, sex, race, Karnofsky score, surgical method, survival |
| Mutations | 290 sequenced patients | IDH1, MGMT, ATRX, TP53, CDKN2A somatic calls |
| MGMT methylation | 285 samples | Promoter beta-value, gene-level |
| 1p/19q copy number | 577 samples | Arm-level means, codeletion flag |

The methylation and copy-number layers were added for this final report. They were missing from my Module 20.1 pass.

## How I cleaned the data

Three steps:

1. **Primary GBM only.** Dropped patients tagged as recurrence. They've already passed the at-diagnosis moment I care about.
2. **Honest 12-month label.** Survived = 1 if the patient lived past 12 months. Died = 0 if they died sooner and the record says deceased. Dropped if the patient was still alive but had less than 12 months of follow-up. I don't know what happened next and I'm not going to guess.
3. **Anti-cheating audit.** Pulled out every field that wouldn't be known on diagnosis day. That includes survival time, adjuvant treatments, recurrence flags, and tumor status at follow-up. If a feature can leak the answer, it doesn't get to be a feature.

Result: 511 patients, 19 features, near-balanced label (54.6% survived).

Molecular missingness is heavy: 52% for the mutation flags, 56% for MGMT methylation, because not every patient consented to or received every assay. KPS is missing for 27%. Imputation happens inside the modeling pipeline (median for numbers, mode for categories) so the imputer never sees the validation fold.

80/20 train/test split, stratified, random_state=42. The test set is touched once at the very end. I never re-tuned to it.

## Models

Three classifiers, same cross-validation protocol.

| Model | Why I tried it |
|---|---|
| Logistic Regression (regularized, class-balanced) | Interpretable. Coefficients tell you which features push the prediction. |
| Random Forest | Catches nonlinear interactions. Doesn't care about feature scale. |
| XGBoost | Default for tabular benchmarks. Handles missing values natively. |

5-fold stratified cross-validation on the training set, grid-searched with `scoring="roc_auc"`. The grids are intentionally small. Wide grids on 408 patients overfit fold noise more than real signal.

## How well it works

| Model | 5-fold CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Brier |
|---|---|---|---|---|
| **Logistic Regression** | 0.71 ± 0.03 | **0.71** | **0.74** | **0.22** |
| Random Forest | 0.72 ± 0.04 | 0.69 | 0.72 | 0.22 |
| XGBoost | 0.69 ± 0.05 | 0.69 | 0.70 | 0.22 |

![ROC and Precision-Recall curves on the held-out test set, all three models](figures/08_roc_pr_curves.png)

The interpretable model wins on the held-out test set. In cross-validation the three are tied within noise. On a 400-patient training set with modest interactions, regularized logistic regression is hard to beat, and interpretability decides the tie.

*Quick plain-English translation:* ROC-AUC of 0.71 means that if you pick two patients at random (one who survived a year, one who didn't), the model correctly identifies the survivor 71% of the time. Random guessing is 50%. A model good enough to drive treatment decisions on its own would be closer to 0.85.

Two things to know about the 0.71:

- **Ordering is strong.** When test patients are split into risk quartiles, the lowest-risk and highest-risk groups separate cleanly on Kaplan-Meier curves. That's the property a clinician would actually use.
- **Calibration is mediocre** (Brier = 0.22). The model's predicted probabilities aren't trustworthy as raw percentages. Read them as ranks, not as odds.

![Kaplan-Meier survival curves for test patients stratified by predicted-risk quartile](figures/13_km_by_predicted_risk.png)

Subgroup audit: AUC is comparable across SEX and RACE strata on the test set (`figures/14_subgroup_auc.png`). The test set has 103 patients so the audit is suggestive, not definitive.

## What drives the prediction

Plain English, for the family in the room:

1. **Age.** Younger patients (under 65) have substantially better odds. The single strongest factor in the model.
2. **Karnofsky score.** Patients who can still take care of themselves at diagnosis live longer.
3. **IDH1 mutation.** Rare in true GBM (~4% of this cohort) but when present, one of the strongest known prognostic markers in brain cancer.
4. **MGMT methylation.** A methylated MGMT promoter makes the tumor more responsive to temozolomide. That translates into longer survival.

What doesn't drive it: sex (men and women have similar survival in this cohort), and 1p/19q codeletion (the molecular signature of a different brain tumor, and rare in GBM).

![Top features by signed Logistic Regression coefficient](figures/11_lr_coefficients.png)

## Where it breaks (external validation)

I took the TCGA-trained model and scored it on three independent cohorts to see if it transfers.

| Cohort | n | 12-mo survival rate | Test AUC | Drop vs. in-sample |
|---|---|---|---|---|
| TCGA (in-sample reference) | 511 | 55% | 0.75 |  |
| CPTAC (newly-diagnosed) | 90 | 61% | **0.53** | -0.23 |
| CGGA (newly-diagnosed, Chinese cohort) | 183 | 65% | **0.62** | -0.14 |
| Columbia 2019 (recurrent, PD-1 trial) | 30 | 97% | 0.64 | -0.11 |

![ROC curves for the TCGA-trained model scored on each external cohort](figures/ext_01_roc_external.png)

The CPTAC AUC of 0.53 is basically random. The likely cause: CPTAC has no Karnofsky score in its schema, and KPS is the model's second-strongest feature. When KPS is missing, the pipeline imputes the TCGA training median. So at inference time KPS is constant across patients and the model loses its discriminative power on it.

CGGA also has no KPS but retains some signal, because its molecular calls (IDH, MGMT, 1p/19q) are high-quality and well-curated.

The Columbia cohort is recurrent disease on a PD-1 trial. It violates the at-diagnosis framing and I included it only as a robustness check.

This is the standard finding in clinical machine learning. Models drift between institutions. Any real deployment of this model would need KPS as a required input (no median fallback), a calibration step retrained on the deployment cohort, and a subgroup-specific re-validation. Running external validation honestly is the point of doing it.

## The better architecture: survival modeling on a bigger cohort

The 12-month-binary GBM framing was a deliberate simplification. What happens if I drop it?

I expanded the cohort to TCGA LGG+GBM (low-grade glioma plus glioblastoma, n=1,047, twice the size). I also dropped the GBM-only restriction, which lets WHO grade enter the model as a feature instead of as a cohort filter. Grade is the single most powerful prognostic factor in glioma, so this matters a lot. Then I fit two survival-time models:

| Model | Cohort | Test C-index |
|---|---|---|
| Cox proportional hazards | TCGA LGG+GBM (n=1,047) | **0.80** |
| Random Survival Forest | TCGA LGG+GBM (n=1,047) | **0.80** |
| (For reference) Binary LR | TCGA-GBM only (n=511) | 0.71 |

*C-index is the survival-analysis sibling of ROC-AUC. Same scale, same intuition: 0.80 means the model correctly orders two random patients by survival time 80% of the time.*

Nine points of improvement, for free. Two reasons. WHO grade recovers the dominant biological signal (the one I filtered out by restricting to GBM-only). And the survival framing reuses censored patients that the binary 12-month label discards.

The Cox model's feature directions match the literature. Worst for survival: WHO Grade IV, WHO Grade III, older age. Best: IDH mutation, 1p/19q codeletion. CDKN2A and TP53 also show up as protective in the raw output, but they're confounded with grade (both are more common in lower-grade tumors) and a stratified follow-up would tease that apart.

![Cox proportional-hazards forest plot of hazard ratios on TCGA LGG+GBM](figures/surv_02_cox_hazard_ratios.png)

This is the architecture I'd ship as the primary version next time. Drop the GBM-only restriction, drop the 12-month threshold, predict overall survival on diffuse glioma.

## Use it for / don't use it for

Appropriate uses:

- Education and counseling. Helping families understand the prognosis evidence base.
- Risk stratification for clinical trials. Identifying low- and high-risk quartiles to balance cohorts.

Not appropriate uses:

- Individual clinical decisions on a single patient. AUC 0.71 is too low and external validation shows the model transfers poorly.
- Hard probability quotes like "you have a 60% chance." Calibration isn't there yet. Read the score as a rank.

## What I'd do next

1. Pull a bigger external cohort. TCGA-GBM has ~600 patients. CPTAC-GBM, CBTN, and the Glioma Longitudinal Analysis would meaningfully grow the training set. Training-set size is the single biggest constraint.
2. Add a calibration step. Platt scaling or isotonic regression on a held-out split. Small change, large interpretability payoff.
3. Ship the survival-model architecture from above as the primary version. C-index 0.80 beats AUC 0.71 and the framing is closer to what clinicians actually want.
4. External validation against a non-TCGA registry before any real-world claim. Cross-cohort drift is the standard failure mode for clinical prognostic models.

## How to reproduce

Python 3.11+. Data is already in `data/`. You just need to run the notebooks.

```bash
pip install -r requirements.txt
pip install scikit-survival   # only needed for notebook 04
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

Everything is deterministic at `random_state=42`.

## Repo guide

| Path | What it is |
|---|---|
| `notebooks/01_data_prep_and_eda.ipynb` | Cohort construction, EDA, baseline Kaplan-Meier |
| `notebooks/02_modeling.ipynb` | LR / RF / XGBoost with grid search, calibration, SHAP, fairness audit |
| `notebooks/03_external_validation.ipynb` | TCGA-trained model scored on CPTAC, CGGA, Columbia |
| `notebooks/04_survival_lgggbm.ipynb` | Cox PH + Random Survival Forest on merged LGG+GBM (n=1,047) |
| `src/data_prep.py` | Loaders, label construction, anti-leakage audit, feature engineering |
| `data/` | Raw TSVs from cBioPortal and the cleaned `modeling_matrix.parquet` |
| `figures/` | 22 figures referenced above |

## Project arc

This is the third pass on the same question.

- **Module 16, Proposal.** Question framing, dataset choice, success criteria. [GitHub](https://github.com/tianatodosiychuk/capstone-project-1/tree/main/Capstone%20Proposal%20Module%2016)
- **Module 20.1, Initial Report and EDA.** First end-to-end pass with a logistic-regression baseline (CV ROC-AUC ≈ 0.70). [GitHub](https://github.com/tianatodosiychuk/capstone-20-gbm-survival)
- **Module 24.1, Final Report.** This document. Adds MGMT methylation and 1p/19q features, three-model comparison, calibration audit, SHAP, fairness audit, external validation, and a survival-time reframe.
