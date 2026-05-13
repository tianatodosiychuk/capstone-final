"""
Data preparation for the TCGA-GBM 12-month survival pipeline.

All four TSVs in data/ were pulled from cBioPortal (TCGA-GBM, Firehose Legacy)
in May 2026. Endpoints used:

* gbm_tcga_clinical_api.tsv     GET  /api/studies/gbm_tcga/clinical-data
                                     ?clinicalDataType=PATIENT (606 patients)
* gbm_tcga_mutations.tsv        POST /api/molecular-profiles/gbm_tcga_mutations
                                     /mutations/fetch for IDH1, MGMT, ATRX,
                                     TP53, CDKN2A (290 sequenced patients)
* gbm_tcga_methylation_mgmt.tsv from gbm_tcga_methylation_hm27, gene MGMT
                                (285 samples; methylated = beta > 0.2)
* gbm_tcga_cna_1p19q.tsv        from gbm_tcga_linear_CNA, 1p and 19q markers
                                (577 samples; codeletion = both arms < -0.2)

Public functions
----------------
* load_clinical    load the wide clinical table
* load_mutations   load mutation flags
* load_mgmt        load MGMT promoter methylation (per patient)
* load_1p19q       load 1p/19q CNA + codeletion flag (per patient)
* merge_all        left-join clinical + mutations + methylation + CNA
* cast_types       coerce numerics / categoricals
* make_label       12-month survival label with right-censoring
* feature_frame    (X, y) ready for modeling, no leaky columns
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLINICAL_API_TSV = PROJECT_ROOT / "data" / "gbm_tcga_clinical_api.tsv"
MUTATIONS_TSV = PROJECT_ROOT / "data" / "gbm_tcga_mutations.tsv"
MGMT_TSV = PROJECT_ROOT / "data" / "gbm_tcga_methylation_mgmt.tsv"
CNA_1P19Q_TSV = PROJECT_ROOT / "data" / "gbm_tcga_cna_1p19q.tsv"


# ---------------------------------------------------------------------------
# Raw loaders
# ---------------------------------------------------------------------------
def load_clinical() -> pd.DataFrame:
    return pd.read_csv(CLINICAL_API_TSV, sep="\t")


def load_mutations() -> pd.DataFrame:
    return pd.read_csv(MUTATIONS_TSV, sep="\t")


def _collapse_to_patient(df: pd.DataFrame, value_cols: list[str]) -> pd.DataFrame:
    """Sample-level → patient-level: average continuous values across a patient's samples,
    take max for binary flags."""
    agg = {c: ("mean" if df[c].dtype.kind == "f" else "max") for c in value_cols}
    return df.groupby("patientId", as_index=False).agg(agg)


def load_mgmt() -> pd.DataFrame:
    raw = pd.read_csv(MGMT_TSV, sep="\t")
    return _collapse_to_patient(raw, ["MGMT_methyl_beta", "MGMT_methylated"])


def load_1p19q() -> pd.DataFrame:
    raw = pd.read_csv(CNA_1P19Q_TSV, sep="\t")
    return _collapse_to_patient(raw, ["cna_1p_mean", "cna_19q_mean", "codel_1p19q"])


def merge_clinical_mutations() -> pd.DataFrame:
    cli = load_clinical()
    mut = load_mutations()
    merged = cli.merge(mut, on="patientId", how="left")
    # Patients missing from the mutation table were not sequenced.
    merged["sequenced"] = merged["sequenced"].fillna(0).astype(int)
    return merged


def merge_all() -> pd.DataFrame:
    """Left-join clinical + mutations + MGMT methylation + 1p/19q CNA.
    All molecular layers are sparse on coverage; missing values left as NaN
    for sklearn imputers downstream."""
    df = merge_clinical_mutations()
    df = df.merge(load_mgmt(), on="patientId", how="left")
    df = df.merge(load_1p19q(), on="patientId", how="left")
    return df


# ---------------------------------------------------------------------------
# Type coercion
# ---------------------------------------------------------------------------
NUMERIC_COLS = [
    "AGE",
    "KARNOFSKY_PERFORMANCE_SCORE",
    "OS_MONTHS",
    "DFS_MONTHS",
    "DAYS_TO_INITIAL_PATHOLOGIC_DIAGNOSIS",
    "INITIAL_PATHOLOGIC_DX_YEAR",
    "SAMPLE_COUNT",
    "ECOG_SCORE",
    "MGMT_methyl_beta",
    "cna_1p_mean",
    "cna_19q_mean",
]

CATEGORICAL_COLS = [
    "SEX",
    "RACE",
    "ETHNICITY",
    "OS_STATUS",
    "DFS_STATUS",
    "HISTOLOGICAL_DIAGNOSIS",
    "METHOD_OF_INITIAL_SAMPLE_PROCUREMENT",
    "HISTORY_NEOADJUVANT_TRTYN",
    "HISTORY_OTHER_MALIGNANCY",
    "HISTORY_LGG_DX_OF_BRAIN_TISSUE",
    "PROSPECTIVE_COLLECTION",
    "RETROSPECTIVE_COLLECTION",
    "PERFORMANCE_STATUS_TIMING",
    "PHARMACEUTICAL_TX_ADJUVANT",
    "RADIATION_TREATMENT_ADJUVANT",
    "TREATMENT_OUTCOME_FIRST_COURSE",
    "TUMOR_STATUS",
    "NEW_TUMOR_EVENT_AFTER_INITIAL_TREATMENT",
    "SITE_OF_TUMOR_TISSUE",
    "ICD_10",
    "ICD_O_3_HISTOLOGY",
    "ICD_O_3_SITE",
]


def cast_types(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in NUMERIC_COLS:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    for c in CATEGORICAL_COLS:
        if c in out.columns:
            s = out[c].astype(object)
            # Normalize empty strings to NaN so sklearn's imputer treats them uniformly
            s = s.where(s.notna() & (s.astype(str).str.strip() != ""), np.nan)
            out[c] = s
    return out


# ---------------------------------------------------------------------------
# 12-month survival label (right-censoring aware)
# ---------------------------------------------------------------------------
def _is_deceased(status) -> bool:
    if pd.isna(status):
        return False
    return str(status).upper().startswith("1") or "DECEASED" in str(status).upper()


def make_label(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    os_months = pd.to_numeric(out["OS_MONTHS"], errors="coerce")
    deceased = out["OS_STATUS"].map(_is_deceased)
    label = np.full(len(out), np.nan)
    label[os_months >= 12] = 1.0
    label[(os_months < 12) & deceased] = 0.0
    # OS_MONTHS < 12 AND LIVING -> stays NaN (right-censored, unknown)
    out["survived_12mo"] = label
    return out


# ---------------------------------------------------------------------------
# Feature frame
# ---------------------------------------------------------------------------
# Post-baseline / leaky columns: never feed to the model.
LEAKY_COLS = [
    "OS_MONTHS", "OS_STATUS",
    "DFS_MONTHS", "DFS_STATUS",
    "NEW_TUMOR_EVENT_AFTER_INITIAL_TREATMENT",
    "TREATMENT_OUTCOME_FIRST_COURSE",
    "TUMOR_STATUS",
    "PHARMACEUTICAL_TX_ADJUVANT",       # post-baseline treatment
    "RADIATION_TREATMENT_ADJUVANT",     # post-baseline treatment
    "HISTORY_NEOADJUVANT_TRTYN",        # pre-collection treatment flag
]

# Admin / constant / too-sparse / free-text identifiers: drop as non-features.
ADMIN_COLS = [
    "patientId",
    "OTHER_PATIENT_ID",
    "FORM_COMPLETION_DATE",
    "INFORMED_CONSENT_VERIFIED",
    "SAMPLE_COUNT",                     # constant (1)
    "DAYS_TO_INITIAL_PATHOLOGIC_DIAGNOSIS",  # always 0 here
    "ICD_10", "ICD_O_3_HISTOLOGY", "ICD_O_3_SITE",   # redundant codes
    "SITE_OF_TUMOR_TISSUE",
    "TISSUE_SOURCE_SITE",
    "PROSPECTIVE_COLLECTION", "RETROSPECTIVE_COLLECTION",  # metadata
    "HISTORY_OTHER_MALIGNANCY",         # very sparse
    "HISTORY_LGG_DX_OF_BRAIN_TISSUE",   # near-constant No
    "ECOG_SCORE",                       # empty for all rows
    "PERFORMANCE_STATUS_TIMING",        # near-constant
    "INITIAL_PATHOLOGIC_DX_YEAR",       # year noise
]


def feature_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y), restricted to primary-GBM patients with a defined label."""
    df = cast_types(df)
    df = make_label(df)

    # Restrict to primary GBM cohort per proposal ("newly-diagnosed glioblastoma")
    histology = df["HISTOLOGICAL_DIAGNOSIS"].fillna("")
    primary_mask = histology.isin([
        "Untreated primary (de novo) GBM",
        "Glioblastoma Multiforme (GBM)",
    ])
    df = df[primary_mask].copy()

    labeled = df.dropna(subset=["survived_12mo"]).copy()

    drop_cols = [c for c in LEAKY_COLS + ADMIN_COLS if c in labeled.columns]
    X = labeled.drop(columns=drop_cols + ["survived_12mo"])

    # --- Feature engineering ---------------------------------------------
    # Age ≥65: clinically-meaningful cut-point for GBM outcome.
    if "AGE" in X.columns:
        X["AGE_ge65"] = (X["AGE"] >= 65).astype(float)
        X.loc[X["AGE"].isna(), "AGE_ge65"] = np.nan
    # KPS ≥70: standard "independent function" threshold.
    if "KARNOFSKY_PERFORMANCE_SCORE" in X.columns:
        kps = X["KARNOFSKY_PERFORMANCE_SCORE"]
        X["KPS_ge70"] = (kps >= 70).astype(float)
        X.loc[kps.isna(), "KPS_ge70"] = np.nan
    # Resection: map to a 3-level ordinal preserved as categorical.
    if "METHOD_OF_INITIAL_SAMPLE_PROCUREMENT" in X.columns:
        X["METHOD_OF_INITIAL_SAMPLE_PROCUREMENT"] = (
            X["METHOD_OF_INITIAL_SAMPLE_PROCUREMENT"].fillna("Unknown")
        )
    # HISTOLOGICAL_DIAGNOSIS already filtered; drop to avoid constant feature.
    X = X.drop(columns=["HISTOLOGICAL_DIAGNOSIS"], errors="ignore")

    y = labeled["survived_12mo"].astype(int)
    return X, y


__all__ = [
    "load_clinical", "load_mutations", "load_mgmt", "load_1p19q",
    "merge_clinical_mutations", "merge_all",
    "cast_types", "make_label", "feature_frame",
    "NUMERIC_COLS", "CATEGORICAL_COLS",
]
