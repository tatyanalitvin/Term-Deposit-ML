import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
)


TARGET = "y"
# TO BE DROPPED beforehand
DROP_COLS = ["duration"]  # known only after the call -> cannot use without leaking info
# TO BE SCALED
NUMERIC_COLS = [
    "age", "campaign", "pdays", "previous",
    "emp.var.rate", "cons.price.idx", "cons.conf.idx",
    "euribor3m", "nr.employed",
]
# Binary cat
BINARY_CAT_COLS = ["default", "housing", "loan"]
CONTACT_COL = "contact"  # cellular=1, telephone=0
# ONE-HOT ENCODE multi-class cat 
MULTI_CAT_COLS = ["job", "marital", "education", "poutcome"]
TEMPORAL_CAT_COLS = ["month", "day_of_week"] # ordinal encoding would imply false ordering
EDUCATION_MAP = {
    "basic.4y": "basic",
    "basic.6y": "basic",
    "basic.9y": "basic",
    "high.school": "high_school",
    "professional.course": "professional",
    "university.degree": "university",
    "illiterate": "illiterate",
    "unknown": "unknown",
}


class CampaignCapper(BaseEstimator):
    def __init__(self, quantile=0.99):
        self.quantile = quantile

    def fit(self, X, y=None):
        self.cap_ = X["campaign"].quantile(self.quantile)
        return self

    def transform(self, X):
        X = X.copy()
        X["campaign"] = X["campaign"].clip(upper=self.cap_)
        return X


# Preprocessing functions, copying to not modify the original DF
def _add_pdays_flag(X):
    X = X.copy()
    X["previously_contacted"] = np.where(X["pdays"] == 999, 0, 1)
    return X

def _encode_binary_cats(X):
    X = X.copy()
    for col in BINARY_CAT_COLS:
        X[col + "_unknown"] = (X[col] == "unknown").astype(int)
        X[col] = X[col].map({"yes": 1, "no": 0}).fillna(0).astype(int)
    return X

def _encode_contact(X):
    # cellular = 1, telephone = 0
    X = X.copy()
    X["contact"] = np.where(X["contact"] == "cellular", 1, 0)
    return X

def _group_education(X):
    X = X.copy()
    X["education"] = X["education"].map(EDUCATION_MAP).fillna("unknown")
    return X

# PIPELINE
def _get_feature_pipeline():
    numeric_after_prep = NUMERIC_COLS + ["previously_contacted"]
    onehot_after_prep = MULTI_CAT_COLS + TEMPORAL_CAT_COLS
    passthrough_after_prep = (
        [CONTACT_COL]
        + [c + "_unknown" for c in BINARY_CAT_COLS]
        + BINARY_CAT_COLS
    )

    column_transformer = ColumnTransformer(
        transformers=[
            # important for log regression, kNN, SVM, but not for trees
            ("num", StandardScaler(), numeric_after_prep),

            ("cat", OneHotEncoder(
                drop="first",
                handle_unknown="ignore",
                sparse_output=False,
            ), onehot_after_prep),

            ("pass", "passthrough", passthrough_after_prep),
        ],
        remainder="drop",  # drop not listed columns (duration!)
        verbose_feature_names_out=False,
    )

    return column_transformer


# FINAL pipeline
def build_preprocessing_pipeline():
    pipeline = Pipeline([
        ("campaign_cap", CampaignCapper(quantile=0.99)),
        ("pdays_flag", FunctionTransformer(_add_pdays_flag)),
        ("education_group", FunctionTransformer(_group_education)),
        ("binary_encode", FunctionTransformer(_encode_binary_cats)),
        ("contact_encode", FunctionTransformer(_encode_contact)),
        ("column_transform", _get_feature_pipeline()),
    ])
    return pipeline


def prepare_data(df):
    df = df.copy()
    X = df.drop(columns=[TARGET] + DROP_COLS, errors="ignore")
    y = df[TARGET].map({"yes": 1, "no": 0}).astype(int)
    return X, y
