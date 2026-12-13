"""Dataset loading and member / non-member / shadow splitting."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_digits, make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

BUILTIN_DATASETS = {
    "Breast Cancer (medical, 569 rows)": "breast_cancer",
    "Handwritten Digits (1,797 rows, 10 classes)": "digits",
    "Synthetic Patients (3,000 rows, 40 features)": "synthetic",
}


@dataclass
class AuditSplit:
    """Four disjoint parts of one dataset.

    target_in  : training data of the audited model (members)
    target_out : data the audited model never saw (non-members)
    shadow_in / shadow_out : data for the attacker's shadow model
    """
    X_target_in: np.ndarray
    y_target_in: np.ndarray
    X_target_out: np.ndarray
    y_target_out: np.ndarray
    X_shadow_in: np.ndarray
    y_shadow_in: np.ndarray
    X_shadow_out: np.ndarray
    y_shadow_out: np.ndarray
    n_classes: int
    name: str


def load_builtin(key: str):
    """Return features X, labels y for a built-in dataset key."""
    if key == "breast_cancer":
        d = load_breast_cancer()
        return d.data, d.target
    if key == "digits":
        d = load_digits()
        return d.data, d.target
    if key == "synthetic":
        # Many features, few informative ones and label noise: a model can easily overfit.
        X, y = make_classification(n_samples=3000, n_features=40, n_informative=8,
                                   n_redundant=4, n_classes=2, flip_y=0.08,
                                   class_sep=0.8, random_state=7)
        return X, y
    raise ValueError(f"Unknown dataset: {key}")


def load_csv(path_or_buffer, target_column: str):
    """Load a user CSV. Numeric columns are used as features; categorical ones are one-hot encoded."""
    df = pd.read_csv(path_or_buffer)
    if target_column not in df.columns:
        raise ValueError(f"Column '{target_column}' not found. Columns: {list(df.columns)}")
    df = df.dropna(subset=[target_column])
    y = LabelEncoder().fit_transform(df[target_column].astype(str))
    X = df.drop(columns=[target_column])
    X = pd.get_dummies(X, drop_first=True, dummy_na=False)
    X = X.apply(pd.to_numeric, errors="coerce").fillna(X.median(numeric_only=True)).fillna(0)
    return X.to_numpy(dtype=float), y


def make_split(X, y, name: str, seed: int = 0) -> AuditSplit:
    """Split into four equal, stratified, disjoint parts and standardise the features."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    strat = y if np.min(np.bincount(y)) >= 4 else None
    X_t, X_s, y_t, y_s = train_test_split(X, y, test_size=0.5, random_state=seed, stratify=strat)
    st = y_t if strat is not None else None
    ss = y_s if strat is not None else None
    X_ti, X_to, y_ti, y_to = train_test_split(X_t, y_t, test_size=0.5, random_state=seed, stratify=st)
    X_si, X_so, y_si, y_so = train_test_split(X_s, y_s, test_size=0.5, random_state=seed + 1, stratify=ss)
    # The owner of each model fits its own scaler on its own training data.
    sc_t = StandardScaler().fit(X_ti)
    sc_s = StandardScaler().fit(X_si)
    return AuditSplit(sc_t.transform(X_ti), y_ti, sc_t.transform(X_to), y_to,
                      sc_s.transform(X_si), y_si, sc_s.transform(X_so), y_so,
                      n_classes=int(len(np.unique(y))), name=name)
