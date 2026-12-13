"""Black-box membership inference attacks.

Every attack returns a score per record: a higher score means "more likely a member".
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve

ATTACKS = {
    "Loss": "Members have lower loss on their true label (Yeom et al., 2018).",
    "Confidence": "Members get higher top-class confidence (Salem et al., 2019).",
    "Modified entropy": "Label-aware entropy of the output (Song & Mittal, 2021).",
    "Shadow model (ML)": "A classifier learns membership from a shadow model's outputs (Shokri et al., 2017).",
}
EPS = 1e-6


def _true_prob(p, y):
    return np.clip(p[np.arange(len(y)), y], EPS, 1.0)


def loss_score(p, y):
    return np.log(_true_prob(p, y))  # = -cross-entropy


def confidence_score(p, y):
    return p.max(axis=1)


def mentr_score(p, y):
    """Negative modified entropy (Song & Mittal, 2021)."""
    p = np.clip(p, EPS, 1 - EPS)
    py = p[np.arange(len(y)), y]
    m = -(1 - py) * np.log(py)
    mask = np.ones_like(p, dtype=bool)
    mask[np.arange(len(y)), y] = False
    m = m - (np.where(mask, p * np.log(1 - p), 0.0)).sum(axis=1)
    return -m


def _features(p, y):
    """Features the learned attack sees for each record."""
    p = np.clip(p, EPS, 1.0)
    ent = -(p * np.log(p)).sum(axis=1)
    top = np.sort(p, axis=1)[:, ::-1][:, :2]
    if top.shape[1] == 1:
        top = np.hstack([top, np.zeros_like(top)])
    return np.column_stack([loss_score(p, y), confidence_score(p, y), mentr_score(p, y), ent, top])


class ShadowAttack:
    """Shokri et al. (2017): train an attack classifier on a shadow model whose members are known."""

    def __init__(self, seed: int = 0):
        self.clf = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=3,
                                                  random_state=seed)

    def fit(self, p_in, y_in, p_out, y_out):
        X = np.vstack([_features(p_in, y_in), _features(p_out, y_out)])
        m = np.r_[np.ones(len(y_in)), np.zeros(len(y_out))]
        self.clf.fit(X, m)
        return self

    def score(self, p, y):
        return self.clf.predict_proba(_features(p, y))[:, 1]


SIMPLE_ATTACKS = {"Loss": loss_score, "Confidence": confidence_score, "Modified entropy": mentr_score}


def evaluate(scores_in, scores_out):
    """AUC, TPR at 1% FPR and membership advantage (max TPR - FPR)."""
    s = np.r_[scores_in, scores_out]
    m = np.r_[np.ones(len(scores_in)), np.zeros(len(scores_out))]
    auc = roc_auc_score(m, s)
    fpr, tpr, _ = roc_curve(m, s)
    tpr_at_1 = float(np.interp(0.01, fpr, tpr))
    return {"auc": float(auc), "tpr@1%fpr": tpr_at_1, "advantage": float(np.max(tpr - fpr)),
            "fpr": fpr, "tpr": tpr}
