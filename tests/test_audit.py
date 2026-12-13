"""Quick checks. Run with:  python -m pytest -q"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from privaudit.advisor import rule_based_report
from privaudit.attacks import evaluate
from privaudit.audit import run_audit
from privaudit.data import load_builtin, make_split
from privaudit.defenses import DEFENSES, release


def test_release_is_valid_distribution():
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(3), size=50)
    for d in DEFENSES:
        out = release(p, d, rng)
        assert np.allclose(out.sum(axis=1), 1.0)
        assert (out >= 0).all()


def test_evaluate_perfect_and_random():
    assert evaluate(np.ones(100), np.zeros(100))["auc"] == 1.0
    r = np.random.default_rng(0)
    assert abs(evaluate(r.random(2000), r.random(2000))["auc"] - 0.5) < 0.05


def test_full_audit_runs():
    X, y = load_builtin("breast_cancer")
    split = make_split(X, y, "breast_cancer", 0)
    table, rocs = run_audit(split, "Logistic Regression", ["No defense", "Regularization"])
    assert len(table) == 2
    assert table["best_auc"].between(0, 1).all()
    assert set(rocs["No defense"]) == {"Loss", "Confidence", "Modified entropy", "Shadow model (ML)"}
    assert "Recommendation" in rule_based_report(table, "breast_cancer", "Logistic Regression")
