"""Runs a full membership inference audit: train, release, attack, measure."""
import numpy as np
import pandas as pd

from .attacks import SIMPLE_ATTACKS, ShadowAttack, evaluate
from .data import AuditSplit
from .defenses import DEFENSES, release
from .models import make_model


def risk_level(auc: float, tpr1: float) -> str:
    if auc >= 0.70 or tpr1 >= 0.10:
        return "HIGH"
    if auc >= 0.58 or tpr1 >= 0.03:
        return "MEDIUM"
    return "LOW"


def _predict(model, X, n_classes):
    """predict_proba with columns for every class, even if one is missing from training."""
    p = model.predict_proba(X)
    if p.shape[1] == n_classes:
        return p
    full = np.zeros((len(X), n_classes))
    full[:, model.classes_] = p
    return full


def audit_one(split: AuditSplit, model_name: str, defense: str, seed: int = 0):
    """Audit a single (model, defense) pair. Returns a summary row and per-attack ROC data."""
    rng = np.random.default_rng(seed)
    reg = defense == "Regularization"
    out_def = defense if defense in ("Confidence rounding", "Top-1 label only", "Output noise") else "No defense"

    # 1) The model owner trains the target model on the members.
    target = make_model(model_name, regularized=reg, seed=seed).fit(split.X_target_in, split.y_target_in)
    p_in = release(_predict(target, split.X_target_in, split.n_classes), out_def, rng)
    p_out = release(_predict(target, split.X_target_out, split.n_classes), out_def, rng)

    # 2) The attacker trains a shadow copy with the same recipe on its own data.
    shadow = make_model(model_name, regularized=reg, seed=seed + 100).fit(split.X_shadow_in, split.y_shadow_in)
    sp_in = release(_predict(shadow, split.X_shadow_in, split.n_classes), out_def, rng)
    sp_out = release(_predict(shadow, split.X_shadow_out, split.n_classes), out_def, rng)

    # 3) Run every attack on the target's released outputs.
    results = {}
    for name, fn in SIMPLE_ATTACKS.items():
        results[name] = evaluate(fn(p_in, split.y_target_in), fn(p_out, split.y_target_out))
    sh = ShadowAttack(seed).fit(sp_in, split.y_shadow_in, sp_out, split.y_shadow_out)
    results["Shadow model (ML)"] = evaluate(sh.score(p_in, split.y_target_in), sh.score(p_out, split.y_target_out))

    # 4) Utility: accuracy on members (train) and on unseen data (test).
    train_acc = float((target.predict(split.X_target_in) == split.y_target_in).mean())
    test_acc = float((target.predict(split.X_target_out) == split.y_target_out).mean())

    best = max(results, key=lambda k: (results[k]["auc"], results[k]["tpr@1%fpr"]))
    best_tpr1 = max(r["tpr@1%fpr"] for r in results.values())
    row = {
        "dataset": split.name, "model": model_name, "defense": defense, "seed": seed,
        "train_acc": train_acc, "test_acc": test_acc, "generalization_gap": train_acc - test_acc,
        **{f"auc_{k}": v["auc"] for k, v in results.items()},
        "best_attack": best, "best_auc": results[best]["auc"], "best_tpr@1%fpr": best_tpr1,
        "best_advantage": max(r["advantage"] for r in results.values()),
    }
    row["risk"] = risk_level(row["best_auc"], best_tpr1)
    return row, results


def run_audit(split: AuditSplit, model_name: str, defenses=None, seed: int = 0):
    """Audit one model under several defenses. Returns (table, roc data per defense)."""
    defenses = defenses or list(DEFENSES)
    rows, rocs = [], {}
    for d in defenses:
        row, res = audit_one(split, model_name, d, seed)
        rows.append(row)
        rocs[d] = res
    return pd.DataFrame(rows), rocs
