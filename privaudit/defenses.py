"""Defenses that the model owner can apply.

Training-time : Regularization (handled in models.make_model)
Output-time   : change the probabilities the model releases to the user (and the attacker).
"""
import numpy as np

DEFENSES = {
    "No defense": "Model releases its full probability vector.",
    "Regularization": "Stronger weight penalty / early stopping / shallower trees during training.",
    "Confidence rounding": "Released probabilities are rounded to 1 decimal place.",
    "Top-1 label only": "Only the predicted label is released, no probabilities.",
    "Output noise": "Random noise is added to the released probabilities.",
}


def release(probs: np.ndarray, defense: str, rng: np.random.Generator) -> np.ndarray:
    """Return what the deployed model shows to the outside world."""
    p = np.asarray(probs, dtype=float)
    if defense == "Confidence rounding":
        p = np.round(p, 1)
        p = np.clip(p, 1e-3, None)
        return p / p.sum(axis=1, keepdims=True)
    if defense == "Top-1 label only":
        out = np.zeros_like(p)
        out[np.arange(len(p)), p.argmax(axis=1)] = 1.0
        return out
    if defense == "Output noise":
        p = p + rng.laplace(0.0, 0.15, size=p.shape)
        p = np.clip(p, 1e-3, None)
        return p / p.sum(axis=1, keepdims=True)
    return p
