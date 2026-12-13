"""Target models and training-time defenses."""
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

MODELS = ["Neural Network (MLP)", "Random Forest", "Gradient Boosting", "Logistic Regression"]


def make_model(name: str, regularized: bool = False, seed: int = 0):
    """Build a classifier. regularized=True applies the 'Regularization' defense:
    stronger weight penalties, early stopping or limited tree depth."""
    if name == "Neural Network (MLP)":
        if regularized:
            return MLPClassifier(hidden_layer_sizes=(64,), alpha=1.0, early_stopping=True,
                                 validation_fraction=0.2, max_iter=300, random_state=seed)
        return MLPClassifier(hidden_layer_sizes=(256, 256), alpha=1e-6, max_iter=600,
                             tol=1e-6, n_iter_no_change=600, random_state=seed)
    if name == "Random Forest":
        if regularized:
            return RandomForestClassifier(n_estimators=200, max_depth=5, min_samples_leaf=10,
                                          random_state=seed, n_jobs=-1)
        return RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
    if name == "Gradient Boosting":
        if regularized:
            return HistGradientBoostingClassifier(max_iter=60, learning_rate=0.05, max_depth=3,
                                                  l2_regularization=5.0, random_state=seed)
        return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.2, max_depth=None,
                                              min_samples_leaf=2, random_state=seed)
    if name == "Logistic Regression":
        return LogisticRegression(C=0.05 if regularized else 1e4, max_iter=5000)
    raise ValueError(f"Unknown model: {name}")
