"""Matplotlib figures used by the app and the benchmark."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = ["#2563eb", "#0d9488", "#d97706", "#dc2626", "#7c3aed"]


def roc_figure(results: dict, title: str):
    fig, ax = plt.subplots(figsize=(6, 5))
    for c, (name, r) in zip(COLORS, results.items()):
        ax.plot(r["fpr"], r["tpr"], color=c, lw=2, label=f"{name} (AUC {r['auc']:.2f})")
    ax.plot([1e-3, 1], [1e-3, 1], "--", color="grey", lw=1, label="Random guess")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(1e-3, 1); ax.set_ylim(1e-3, 1.05)
    ax.axvline(0.01, color="grey", lw=0.8, ls=":")
    ax.set_xlabel("False positive rate (log)"); ax.set_ylabel("True positive rate (log)")
    ax.set_title(title); ax.legend(loc="lower right", fontsize=8); ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    return fig


def tradeoff_figure(table, title: str):
    """Privacy (best attack AUC) versus utility (test accuracy) for each defense."""
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for i, (c, (_, r)) in enumerate(zip(COLORS, table.iterrows())):
        ax.scatter(r["best_auc"], r["test_acc"], s=160, color=c, edgecolor="black", zorder=3,
                   label=r["defense"])
        ax.annotate(r["defense"], (r["best_auc"], r["test_acc"]), xytext=(0, 14 if i % 2 == 0 else -20),
                    textcoords="offset points", fontsize=8, ha="center")
    lo, hi = table["test_acc"].min(), table["test_acc"].max()
    ax.set_ylim(max(0, lo - 0.04), min(1.02, hi + 0.04))
    ax.set_xlim(0.45, max(1.0, table["best_auc"].max() + 0.05))
    ax.axvline(0.5, color="grey", ls="--", lw=1)
    ax.text(0.505, ax.get_ylim()[0], " no leakage", color="grey", fontsize=8, va="bottom")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_xlabel("Best attack AUC  (lower = more private)")
    ax.set_ylabel("Test accuracy  (higher = more useful)")
    ax.set_title(title); ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def gap_figure(table, title: str):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    x = np.arange(len(table))
    ax.bar(x - 0.2, table["train_acc"], 0.4, label="Train (members)", color="#2563eb")
    ax.bar(x + 0.2, table["test_acc"], 0.4, label="Test (non-members)", color="#0d9488")
    ax.set_xticks(x); ax.set_xticklabels(table["defense"], rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05); ax.set_ylabel("Accuracy"); ax.set_title(title); ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    return fig
