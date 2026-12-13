"""Benchmark: every model x every defense x every built-in dataset, over several seeds.

Usage:  python experiments/run_benchmark.py --seeds 3
Writes results/benchmark_full.csv, results/benchmark_summary.csv and figures to results/.
"""
import argparse
import os
import sys
import time
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from privaudit.audit import run_audit
from privaudit.data import BUILTIN_DATASETS, load_builtin, make_split
from privaudit.defenses import DEFENSES
from privaudit.models import MODELS
from privaudit.plots import roc_figure, tradeoff_figure

OUT = os.path.join(os.path.dirname(__file__), "..", "results")


def main(seeds: int):
    os.makedirs(OUT, exist_ok=True)
    rows = []
    t0 = time.time()
    for label, key in BUILTIN_DATASETS.items():
        X, y = load_builtin(key)
        for seed in range(seeds):
            split = make_split(X, y, key, seed)
            for model in MODELS:
                table, rocs = run_audit(split, model, seed=seed)
                rows.append(table)
                if seed == 0 and key == "synthetic" and model == "Random Forest":
                    roc_figure(rocs["No defense"], "Attacks on Random Forest, no defense (synthetic)") \
                        .savefig(os.path.join(OUT, "roc_random_forest_synthetic.png"), dpi=150)
                print(f"[{time.time()-t0:6.0f}s] {key:13s} seed {seed} {model}", flush=True)
    full = pd.concat(rows, ignore_index=True)
    full.to_csv(os.path.join(OUT, "benchmark_full.csv"), index=False)

    metrics = ["test_acc", "generalization_gap", "best_auc", "best_tpr@1%fpr"]
    summ = full.groupby(["dataset", "model", "defense"], sort=False)[metrics].agg(["mean", "std"]).round(3)
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.reset_index().to_csv(os.path.join(OUT, "benchmark_summary.csv"), index=False)

    # Heatmap: mean best-attack AUC per model x defense (averaged over datasets and seeds)
    piv = full.pivot_table(index="model", columns="defense", values="best_auc", aggfunc="mean")[list(DEFENSES)]
    fig, ax = plt.subplots(figsize=(9, 4))
    im = ax.imshow(piv.values, cmap="RdYlGn_r", vmin=0.5, vmax=0.9)
    ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels(piv.columns, rotation=20, ha="right")
    ax.set_yticks(range(len(piv.index))); ax.set_yticklabels(piv.index)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.values[i, j]:.2f}", ha="center", va="center", fontsize=10)
    fig.colorbar(im, ax=ax, label="Best attack AUC (0.5 = no leakage)")
    ax.set_title(f"Membership leakage by model and defense (mean of 3 datasets x {seeds} seeds)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "heatmap_auc_model_defense.png"), dpi=150)

    # Privacy-utility trade-off for Random Forest on the synthetic data (mean over seeds)
    rf = full[(full.model == "Random Forest") & (full.dataset == "synthetic")] \
        .groupby("defense", sort=False)[["best_auc", "test_acc"]].mean().reset_index()
    tradeoff_figure(rf, "Privacy vs utility: Random Forest (synthetic)") \
        .savefig(os.path.join(OUT, "tradeoff_random_forest_synthetic.png"), dpi=150)
    print(piv.round(3).to_string())
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    main(ap.parse_args().seeds)
