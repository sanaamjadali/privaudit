# 🔒 PrivAudit: AI-assisted Membership Inference Auditor

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sanaamjadali/privaudit/blob/main/notebooks/PrivAudit_Colab.ipynb)
![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Can an attacker tell whether a person's record was used to train your model?**

PrivAudit is a data science tool that answers this question. You give it a dataset and a model. It:

1. trains the model the way you would deploy it,
2. attacks it with **4 membership inference attacks**, including a **machine-learning shadow-model attack**,
3. tests **4 defenses** and measures their privacy *and* accuracy,
4. lets an **AI Privacy Advisor** (Google Gemini, or a built-in rule-based advisor offline) explain the risk in plain English and recommend a defense.

Everything runs on a normal CPU in about 10–40 seconds per audit, in Google Colab or on your own machine.

> Term project (Option 2: AI-Based Data Science Tool), *Tools and Techniques for Data Science*, ITU Lahore.
> Author: **Sana Amjad Ali (MSCS24039)**.

---

## Why it matters

A **membership inference attack** decides whether a specific record was part of a model's training data. For a model trained on hospital records, a "yes" alone reveals that a person was a patient. Models leak membership mainly because they are more confident on data they were trained on (the *generalization gap*). PrivAudit measures this leakage and shows which defense reduces it at the lowest cost in accuracy.

## Features

| Area | What PrivAudit does |
|---|---|
| **Data** | 3 built-in datasets (Breast Cancer, Digits, Synthetic Patients) or **upload your own CSV** (categorical columns are one-hot encoded automatically) |
| **Models** | Neural Network (MLP), Random Forest, Gradient Boosting, Logistic Regression |
| **Attacks** | Loss (Yeom et al. 2018), Confidence (Salem et al. 2019), Modified Entropy (Song & Mittal 2021), **Shadow-model ML attack** (Shokri et al. 2017) |
| **Defenses** | Regularization, Confidence rounding, Top-1 label only, Output noise |
| **Metrics** | ROC-AUC, **TPR @ 1% FPR** (Carlini et al. 2022), membership advantage, train/test accuracy, generalization gap |
| **AI advisor** | Gemini writes a manager-friendly report from the results (optional API key); otherwise a rule-based advisor recommends the most private defense that loses ≤ 3 points of accuracy |
| **Outputs** | Risk badge (LOW / MEDIUM / HIGH), results table, ROC curves, privacy–utility plot, generalization-gap plot, downloadable CSV |

## How it works

```
             ┌──────────── dataset ────────────┐
             │                                 │
   target members   target non-members   shadow in / shadow out   (4 disjoint parts)
        │                   │                     │
   train TARGET model       │              train SHADOW model (same recipe)
        │                   │                     │
   apply defense ───────► released probabilities ─┤
                                                  ▼
             4 attacks score every record:  "member?"  ──►  AUC, TPR@1%FPR
                                                  ▼
                         AI Privacy Advisor  ──►  risk level + recommended defense
```

- The attacker's **shadow model** is trained by the attacker on its own data with the same recipe (and the same defense), so the learned attack is realistic.
- **Training-time defense:** Regularization (stronger weight penalty, early stopping, shallower trees).
- **Output-time defenses:** what the deployed model reveals is changed: probabilities rounded to 1 decimal, only the top-1 label, or Laplace noise added.

## Quick start

### Option A: Google Colab (recommended, no installation)
Click the **Open in Colab** badge above and run the cells top to bottom. The last cell prints a public `gradio.live` link to the web app.

For the Gemini-written report, add a Colab secret named `GEMINI_API_KEY` (🔑 icon on the left). A free key is available from [Google AI Studio](https://aistudio.google.com/). Without a key the tool still works with the rule-based advisor.

### Option B: Run locally
```bash
git clone https://github.com/sanaamjadali/privaudit.git
cd privaudit
pip install -r requirements.txt
python app.py                  # opens http://127.0.0.1:7860
```
Optional: `export GEMINI_API_KEY=your_key` (Windows: `set GEMINI_API_KEY=your_key`) before `python app.py`.
To choose the Gemini model, set `GEMINI_MODEL` (default `gemini-2.5-flash`).

### Use it as a Python library
```python
from privaudit.data import load_builtin, make_split
from privaudit.audit import run_audit
from privaudit.advisor import ai_report

X, y = load_builtin("synthetic")
split = make_split(X, y, "synthetic", seed=0)
table, rocs = run_audit(split, "Random Forest")
print(table[["defense", "test_acc", "best_auc", "best_tpr@1%fpr", "risk"]])
print(ai_report(table, "Synthetic Patients", "Random Forest")[0])
```

### Reproduce the benchmark and run the tests
```bash
python experiments/run_benchmark.py --seeds 3    # about 10 minutes on a laptop CPU
python -m pytest -q
```

## Results

Benchmark: **3 datasets × 4 models × 5 settings × 3 seeds = 180 audits**. Full numbers are in
[`results/benchmark_full.csv`](results/benchmark_full.csv) and [`results/benchmark_summary.csv`](results/benchmark_summary.csv).

### 1. Without a defense, flexible models leak membership

Best attack per model, no defense (mean of 3 seeds):

| Dataset | Model | Test accuracy | Train–test gap | Best attack AUC | TPR @ 1% FPR |
|---|---|---|---|---|---|
| Synthetic Patients | Random Forest | 0.862 | 0.138 | **0.897** | **33.8%** |
| Synthetic Patients | Gradient Boosting | 0.876 | 0.124 | 0.809 | 2.3% |
| Synthetic Patients | Neural Network | 0.810 | 0.190 | 0.793 | 6.1% |
| Synthetic Patients | Logistic Regression | 0.801 | 0.036 | 0.518 | 1.1% |
| Digits | Random Forest | 0.953 | 0.047 | 0.826 | 7.5% |
| Digits | Gradient Boosting | 0.893 | 0.107 | 0.718 | 1.9% |
| Digits | Neural Network | 0.959 | 0.041 | 0.682 | 3.8% |
| Breast Cancer | Random Forest | 0.948 | 0.052 | 0.622 | 1.7% |
| Breast Cancer | Logistic Regression | 0.965 | 0.035 | 0.525 | 2.2% |

On the synthetic patient data, an attacker identifies **one in three training records** of the Random Forest while making only 1% false alarms. The simple Logistic Regression barely leaks (AUC ≈ 0.52).

![ROC curves](results/roc_random_forest_synthetic.png)

### 2. Defenses reduce leakage, but not equally

Mean best-attack AUC per model and defense (0.5 = no leakage):

![Heatmap](results/heatmap_auc_model_defense.png)

| Defense (mean over all audits) | Test accuracy | Best attack AUC | TPR @ 1% FPR |
|---|---|---|---|
| No defense | 0.909 | 0.677 | 5.5% |
| Regularization | 0.888 | 0.554 | 1.9% |
| Confidence rounding | 0.909 | 0.609 | 3.0% |
| Top-1 label only | 0.909 | 0.539 | 1.1% |
| Output noise | 0.909 | 0.581 | 2.7% |

### 3. Privacy–utility trade-off

![Trade-off](results/tradeoff_random_forest_synthetic.png)

**Key findings**

- **Leakage follows the generalization gap.** Models that fit their training data almost perfectly (Random Forest, boosted trees, large MLPs) leak most.
- **Confidence rounding is weak against tree models**: on Random Forest the AUC only drops from 0.78 to 0.75, because members still get visibly higher rounded confidence.
- **Top-1 label only** gives the lowest attack AUC without changing accuracy, but users lose the probability scores, and label-only attacks can still exploit the gap.
- **Regularization** fixes the cause (the gap) at a cost of about 2 accuracy points on average.
- No setting here gives a *provable* guarantee; for that, differentially private training (DP-SGD) is needed.

## Project structure

```
privaudit/
├── app.py                     # Gradio web app
├── privaudit/
│   ├── data.py                # built-in datasets, CSV loading, 4-way member/non-member split
│   ├── models.py              # target models + regularization defense
│   ├── defenses.py            # output-time defenses
│   ├── attacks.py             # Loss, Confidence, Modified Entropy, Shadow-model attack, metrics
│   ├── audit.py               # end-to-end audit and risk level
│   ├── advisor.py             # AI Privacy Advisor (Gemini or rule-based)
│   └── plots.py               # ROC, trade-off and gap figures
├── experiments/run_benchmark.py
├── notebooks/PrivAudit_Colab.ipynb
├── results/                   # benchmark CSVs and figures
├── tests/test_audit.py
└── requirements.txt
```

## Limitations

- Small tabular datasets: TPR @ 1% FPR is noisy when there are only a few hundred non-members (e.g. Breast Cancer).
- Black-box attacks only (the attacker sees released probabilities, not model weights).
- The defenses are practical heuristics, not formal privacy guarantees.
- The Gemini report depends on an API key and network; the rule-based advisor is used otherwise.

## References

1. R. Shokri, M. Stronati, C. Song, V. Shmatikov. *Membership Inference Attacks Against Machine Learning Models.* IEEE S&P, 2017.
2. S. Yeom, I. Giacomelli, M. Fredrikson, S. Jha. *Privacy Risk in Machine Learning: Analyzing the Connection to Overfitting.* IEEE CSF, 2018.
3. A. Salem et al. *ML-Leaks: Model and Data Independent Membership Inference Attacks and Defenses on Machine Learning Models.* NDSS, 2019.
4. L. Song, P. Mittal. *Systematic Evaluation of Privacy Risks of Machine Learning Models.* USENIX Security, 2021.
5. N. Carlini et al. *Membership Inference Attacks From First Principles.* IEEE S&P, 2022.
6. M. Abadi et al. *Deep Learning with Differential Privacy.* ACM CCS, 2016.

## License

MIT, see [LICENSE](LICENSE).
