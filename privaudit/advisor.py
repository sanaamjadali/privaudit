"""AI Privacy Advisor: turns the audit table into a plain-English report.

If a Gemini API key is available (environment variable GEMINI_API_KEY), a Gemini model
writes the report. Otherwise a built-in rule-based advisor is used, so the tool always works offline.
"""
import json
import os

DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")


def recommend(table, max_accuracy_drop: float = 0.03):
    """Pick the most private defense whose test accuracy stays within max_accuracy_drop of no defense."""
    base = table[table["defense"] == "No defense"]
    base_acc = float(base["test_acc"].iloc[0]) if len(base) else float(table["test_acc"].max())
    ok = table[table["test_acc"] >= base_acc - max_accuracy_drop]
    if ok.empty:
        ok = table
    best = ok.sort_values(["best_auc", "best_tpr@1%fpr", "test_acc"], ascending=[True, True, False]).iloc[0]
    return best, base_acc


def rule_based_report(table, dataset: str, model: str) -> str:
    base = table[table["defense"] == "No defense"].iloc[0]
    best, base_acc = recommend(table)
    lines = [
        f"### Privacy audit: {model} on {dataset}",
        "",
        f"**Risk without a defense: {base['risk']}.** The strongest attack ({base['best_attack']}) "
        f"reaches AUC **{base['best_auc']:.2f}** and finds **{base['best_tpr@1%fpr']*100:.1f}%** of training "
        f"records while wrongly flagging only 1% of other records.",
        "",
        f"- The model is **{base['generalization_gap']*100:.1f} points** more accurate on its training data than "
        f"on new data. This gap is the main reason membership leaks.",
    ]
    for _, r in table.iterrows():
        if r["defense"] == "No defense":
            continue
        lines.append(f"- **{r['defense']}**: attack AUC {r['best_auc']:.2f}, "
                     f"TPR@1%FPR {r['best_tpr@1%fpr']*100:.1f}%, test accuracy {r['test_acc']*100:.1f}% "
                     f"(risk {r['risk']}).")
    drop = (base_acc - best["test_acc"]) * 100
    lines += [
        "",
        f"**Recommendation: {best['defense']}.** It lowers the best attack AUC from {base['best_auc']:.2f} to "
        f"{best['best_auc']:.2f}; " + ("test accuracy is unchanged." if abs(drop) < 0.05
                                         else f"test accuracy changes by {-drop:+.1f} points."),
    ]
    if best["risk"] != "LOW":
        lines.append("Leakage is still measurable. For strong, provable protection, train with "
                     "differential privacy (DP-SGD) and accept some loss in accuracy.")
    lines.append("")
    lines.append("_Note: output-only defenses (rounding, noise, top-1) hide confidence scores but do not "
                 "fix the generalization gap; a label-only attacker can still exploit it._")
    return "\n".join(lines)


def ai_report(table, dataset: str, model: str, api_key: str | None = None) -> tuple[str, str]:
    """Return (report_markdown, source). source is 'Gemini' or 'Rule-based advisor'."""
    key = api_key or os.environ.get("GEMINI_API_KEY")
    fallback = rule_based_report(table, dataset, model)
    if not key:
        return fallback, "Rule-based advisor"
    try:
        from google import genai
        cols = ["defense", "train_acc", "test_acc", "best_attack", "best_auc", "best_tpr@1%fpr", "risk"]
        data = table[cols].round(3).to_dict(orient="records")
        best, _ = recommend(table)
        prompt = (
            "You are a data privacy consultant. A membership inference audit was run on a machine "
            f"learning model ({model}) trained on the dataset '{dataset}'. Results per defense (JSON):\n"
            f"{json.dumps(data)}\n\n"
            "AUC 0.5 means no leakage; TPR@1%FPR is the share of training records an attacker finds "
            "while wrongly flagging only 1% of other records. "
            f"The tool's rule-based recommendation is '{best['defense']}'.\n"
            "Write a short report in Markdown (max 220 words) for a non-expert manager: overall risk, "
            "what the numbers mean, which defense to use and why, and one honest limitation. "
            "Use only the numbers given; do not invent results."
        )
        client = genai.Client(api_key=key)
        resp = client.models.generate_content(model=DEFAULT_MODEL, contents=prompt)
        text = (resp.text or "").strip()
        return (text, f"Gemini ({DEFAULT_MODEL})") if text else (fallback, "Rule-based advisor")
    except Exception as e:  # network, quota or package problems: never break the audit
        return fallback + f"\n\n_(Gemini unavailable: {type(e).__name__}; rule-based report shown.)_", "Rule-based advisor"
