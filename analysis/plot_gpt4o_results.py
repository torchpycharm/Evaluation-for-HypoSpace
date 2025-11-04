import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = REPO_ROOT / "causal" / "results"
PLOT_DIR = REPO_ROOT / "analysis" / "figures"

FILE_LABELS = {
    "causal_n3_obs2_fixed_gpt-4o_oripro_qm1_templ_results.json": "ori | qm1 | temp-linear",
    "causal_n3_obs2_fixed_gpt-4o_oripro_qm2_results.json": "ori | qm2 | temp=0.7",
    "causal_n3_obs2_fixed_gpt-4o_oripro_qm2_templ_results.json": "ori | qm2 | temp-linear",
    "causal_n3_obs2_fixed_gpt-4o_impro_qm1_results.json": "imp | qm1 | temp=0.7",
    "causal_n3_obs2_fixed_gpt-4o_impro_qm1_templ_results.json": "imp | qm1 | temp-linear",
    "causal_n3_obs2_fixed_gpt-4o_impro_qm2_results.json": "imp | qm2 | temp=0.7",
}

GROUPS: Dict[str, List[str]] = {
    "oripro_comparison": [
        "causal_n3_obs2_fixed_gpt-4o_oripro_qm1_templ_results.json",
        "causal_n3_obs2_fixed_gpt-4o_oripro_qm2_results.json",
        "causal_n3_obs2_fixed_gpt-4o_oripro_qm2_templ_results.json"
    ],
    "impro_comparison": [
        "causal_n3_obs2_fixed_gpt-4o_impro_qm2_results.json",
        "causal_n3_obs2_fixed_gpt-4o_impro_qm1_results.json",
        "causal_n3_obs2_fixed_gpt-4o_impro_qm1_templ_results.json"
    ],
    "qm1_templ_prompt": [
        "causal_n3_obs2_fixed_gpt-4o_oripro_qm1_templ_results.json",
        "causal_n3_obs2_fixed_gpt-4o_impro_qm1_templ_results.json"
    ],
    "optimization_path": [
        "causal_n3_obs2_fixed_gpt-4o_oripro_qm2_results.json",
        "causal_n3_obs2_fixed_gpt-4o_impro_qm2_results.json",
        "causal_n3_obs2_fixed_gpt-4o_impro_qm1_results.json",
        "causal_n3_obs2_fixed_gpt-4o_impro_qm1_templ_results.json"
    ]
}


def extract_metrics(path: Path) -> Dict[str, float]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)

    stats = data["statistics"]
    token_usage = data.get("token_usage", {})
    cost = data.get("cost", {})
    per_sample = data.get("per_sample_results", [])

    if per_sample:
        avg_queries = np.mean([sample.get("n_queries", 0) for sample in per_sample])
    else:
        avg_queries = float(data.get("n_queries_per_sample") or 0)

    return {
        "label": FILE_LABELS.get(path.name, path.stem),
        "valid_mean": stats["valid_rate"]["mean"],
        "novelty_mean": stats["novelty_rate"]["mean"],
        "recovery_mean": stats["recovery_rate"]["mean"],
        "tokens_avg_sample": token_usage.get("avg_tokens_per_sample", 0),
        "cost_avg_sample": cost.get("avg_cost_per_sample", 0),
        "avg_queries": avg_queries,
        "n_samples": data.get("n_samples", len(per_sample)),
    }


def plot_group(group_name: str, files: List[str]) -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    metrics = []
    missing = []
    for fname in files:
        fpath = RESULT_DIR / fname
        if not fpath.exists():
            missing.append(fname)
            continue
        metrics.append(extract_metrics(fpath))

    if missing:
        print(f"[WARN] group '{group_name}' missing files: {missing}")
    if not metrics:
        print(f"[WARN] group '{group_name}' has no data, skipping.")
        return

    labels = [m["label"] for m in metrics]
    valid = [m["valid_mean"] for m in metrics]
    novelty = [m["novelty_mean"] for m in metrics]
    recovery = [m["recovery_mean"] for m in metrics]
    tokens = [m["tokens_avg_sample"] for m in metrics]
    costs = [m["cost_avg_sample"] for m in metrics]
    avg_queries = [m["avg_queries"] for m in metrics]
    n_samples = [m["n_samples"] for m in metrics]

    x = np.arange(len(labels))
    width = 0.25

    fig, (ax_metrics, ax_usage) = plt.subplots(1, 2, figsize=(15, 5))

    ax_metrics.bar(x - width, valid, width, label="valid_rate")
    ax_metrics.bar(x, novelty, width, label="novelty_rate")
    ax_metrics.bar(x + width, recovery, width, label="recovery_rate")
    ax_metrics.set_title(f"{group_name}: quality metrics")
    ax_metrics.set_xticks(x)
    ax_metrics.set_xticklabels(labels, rotation=20, ha="right")
    ax_metrics.set_ylim(0, 1.05)
    ax_metrics.set_ylabel("score")
    ax_metrics.legend()
    ax_metrics.grid(axis="y", linestyle="--", alpha=0.3)

    bars = ax_usage.bar(x, tokens, width=0.4, color="#4C78A8", label="avg tokens / sample")
    ax_usage.set_ylabel("avg tokens / sample")
    ax_usage.set_title(f"{group_name}: cost & queries")
    ax_usage.set_xticks(x)
    ax_usage.set_xticklabels(labels, rotation=20, ha="right")
    ax_usage.grid(axis="y", linestyle="--", alpha=0.3)

    ax_usage2 = ax_usage.twinx()
    ax_usage2.plot(x, costs, color="#F58518", marker="o", label="avg cost / sample")
    ax_usage2.set_ylabel("avg cost / sample (USD)")

    handles1, labels1 = ax_usage.get_legend_handles_labels()
    handles2, labels2 = ax_usage2.get_legend_handles_labels()
    ax_usage2.legend(handles1 + handles2, labels1 + labels2, loc="upper left")

    bar_labels = [f"{token:.0f}\nq={q:.1f}\nn={n}" for token, q, n in zip(tokens, avg_queries, n_samples)]
    ax_usage.bar_label(bars, labels=bar_labels, padding=6)

    for idx, cost_value in enumerate(costs):
        ax_usage2.annotate(
            f"{cost_value:.4f}",
            xy=(x[idx], cost_value),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            color="#F58518",
            fontsize=9,
        )

    fig.suptitle(f"GPT-4o comparison: {group_name}", fontsize=14, fontweight="bold")
    fig.tight_layout()

    out_path = PLOT_DIR / f"gpt4o_{group_name}.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[INFO] saved figure: {out_path}")


def main():
    for name, files in GROUPS.items():
        plot_group(name, files)


if __name__ == "__main__":
    main()
