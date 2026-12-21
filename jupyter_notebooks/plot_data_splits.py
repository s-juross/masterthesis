import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import StratifiedKFold


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from configs.config import HARMONIZED_DATA_PATH
from gpu.gnn_models_utils import smiles_to_graph


SPLIT_COLORS = {
    "Train": "#4C72B0",
    "Validation": "#F2C14E",
    "Test": "#DD8452",
}
SPLIT_ORDER = ["Train", "Validation", "Test"]


def create_split_indices(df):
    graph_cache = {
        smiles: graph
        for smiles in df["SMILES"].dropna().unique()
        if (graph := smiles_to_graph(smiles)) is not None
    }
    df_sub = df[
        df["SMILES"].isin(graph_cache) & df["LN_IC50"].notna()
    ].reset_index(drop=True)

    group_means = (
        df_sub[["SMILES", "LN_IC50"]]
        .groupby("SMILES", sort=False)["LN_IC50"]
        .mean()
        .reset_index(name="target_val")
    )
    group_means["mean_bin"] = pd.qcut(
        group_means["target_val"], q=5, labels=False, duplicates="drop"
    )

    skf_test = StratifiedKFold(
        n_splits=10, shuffle=True, random_state=18092026
    )
    train_val_idx, test_idx = next(
        skf_test.split(group_means["SMILES"], group_means["mean_bin"])
    )
    test_groups = group_means.iloc[test_idx]["SMILES"].to_numpy()

    train_val_groups = group_means.iloc[train_val_idx].reset_index(drop=True)
    skf_val = StratifiedKFold(
        n_splits=9, shuffle=True, random_state=18092026
    )
    train_idx, val_idx = next(
        skf_val.split(train_val_groups["SMILES"], train_val_groups["mean_bin"])
    )
    val_groups = train_val_groups.iloc[val_idx]["SMILES"].to_numpy()
    train_groups = train_val_groups.iloc[train_idx]["SMILES"].to_numpy()

    groups = df_sub["SMILES"].to_numpy()
    split_indices = {
        "Train": np.where(np.isin(groups, train_groups))[0],
        "Validation": np.where(np.isin(groups, val_groups))[0],
        "Test": np.where(np.isin(groups, test_groups))[0],
    }
    split_groups = {
        "Train": train_groups,
        "Validation": val_groups,
        "Test": test_groups,
    }
    return df_sub, split_indices, split_groups


def add_bar_labels(ax, values, percentages):
    for bar, value, percentage in zip(ax.patches, values, percentages):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:,}\n({percentage:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )


def plot_splits(df_sub, split_indices, split_groups, output_path):
    sns.set_theme(style="whitegrid", font_scale=1.0)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=160)
    fig.suptitle(
        "Held-out Drug Split",
        fontsize=19,
        fontweight="bold",
        y=0.98,
    )

    sample_counts = [len(split_indices[name]) for name in SPLIT_ORDER]
    sample_percentages = np.array(sample_counts) / sum(sample_counts) * 100
    drug_counts = [len(split_groups[name]) for name in SPLIT_ORDER]
    drug_percentages = np.array(drug_counts) / sum(drug_counts) * 100

    ax = axes[0, 0]
    ax.bar(
        SPLIT_ORDER,
        sample_counts,
        color=[SPLIT_COLORS[name] for name in SPLIT_ORDER],
        width=0.72,
    )
    ax.set_title("Anzahl Beobachtungen", fontweight="bold")
    ax.set_ylabel("Samples")
    ax.ticklabel_format(axis="y", style="plain")
    ax.grid(axis="x", visible=False)
    add_bar_labels(ax, sample_counts, sample_percentages)
    ax.set_ylim(0, max(sample_counts) * 1.16)

    ax = axes[0, 1]
    ax.bar(
        SPLIT_ORDER,
        drug_counts,
        color=[SPLIT_COLORS[name] for name in SPLIT_ORDER],
        width=0.72,
    )
    ax.set_title("Anzahl eindeutiger Drugs", fontweight="bold")
    ax.set_ylabel("Unique SMILES")
    ax.grid(axis="x", visible=False)
    add_bar_labels(ax, drug_counts, drug_percentages)
    ax.set_ylim(0, max(drug_counts) * 1.16)

    target = df_sub["LN_IC50"].to_numpy(dtype=float)
    ax = axes[1, 0]
    for name in SPLIT_ORDER:
        values = target[split_indices[name]]
        sns.kdeplot(
            values,
            ax=ax,
            label=name,
            color=SPLIT_COLORS[name],
            linewidth=2.3,
            fill=True,
            alpha=0.12,
        )
        ax.axvline(
            np.median(values),
            color=SPLIT_COLORS[name],
            linestyle="--",
            linewidth=1.2,
            alpha=0.9,
        )
    ax.set_title("Verteilung von LN_IC50 pro Beobachtung", fontweight="bold")
    ax.set_xlabel("LN_IC50")
    ax.set_ylabel("Dichte")
    ax.legend(title="Split", frameon=False)
    ax.grid(axis="x", visible=False)

    group_means = (
        df_sub[["SMILES", "LN_IC50"]]
        .groupby("SMILES", sort=False)["LN_IC50"]
        .mean()
    )
    group_values = [
        group_means.loc[split_groups[name]].to_numpy(dtype=float)
        for name in SPLIT_ORDER
    ]
    ax = axes[1, 1]
    sns.boxplot(
        data=group_values,
        ax=ax,
        palette=[SPLIT_COLORS[name] for name in SPLIT_ORDER],
        width=0.55,
        fliersize=2,
    )
    ax.set_xticks(range(len(SPLIT_ORDER)))
    ax.set_xticklabels(SPLIT_ORDER)
    ax.set_title("Mittleres LN_IC50 je Drug", fontweight="bold")
    ax.set_xlabel("Split")
    ax.set_ylabel("Mittleres LN_IC50")
    ax.grid(axis="x", visible=False)

    overlap = (
        set(split_groups["Train"])
        & set(split_groups["Validation"])
        | set(split_groups["Train"]) & set(split_groups["Test"])
        | set(split_groups["Validation"]) & set(split_groups["Test"])
    )
    fig.text(
        0.5,
        0.015,
        (
            "Stratifizierung nach mittlerem LN_IC50 je Drug; "
            f"Drug-Overlap: {len(overlap)}; random_state=18092026"
        ),
        ha="center",
        fontsize=9,
        color="#555555",
    )

    fig.subplots_adjust(left=0.07, right=0.98, top=0.91, bottom=0.08, hspace=0.34)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path.with_suffix(".png"), bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "images" / "data_split_visualization",
    )
    args = parser.parse_args()

    df = pd.read_parquet(HARMONIZED_DATA_PATH)
    df_sub, split_indices, split_groups = create_split_indices(df)
    plot_splits(df_sub, split_indices, split_groups, args.output)

    print(
        "Samples:",
        ", ".join(
            f"{name}={len(split_indices[name]):,}"
            for name in SPLIT_ORDER
        ),
    )
    print(
        "Unique drugs:",
        ", ".join(
            f"{name}={len(split_groups[name]):,}"
            for name in SPLIT_ORDER
        ),
    )


if __name__ == "__main__":
    main()
