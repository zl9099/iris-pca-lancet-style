from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


COLORS = {
    "setosa": "#005F73",
    "versicolor": "#9B2226",
    "virginica": "#CA6702",
}

PANEL_TITLES = {
    "A": "Explained variance",
    "B": "PCA scores",
    "C": "Biplot",
    "D": "PC1 by species",
    "E": "PC2 by species",
    "F": "Feature loadings",
}


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#1A1A1A",
            "axes.linewidth": 0.9,
            "axes.labelcolor": "#1A1A1A",
            "axes.titlecolor": "#1A1A1A",
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.5,
            "xtick.color": "#1A1A1A",
            "ytick.color": "#1A1A1A",
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "legend.frameon": False,
            "legend.fontsize": 7.4,
            "savefig.facecolor": "white",
            "savefig.dpi": 360,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_and_project() -> tuple[pd.DataFrame, pd.DataFrame, PCA, list[str]]:
    iris = load_iris()
    feature_names = [
        name.replace(" (cm)", "").replace(" ", "\n") for name in iris.feature_names
    ]
    species = np.array([iris.target_names[i] for i in iris.target])

    x_scaled = StandardScaler().fit_transform(iris.data)
    pca = PCA(n_components=4, random_state=42)
    pcs = pca.fit_transform(x_scaled)

    scores = pd.DataFrame(pcs, columns=[f"PC{i}" for i in range(1, 5)])
    scores["species"] = species

    loadings = pd.DataFrame(
        pca.components_.T,
        index=feature_names,
        columns=[f"PC{i}" for i in range(1, 5)],
    )
    return scores, loadings, pca, feature_names


def clean_axis(ax: plt.Axes, grid_axis: str | None = None) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color="#E6E1DC", linewidth=0.55)
        ax.set_axisbelow(True)


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.12,
        1.08,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=12,
        fontweight="bold",
        color="#1A1A1A",
    )


def covariance_ellipse(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    color: str,
    level_scale: float = 2.4477,
) -> None:
    cov = np.cov(x, y)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    width, height = 2 * level_scale * np.sqrt(np.maximum(vals, 0))
    ellipse = Ellipse(
        (np.mean(x), np.mean(y)),
        width=width,
        height=height,
        angle=angle,
        facecolor="none",
        edgecolor=color,
        linewidth=1.0,
        alpha=0.82,
    )
    ax.add_patch(ellipse)


def draw_panel_a(ax: plt.Axes, pca: PCA) -> None:
    ratios = pca.explained_variance_ratio_ * 100
    cumulative = np.cumsum(ratios)
    xs = np.arange(1, len(ratios) + 1)
    ax.bar(xs, ratios, color="#D8D1C7", edgecolor="#1A1A1A", linewidth=0.7)
    ax.plot(xs, cumulative, color="#005F73", marker="o", markersize=3.5, linewidth=1.5)
    ax.set_xticks(xs)
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Variance explained (%)")
    ax.set_ylim(0, 105)
    ax.set_title(PANEL_TITLES["A"], loc="left", fontweight="bold")
    clean_axis(ax, "y")


def draw_scores(
    ax: plt.Axes,
    scores: pd.DataFrame,
    pca: PCA,
    with_ellipses: bool = True,
    alpha: float = 0.82,
) -> None:
    for species, color in COLORS.items():
        subset = scores[scores["species"] == species]
        ax.scatter(
            subset["PC1"],
            subset["PC2"],
            s=20,
            color=color,
            edgecolor="white",
            linewidth=0.45,
            alpha=alpha,
            label=species,
        )
        if with_ellipses:
            covariance_ellipse(ax, subset["PC1"].to_numpy(), subset["PC2"].to_numpy(), color)

    ax.axhline(0, color="#B7B0A8", linewidth=0.6, zorder=0)
    ax.axvline(0, color="#B7B0A8", linewidth=0.6, zorder=0)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)")
    clean_axis(ax)


def draw_panel_b(ax: plt.Axes, scores: pd.DataFrame, pca: PCA) -> None:
    draw_scores(ax, scores, pca, with_ellipses=True)
    ax.set_title(PANEL_TITLES["B"], loc="left", fontweight="bold")
    ax.legend(loc="upper right", handletextpad=0.3, borderaxespad=0.2)


def draw_panel_c(ax: plt.Axes, scores: pd.DataFrame, loadings: pd.DataFrame, pca: PCA) -> None:
    draw_scores(ax, scores, pca, with_ellipses=False, alpha=0.3)
    x_span = np.ptp(scores["PC1"])
    y_span = np.ptp(scores["PC2"])
    scale = min(x_span, y_span) * 0.46

    for feature, row in loadings.iterrows():
        x_arrow = row["PC1"] * scale
        y_arrow = row["PC2"] * scale
        ax.arrow(
            0,
            0,
            x_arrow,
            y_arrow,
            color="#1A1A1A",
            linewidth=0.95,
            head_width=0.09,
            length_includes_head=True,
            alpha=0.9,
        )
        ax.text(
            x_arrow * 1.12,
            y_arrow * 1.12,
            feature.replace("\n", " "),
            ha="center",
            va="center",
            fontsize=7,
            color="#1A1A1A",
        )

    ax.set_title(PANEL_TITLES["C"], loc="left", fontweight="bold")


def draw_distribution(ax: plt.Axes, scores: pd.DataFrame, component: str, title: str) -> None:
    species_order = list(COLORS.keys())
    data = [scores.loc[scores["species"] == species, component].to_numpy() for species in species_order]
    positions = np.arange(1, len(species_order) + 1)
    violins = ax.violinplot(data, positions=positions, widths=0.74, showextrema=False)

    for body, species in zip(violins["bodies"], species_order):
        body.set_facecolor(COLORS[species])
        body.set_edgecolor("#1A1A1A")
        body.set_alpha(0.24)
        body.set_linewidth(0.75)

    box = ax.boxplot(
        data,
        positions=positions,
        widths=0.26,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#1A1A1A", "linewidth": 1.0},
        boxprops={"facecolor": "white", "edgecolor": "#1A1A1A", "linewidth": 0.8},
        whiskerprops={"color": "#1A1A1A", "linewidth": 0.75},
        capprops={"color": "#1A1A1A", "linewidth": 0.75},
    )
    _ = box

    rng = np.random.default_rng(7)
    for pos, species, values in zip(positions, species_order, data):
        jitter = rng.normal(0, 0.035, len(values))
        ax.scatter(
            np.full_like(values, pos, dtype=float) + jitter,
            values,
            s=8,
            color=COLORS[species],
            alpha=0.48,
            linewidth=0,
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(["setosa", "versicolor", "virginica"], rotation=18, ha="right")
    ax.set_ylabel(component)
    ax.set_title(title, loc="left", fontweight="bold")
    clean_axis(ax, "y")


def draw_panel_f(ax: plt.Axes, loadings: pd.DataFrame) -> None:
    data = loadings.to_numpy()
    image = ax.imshow(data, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(np.arange(loadings.shape[1]))
    ax.set_xticklabels(loadings.columns)
    ax.set_yticks(np.arange(loadings.shape[0]))
    ax.set_yticklabels([idx.replace("\n", " ") for idx in loadings.index])

    for row in range(data.shape[0]):
        for col in range(data.shape[1]):
            ax.text(
                col,
                row,
                f"{data[row, col]:.2f}",
                ha="center",
                va="center",
                fontsize=6.8,
                color="white" if abs(data[row, col]) > 0.55 else "#1A1A1A",
            )

    ax.set_title(PANEL_TITLES["F"], loc="left", fontweight="bold")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    cbar = plt.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
    cbar.ax.tick_params(labelsize=6.8, length=2)
    cbar.outline.set_linewidth(0.45)


def draw_combined(scores: pd.DataFrame, loadings: pd.DataFrame, pca: PCA, output_dir: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.9), constrained_layout=True)
    flat_axes = axes.ravel()
    draw_panel_a(flat_axes[0], pca)
    draw_panel_b(flat_axes[1], scores, pca)
    draw_panel_c(flat_axes[2], scores, loadings, pca)
    draw_distribution(flat_axes[3], scores, "PC1", PANEL_TITLES["D"])
    draw_distribution(flat_axes[4], scores, "PC2", PANEL_TITLES["E"])
    draw_panel_f(flat_axes[5], loadings)

    for label, ax in zip("ABCDEF", flat_axes):
        add_panel_label(ax, label)

    fig.suptitle(
        "Iris dataset principal component analysis",
        x=0.01,
        ha="left",
        y=1.02,
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(output_dir / "iris_pca_lancet_style_combined.png", bbox_inches="tight")
    fig.savefig(output_dir / "iris_pca_lancet_style_combined.pdf", bbox_inches="tight")
    plt.close(fig)


def save_individual_panels(
    scores: pd.DataFrame,
    loadings: pd.DataFrame,
    pca: PCA,
    output_dir: Path,
) -> None:
    panel_specs = [
        ("A", "panel_A_explained_variance.png", lambda ax: draw_panel_a(ax, pca)),
        ("B", "panel_B_scores_pc1_pc2.png", lambda ax: draw_panel_b(ax, scores, pca)),
        ("C", "panel_C_biplot.png", lambda ax: draw_panel_c(ax, scores, loadings, pca)),
        ("D", "panel_D_pc1_distribution.png", lambda ax: draw_distribution(ax, scores, "PC1", PANEL_TITLES["D"])),
        ("E", "panel_E_pc2_distribution.png", lambda ax: draw_distribution(ax, scores, "PC2", PANEL_TITLES["E"])),
        ("F", "panel_F_loadings_heatmap.png", lambda ax: draw_panel_f(ax, loadings)),
    ]

    for label, filename, draw_func in panel_specs:
        fig, ax = plt.subplots(figsize=(4.2, 3.15), constrained_layout=True)
        draw_func(ax)
        add_panel_label(ax, label)
        fig.savefig(output_dir / filename, bbox_inches="tight")
        plt.close(fig)


def write_summary(scores: pd.DataFrame, pca: PCA, output_dir: Path) -> None:
    summary = pd.DataFrame(
        {
            "component": [f"PC{i}" for i in range(1, 5)],
            "explained_variance_ratio": pca.explained_variance_ratio_,
            "explained_variance_percent": pca.explained_variance_ratio_ * 100,
            "cumulative_percent": np.cumsum(pca.explained_variance_ratio_) * 100,
        }
    )
    species_counts = scores["species"].value_counts().sort_index().rename_axis("species")
    summary.to_csv(output_dir / "pca_variance_summary.csv", index=False)
    species_counts.to_csv(output_dir / "species_counts.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run PCA on Iris and create six publication-style panels.")
    parser.add_argument(
        "--output-dir",
        default="results",
        type=Path,
        help="Directory for generated figures and summary tables.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_style()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    scores, loadings, pca, _ = load_and_project()
    save_individual_panels(scores, loadings, pca, output_dir)
    draw_combined(scores, loadings, pca, output_dir)
    write_summary(scores, pca, output_dir)
    print(f"Wrote figures and summaries to {output_dir.resolve()}")


if __name__ == "__main__":
    main()

