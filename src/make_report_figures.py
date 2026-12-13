# Draw the two summary figures of the 72-model grid from results/all_72_results.csv.

# figures/report_sweeps_f1.png shows train vs validation F1 against the regularization value,
# with one panel per model x transformation and the best validation F1 circled.
# figures/report_sweeps_errors.png shows the validation false alarms and missed attacks against
# the regularization value, with the same layout.

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# Paths, plus the combined results of all 72 models
ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "figures"
df = pd.read_csv(ROOT / "results" / "all_72_results.csv")

# One row per model and one column per transformation, with a short name for each panel title
MODELS = ["LR", "SVM", "MLP"]
TRANSFORMS = ["T0", "T1", "T2", "T3"]
NAMES = {
    ("LR", "T0"): "scaled (73)", ("LR", "T1"): "poly 2 (2,774)",
    ("LR", "T2"): "PCA 95% (17)", ("LR", "T3"): "PCA 15 + poly 3 (815)",
    ("SVM", "T0"): "scaled (73)", ("SVM", "T1"): "poly 2 (2,774)",
    ("SVM", "T2"): "+ K-means dist. (93)", ("SVM", "T3"): "PCA 20 + poly 2 (230)",
    ("MLP", "T0"): "(64)", ("MLP", "T1"): "(64, 32)",
    ("MLP", "T2"): "(128, 64, 32)", ("MLP", "T3"): "(256)",
}
BLUE, ORANGE, GREEN = "#1f77b4", "#ff7f0e", "#2ca02c"  # same colors as the notebook figures


def xlabel(model):
    # LR and SVM use C, while the MLP uses alpha, which goes the other way
    return "C (smaller = stronger)" if model != "MLP" else "alpha (larger = stronger)"


def grid(plot_cell, ylabel, fname, legend_handles):
    # Make the 3 x 4 grid, let plot_cell draw each panel, then save the figure to figures/
    fig, axes = plt.subplots(3, 4, figsize=(13, 8.2), sharey="row")
    for i, m in enumerate(MODELS):
        for j, t in enumerate(TRANSFORMS):
            ax = axes[i, j]
            d = df[(df.model == m) & (df.transformation == t)].sort_values("value")
            plot_cell(ax, d)
            ax.set_xscale("log")
            ax.set_title(f"{m} {t}: {NAMES[(m, t)]}", fontsize=9.5)
            ax.grid(alpha=0.3, linewidth=0.6)
            ax.tick_params(labelsize=8)
            # Small cleanups so the 12 panels are easier to read
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if i == 2 or m != "MLP":
                ax.set_xlabel(xlabel(m), fontsize=8)
            if j == 0:
                ax.set_ylabel(f"{m}\n{ylabel}", fontsize=9)
    fig.legend(handles=legend_handles, loc="upper center", ncol=len(legend_handles),
               frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(FIGS / fname, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", FIGS / fname)


def f1_cell(ax, d):
    # Train and validation F1 for one model, with the best validation value circled and written on it
    ax.plot(d.value, d.train_f1, "--s", color=BLUE, lw=1.5, ms=4.5, label="train F1")
    ax.plot(d.value, d.val_f1, "-o", color=ORANGE, lw=2, ms=5, label="validation F1")
    best = d.loc[d.val_f1.idxmax()]
    ax.plot(best.value, best.val_f1, "o", ms=10, mfc="none", mec="black", mew=1.3)
    above = best.train_f1 < best.val_f1  # put the label on the side away from the train line
    ax.annotate(f"{best.val_f1:.4f}", (best.value, best.val_f1), textcoords="offset points",
                xytext=(0, 9 if above else -13), ha="center", fontsize=7.5)


N_NORMAL, N_ATTACK = 2890, 3110  # class counts in the validation set


def err_cell(ax, d):
    # Turn the FPR and recall back into counts of false alarms and missed attacks
    fa = (d.val_fpr * N_NORMAL).round()
    miss = ((1 - d.val_recall) * N_ATTACK).round()
    ax.plot(d.value, fa, "-o", color=BLUE, lw=1.8, ms=4.5)
    ax.plot(d.value, miss, "--s", color=ORANGE, lw=1.8, ms=4.5)
    ax.set_ylim(0, 580)  # same y range in every panel, so they can be compared


# Figure 1, train vs validation F1
h = [plt.Line2D([], [], color=BLUE, ls="--", marker="s", label="train F1"),
     plt.Line2D([], [], color=ORANGE, ls="-", marker="o", label="validation F1"),
     plt.Line2D([], [], color="black", ls="", marker="o", mfc="none", ms=9, label="best validation F1")]
grid(f1_cell, "F1", "report_sweeps_f1.png", h)

# Figure 2, false alarms and missed attacks on validation
h = [plt.Line2D([], [], color=BLUE, ls="-", marker="o", label="false alarms (of 2,890 normal)"),
     plt.Line2D([], [], color=ORANGE, ls="--", marker="s", label="missed attacks (of 3,110 attacks)")]
grid(err_cell, "validation errors", "report_sweeps_errors.png", h)

