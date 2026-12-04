"""Figures."""

import matplotlib.pyplot as plt
import numpy as np


def plot_group_matrices(mats, y, labels, path=None):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    child, adult = mats[y == 0].mean(0), mats[y == 1].mean(0)
    for ax, m, title, cmap, lim in [
        (axes[0], child, "Children: mean connectivity", "RdBu_r", 1),
        (axes[1], adult, "Adults: mean connectivity", "RdBu_r", 1),
        (axes[2], adult - child, "Adults minus children", "PuOr_r", 0.4),
    ]:
        m = m.copy()
        np.fill_diagonal(m, 0)
        im = ax.imshow(m, cmap=cmap, vmin=-lim, vmax=lim)
        ax.set_xticks(range(len(labels)), labels, rotation=90)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def plot_permutation(result, path=None):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(result["perm_scores"], bins=30, color="0.75", label="shuffled labels")
    ax.axvline(result["mean"], color="crimson", lw=2,
               label=f"real labels: {result['mean']:.2f} (p = {result['p_value']:.3f})")
    ax.axvline(result["chance"], color="k", ls="--", lw=1, label="chance")
    ax.set_xlabel("Balanced accuracy (10-fold CV)")
    ax.set_ylabel("Count")
    ax.legend(frameon=False)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def plot_top_edges(top, path=None):
    names, w = zip(*top[::-1])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(names, w, color=["#b2182b" if v > 0 else "#2166ac" for v in w])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Classifier weight (positive = stronger in adults)")
    ax.set_title("Most informative DMN connections")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def plot_connectome_on_brain(weights_matrix, coords, path=None, threshold="90%"):
    """Draw the informative edges on a glass brain (needs nilearn plotting)."""
    from nilearn import plotting
    display = plotting.plot_connectome(
        weights_matrix, coords, edge_threshold=threshold,
        title="Edges that distinguish adults from children",
    )
    if path:
        display.savefig(path, dpi=150)
    return display
