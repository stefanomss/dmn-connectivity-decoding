"""Turn time series into connectivity features."""

import numpy as np
from nilearn.connectome import ConnectivityMeasure, sym_matrix_to_vec


def connectivity_matrices(series, kind="correlation"):
    """One (n_regions x n_regions) matrix per participant.

    kind="correlation": Pearson correlation between every pair of regions.
    kind="tangent": correlations expressed relative to the group mean,
    often more accurate for classification (Dadi et al., 2019).
    """
    measure = ConnectivityMeasure(kind=kind, standardize="zscore_sample")
    return measure.fit_transform(series)


def vectorize(matrices):
    """Keep the unique edges (lower triangle, no diagonal).

    With 11 regions this gives 11*10/2 = 55 features per participant.
    """
    return sym_matrix_to_vec(matrices, discard_diagonal=True)


def edge_labels(labels):
    """Names like 'PCC-aMPFC' in the same order as `vectorize`."""
    n = len(labels)
    return [f"{labels[i]}-{labels[j]}" for i in range(n) for j in range(i)]


def mean_within_dmn(matrices):
    """Average off-diagonal correlation: one 'overall DMN coupling' score."""
    n = matrices.shape[1]
    mask = ~np.eye(n, dtype=bool)
    return np.array([m[mask].mean() for m in matrices])
