import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dmn_decoding import data, features, model  # noqa: E402
from dmn_decoding.seeds import LABELS  # noqa: E402


def test_feature_shape():
    series, y = data.simulate_timeseries(n_subjects=20)
    X = features.vectorize(features.connectivity_matrices(series))
    assert X.shape == (20, len(LABELS) * (len(LABELS) - 1) // 2)
    assert len(features.edge_labels(LABELS)) == X.shape[1]


def test_detects_planted_effect():
    series, y = data.simulate_timeseries(n_subjects=60, effect=0.8)
    X = features.vectorize(features.connectivity_matrices(series))
    res = model.evaluate(X, y, n_permutations=50)
    assert res["mean"] > 0.7 and res["p_value"] < 0.05


def test_chance_with_no_effect():
    series, y = data.simulate_timeseries(n_subjects=60, effect=0.0, seed=3)
    X = features.vectorize(features.connectivity_matrices(series))
    res = model.evaluate(X, y, n_permutations=50)
    assert res["mean"] < 0.75


def test_adults_have_higher_coupling_in_simulation():
    series, y = data.simulate_timeseries(n_subjects=60, effect=0.8)
    m = features.mean_within_dmn(features.connectivity_matrices(series))
    assert m[y == 1].mean() > m[y == 0].mean()
    assert np.isfinite(m).all()
