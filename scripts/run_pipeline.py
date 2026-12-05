"""Run the full analysis from the command line.

    python scripts/run_pipeline.py              # real data (downloads ~1 GB)
    python scripts/run_pipeline.py --n 40       # quicker, 40 participants
    python scripts/run_pipeline.py --synthetic  # no download, tests the code
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from nilearn.connectome import vec_to_sym_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dmn_decoding import data, features, model, plots  # noqa: E402
from dmn_decoding.seeds import COORDS, LABELS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None, help="number of participants")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--kind", default="correlation", choices=["correlation", "tangent"])
    ap.add_argument("--permutations", type=int, default=1000)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    if args.synthetic:
        print("Using synthetic data (pipeline test, not a scientific result)")
        series, y = data.simulate_timeseries(n_subjects=args.n or 60)
    else:
        print("Loading developmental fMRI dataset...")
        func, conf, y, _ = data.load_dataset(n_subjects=args.n)
        print(f"{len(func)} participants: {int((y == 0).sum())} children, {int(y.sum())} adults")
        series = data.extract_timeseries(func, conf)

    mats = features.connectivity_matrices(series, kind=args.kind)
    X = features.vectorize(mats)
    names = features.edge_labels(LABELS)
    print(f"Feature matrix: {X.shape[0]} participants x {X.shape[1]} DMN edges")

    res = model.evaluate(X, y, n_permutations=args.permutations)
    print(f"Balanced accuracy: {res['mean']:.3f} +/- {res['std']:.3f} (p = {res['p_value']:.4f})")

    w = model.fit_weights(X, y)
    top = model.top_edges(w, names)
    for n_, v in top:
        print(f"  {n_:>14s}  {v:+.3f}")

    plots.plot_group_matrices(features.connectivity_matrices(series, "correlation"), y, LABELS,
                              out / "group_matrices.png")
    plots.plot_permutation(res, out / "permutation_test.png")
    plots.plot_top_edges(top, out / "top_edges.png")
    if not args.synthetic:
        plots.plot_connectome_on_brain(vec_to_sym_matrix(w, diagonal=np.zeros(len(LABELS))),
                                       COORDS, out / "connectome.png")

    summary = {
        "data": "synthetic" if args.synthetic else "development_fmri",
        "n_participants": int(len(y)),
        "connectivity": args.kind,
        "balanced_accuracy_mean": round(float(res["mean"]), 3),
        "balanced_accuracy_std": round(float(res["std"]), 3),
        "p_value": float(res["p_value"]),
        "top_edges": top,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Figures and summary saved in {out}/")


if __name__ == "__main__":
    main()
