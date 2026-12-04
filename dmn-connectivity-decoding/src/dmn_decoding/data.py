"""Load the open developmental fMRI dataset and extract DMN time series.

Dataset: Richardson et al. (2018), children (3-12 y) and adults watching a short
Pixar movie in the scanner. nilearn downloads a preprocessed version (~1 GB for
all 155 participants) the first time it is used.
"""

import numpy as np
from nilearn import datasets
from nilearn.maskers import NiftiSpheresMasker

from .seeds import COORDS

TR = 2.0  # repetition time of this dataset, in seconds


def load_dataset(n_subjects=None, data_dir=None):
    """Download (once) and return file paths, confounds and labels.

    Returns
    -------
    func : list of str           4D fMRI files, one per participant
    confounds : list of str      motion/noise regressors, one per participant
    y : np.ndarray               1 = adult, 0 = child
    phenotypic : pandas.DataFrame
    """
    data = datasets.fetch_development_fmri(n_subjects=n_subjects, data_dir=data_dir)
    pheno = data.phenotypic
    y = (pheno["Child_Adult"].to_numpy() == "adult").astype(int)
    return data.func, data.confounds, y, pheno


def make_masker(radius=8):
    """Sphere masker: average signal in an 8 mm sphere around each DMN seed.

    Cleaning steps applied to every time series:
    detrending, band-pass filter 0.01-0.1 Hz (the range where intrinsic
    network fluctuations live) and z-scoring.
    """
    return NiftiSpheresMasker(
        seeds=COORDS,
        radius=radius,
        allow_overlap=True,
        detrend=True,
        standardize="zscore_sample",
        low_pass=0.1,
        high_pass=0.01,
        t_r=TR,
    )


def extract_timeseries(func, confounds, masker=None, verbose=True):
    """Return a list of (n_timepoints, n_regions) arrays, one per participant."""
    masker = masker or make_masker()
    series = []
    for i, (img, conf) in enumerate(zip(func, confounds)):
        series.append(masker.fit_transform(img, confounds=conf))
        if verbose and (i + 1) % 10 == 0:
            print(f"  extracted {i + 1}/{len(func)} participants")
    return series


def simulate_timeseries(n_subjects=60, n_timepoints=168, n_regions=11, effect=0.6, seed=0):
    """Synthetic data for testing the pipeline without downloading anything.

    'Adults' get a stronger shared DMN component (higher within-network
    coupling), mimicking the developmental strengthening of DMN connectivity.
    """
    rng = np.random.default_rng(seed)
    y = np.array([0, 1] * (n_subjects // 2))
    series = []
    for label in y:
        shared = rng.standard_normal((n_timepoints, 1))
        weight = 0.3 + effect * label + 0.1 * rng.standard_normal(n_regions)
        ts = shared * weight + rng.standard_normal((n_timepoints, n_regions))
        series.append((ts - ts.mean(0)) / ts.std(0))
    return series, y
