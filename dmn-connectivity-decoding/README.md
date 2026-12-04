# Decoding age group from Default Mode Network connectivity

A small, fully reproducible machine-learning analysis of open fMRI data in Python.
It asks whether functional connectivity **within the Default Mode Network (DMN)** is enough to tell children from adults.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR-USERNAME/dmn-connectivity-decoding/blob/main/notebooks/dmn_decoding.ipynb)

## Background
The DMN (medial prefrontal cortex, posterior cingulate, angular gyrus, medial temporal lobe) supports self-referential thought, autobiographical memory and mentalising, and its internal coupling strengthens across development. This project extends my Master's thesis on the DMN and the neurobiology of self-reflection from the literature to hands-on analysis of neural data.

## Data
`development_fmri` (Richardson et al., 2018): 122 children (3–12 years) and 33 adults watching a short animated movie. A preprocessed version is downloaded automatically by [nilearn](https://nilearn.github.io) (~1 GB).

## Method
| Step | What | Tool |
|---|---|---|
| Regions | 11 DMN seeds (Andrews-Hanna et al., 2010), 8 mm spheres | `NiftiSpheresMasker` |
| Cleaning | detrending, motion/noise confound regression, 0.01–0.1 Hz band-pass, z-scoring | nilearn |
| Features | Pearson correlation between all region pairs → 55 connections | `ConnectivityMeasure` |
| Group test | mean within-DMN coupling, children vs adults (Welch t-test) | SciPy |
| Classifier | standardisation + L2 logistic regression | scikit-learn |
| Validation | 10-fold stratified cross-validation, balanced accuracy, 1,000-permutation test | scikit-learn |
| Interpretation | classifier weights per connection, glass-brain connectome | nilearn |

## Results
*Run the notebook, then fill in this section with your numbers and the figures saved in `results/`.*

- Balanced accuracy: **…** (chance = 0.50), permutation p = **…**
- Most informative connections: **…**

## How to run
**Google Colab (no installation):** click the badge above and run all cells.

**Locally:**
```bash
pip install -r requirements.txt
python scripts/run_pipeline.py --n 40         # quick run on 40 participants
python scripts/run_pipeline.py                # all 155 participants
python scripts/run_pipeline.py --synthetic    # test the code on simulated data
pytest tests                                  # unit tests on simulated data
```

## Repository structure
```
src/dmn_decoding/   seeds.py     DMN coordinates
                    data.py      loading, time-series extraction, simulation
                    features.py  connectivity matrices and feature vectors
                    model.py     classifier, cross-validation, permutation test
                    plots.py     figures
scripts/            run_pipeline.py   full analysis from the command line
notebooks/          dmn_decoding.ipynb   guided walkthrough
tests/              tests on simulated data
```

## Limitations
Residual head motion differs with age; data come from movie watching rather than rest; groups are unbalanced; seeds are a simplified, mostly left-hemisphere DMN; classifier weights are descriptive, not causal.

## References
- Andrews-Hanna, J. R., Reidler, J. S., Sepulcre, J., Poulin, R., & Buckner, R. L. (2010). Functional-anatomic fractionation of the brain's default network. *Neuron, 65*(4), 550–562.
- Richardson, H., Lisandrelli, G., Riobueno-Naylor, A., & Saxe, R. (2018). Development of the social brain from age three to twelve years. *Nature Communications, 9*, 1027.
- Abraham, A., et al. (2014). Machine learning for neuroimaging with scikit-learn. *Frontiers in Neuroinformatics, 8*, 14.

---
Self-directed learning project, December 2026. Code written with the help of an AI coding assistant; analyses run, reviewed and interpreted by the author.
