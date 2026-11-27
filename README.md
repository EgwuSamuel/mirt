# MIRT

MIRT (Multiclass Informative Resampling Technique) is an oversampler for imbalanced data with more than two
classes. It works like SMOTE: every smaller class is filled up to the size of the largest one with synthetic
examples placed between an example and one of its same-class neighbours. In addition, MIRT estimates how
similar the classes are to each other (ESDA, the Enhanced Similarity Degree Algorithm) and how difficult each
example is, and uses both to keep synthetic examples of noisy, easily confused classes closer to their seeds.

This repository contains the code and all raw results of the article *MIRT: A Systematic Evaluation of
Similarity-Guided Oversampling for Multiclass Imbalanced Classification*.

## Install

Python 3.13 was used. From the repository folder:

```
pip install -r experiment/requirements-benchmark.txt
pip install --no-deps -r experiment/requirements-nodeps.txt
```

## Use MIRT on your own data

MIRT follows the `fit_resample` convention of imbalanced-learn. Run Python from the `experiment` folder:

```python
from sklearn.datasets import load_wine
from mirtplus import MIRTPlusResampler

X, y = load_wine(return_X_y=True)
X_res, y_res = MIRTPlusResampler(seed=0).fit_resample(X, y)   # every class now has the size of the largest
```

Resample the training data only, never the test data.

## Rerun the experiments

All commands run from the `experiment` folder. The datasets are downloaded from OpenML on first use.

```
python run_extended_benchmark.py --jobs 3                  # main comparison: 18 methods, 32 datasets, 5 classifiers
python run_revision.py --group abl,cw,v2,sens --jobs 6     # ablation, class weighting, MIRT-v2, sensitivity
python test_esda_invariance.py
python esda_diagnostics.py --validity
python diagnostic_validity.py --boot 100 --jobs 2          # ESDA against simpler similarity estimators
python make_assets.py                                      # all tables, figures and numbers -> paper_assets/
```

The full run takes several hours on a laptop; `run_revision.py` can be stopped and restarted and continues
where it left off. The results used in the article are already included (`results_ext/`, `results_revision/`),
so `make_assets.py` can be run on its own.

Notes:

* To work offline, save the preprocessed datasets once with `benchmark_datasets.export(folder)` and set the
  environment variable `MIRT_DATA_DIR` to that folder.
* The MC-CCR, MC-RBO and SWIM code of their authors is not included because it has no licence. Obtain
  `mc_ccr_algorithms.py`, `mc_rbo_algorithms.py` and `swim_maha.py` from the authors of the cited papers and
  put them in `experiment/third_party/`; everything else runs without them.

## Folders

| Folder / file | Content |
|---|---|
| `experiment/mirtplus.py` | MIRT and ESDA |
| `experiment/mirt_v2.py` | MIRT-v2 (similarity-guided cleaning) |
| `experiment/baselines.py` | the 17 baselines and class weighting |
| `experiment/results_ext/` | per-fold results of the main comparison |
| `experiment/results_revision/` | per-fold results of the additional experiments |
| `experiment/third_party/` | the multi-imbalance code used for SOUP, MDO and Static-SMOTE (with its licence) |
