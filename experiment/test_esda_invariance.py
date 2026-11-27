"""
JIIS revision, R2.1 / experiment E1: the shrinkage step removed from ESDA changes nothing.

For the first training fold of every evaluation dataset (and optionally all ten folds) this script
compares the submitted implementation (git tag jiis-v1.0, lambda = 0.85) with the revised one:

  * max |mu_v1 - mu_rev| over all class pairs, and the same for lambda in {0.5, 1.0} in v1;
  * whether MIRTPlusResampler(v1) and MIRTPlusResampler(revised) return byte-identical
    resampled training sets (then every published MIRT result is unchanged by construction).

  python test_esda_invariance.py            # first fold of every dataset
  python test_esda_invariance.py --all-folds
"""
import argparse
import importlib.util
import os
import subprocess
import sys
import tempfile
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import benchmark_datasets as bd   # noqa: E402
import baselines                  # noqa: E402
import mirtplus as rev            # noqa: E402


def load_v1(tag='jiis-v1.0'):
    src = subprocess.run(['git', 'show', f'{tag}:experiment/mirtplus.py'], cwd=HERE,
                         capture_output=True, text=True, encoding='utf-8', check=True).stdout
    path = os.path.join(tempfile.mkdtemp(), 'mirtplus_v1.py')
    open(path, 'w', encoding='utf-8').write(src)
    spec = importlib.util.spec_from_file_location('mirtplus_v1', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def mu_array(mu, classes):
    return np.array([[mu[a][b] for b in classes] for a in classes])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--all-folds', action='store_true')
    ap.add_argument('--datasets', default=None)
    ap.add_argument('--out', default=os.path.join(HERE, 'results_revision', 'E1_lambda_invariance.csv'))
    a = ap.parse_args()
    v1 = load_v1()
    names = list(bd.EVAL_DATASETS) if not a.datasets else a.datasets.split(',')
    rows = []
    for name in names:
        X, y = bd.load(name, bd.EVAL_DATASETS)
        splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42).split(X, y))
        for i, (tr, _) in enumerate(splits if a.all_folds else splits[:1]):
            rep, fold = divmod(i, 5)
            Xtr = StandardScaler().fit(X[tr]).transform(X[tr]); ytr = y[tr]
            seed = 1000 * rep + fold
            mu_r, cls, _ = rev.compute_enhanced_similarity(Xtr, ytr, seed=42)
            M_r = mu_array(mu_r, cls)
            diffs = {}
            for lam in (0.5, 0.85, 1.0):
                mu_o, _, _ = v1.compute_enhanced_similarity(Xtr, ytr, lam=lam, seed=42)
                diffs[lam] = float(np.abs(mu_array(mu_o, cls) - M_r).max())
            k = max(1, min(5, baselines._min_k(ytr) - 1))
            Xa, ya = v1.MIRTPlusResampler(seed=seed, k_neighbors=k).fit_resample(Xtr, ytr)
            Xb, yb = rev.MIRTPlusResampler(seed=seed, k_neighbors=k).fit_resample(Xtr, ytr)
            same = Xa.shape == Xb.shape and np.array_equal(Xa, Xb) and np.array_equal(ya, yb)
            maxdiff = float(np.abs(Xa - Xb).max()) if Xa.shape == Xb.shape else float('inf')
            rows.append({'dataset': name, 'rep': rep, 'fold': fold, 'K': len(cls),
                         'maxdiff_mu_lam0.5': diffs[0.5], 'maxdiff_mu_lam0.85': diffs[0.85],
                         'maxdiff_mu_lam1.0': diffs[1.0], 'resample_identical': same,
                         'resample_maxdiff': maxdiff})
            print(f"{name:20s} r{rep}f{fold}  |dmu| {diffs[0.85]:.1e}  identical={same}", flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_csv(a.out, index=False)
    worst = df[[c for c in df if c.startswith('maxdiff_mu')]].to_numpy().max()
    print(f'\nmax |mu_v1 - mu_rev| over all folds and lambdas: {worst:.2e}')
    print(f"resampled sets byte-identical: {int(df.resample_identical.sum())}/{len(df)}; "
          f"max |dX| = {df.resample_maxdiff.max():.2e}")
    ok = worst < 1e-12 and df.resample_maxdiff.max() < 1e-12
    print('E1', 'PASSED' if ok else 'FAILED')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
