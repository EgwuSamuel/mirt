"""
JIIS revision experiments (same protocol as run_extended_benchmark.py: 5-fold stratified CV x 2,
standardisation and resampling on the training fold only, the same 5 classifiers, metrics and seeds).

Groups (--group):
  sens   E3  sensitivity of MIRT to beta, kappa_min (noise_floor), rho (rare_ratio) and eta.
             ESDA is fitted once per fold and reused by every configuration (precomputed=),
             which does not change the random stream; the 'default' configuration is a cached
             copy of MIRT-v1 and must reproduce it exactly (cache check).
             Realised kappa_c per class/config/fold -> <out>/sens/kappa/.
  v2     E4  similarity-steered synthesis (mirt_v2.py), frozen dev-split configuration, with the
             uniform-mu control and the no-cleaning variant.
  cw     E5  class-weighted learning without resampling (class_weight='balanced'; CART, SVM,
             RF, LightGBM - k-NN has no class weights and is not run).
  abl    E6  ablation of MIRT on the 5x2 protocol (submission used 5x1).
Every group also runs the anchors NoResample, SMOTE and MIRT-v1, so comparisons can be made inside
one environment (e.g. Kaggle) and checked against results_ext/.

Per fold one CSV: <out>/<group>/<dataset>__r<rep>f<fold>.csv  (resumable, like the main runner).

  python run_revision.py --group sens --out results_revision --jobs 4 [--max-hours 11]
  python run_revision.py --group cw,v2,abl --datasets glass,ecoli --jobs 2
  python run_revision.py --list sens            # print the configurations of a group
"""
import argparse
import os
import sys
import time
import warnings
import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
warnings.filterwarnings('ignore')

from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler

import baselines
import benchmark_datasets as bd
import run_extended_benchmark as R

ANCHORS = {'NoResample': ('NoResample', None), 'SMOTE': ('SMOTE', None), 'MIRT-v1': ('MIRT-v1', None)}

# ---------------------------------------------------------------- E3 sensitivity grid
DEFAULT = dict(beta=0.15, noise_floor=0.6, rare_ratio=6.0, eta=0.85)
INF = float('inf')


def _tag(p):
    r = 'inf' if p['rare_ratio'] == INF else f"{p['rare_ratio']:g}"
    return f"MIRT[b={p['beta']:g},kmin={p['noise_floor']:g},rho={r},eta={p['eta']:g}]"


def sens_configs():
    cfg = {'MIRT[default,cached]': dict(DEFAULT)}
    for rho in (6.0, INF):
        cfg[_tag(dict(DEFAULT, beta=0.0, rare_ratio=rho))] = dict(DEFAULT, beta=0.0, rare_ratio=rho)
        for beta in (0.15, 0.5, 1.0, 2.0, 5.0):
            for kmin in (0.2, 0.4, 0.6):
                p = dict(DEFAULT, beta=beta, noise_floor=kmin, rare_ratio=rho)
                if p != DEFAULT:
                    cfg[_tag(p)] = p
    for beta, kmin in ((0.15, 0.6), (2.0, 0.4)):            # rho sweep
        for rho in (3.0, 12.0):
            p = dict(DEFAULT, beta=beta, noise_floor=kmin, rare_ratio=rho)
            cfg[_tag(p)] = p
    # similarity switched off entirely: SMOTE with neighbours in the RF-weighted space
    cfg['MIRT[mu-off: b=0,eta=1]'] = dict(DEFAULT, beta=0.0, eta=1.0, rare_ratio=INF)
    return cfg


# ---------------------------------------------------------------- E4 similarity-steered synthesis
# frozen after dev-split pilot round 3 (results_pilot3/pilot_v2_summary.csv)
MIRT_V2_FINAL = dict(similarity='esda', alpha=0.0, guard=False, clean=True,
                     clean_mode='fuzzy_remove', clean_theta=0.5, clean_frac=0.2)
V2_METHODS = {
    'MIRT-v2': ('MIRT-v2', MIRT_V2_FINAL),
    'MIRT-v2[uniform-mu]': ('MIRT-v2', dict(MIRT_V2_FINAL, similarity='uniform')),
    'MIRT-v2[no-clean]': ('MIRT-v2', dict(MIRT_V2_FINAL, clean=False)),
}

# ---------------------------------------------------------------- E6 ablation on 5x2
ABL_VARIANTS = {'Full': {}, '-FeatWeights': dict(feat_weights=False), '-Subgroups': dict(subgroups=False),
                '-Mahalanobis': dict(mahalanobis=False), '-NoiseGate': dict(noise_gate=False),
                '-ConfSteer': dict(conf_steer=False)}
ABL_METHODS = {f'ABL[{v}]': ('MIRT-v1-ablate', kw) for v, kw in ABL_VARIANTS.items()}


def group_methods(group):
    if group == 'sens':
        return {k: ('MIRT-param', v) for k, v in sens_configs().items()}
    if group == 'v2':
        return dict(V2_METHODS)
    if group == 'cw':
        return {'ClassWeighted': ('NoResample', None)}
    if group == 'abl':
        return dict(ABL_METHODS)
    raise ValueError(group)


def cw_classifiers(seed):
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier
    from lightgbm import LGBMClassifier
    return {
        'CART': DecisionTreeClassifier(random_state=seed, class_weight='balanced'),
        'SVM': SVC(C=1.0, gamma='scale', random_state=seed, class_weight='balanced'),
        'RF': RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1, class_weight='balanced'),
        'LGBM': LGBMClassifier(n_estimators=200, learning_rate=0.05, random_state=seed, n_jobs=1,
                               verbose=-1, class_weight='balanced'),
    }


def run_task(dname, rep, fold, tr, te, group, out_dir, registry, deadline=None):
    gdir = os.path.join(out_dir, group)
    os.makedirs(gdir, exist_ok=True)
    path = os.path.join(gdir, f'{dname}__r{rep}f{fold}.csv')
    if os.path.exists(path):
        return path
    if deadline is not None and time.time() > deadline:
        return None
    warnings.filterwarnings('ignore')
    X, y = bd.load(dname, registry)
    sc = StandardScaler().fit(X[tr])
    Xtr, Xte, ytr, yte = sc.transform(X[tr]), sc.transform(X[te]), y[tr].copy(), y[te]
    classes = np.unique(y)
    seed = 1000 * rep + fold
    k = max(1, min(5, baselines._min_k(ytr) - 1))
    methods = {**ANCHORS, **group_methods(group)}

    cache = None
    if group == 'sens':                                   # one ESDA fit per fold, as MIRT-v1 does it
        from mirtplus import compute_enhanced_similarity
        t0 = time.perf_counter()
        mu, _, w = compute_enhanced_similarity(Xtr, ytr, seed=seed)
        cache, t_esda = (mu, w), time.perf_counter() - t0

    rows, kappa_rows = [], []
    for mname, (base, params) in methods.items():
        failed, t0, s = 0, time.perf_counter(), None
        try:
            if base == 'MIRT-param':
                from mirtplus import MIRTPlusResampler
                s = MIRTPlusResampler(seed=seed, k_neighbors=k, precomputed=cache, **params)
            else:
                s = baselines.make(base, seed, ytr, params)
            Xr, yr = (Xtr, ytr) if s is None else s.fit_resample(Xtr, ytr)
            Xr, yr = np.asarray(Xr, dtype=float), np.asarray(yr).astype(int)
            if not np.isfinite(Xr).all() or len(np.unique(yr)) < len(classes):
                raise ValueError('degenerate resample')
        except Exception:
            failed, Xr, yr = 1, Xtr, ytr
        t_res = time.perf_counter() - t0 + (t_esda if base == 'MIRT-param' else 0.0)
        if base == 'MIRT-param' and s is not None and hasattr(s, 'kappa_'):
            for c, kap in s.kappa_.items():
                kappa_rows.append({'dataset': dname, 'rep': rep, 'fold': fold, 'method': mname, 'class': c,
                                   'n_c': int(np.sum(ytr == c)), 'kappa': kap,
                                   'floor_active': s.floor_active_[c], **params})
        clfs = cw_classifiers(seed) if mname == 'ClassWeighted' else R.classifiers(seed)
        for cname, clf in clfs.items():
            try:
                clf.fit(Xr, yr)
                m = R.metrics(yte, clf.predict(Xte), R._scores(clf, Xte), classes)
            except Exception:
                m = {kk: np.nan for kk in ('gmean', 'gmean_ovr', 'bacc', 'f1', 'mcc', 'min_recall', 'auc')}
            rows.append({'dataset': dname, 'rep': rep, 'fold': fold, 'group': group, 'method': mname,
                         'clf': cname, 'failed': failed, 'resample_s': t_res, 'n_train_res': len(yr), **m})
    if kappa_rows:
        kdir = os.path.join(gdir, 'kappa')
        os.makedirs(kdir, exist_ok=True)
        pd.DataFrame(kappa_rows).to_csv(os.path.join(kdir, f'{dname}__r{rep}f{fold}.csv'), index=False)
    tmp = path + '.tmp'
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--group', default='sens', help='comma-separated: sens,v2,cw,abl')
    ap.add_argument('--datasets', default=None)
    ap.add_argument('--out', default=os.path.join(_HERE, 'results_revision'))
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--max-hours', type=float, default=None)
    ap.add_argument('--shard', default=None, help='i/n: run only every n-th fold starting at i (split work '
                                                   'across several Kaggle notebooks)')
    ap.add_argument('--list', default=None)
    ap.add_argument('--keep-awake', action='store_true',
                    help='Windows: ask the OS not to idle-sleep while this process runs (no settings change)')
    a = ap.parse_args()
    if a.keep_awake and os.name == 'nt':
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        print('keep-awake: idle sleep blocked while this run is active', flush=True)
    if a.list:
        for k, v in group_methods(a.list).items():
            print(k, v[1])
        print(len(group_methods(a.list)), 'methods (+3 anchors)')
        return
    deadline = time.time() + 3600 * a.max_hours if a.max_hours else None
    registry = bd.EVAL_DATASETS
    names = list(registry) if not a.datasets else [s.strip() for s in a.datasets.split(',')]
    groups = [g.strip() for g in a.group.split(',')]
    tasks = []
    for dname in names:
        X, y = bd.load(dname, registry)
        rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42)
        for i, (tr, te) in enumerate(rskf.split(X, y)):
            for g in groups:
                tasks.append((dname, i // 5, i % 5, tr, te, g))
    tasks.sort(key=lambda t: (-len(t[3]), t[0], t[1], t[2], t[5]))
    if a.shard:
        i, n = map(int, a.shard.split('/'))
        tasks = tasks[i::n]
    print(f'{len(names)} datasets, groups {groups}, {len(tasks)} fold-tasks -> {a.out}', flush=True)

    from joblib import Parallel, delayed
    t0, done = time.time(), 0
    for _ in Parallel(n_jobs=a.jobs, return_as='generator_unordered')(
            delayed(run_task)(d, r, f, tr, te, g, a.out, registry, deadline) for d, r, f, tr, te, g in tasks):
        done += 1
        if done % 10 == 0 or done == len(tasks):
            el = time.time() - t0
            print(f'  {done}/{len(tasks)}  {el/60:.1f} min, ~{el/done*(len(tasks)-done)/60:.0f} min left', flush=True)

    left = sum(not os.path.exists(os.path.join(a.out, g, f'{d}__r{r}f{f}.csv')) for d, r, f, _, _, g in tasks)
    for g in groups:
        gdir = os.path.join(a.out, g)
        fs = [os.path.join(gdir, f) for f in os.listdir(gdir) if f.endswith('.csv') and '__' in f]
        if fs:
            pd.concat(map(pd.read_csv, fs)).to_csv(os.path.join(gdir, 'ALL_RESULTS.csv'), index=False)
        kdir = os.path.join(gdir, 'kappa')
        if os.path.isdir(kdir):
            ks = [os.path.join(kdir, f) for f in os.listdir(kdir) if '__' in f]
            pd.concat(map(pd.read_csv, ks)).to_csv(os.path.join(gdir, 'ALL_KAPPA.csv'), index=False)
        print(f'{g}: {len(fs)} fold files in {gdir}')
    print('RUN COMPLETE' if left == 0 else f'INCOMPLETE: {left} fold-tasks left - rerun to resume', flush=True)


if __name__ == '__main__':
    main()
