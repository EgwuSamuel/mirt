"""
JIIS revision, experiments E7 + E8 (R2.4, R2.5): how well does ESDA, and how well do simpler
estimators, predict how classifiers confuse the classes?

Targets (E8). For each dataset and each of the 5 benchmark classifiers (k-NN, CART, SVM, RF, LightGBM,
same settings as the benchmark, no resampling, standardisation fitted on the training folds), the
confusion matrix is accumulated over 5-fold stratified CV x 2 repeats (the benchmark splits) and
row-normalised: gamma_ij = share of class-i test examples predicted as j. Because the similarity
estimators are symmetric, the primary unit is the UNORDERED pair {i,j} with the symmetrised
confusion (gamma_ij + gamma_ji) / 2 (K(K-1)/2 pairs). 'consensus' is the mean over the 5 classifiers.
The submission's measure (ESDA vs 5-fold CART, ordered pairs) is reproduced as target 'CART-ordered-v1'.

Reference ceilings. 'split-half(<clf>)': the classifier's confusion from repeat 0 used to predict the
same classifier's confusion from repeat 1 (how reproducible the target itself is). 'CART-confusion':
the CART confusion used as a predictor of the other classifiers' confusion (what a practitioner gets
from one quick cross-validated tree).

Estimators (E7), all computed on the whole dataset, like the target, without any classifier:
  ESDA                 revised ESDA (mirtplus.compute_enhanced_similarity)
  ESDA-noRF            ESDA with uniform feature weights          \
  ESDA-noSubgroups     ESDA with one subgroup per class            } ablation variants (R2.4: report
  ESDA-Euclidean       ESDA with Euclidean subgroup distances     /  ESDA validity in the ablation)
  Centroid-Euclidean   exp(-alpha d) of Euclidean class-centroid distance, standardised features
  Centroid-Mahalanobis exp(-alpha d) of class-centroid Mahalanobis distance, pooled within-class cov.
  SOUP                 min(n_i, n_j) / max(n_i, n_j), the class similarity used by SOUP
                       (multi_imbalance/resampling/soup.py) - depends on class sizes only
  kNN-overlap          share of the 5 nearest neighbours of class-i examples that belong to j,
                       symmetrised (training data only, no classifier is fitted)
  F1-overlap           1 / (1 + max_f Fisher discriminant ratio) on the two-class subset
  N1                   share of the two-class subset's points joined to the other class in the
                       Euclidean minimum spanning tree
  N3                   leave-one-out 1-NN error on the two-class subset
  R-value              Oh (2011) overlap: share of points with more than theta = 3 of their k = 7
                       nearest neighbours in the other class (two-class subset)
(exp(-alpha d) uses the median heuristic alpha = 1 / median distance, as ESDA does; Spearman and
Kendall correlations do not depend on this monotone transform.)

Uncertainty. Per dataset, B stratified 80% subsamples of the examples (without replacement, so that
no duplicate points distort the nearest-neighbour measures) recompute ESDA and the cheap estimators
(targets fixed at their 10-fold average), giving a percentile 95% interval of every correlation. Across datasets, summaries (median r and its bootstrap CI over datasets, Wilcoxon tests
of ESDA against each alternative) are produced by the analysis step (make_assets.py).

Output (results_revision/E7/):
  corr_<dataset>.csv       one row per (estimator, target): n_pairs, pearson, spearman, kendall,
                           p_at_1, p_at_3, and bootstrap CI columns
  sim_<dataset>.npz        every estimator's matrix and every target matrix (for figures)
  time_<dataset>.csv       estimator run times

  python diagnostic_validity.py --jobs 4 --boot 100
  python diagnostic_validity.py --datasets wine,glass --boot 10 --jobs 2
"""
import argparse
import os
import sys
import time
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, spearmanr, kendalltau
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict
from sklearn.metrics import confusion_matrix
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import benchmark_datasets as bd                       # noqa: E402
import run_extended_benchmark as R                    # noqa: E402
from mirtplus import compute_enhanced_similarity      # noqa: E402
from mirtplus_ablation import compute_similarity_ablate  # noqa: E402

CLFS = ['KNN', 'CART', 'SVM', 'RF', 'LGBM']


# ------------------------------------------------------------------ helpers
def _dict_to_mat(mu, classes):
    return np.array([[mu[a][b] for b in classes] for a in classes], dtype=float)


def _exp_sim(D):
    """exp(-alpha d) with the median heuristic over the off-diagonal entries (as in ESDA)."""
    K = len(D)
    off = D[~np.eye(K, dtype=bool)]
    med = np.median(off)
    alpha = 1.0 / med if med > 0 else 1.0
    S = np.exp(-alpha * D)
    np.fill_diagonal(S, 1.0)
    return S


def upper(M):
    i, j = np.triu_indices(len(M), 1)
    return M[i, j]


def sym(M):
    return (M + M.T) / 2.0


# ------------------------------------------------------------------ estimators
def est_esda(X, y, **kw):
    mu, cls, _ = compute_enhanced_similarity(X, y, seed=42)
    return _dict_to_mat(mu, cls)


def est_esda_ablate(X, y, **flags):
    mu, cls, _ = compute_similarity_ablate(X, y, seed=42, **flags)
    return _dict_to_mat(mu, cls)


def est_centroid_euclid(Xs, y, K):
    C = np.array([Xs[y == c].mean(0) for c in range(K)])
    return _exp_sim(cdist(C, C))


def est_centroid_maha(Xs, y, K, eps=1e-6):
    C = np.array([Xs[y == c].mean(0) for c in range(K)])
    R_ = np.vstack([Xs[y == c] - C[c] for c in range(K)])
    S = np.cov(R_, rowvar=False) + eps * np.eye(Xs.shape[1])
    Si = np.linalg.pinv(S)
    D = np.sqrt(np.maximum(cdist(C, C, 'mahalanobis', VI=Si), 0) ** 2)
    return _exp_sim(D)


def est_soup(y, K):
    n = np.bincount(y, minlength=K).astype(float)
    return np.minimum.outer(n, n) / np.maximum.outer(n, n)


def est_knn_overlap(Xs, y, K, k=5):
    _, idx = NearestNeighbors(n_neighbors=k + 1).fit(Xs).kneighbors(Xs)
    lab = y[idx[:, 1:]]
    M = np.zeros((K, K))
    for c in range(K):
        Lc = lab[y == c]
        M[c] = [np.mean(Lc == j) for j in range(K)]
    S = sym(M)
    np.fill_diagonal(S, 1.0)
    return S


def _pairwise(Xs, y, K, fn):
    S = np.ones((K, K))
    for i in range(K):
        for j in range(i + 1, K):
            m = (y == i) | (y == j)
            S[i, j] = S[j, i] = fn(Xs[m], (y[m] == j).astype(int))
    return S


def _f1_overlap(X, b):
    a, c = X[b == 0], X[b == 1]
    num = (a.mean(0) - c.mean(0)) ** 2
    den = a.var(0) + c.var(0)
    with np.errstate(divide='ignore', invalid='ignore'):
        r = np.where(den > 0, num / den, np.where(num > 0, np.inf, 0.0))
    return 1.0 / (1.0 + np.max(r))


def _n1(X, b):
    T = minimum_spanning_tree(cdist(X, X)).tocoo()
    on_border = np.zeros(len(b), dtype=bool)
    cross = b[T.row] != b[T.col]
    on_border[T.row[cross]] = True
    on_border[T.col[cross]] = True
    return float(on_border.mean())


def _n3(X, b):
    _, idx = NearestNeighbors(n_neighbors=2).fit(X).kneighbors(X)
    return float(np.mean(b[idx[:, 1]] != b))


def _rvalue(X, b, k=7, theta=3):
    kk = min(k, len(b) - 1)
    _, idx = NearestNeighbors(n_neighbors=kk + 1).fit(X).kneighbors(X)
    other = (b[idx[:, 1:]] != b[:, None]).sum(1)
    return float(np.mean(other > theta))


def all_estimators(X, y, K, cheap_only=False):
    """Return {name: KxK similarity}, {name: seconds}. X raw (ESDA standardises itself)."""
    Xs = StandardScaler().fit_transform(X)
    out, tm = {}, {}

    def run(name, f):
        t0 = time.perf_counter()
        out[name] = f()
        tm[name] = time.perf_counter() - t0

    run('ESDA', lambda: est_esda(X, y))
    if not cheap_only:
        run('ESDA-noRF', lambda: est_esda_ablate(X, y, feat_weights=False))
        run('ESDA-noSubgroups', lambda: est_esda_ablate(X, y, subgroups=False))
        run('ESDA-Euclidean', lambda: est_esda_ablate(X, y, mahalanobis=False))
    run('Centroid-Euclidean', lambda: est_centroid_euclid(Xs, y, K))
    run('Centroid-Mahalanobis', lambda: est_centroid_maha(Xs, y, K))
    run('SOUP', lambda: est_soup(y, K))
    run('kNN-overlap', lambda: est_knn_overlap(Xs, y, K))
    run('F1-overlap', lambda: _pairwise(Xs, y, K, _f1_overlap))
    run('N3', lambda: _pairwise(Xs, y, K, _n3))
    run('R-value', lambda: _pairwise(Xs, y, K, _rvalue))
    if not cheap_only:
        run('N1', lambda: _pairwise(Xs, y, K, _n1))
    return out, tm


# ------------------------------------------------------------------ targets
def confusion_targets(X, y, K):
    """Row-normalised confusion per classifier, per repeat (5x2 CV, benchmark splits)."""
    C = {(c, r): np.zeros((K, K)) for c in CLFS for r in (0, 1)}
    for i, (tr, te) in enumerate(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42).split(X, y)):
        rep, fold = divmod(i, 5)
        sc = StandardScaler().fit(X[tr])
        Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        for cname, clf in R.classifiers(1000 * rep + fold).items():
            clf.fit(Xtr, y[tr])
            C[(cname, rep)] += confusion_matrix(y[te], clf.predict(Xte), labels=range(K))
    norm = lambda M: M / np.maximum(M.sum(1, keepdims=True), 1)
    T = {c: norm(C[(c, 0)] + C[(c, 1)]) for c in CLFS}
    half = {c: (norm(C[(c, 0)]), norm(C[(c, 1)])) for c in CLFS}
    return T, half


def corr_row(s, t, S_mat=None, T_mat=None):
    """Correlations over unordered pairs plus top-pair agreement."""
    row = {'n_pairs': len(s)}
    ok = len(s) >= 3 and np.ptp(s) > 0 and np.ptp(t) > 0
    row['pearson'] = pearsonr(s, t)[0] if ok else np.nan
    row['spearman'] = spearmanr(s, t)[0] if ok else np.nan
    row['kendall'] = kendalltau(s, t)[0] if ok else np.nan
    top_t = set(np.argsort(-t, kind='stable')[:1])
    row['p_at_1'] = float(int(np.argmax(s)) in top_t) if ok else np.nan
    if len(s) >= 6 and ok:
        row['p_at_3'] = len(set(np.argsort(-s, kind='stable')[:3]) & set(np.argsort(-t, kind='stable')[:3])) / 3
    else:
        row['p_at_3'] = np.nan
    return row


def run_dataset(name, outdir, B, seed=0):
    path = os.path.join(outdir, f'corr_{name}.csv')
    if os.path.exists(path):
        return path
    warnings.filterwarnings('ignore')
    X, y = bd.load(name, bd.EVAL_DATASETS)
    K = int(y.max()) + 1
    t0 = time.perf_counter()
    T, half = confusion_targets(X, y, K)
    t_targets = time.perf_counter() - t0
    targets = {c: sym(T[c]) for c in CLFS}
    targets['consensus'] = np.mean([targets[c] for c in CLFS], axis=0)

    S, tm = all_estimators(X, y, K)
    rows = []
    for en, Sm in S.items():
        for tn, Tm in targets.items():
            rows.append({'dataset': name, 'K': K, 'estimator': en, 'target': tn, **corr_row(upper(Sm), upper(Tm))})
    # reference ceilings
    for c in CLFS:
        a, b = half[c]
        rows.append({'dataset': name, 'K': K, 'estimator': f'split-half({c})', 'target': c,
                     **corr_row(upper(sym(a)), upper(sym(b)))})
        if c != 'CART':
            rows.append({'dataset': name, 'K': K, 'estimator': 'CART-confusion', 'target': c,
                         **corr_row(upper(targets['CART']), upper(targets[c]))})
    rows.append({'dataset': name, 'K': K, 'estimator': 'CART-confusion', 'target': 'consensus-without-CART',
                 **corr_row(upper(targets['CART']),
                            upper(np.mean([targets[c] for c in CLFS if c != 'CART'], axis=0)))})
    # the submission's measure: ESDA vs 5-fold CART, ordered pairs
    yp = cross_val_predict(DecisionTreeClassifier(random_state=42), X, y, cv=5)
    G = confusion_matrix(y, yp, labels=range(K)).astype(float)
    G /= np.maximum(G.sum(1, keepdims=True), 1)
    off = ~np.eye(K, dtype=bool)
    s_o, g_o = S['ESDA'][off], G[off]
    rows.append({'dataset': name, 'K': K, 'estimator': 'ESDA', 'target': 'CART-ordered-v1', 'n_pairs': int(off.sum()),
                 'pearson': pearsonr(s_o, g_o)[0] if np.ptp(g_o) > 0 else np.nan,
                 'spearman': spearmanr(s_o, g_o)[0] if np.ptp(g_o) > 0 else np.nan})
    df = pd.DataFrame(rows)

    # stratified 80% subsampling without replacement (a bootstrap with replacement would create
    # duplicate points, which bias every nearest-neighbour measure): interval of each estimator's
    # correlation with the targets held fixed. ESDA ablation variants and N1 are not resampled (cost).
    if B > 0:
        rng = np.random.default_rng(seed)
        boot = {}
        for b in range(B):
            idx = np.concatenate([rng.choice(np.where(y == c)[0], size=max(6, int(0.8 * np.sum(y == c))),
                                             replace=False) for c in range(K)])
            Sb, _ = all_estimators(X[idx], y[idx], K, cheap_only=True)
            for en, Sm in Sb.items():
                for tn, Tm in targets.items():
                    s, t = upper(Sm), upper(Tm)
                    ok = np.ptp(s) > 0 and np.ptp(t) > 0 and len(s) >= 3
                    boot.setdefault((en, tn), []).append((pearsonr(s, t)[0] if ok else np.nan,
                                           spearmanr(s, t)[0] if ok else np.nan))
        lo, hi, slo, shi = {}, {}, {}, {}
        for key, v in boot.items():
            v = np.array(v, dtype=float)
            if len(v) and np.isfinite(v[:, 0]).sum() >= 0.8 * B:
                lo[key], hi[key] = np.nanpercentile(v[:, 0], [2.5, 97.5])
                slo[key], shi[key] = np.nanpercentile(v[:, 1], [2.5, 97.5])
        k = list(zip(df.estimator, df.target))
        df['pearson_lo'] = [lo.get(x, np.nan) for x in k]
        df['pearson_hi'] = [hi.get(x, np.nan) for x in k]
        df['spearman_lo'] = [slo.get(x, np.nan) for x in k]
        df['spearman_hi'] = [shi.get(x, np.nan) for x in k]
        df['boot_B'] = B
    np.savez_compressed(os.path.join(outdir, f'sim_{name}.npz'),
                        **{f'S__{k}': v for k, v in S.items()}, **{f'T__{k}': v for k, v in targets.items()})
    pd.DataFrame([{'dataset': name, 'estimator': k, 'seconds': v} for k, v in tm.items()] +
                 [{'dataset': name, 'estimator': 'targets(5 clf x 10 folds)', 'seconds': t_targets}]
                 ).to_csv(os.path.join(outdir, f'time_{name}.csv'), index=False)
    tmp = path + '.tmp'
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', default=None)
    ap.add_argument('--out', default=os.path.join(HERE, 'results_revision', 'E7'))
    ap.add_argument('--boot', type=int, default=100)
    ap.add_argument('--jobs', type=int, default=2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    names = list(bd.EVAL_DATASETS) if not a.datasets else a.datasets.split(',')
    names.sort(key=lambda n: -len(bd.load(n, bd.EVAL_DATASETS)[1]))
    from joblib import Parallel, delayed
    t0 = time.time()
    for i, p in enumerate(Parallel(n_jobs=a.jobs, return_as='generator_unordered')(
            delayed(run_dataset)(n, a.out, a.boot) for n in names), 1):
        print(f'  {i}/{len(names)} {os.path.basename(p)}  {(time.time()-t0)/60:.1f} min', flush=True)
    df = pd.concat(pd.read_csv(os.path.join(a.out, f'corr_{n}.csv')) for n in names)
    df.to_csv(os.path.join(a.out, 'ALL_CORR.csv'), index=False)
    main_t = df[df.target == 'consensus']
    summ = main_t.groupby('estimator').agg(median_r=('pearson', 'median'), median_rho=('spearman', 'median'),
                                            positive=('pearson', lambda v: int((v > 0).sum())),
                                            p_at_1=('p_at_1', 'mean')).sort_values('median_r', ascending=False)
    print('\nconsensus target (mean symmetrised confusion of 5 classifiers), unordered pairs:')
    print(summ.round(3).to_string())
    print('\nceilings (median Pearson):')
    print(df[df.estimator.str.startswith(('split-half', 'CART-confusion'))]
          .groupby(['estimator', 'target']).pearson.median().round(3).to_string())
    print('E7 COMPLETE', flush=True)


if __name__ == '__main__':
    main()
