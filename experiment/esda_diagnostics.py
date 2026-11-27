"""
JIIS revision, R2.2 / experiment E2: what the feature weights do inside ESDA, and how often the
pooled subgroup covariances are (near-)singular.

Part 1 (all datasets, first training fold, or --all-folds): for every pair of subgroups from
different classes, as computed by ESDA (same k-means seeds), record
  * rank of the pooled covariance before the ridge, and d;
  * condition number of Sigma + eps*I, and whether np.linalg.solve raised (Euclidean fallback);
  * the distance in the weighted space (ESDA) and the identity check
        delta' D (D S D + eps I)^-1 D delta  ==  delta' (S + eps D^-2)^-1 delta;
  * the distance in the unweighted standardized space with the SAME subgroups and ridge eps,
    i.e. how much the weights change the distance other than through eps.
Per dataset it reports the share of near-singular pairs (rank < d, cond > 1e8), the number of
fallbacks, and the median relative change |d_w - d_unw| / d_unw.

Part 2 (--validity): ESDA validity (Pearson r of mu with 5-fold CART confusion over ordered pairs,
the submission's measure) under eps in {1e-6, 1e-3, 1e-1}, Ledoit-Wolf covariances, and the
Euclidean distance, to test whether a negative r (splice) is a conditioning artefact.

  python esda_diagnostics.py
  python esda_diagnostics.py --validity --datasets splice,kr-vs-k,soybean,wall-robot-nav
"""
import argparse
import math
import os
import sys
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.covariance import LedoitWolf
from sklearn.metrics import silhouette_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import benchmark_datasets as bd                                   # noqa: E402
from mirtplus import _feature_weights, similarity_vs_confusability  # noqa: E402


def subgroup_labels(Xc, m_max=3, seed=42, min_per_cluster=10):
    """Same subgroup search as mirtplus._class_subgroups, returning labels."""
    n = len(Xc)
    max_k = max(1, min(m_max, n // min_per_cluster))
    best_k, best_score = 1, -1.0
    if max_k >= 2 and n >= 2 * min_per_cluster:
        for k in range(2, max_k + 1):
            km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(Xc)
            if len(np.unique(km.labels_)) < 2:
                continue
            try:
                score = silhouette_score(Xc, km.labels_)
            except Exception:
                score = -1.0
            if score > best_score:
                best_score, best_k = score, k
    if best_k == 1:
        return np.zeros(n, dtype=int)
    return KMeans(n_clusters=best_k, random_state=seed, n_init=10).fit(Xc).labels_


def _cov(S, cov_mode):
    if len(S) < 2:
        return np.eye(S.shape[1])
    if cov_mode == 'ledoit-wolf':
        return LedoitWolf().fit(S).covariance_
    return np.cov(S, rowvar=False)


def esda_variant(X, y, eps=1e-6, cov_mode='sample', distance='mahalanobis', seed=42, m_max=3,
                 record=None):
    """ESDA (revised, without the no-op shrinkage) with switchable eps / covariance / distance.
    If `record` is a list, per-pair diagnostics are appended to it."""
    classes = sorted(np.unique(y).tolist())
    d = X.shape[1]
    Xs = StandardScaler().fit_transform(X)
    w = _feature_weights(Xs, y, seed)
    Xw = Xs * np.sqrt(w)
    Dm2 = np.where(w > 0, 1.0 / np.maximum(w, 1e-300), np.inf)
    sub = {}
    for c in classes:
        lab = subgroup_labels(Xw[y == c], m_max=m_max, seed=seed)
        Xc_w, Xc_s = Xw[y == c], Xs[y == c]
        sub[c] = [(Xc_w[lab == g], Xc_s[lab == g]) for g in np.unique(lab)]
    dist, wgt, all_d = {}, {}, []
    for ci in classes:
        for cj in classes:
            for p, (Pw, Ps) in enumerate(sub[ci]):
                for q, (Qw, Qs) in enumerate(sub[cj]):
                    diff = Pw.mean(0) - Qw.mean(0)
                    fallback = False
                    if distance == 'euclidean':
                        dd = float(np.linalg.norm(diff))
                    else:
                        S0 = (np.atleast_2d(_cov(Pw, cov_mode)) + np.atleast_2d(_cov(Qw, cov_mode))) / 2
                        Sig = S0 + eps * np.eye(d)
                        try:
                            dd = float(np.sqrt(max(diff @ np.linalg.solve(Sig, diff), 0)))
                        except np.linalg.LinAlgError:
                            dd, fallback = float(np.linalg.norm(diff)), True
                        if record is not None and ci != cj and (ci, p) < (cj, q):
                            ev = np.linalg.eigvalsh(S0)
                            rank = int(np.sum(ev > ev.max() * d * np.finfo(float).eps)) if ev.max() > 0 else 0
                            cond = float(np.linalg.cond(Sig))
                            # identity check and unweighted distance with the same subgroups
                            Su = (np.atleast_2d(_cov(Ps, cov_mode)) + np.atleast_2d(_cov(Qs, cov_mode))) / 2
                            du = Ps.mean(0) - Qs.mean(0)
                            keep = np.isfinite(Dm2)
                            A = Su[np.ix_(keep, keep)] + np.diag(eps * Dm2[keep])
                            try:
                                d_id = float(np.sqrt(max(du[keep] @ np.linalg.solve(A, du[keep]), 0)))
                                d_unw = float(np.sqrt(max(du @ np.linalg.solve(Su + eps * np.eye(d), du), 0)))
                            except np.linalg.LinAlgError:
                                d_id = d_unw = float('nan')
                            record.append({'ci': ci, 'cj': cj, 'p': p, 'q': q, 'n_p': len(Pw), 'n_q': len(Qw),
                                           'd': d, 'rank': rank, 'cond': cond, 'fallback': fallback,
                                           'dist_w': dd, 'dist_identity': d_id, 'dist_unweighted': d_unw})
                    dist[(ci, cj, p, q)] = dd
                    wgt[(ci, cj, p, q)] = len(Pw) * len(Qw)
                    if ci != cj:
                        all_d.append(dd)
    med = np.median(all_d) if all_d else 1.0
    alpha = 1.0 / med if med > 0 else 1.0
    raw = {}
    for ci in classes:
        for cj in classes:
            num = den = 0.0
            for p in range(len(sub[ci])):
                for q in range(len(sub[cj])):
                    num += wgt[(ci, cj, p, q)] * math.exp(-alpha * dist[(ci, cj, p, q)])
                    den += wgt[(ci, cj, p, q)]
            raw[(ci, cj)] = num / den
    od = [raw[(a, b)] for a in classes for b in classes if a != b]
    lo, hi = min(od), max(od)
    rng = hi - lo if hi > lo else 1.0
    mu = {a: {b: (1.0 if a == b else (raw[(a, b)] - lo) / rng) for b in classes} for a in classes}
    return mu, classes, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', default=None)
    ap.add_argument('--all-folds', action='store_true')
    ap.add_argument('--validity', action='store_true')
    ap.add_argument('--outdir', default=os.path.join(HERE, 'results_revision'))
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    names = list(bd.EVAL_DATASETS) if not a.datasets else a.datasets.split(',')

    if not a.validity:
        pair_rows, summ = [], []
        for name in names:
            X, y = bd.load(name, bd.EVAL_DATASETS)
            splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42).split(X, y))
            for i, (tr, _) in enumerate(splits if a.all_folds else splits[:1]):
                Xtr = StandardScaler().fit(X[tr]).transform(X[tr])
                rec = []
                esda_variant(Xtr, y[tr], record=rec)
                for r in rec:
                    r.update(dataset=name, split=i)
                pair_rows += rec
                R = pd.DataFrame(rec)
                rel = (R.dist_w - R.dist_unweighted).abs() / R.dist_unweighted.replace(0, np.nan)
                idg = (R.dist_w - R.dist_identity).abs() / R.dist_w.replace(0, np.nan)
                summ.append({'dataset': name, 'split': i, 'd': X.shape[1], 'pairs': len(R),
                             'share_rank_deficient': float((R['rank'] < R.d).mean()),
                             'share_cond_gt_1e8': float((R.cond > 1e8).mean()),
                             'median_cond': float(R.cond.median()), 'max_cond': float(R.cond.max()),
                             'fallbacks': int(R.fallback.sum()),
                             'median_rel_change_weighting': float(rel.median()),
                             'max_identity_error': float(idg.max())})
                s = summ[-1]
                print(f"{name:20s} d={s['d']:3d} pairs={s['pairs']:4d} rank<d {s['share_rank_deficient']:.0%} "
                      f"cond>1e8 {s['share_cond_gt_1e8']:.0%} fallbacks={s['fallbacks']} "
                      f"weighting changes d by {s['median_rel_change_weighting']:.1e} (median)", flush=True)
        pd.DataFrame(pair_rows).to_csv(os.path.join(a.outdir, 'E2_covariance_pairs.csv'), index=False)
        pd.DataFrame(summ).to_csv(os.path.join(a.outdir, 'E2_covariance_summary.csv'), index=False)
        return

    variants = {'eps=1e-6 (default)': dict(eps=1e-6), 'eps=1e-3': dict(eps=1e-3), 'eps=1e-1': dict(eps=1e-1),
                'Ledoit-Wolf': dict(cov_mode='ledoit-wolf'), 'Euclidean': dict(distance='euclidean')}
    rows = []
    for name in names:
        X, y = bd.load(name, bd.EVAL_DATASETS)
        Xs = StandardScaler().fit_transform(X)
        for vname, kw in variants.items():
            mu, cls, _ = esda_variant(Xs, y, **kw)
            r, rho = similarity_vs_confusability(Xs, y, mu, cls)
            rows.append({'dataset': name, 'variant': vname, 'pearson': r, 'spearman': rho})
            print(f'{name:20s} {vname:20s} r={r:+.2f} rho={rho:+.2f}', flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.outdir, 'E2_validity_conditioning.csv'), index=False)


if __name__ == '__main__':
    main()
