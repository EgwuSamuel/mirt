"""
mirt_v2.py - MIRT v2: similarity-guarded multiclass oversampling.

What changes from v1 (mirtplus.py)
----------------------------------
In v1 the inter-class similarity mu only scaled the interpolation step inside
[0.85, 1], so synthesis was almost SMOTE. In v2, mu decides *where* synthetic
examples may be placed:

1. Confusability-aware seed weighting.  For a seed x of class c with k-NN
   label fractions f_j(x), its local confusability threat is
        t(x) = sum_{j != c} w_cj f_j(x),      w_cj = mu_cj ** eta
   and its sampling weight is max(w_min, 1 - alpha t(x)) (alpha > 0 avoids
   seeds inside confusable regions, alpha < 0 favours them, alpha = 0 is
   uniform as in SMOTE).

2. Similarity-weighted placement guard.  Each candidate
        x_new = x_s + delta (x_n - x_s),   delta ~ U(0, 1)
   is checked against the k nearest *original* training examples. If its
   risk r(x_new) = sum_{j != c} w_cj f_j(x_new) exceeds tau, delta is halved
   (the point is pulled back toward its seed) up to `retries` times. Synthetic
   points therefore stay out of regions owned by classes that c is confusable
   with, which is the behaviour v1 claimed but did not implement.

3. Similarity-aware cleaning (applied BEFORE synthesis; synthesis then runs on
   the cleaned set).
   clean_mode='crisp'  : an example of a larger class j whose neighbourhood mass
                         from smaller classes, weighted by mu_jc, is >= clean_theta
                         is removed (up to clean_frac of class j).
   clean_mode='fuzzy_remove' / 'fuzzy_translate' : fuzzy-relational cleaning.
       Every training example x_i of class j gets distance-weighted fuzzy k-NN
       memberships u(x_i) (Keller labels of its neighbours, self excluded). Its
       degree of intrusion into a smaller, confusable class is the sup-min
       composition
            iota(x_i) = max_{c : n_c < n_j} min( mu_jc , u_c(x_i) ).
       The clean_theta alpha-cut of this fuzzy set selects the intruders (at most
       clean_frac of class j, most intrusive first). 'fuzzy_remove' deletes them;
       'fuzzy_translate' moves each one away from the mean of its neighbours of
       the most-intruded class c*:   x_i <- x_i + iota(x_i) (x_i - m_{c*}(x_i)).

Similarity estimators (`similarity=`)
  'esda'     - full ESDA from v1 (RF feature weights, subgroups, Mahalanobis)
  'lite'     - ESDA with a single subgroup per class (no k-means / silhouette)
  'conf'     - empirical confusability from an inner 3-fold k-NN on the
               training fold (no test data involved)
  'uniform'  - all off-diagonal mu = 1 (ablation: guard without similarity)

Fuzzy-relational mode (`fuzzy=True`, soft-computing formulation)
  mu is a reflexive, symmetric fuzzy relation on the classes (a fuzzy proximity
  relation). Each point receives fuzzy class memberships u(x) by fuzzy k-NN
  (Keller, Gray & Givens 1985): training points get Keller's initialisation
  u_j(x_i) = 0.51 + 0.49 f_j(x_i) if j = y_i else 0.49 f_j(x_i), and a new point
  inherits the inverse-squared-distance weighted memberships of its k nearest
  training points (fuzzifier m = 2). The confusability risk of placing a class-c
  point at x is the sup-min composition of the class relation with u(x):
        rho_c(x) = max_{j != c} min( mu_cj , u_j(x) )
  Seed weights use 1 - alpha * rho_c(seed) and, instead of a hard threshold, every
  candidate is pulled toward its seed by its acceptance degree:
        delta <- delta * (1 - rho_c(x_new))      (repeated `retries` times)

All neighbourhood computations are done in the RF-feature-weighted
standardized space of ESDA (Eq. 3 of the paper); 'uniform' and 'conf' use the
plain standardized space.
"""
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors, KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import confusion_matrix

from mirtplus import compute_enhanced_similarity


def _mu_matrix(mu_dict, classes):
    K = len(classes)
    M = np.ones((K, K))
    for a, ci in enumerate(classes):
        for b, cj in enumerate(classes):
            M[a, b] = mu_dict[ci][cj]
    return M


def _confusion_similarity(Xs, y_idx, K, seed):
    """Symmetrised, min-max normalised inner-CV k-NN confusion (training fold only)."""
    min_count = np.bincount(y_idx, minlength=K).min()
    n_splits = int(max(2, min(3, min_count)))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    yp = cross_val_predict(KNeighborsClassifier(5), Xs, y_idx, cv=cv)
    C = confusion_matrix(y_idx, yp, labels=range(K)).astype(float)
    C /= np.maximum(C.sum(axis=1, keepdims=True), 1)
    S = (C + C.T) / 2
    off = S[~np.eye(K, dtype=bool)]
    lo, hi = off.min(), off.max()
    M = (S - lo) / (hi - lo) if hi > lo else np.ones_like(S)
    np.fill_diagonal(M, 1.0)
    return M


class MIRTv2:
    def __init__(self, similarity='esda', k=5, alpha=1.0, eta=1.0, w_min=0.1,
                 guard=True, tau=0.5, retries=3, clean=False, clean_frac=0.1,
                 clean_theta=0.6, clean_mode='crisp', m_max=3, lam=0.85, fuzzy=False,
                 step_cap=1.0, seed=42):
        self.similarity = similarity
        self.k = k
        self.alpha = alpha
        self.eta = eta
        self.w_min = w_min
        self.guard = guard
        self.tau = tau
        self.retries = retries
        self.clean = clean
        self.clean_frac = clean_frac
        self.clean_theta = clean_theta
        self.clean_mode = clean_mode
        self.m_max = m_max
        self.lam = lam
        self.fuzzy = fuzzy
        self.step_cap = step_cap
        self.seed = seed

    # -- similarity ---------------------------------------------------------
    def _similarity(self, X, y_idx, K):
        Xs = StandardScaler().fit_transform(X)
        if self.similarity in ('esda', 'lite'):
            m_max = self.m_max if self.similarity == 'esda' else 1
            mu, cls, w = compute_enhanced_similarity(X, y_idx, m_max=m_max, lam=self.lam,
                                                     seed=self.seed)
            return _mu_matrix(mu, cls), Xs * np.sqrt(w)
        if self.similarity == 'conf':
            return _confusion_similarity(Xs, y_idx, K, self.seed), Xs
        if self.similarity == 'uniform':
            return np.ones((K, K)), Xs
        raise ValueError(self.similarity)

    # -- main -----------------------------------------------------------------
    def fit_resample(self, X, y):
        rng = np.random.default_rng(self.seed)
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        classes, y_idx = np.unique(y, return_inverse=True)
        K = len(classes)
        counts = np.bincount(y_idx, minlength=K)

        M, Z = self._similarity(X, y_idx, K)        # M[c, j] = mu_cj ; Z = metric space
        self.mu_ = M
        W = np.where(np.eye(K, dtype=bool), 0.0, np.clip(M, 0, 1) ** self.eta)

        kk = min(self.k, len(y) - 1)
        if self.clean:
            X, Z, y_idx = self._clean(X, Z, y_idx, counts, W, kk, rng)
            counts = np.bincount(y_idx, minlength=K)
        nn_all, F, U = self._neighbourhood(Z, y_idx, K, kk)

        out_X, out_y = [X], [y_idx]
        target = counts.max()
        self.n_guarded_ = 0
        for c in range(K):
            need = target - counts[c]
            if need <= 0:
                continue
            idx_c = np.where(y_idx == c)[0]
            n_c = len(idx_c)
            if n_c < 2:
                out_X.append(X[rng.choice(idx_c, need)]); out_y.append(np.full(need, c))
                continue
            # 1. confusability-aware seed weights
            if self.fuzzy:
                threat = np.minimum(W[c][None, :], F[idx_c]).max(axis=1)   # sup-min
            else:
                threat = F[idx_c] @ W[c]
            sw = np.maximum(self.w_min, 1.0 - self.alpha * threat)
            sw = sw / sw.sum()
            # same-class neighbours
            kc = min(self.k, n_c - 1)
            nb_c = NearestNeighbors(n_neighbors=kc + 1).fit(Z[idx_c]) \
                .kneighbors(Z[idx_c], return_distance=False)[:, 1:]
            s = rng.choice(n_c, size=need, p=sw)
            t = nb_c[s, rng.integers(0, kc, size=need)]
            delta = rng.uniform(0, self.step_cap, size=need)
            xs, xn = X[idx_c[s]], X[idx_c[t]]
            zs, zn = Z[idx_c[s]], Z[idx_c[t]]
            # 2. similarity-weighted placement guard (vectorised)
            if self.guard and self.fuzzy:
                for _ in range(self.retries + 1):
                    zc = zs + delta[:, None] * (zn - zs)
                    dist, nb = nn_all.kneighbors(zc, n_neighbors=kk)
                    wgt = 1.0 / (dist ** 2 + 1e-12)
                    u = (wgt[:, :, None] * U[nb]).sum(axis=1) / wgt.sum(axis=1, keepdims=True)
                    rho = np.minimum(W[c][None, :], u).max(axis=1)              # sup-min
                    if (rho < 1e-3).all():
                        break
                    delta *= (1.0 - rho)
                    self.n_guarded_ += int((rho >= 1e-3).sum())
            elif self.guard:
                active = np.arange(need)
                for _ in range(self.retries + 1):
                    zc = zs[active] + delta[active, None] * (zn[active] - zs[active])
                    nb = nn_all.kneighbors(zc, n_neighbors=kk, return_distance=False)
                    frac = np.zeros((len(active), K))
                    np.add.at(frac, (np.repeat(np.arange(len(active)), kk),
                                     y_idx[nb].ravel()), 1.0 / kk)
                    risk = frac @ W[c]
                    bad = risk > self.tau
                    if not bad.any():
                        break
                    active = active[bad]
                    delta[active] *= 0.5
                    self.n_guarded_ += int(bad.sum())
            syn = xs + delta[:, None] * (xn - xs)
            out_X.append(syn); out_y.append(np.full(need, c))

        X_res = np.vstack(out_X)
        y_res = classes[np.concatenate(out_y)]
        perm = rng.permutation(len(y_res))
        return X_res[perm], y_res[perm]

    @staticmethod
    def _neighbourhood(Z, y_idx, K, kk):
        """k-NN label fractions F, Keller fuzzy labels U and the fitted index."""
        n = len(y_idx)
        nn_all = NearestNeighbors(n_neighbors=kk + 1).fit(Z)
        nbr = nn_all.kneighbors(Z, return_distance=False)[:, 1:]
        F = np.zeros((n, K))
        np.add.at(F, (np.repeat(np.arange(n), kk), y_idx[nbr].ravel()), 1.0 / kk)
        U = 0.49 * F                                  # Keller, Gray & Givens (1985)
        U[np.arange(n), y_idx] += 0.51
        return nn_all, F, U

    def _clean(self, X, Z, y_idx, counts, W, kk, rng):
        """Similarity-aware cleaning of larger classes inside confusable smaller ones."""
        K = len(counts)
        nn_all, F, U = self._neighbourhood(Z, y_idx, K, kk)
        if self.clean_mode == 'crisp':
            score = np.zeros(len(y_idx))
            for j in range(K):
                smaller = counts < counts[j]
                idx_j = np.where(y_idx == j)[0]
                if smaller.any():
                    score[idx_j] = F[idx_j][:, smaller] @ W[j][smaller]
            target_cls = None
        else:
            dist, nbr = nn_all.kneighbors(Z)
            dist, nbr = dist[:, 1:], nbr[:, 1:]
            wgt = 1.0 / (dist ** 2 + 1e-12)
            u = (wgt[:, :, None] * U[nbr]).sum(axis=1) / wgt.sum(axis=1, keepdims=True)
            smaller = counts[None, :] < counts[y_idx][:, None]          # (n, K)
            comp = np.where(smaller, np.minimum(W[y_idx], u), 0.0)      # sup-min terms
            score = comp.max(axis=1)
            target_cls = comp.argmax(axis=1)
            self.intrusion_ = score
        sel = np.zeros(len(y_idx), dtype=bool)
        for j in range(K):
            idx_j = np.where(y_idx == j)[0]
            cand = idx_j[score[idx_j] >= self.clean_theta]
            cap = int(self.clean_frac * len(idx_j))
            if len(cand) and cap:
                sel[cand[np.argsort(-score[cand])[:cap]]] = True
        self.n_cleaned_ = int(sel.sum())
        if self.clean_mode == 'fuzzy_translate':
            X, Z = X.copy(), Z.copy()
            for i in np.where(sel)[0]:
                c_star = target_cls[i]
                nb = nbr[i][y_idx[nbr[i]] == c_star]
                if len(nb):
                    X[i] = X[i] + score[i] * (X[i] - X[nb].mean(axis=0))
                    Z[i] = Z[i] + score[i] * (Z[i] - Z[nb].mean(axis=0))
            return X, Z, y_idx
        keep = ~sel
        return X[keep], Z[keep], y_idx[keep]
