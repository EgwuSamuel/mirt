"""
Generate every table (LaTeX), results figure (EPS + PDF + 600-dpi PNG) and quoted number of the revised
JIIS manuscript directly from the experiment outputs. No number in the paper is typed by hand, and every
qualitative statement in the text is checked against the data (the script stops if one fails).

Inputs
  results_ext/ALL_RESULTS.csv            main benchmark (17 baselines; 5x2 CV; 5 classifiers)
  results_revision/{abl,cw,v2,sens}/     revision runs (run_revision.py); every group re-runs the anchors
                                         NoResample, SMOTE and MIRT-v1 on the same folds
  results_revision/E1_*, E2_*            lambda invariance and covariance diagnostics
  results_revision/E7/                   diagnostic comparison (diagnostic_validity.py)
  results_ext/tables/T_*.csv             worked example and cost profile
Outputs
  tab_*.tex, Fig2-Fig6 (.eps/.pdf/.png), FigS1, numbers.tex (LaTeX macros), numbers.json, esm_*.csv
  python make_assets.py
"""
import contextlib
import glob
import io
import json
import os
import re
import sys
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import friedmanchisquare, wilcoxon, norm, studentized_range

HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.isdir(os.path.join(HERE, 'results_ext')):          # repository: experiment/make_assets.py
    EXP, OUT = HERE, os.path.join(HERE, 'paper_assets')
else:                                                         # authors' manuscript folder
    EXP = os.path.join(HERE, '..', 'mirtplus-api', 'experiment')
    OUT = HERE
OUT = os.environ.get('MIRT_OUT', OUT)
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, EXP)
import benchmark_datasets as bd                      # noqa: E402
import dataset_level_stats as dls                    # noqa: E402
from dataset_level_stats import holm                 # noqa: E402
import baycomp                                       # noqa: E402

REV = os.path.join(EXP, 'results_revision')
plt.rcParams.update({'font.family': 'Arial', 'font.size': 8, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'pdf.fonttype': 42, 'ps.fonttype': 42})
BLUE, GREY, INK, MUTED, DARK = '#2a78d6', '#a9a8a3', '#0b0b0b', '#52514e', '#1f1f1f'
CLFS = ['KNN', 'CART', 'SVM', 'RF', 'LGBM']
CLF_LABEL = {'KNN': 'k-NN', 'CART': 'CART', 'SVM': 'SVM', 'RF': 'RF', 'LGBM': 'LightGBM'}
WORDS = {0: 'none', 1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six', 7: 'seven', 8: 'eight',
         9: 'nine', 10: 'ten', 11: 'eleven', 12: 'twelve', 13: 'thirteen', 14: 'fourteen', 15: 'fifteen',
         16: 'sixteen', 17: 'seventeen'}
ORD = {1: 'first', 2: 'second', 3: 'third', 4: 'fourth', 5: 'fifth', 6: 'sixth', 7: 'seventh', 8: 'eighth',
       9: 'ninth', 10: 'tenth', 11: 'eleventh', 12: 'twelfth', 13: 'thirteenth', 14: 'fourteenth',
       15: 'fifteenth', 16: 'sixteenth', 17: 'seventeenth', 18: 'eighteenth'}
FALLBACK = ['ADASYN', 'KMeans-SMOTE']                 # resamplers that fail on some folds (marked with a dagger)
RECENT = ['MDO', 'SOUP', 'MC-CCR', 'MC-RBO', 'SWIM', 'KNNOR', 'Static-SMOTE']
num, mac, claims = {}, {}, {}


def word(n):
    return WORDS.get(n, str(n))


def nice(names):
    names = [('no resampling' if n == 'No resampling' else n) for n in names]
    if not names:
        return 'none'
    return names[0] if len(names) == 1 else ', '.join(names[:-1]) + ' and ' + names[-1]


def tex_escape(s):
    return s.replace('_', r'\_').replace('&', r'\&').replace('%', r'\%')


def label(m):
    return tex_escape(m) + (r'$^{\dagger}$' if m in FALLBACK else '')


def write(name, body):
    if name.endswith('.tex'):   # typographic minus for negative numbers in table cells
        body = re.sub(r'(?<=[\s&\[(])-(?=\d)', '$-$', body)
    open(os.path.join(OUT, name), 'w', encoding='utf-8').write(body)


def quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def ranks(P):
    return P.rank(axis=1, ascending=False).mean()


FAST = os.environ.get('MIRT_FAST') == '1'           # development only: fewer Monte-Carlo samples


def bayes(a, b, rope=0.01, n=200000):
    n = 20000 if FAST else n
    return baycomp.two_on_multiple(np.asarray(a), np.asarray(b), rope=rope, nsamples=n, random_state=0)


def hodges_lehmann(d, alpha=0.05):
    """Hodges-Lehmann estimate of the median paired difference with the distribution-free CI
    obtained from the Wilcoxon signed-rank statistic (normal approximation of its critical value)."""
    d = np.asarray(d, float); n = len(d)
    w = np.sort([(d[i] + d[j]) / 2 for i in range(n) for j in range(i, n)])
    M = len(w)
    c = int(np.floor(M / 2 - norm.ppf(1 - alpha / 2) * np.sqrt(n * (n + 1) * (2 * n + 1) / 24)))
    c = max(c, 1)
    return float(np.median(w)), float(w[c - 1]), float(w[M - c])


def tost(d, margin=0.01):
    """Two one-sided Wilcoxon signed-rank tests of equivalence within +-margin; returns max(p1, p2)."""
    d = np.asarray(d, float)
    p1 = wilcoxon(d + margin, alternative='greater', zero_method='zsplit').pvalue
    p2 = wilcoxon(d - margin, alternative='less', zero_method='zsplit').pvalue
    return float(max(p1, p2))


def wtl(d, tol=0.002):
    d = np.asarray(d)
    return f"{int((d > tol).sum())}/{int((np.abs(d) <= tol).sum())}/{int((d < -tol).sum())}"


def save(fig, name):
    for ext, kw in [('eps', {}), ('pdf', {}), ('png', {'dpi': 600})]:
        fig.savefig(os.path.join(OUT, f'{name}.{ext}'), bbox_inches='tight', facecolor='white', **kw)
    plt.close(fig)


PARTIAL = os.environ.get('MIRT_PARTIAL') == '1'      # development only: use the datasets finished so far


def load_group(g):
    files = sorted(glob.glob(os.path.join(REV, g, '*__r[0-9]f[0-9].csv')))
    assert PARTIAL or len(files) == 320, f'group {g}: {len(files)}/320 fold-tasks finished - rerun run_revision.py'
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


# ======================================================================= data
V2OLD = ['MIRT-v2', 'MIRT-v2-Lite', 'MIRT-v2[uniform-mu]', 'MIRT-v2[crisp-clean]', 'MIRT-v2[no-clean]']
RENAME = {'MIRT-v1': 'MIRT', 'NoResample': 'No resampling'}
base = pd.read_csv(os.path.join(EXP, 'results_ext', 'ALL_RESULTS.csv'))
base = base[~base.method.isin(V2OLD)].copy()
R = {g: load_group(g) for g in ['abl', 'cw', 'v2', 'sens']}
KEY = ['dataset', 'rep', 'fold', 'clf']
if PARTIAL:
    done = set.intersection(*[set(n for n, c in Rg.groupby('dataset').fold.count().items()
                                  if Rg[Rg.dataset == n][['rep', 'fold']].drop_duplicates().shape[0] == 10) for Rg in R.values()])
    R = {g: Rg[Rg.dataset.isin(done)] for g, Rg in R.items()}
    base = base[base.dataset.isin(done)]
    print('PARTIAL MODE:', len(done), 'datasets', sorted(done))
COLS = KEY + ['method', 'failed', 'resample_s', 'gmean', 'bacc', 'f1', 'mcc', 'auc', 'min_recall']

# --- anchors: the revision re-ran NoResample, SMOTE and MIRT on identical folds in every group
anchor = {}
for g, Rg in R.items():
    for m in ['NoResample', 'SMOTE', 'MIRT-v1']:
        a = Rg[Rg.method == m].set_index(KEY).gmean.sort_index()
        b = base[base.method == m].set_index(KEY).gmean.sort_index()
        anchor[(g, m)] = float((a - b.loc[a.index]).abs().max())
num['anchor_max_abs_diff'] = {f'{g}/{m}': v for (g, m), v in anchor.items()}
groups_equal = all(np.allclose(R[g][R[g].method == 'MIRT-v1'].set_index(KEY).gmean.sort_index(),
                               R['abl'][R['abl'].method == 'MIRT-v1'].set_index(KEY).gmean.sort_index())
                   for g in R)
claims['MIRT anchor identical in all four revision groups'] = groups_equal
anc_rows, anc_ds, anc_set, anc_arg = 0, 0.0, set(), None
for m in ['NoResample', 'SMOTE']:
    a = R['abl'][R['abl'].method == m].set_index(KEY).gmean.sort_index()
    b = base[base.method == m].set_index(KEY).gmean.sort_index().loc[a.index]
    d = a - b
    anc_rows += int((d.abs() > 1e-9).sum())
    anc_set |= set(d[d.abs() > 1e-9].index.get_level_values('dataset'))
    dm = d.groupby(level='dataset').mean().abs()
    if dm.max() > anc_ds:
        anc_ds, anc_arg = float(dm.max()), (m, dm.idxmax())
num['anchor_rows_differing'] = anc_rows; num['anchor_max_dataset_diff'] = anc_ds
num['anchor_datasets'] = sorted(anc_set); num['anchor_argmax'] = list(anc_arg)
# text: differences only on cmc, flare, car, nursery, kr-vs-k and fo-theorem-proving (nearest-neighbour ties);
# the largest dataset-mean difference is flare without resampling (one fold missed a class in the published run)
claims['anchor differences confined to the six datasets named in the text'] =     anc_set <= {'cmc', 'flare', 'car', 'nursery', 'kr-vs-k', 'fo-theorem-proving'}
claims['largest anchor difference is flare without resampling'] = anc_arg == ('NoResample', 'flare')
mirt_drift = R['abl'][R['abl'].method == 'MIRT-v1'].set_index(KEY).gmean.sort_index() - \
    base[base.method == 'MIRT-v1'].set_index(KEY).gmean.sort_index()
drift_ds = sorted(mirt_drift[mirt_drift.abs() > 1e-9].index.get_level_values('dataset').unique().tolist())
num['mirt_drift_datasets'] = drift_ds
num['mirt_drift_dataset_mean_max'] = float(mirt_drift.groupby(level='dataset').mean().abs().max())

# --- main table data: the 17 published baselines + MIRT recomputed with the revised code (no lambda)
mirt_rev = R['abl'][R['abl'].method == 'MIRT-v1'][COLS].copy()
df = pd.concat([base[base.method != 'MIRT-v1'][COLS], mirt_rev], ignore_index=True)
df['method'] = df['method'].replace(RENAME)
METHODS = sorted(df.method.unique())
assert len(METHODS) == 18 and (PARTIAL or len(df) == 18 * 320 * 5)
cw = R['cw'][R['cw'].method == 'ClassWeighted'][COLS].copy()
meta = bd.describe(sorted(df.dataset.unique()), bd.EVAL_DATASETS)
HARD = meta.loc[meta.hard, 'dataset'].tolist()
KOF = meta.set_index('dataset').K


def per_ds(metric, clf=None, subset=None, data=None):
    d = df if data is None else data
    d = d if clf is None else d[d.clf == clf]
    P = d.groupby(['dataset', 'method'])[metric].mean().unstack()
    return P.loc[subset] if subset is not None else P


# ======================================================================= Table: datasets
m = meta.sort_values('IR').reset_index(drop=True)
rows = [f"{tex_escape(r.dataset)} & {r.openml_id} & {r.n} & {r.d} & {r.K} & {r.IR:.1f} & "
        f"{'$\\checkmark$' if r.hard else ''} \\\\" for r in m.itertuples()]
half = (len(rows) + 1) // 2
L_, R_ = rows[:half], rows[half:] + [r'\\'] * (2 * half - len(rows))
body = '\n'.join(f"{a[:-3]} & {b[:-3] if b != chr(92)*2 else '& & & & & &'} \\\\" for a, b in zip(L_, R_))
write('tab_datasets.tex', r"""\begin{table}[t]
\caption{The 32 benchmark datasets (OpenML identifiers; characteristics computed from the
preprocessed data). $n$: examples, $d$: features after encoding, $K$: classes, IR: imbalance
ratio, H: hard regime (IR $\geq 8$ and $K \geq 5$)}\label{tab:datasets}
\centering\scriptsize\setlength{\tabcolsep}{1.3pt}
\begin{tabular}{@{}lrrrrrc lrrrrrc@{}}
\toprule
Dataset & ID & $n$ & $d$ & $K$ & IR & H & Dataset & ID & $n$ & $d$ & $K$ & IR & H\\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\end{table}
""")
mac.update({'NDatasets': len(meta), 'NHard': len(HARD), 'NDown': int((meta.n >= 3990).sum()),
            'IRmin': f'{meta.IR.min():.1f}', 'IRmax': f'{meta.IR.max():.1f}',
            'Kmin': int(meta.K.min()), 'Kmax': int(meta.K.max()),
            'NKthree': int((meta.K == 3).sum()), 'NKfour': int((meta.K <= 4).sum())})

# ======================================================================= overall comparison
G = per_ds('gmean')
r_all, pw_all = quiet(dls.analyse, G, 'MIRT')
pw_all = pw_all.set_index('baseline')
Ghard = per_ds('gmean', subset=HARD)
r_hard, pw_hard = quiet(dls.analyse, Ghard, 'MIRT')
pw_hard = pw_hard.set_index('baseline')
rank_tab = pd.DataFrame({c: ranks(per_ds('gmean', c)) for c in CLFS})
rank_tab['All'] = r_all
rank_tab['Hard'] = r_hard
order = rank_tab['All'].sort_values().index.tolist()
means = pd.DataFrame({k: per_ds(k).mean() for k in ['gmean', 'bacc', 'f1', 'mcc', 'auc']})
chi2, pF = friedmanchisquare(*[G[c] for c in G.columns])
k_, N_ = G.shape[1], G.shape[0]
cd = studentized_range.ppf(0.95, k_, np.inf) / np.sqrt(2) * np.sqrt(k_ * (k_ + 1) / (6.0 * N_))
ff = (N_ - 1) * chi2 / (N_ * (k_ - 1) - chi2)

lines = []
best = {c: rank_tab[c].min() for c in rank_tab}
bestm = {c: means[c].max() for c in means}
for mth in order:
    cells = [label(mth) if mth != 'MIRT' else r'\textbf{MIRT}']
    for c in ['All'] + CLFS + ['Hard']:
        v = f'{rank_tab.loc[mth, c]:.2f}'
        cells.append(r'\textbf{' + v + '}' if np.isclose(rank_tab.loc[mth, c], best[c]) else v)
    for c in ['gmean', 'bacc', 'f1', 'mcc']:
        v = f'{means.loc[mth, c]:.3f}'
        cells.append(r'\textbf{' + v + '}' if np.isclose(means.loc[mth, c], bestm[c]) else v)
    lines.append(' & '.join(cells) + r' \\')
write('tab_main.tex', r"""\begin{table}[t]
\caption{Average ranks on G-mean (1 = best; datasets are the unit) pooled over the five classifiers
(All), per classifier (LGBM: LightGBM) and on the 11 hard-regime datasets (Hard), followed by the mean
over datasets of G-mean, balanced accuracy (BAcc), macro-F1 (F1) and MCC. Methods are ordered by the
pooled rank; the best value in each column is in bold. $^{\dagger}$: the resampler failed on some
folds (ADASYN """ + f"{100 * df[df.method == 'ADASYN'].failed.mean():.0f}" + r"""\%, KMeans-SMOTE """ +
      f"{100 * df[df.method == 'KMeans-SMOTE'].failed.mean():.0f}" + r"""\% of the folds), which then used the
original training data}\label{tab:main}
\centering\scriptsize\setlength{\tabcolsep}{1.2pt}
\begin{tabular}{@{}l rrrrrrr rrrr@{}}
\toprule
 & \multicolumn{7}{c}{Average rank (G-mean)} & \multicolumn{4}{c}{Mean over datasets}\\
\cmidrule(lr){2-8}\cmidrule(l){9-12}
Method & All & k-NN & CART & SVM & RF & LGBM & Hard & G-mean & BAcc & F1 & MCC\\
\midrule
""" + '\n'.join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# --- A2: effect sizes, equivalence tests and Bayesian posteriors
pw = []
for b in [x for x in order if x != 'MIRT']:
    d = (G['MIRT'] - G[b]).values
    hl, lo, hi = hodges_lehmann(d)
    p2 = wilcoxon(d, zero_method='zsplit').pvalue
    pr = wilcoxon(-d, alternative='greater', zero_method='zsplit').pvalue
    pw.append({'baseline': b, 'mean_diff': d.mean(), 'hl': hl, 'hl_lo': lo, 'hl_hi': hi, 'W/T/L': wtl(d),
               'p_one': pw_all.loc[b, 'wilcoxon_p'], 'p_rev': pr, 'p_two': p2, 'p_tost': tost(d),
               'P(better)': pw_all.loc[b, 'P(better)'], 'P(rope)': pw_all.loc[b, 'P(rope)'],
               'P(worse)': pw_all.loc[b, 'P(worse)']})
PW = pd.DataFrame(pw).set_index('baseline')
PW['holm_one'] = holm(PW.p_one); PW['holm_rev'] = holm(PW.p_rev)
PW['holm_two'] = holm(PW.p_two); PW['holm_tost'] = holm(PW.p_tost)
lines = []
for b, a in PW.iterrows():
    star = lambda p: r'$^{\ast}$' if p < 0.05 else ''
    lines.append(f"{label(b)} & {a.mean_diff:+.3f} & {a.hl:+.3f} [{a.hl_lo:+.3f}, {a.hl_hi:+.3f}] & {a['W/T/L']} & "
                 f"{a.holm_one:.3f}{star(a.holm_one)} & {a.holm_rev:.2f} & {a.holm_tost:.3f}{star(a.holm_tost)} & "
                 f"{a['P(better)']:.2f}/{a['P(rope)']:.2f}/{a['P(worse)']:.2f} \\\\")
write('tab_pairwise.tex', r"""\begin{table}[t]
\caption{MIRT versus each baseline on G-mean (datasets are the unit, $N=32$). $\Delta$: mean difference
MIRT $-$ baseline; HL: Hodges--Lehmann estimate of the median difference with its 95\% confidence
interval; W/T/L: datasets won, tied ($|\Delta|\leq 0.002$) and lost by MIRT. Holm-corrected $p$-values
over the 17 comparisons: one-sided Wilcoxon test that MIRT is better ($p_{>}$) and that the baseline is
better ($p_{<}$), and the two one-sided tests (TOST) of equivalence within $\pm 0.01$ ($p_{\equiv}$;
$^{\ast}$: $p<0.05$). P(b/e/w): Bayesian signed-rank posterior probabilities that MIRT is better,
practically equivalent (ROPE $\pm 0.01$) or worse}\label{tab:pairwise}
\centering\scriptsize\setlength{\tabcolsep}{0.5pt}
\begin{tabular}{@{}l r c r rrr c@{}}
\toprule
Baseline & $\Delta$ & HL [95\% CI] & W/T/L & $p_{>}$ & $p_{<}$ & $p_{\equiv}$ & P(b/e/w)\\
\midrule
""" + '\n'.join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
sig_all = PW.index[PW.holm_one < 0.05].tolist()
sig_rev = PW.index[PW.holm_rev < 0.05].tolist()
tost_eq = PW.index[PW.holm_tost < 0.05].tolist()
rope_eq = PW.index[PW['P(rope)'] >= 0.95].tolist()
undecided = [b for b in PW.index if b not in sig_all and b not in tost_eq]
sig_hard = pw_hard.index[pw_hard.holm_p < 0.05].tolist()

# ROPE sensitivity (for the methods closest to MIRT) and power of the Wilcoxon test with N = 32
ROPE_SENS = [b for b in ['SMOTE', 'SMOTE-Tomek', 'ProWSyn', 'MC-CCR', 'SMOTE-ENN'] if b in PW.index]
rope_sens = {b: {r: float(bayes(G['MIRT'], G[b], rope=r, n=100000)[1]) for r in (0.005, 0.01, 0.02)} for b in ROPE_SENS}
rng = np.random.default_rng(0)
d0 = (G['MIRT'] - G['SMOTE']).values
d0 = d0 - np.median(d0)


def power(delta, alpha, B=2000):
    hits = 0
    for _ in range(B):
        s = rng.choice(d0, size=len(d0), replace=True) + delta
        hits += wilcoxon(s, alternative='greater', zero_method='zsplit').pvalue < alpha
    return hits / B


grid = np.round(np.arange(0.0, 0.0301, 0.0005), 4)
mde = {}
for name, alpha in [('unadjusted', 0.05), ('holm_strictest', 0.05 / 17)]:
    mde[name] = next((float(dl) for dl in grid if power(dl, alpha, 150 if FAST else 1000) >= 0.8), float('nan'))
num['power_mde'] = mde
num['rope_sensitivity'] = rope_sens

# other metrics: rank and two-sided Holm in both directions
other = {}
for met in ['gmean', 'bacc', 'f1', 'mcc', 'auc']:
    P = per_ds(met)
    rr = ranks(P).sort_values()
    bl = [b for b in P.columns if b != 'MIRT']
    p_better = holm([wilcoxon(P['MIRT'], P[b], alternative='greater', zero_method='zsplit').pvalue for b in bl])
    p_worse = holm([wilcoxon(P[b], P['MIRT'], alternative='greater', zero_method='zsplit').pvalue for b in bl])
    other[met] = {'rank': float(rr['MIRT']), 'position': int(list(rr.index).index('MIRT') + 1),
                  'first': rr.index[0],
                  'mirt_better_than': sorted(b for b, p in zip(bl, p_better) if p < 0.05),
                  'better_than_mirt': sorted(b for b, p in zip(bl, p_worse) if p < 0.05)}
num['other_metrics'] = other

# is any method significantly better than SMOTE? (one-sided Wilcoxon, Holm over the 17 other methods)
p_vs_smote = pd.Series(holm([wilcoxon(G[b], G['SMOTE'], alternative='greater', zero_method='zsplit').pvalue
                             for b in G.columns if b != 'SMOTE']), index=[b for b in G.columns if b != 'SMOTE'])
num['better_than_smote_holm'] = p_vs_smote.round(4).to_dict()
claims['no method significantly better than SMOTE on G-mean'] = (p_vs_smote >= 0.05).all()

# A3: ranking without the two resamplers that fall back on some folds
G_nofb = G.drop(columns=FALLBACK)
r_nofb = ranks(G_nofb).sort_values()
num['rank_without_fallback'] = {'mirt_rank': float(r_nofb['MIRT']), 'mirt_pos': int(list(r_nofb.index).index('MIRT') + 1),
                                'first': r_nofb.index[0]}
fail = df.groupby('method')['failed'].mean() * 100
fail_ds = df[df.method.isin(FALLBACK)].groupby(['method', 'dataset']).failed.mean().unstack(0)

# ======================================================================= A1: classifier x resampler combinations
comb = df.assign(combo=df.method + ' | ' + df.clf)
cwc = cw.assign(method='Class weighting', combo='Class weighting | ' + cw.clf)
comb = pd.concat([comb, cwc], ignore_index=True)
CM = {met: comb.groupby(['dataset', 'combo'])[met].mean().unstack() for met in ['gmean', 'bacc', 'f1', 'mcc']}
assert CM['gmean'].shape[1] == 18 * 5 + 4
crank = ranks(CM['gmean']).sort_values()
ctab = pd.DataFrame({'rank': crank, **{met: CM[met].mean() for met in CM}}).sort_values('rank')  # union index is alphabetical
ctab['method'] = [c.split(' | ')[0] for c in ctab.index]
ctab['clf'] = [c.split(' | ')[1] for c in ctab.index]
ctab['pos'] = np.arange(1, len(ctab) + 1)
ctab.round(4).to_csv(os.path.join(OUT, 'esm_combinations.csv'))
TOPN = 10
REFM = ['No resampling', 'Class weighting']
ref_rows = ctab[ctab.method.isin(REFM)].sort_values(['clf', 'pos'])


def crow(c, r):
    nm = label(r.method) + ' + ' + CLF_LABEL[r.clf]
    if r.method == 'MIRT':
        nm = r'\textbf{MIRT} + ' + CLF_LABEL[r.clf]
    return f"{int(r.pos)} & {nm} & {r['rank']:.1f} & {r.gmean:.3f} & {r.bacc:.3f} & {r.f1:.3f} & {r.mcc:.3f} \\\\"


top_lines = [crow(c, r) for c, r in ctab.head(TOPN).iterrows()]
ref_lines = []
for c_ in CLFS:
    for c, r in ref_rows[ref_rows.clf == c_].iterrows():
        ref_lines.append(crow(c, r))
write('tab_combinations.tex', r"""\begin{table}[t]
\caption{Classifier--resampler combinations ranked jointly. For every dataset the """ + str(CM['gmean'].shape[1]) +
      r""" combinations (18 resampling strategies $\times$ 5 classifiers, plus class-weighted CART, SVM, RF and
LightGBM without resampling) are ranked by mean G-mean; the table gives the average rank over the 32
datasets (1 = best) and the mean G-mean, balanced accuracy, macro-F1 and MCC. Top: the """ + str(TOPN) +
      r""" best combinations. Bottom: each classifier without resampling and with class weighting;
Fig.~\ref{fig:comb} gives the rank of every combination}\label{tab:comb}
\centering\scriptsize\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}rl rrrrr@{}}
\toprule
Pos. & Combination & Rank & G-mean & BAcc & F1 & MCC\\
\midrule
""" + '\n'.join(top_lines) + r"""
\midrule
\multicolumn{7}{@{}l}{\emph{Reference combinations}}\\
""" + '\n'.join(ref_lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
best_c = ctab.iloc[0]
top10_clf = ctab.head(10).clf.value_counts()
# gain over each classifier's own no-resampling baseline vs its level (R3: weak classifiers gain more)
gain = {}
for c_ in CLFS:
    nr = CM['gmean'][f'No resampling | {c_}']
    best_res = CM['gmean'][[f'{mm} | {c_}' for mm in METHODS if mm != 'No resampling']].mean().idxmax()
    gain[c_] = {'none': float(nr.mean()), 'smote_gain': float((CM['gmean'][f'SMOTE | {c_}'] - nr).mean()),
                'mirt_gain': float((CM['gmean'][f'MIRT | {c_}'] - nr).mean()),
                'best_resampler': best_res.split(' | ')[0], 'best_level': float(CM['gmean'][best_res].mean())}
from scipy.stats import spearmanr      # noqa: E402
lvl = np.concatenate([CM['gmean'][f'No resampling | {c_}'].values for c_ in CLFS])
gn = np.concatenate([(CM['gmean'][f'SMOTE | {c_}'] - CM['gmean'][f'No resampling | {c_}']).values for c_ in CLFS])
rho_gain, p_gain = spearmanr(lvl, gn)
num['combinations'] = {'best': best_c.name, 'top10_clf': top10_clf.to_dict(), 'gain': gain,
                       'gain_vs_level_spearman': [float(rho_gain), float(p_gain)]}

# Fig 3: resampler x classifier heatmap (mean G-mean; text: joint rank)
rows_h = order + ['Class weighting']
H = pd.DataFrame(index=rows_h, columns=CLFS, dtype=float)
Hr = H.copy()
for mm in rows_h:
    for c_ in CLFS:
        key = f'{mm} | {c_}'
        if key in CM['gmean']:
            H.loc[mm, c_] = CM['gmean'][key].mean(); Hr.loc[mm, c_] = crank[key]
HT, HrT = H.T, Hr.T                                   # classifiers as rows: a wide, short figure
fig, ax = plt.subplots(figsize=(6.85, 2.55))
im = ax.imshow(HT.values.astype(float), cmap='Blues', aspect='auto', vmin=np.nanmin(H.values) - 0.02, vmax=np.nanmax(H.values))
for i in range(HT.shape[0]):
    for j in range(HT.shape[1]):
        v = HT.values[i, j]
        if np.isnan(v):
            ax.text(j, i, 'n/a', ha='center', va='center', fontsize=5.2, color=MUTED)
            continue
        ax.text(j, i, f'{v:.3f}\n({HrT.values[i, j]:.0f})', ha='center', va='center', fontsize=4.6,
                color='white' if im.norm(v) > 0.6 else INK)
ax.set_yticks(range(len(CLFS)), [CLF_LABEL[c] for c in CLFS], fontsize=6.8)
ax.set_xticks(range(len(rows_h)), [(r + ('$^{\\dagger}$' if r in FALLBACK else '')) for r in rows_h], fontsize=6.2,
              rotation=55, ha='right')
for t in ax.get_xticklabels():
    if t.get_text() == 'MIRT':
        t.set_color(BLUE); t.set_fontweight('bold')
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01); cb.set_label('Mean G-mean', fontsize=6.5)
cb.ax.tick_params(labelsize=5.5)
save(fig, 'Fig2')

# ======================================================================= class weighting (E5)
cw_rows = []
for c_ in ['CART', 'SVM', 'RF', 'LGBM']:
    nr, cwv = CM['gmean'][f'No resampling | {c_}'], CM['gmean'][f'Class weighting | {c_}']
    sm, mi = CM['gmean'][f'SMOTE | {c_}'], CM['gmean'][f'MIRT | {c_}']
    cw_rows.append({'clf': c_, 'none': nr.mean(), 'cw': cwv.mean(), 'smote': sm.mean(), 'mirt': mi.mean(),
                    'p_cw_none': wilcoxon(cwv, nr, zero_method='zsplit').pvalue,
                    'p_smote_cw': wilcoxon(sm, cwv, zero_method='zsplit').pvalue,
                    'p_mirt_cw': wilcoxon(mi, cwv, zero_method='zsplit').pvalue,
                    'wtl_smote_cw': wtl(sm - cwv), 'wtl_mirt_cw': wtl(mi - cwv),
                    'rope_smote_cw': bayes(sm, cwv)})
CWT = pd.DataFrame(cw_rows).set_index('clf')
for col in ['p_cw_none', 'p_smote_cw', 'p_mirt_cw']:
    CWT[col + '_holm'] = holm(CWT[col])
lines = [f"{CLF_LABEL[c]} & {r.none:.3f} & {r.cw:.3f} & {r.smote:.3f} & {r.mirt:.3f} & {r.wtl_smote_cw} & "
         f"{r.p_smote_cw_holm:.3f} & {r.wtl_mirt_cw} & {r.p_mirt_cw_holm:.3f} \\\\" for c, r in CWT.iterrows()]
write('tab_cw.tex', r"""\begin{table}[t]
\caption{Class weighting (no resampling; \texttt{class\_weight="balanced"}) compared with no resampling,
SMOTE and MIRT, per classifier (mean G-mean over 32 datasets; $k$-NN has no class weights). W/T/L:
datasets on which the resampler wins, ties or loses against class weighting; $p$: two-sided Wilcoxon
test, Holm-corrected over the four classifiers}\label{tab:cw}
\centering\scriptsize\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}l rrrr rr rr@{}}
\toprule
 & \multicolumn{4}{c}{Mean G-mean} & \multicolumn{2}{c}{SMOTE vs.\ weighting} & \multicolumn{2}{c}{MIRT vs.\ weighting}\\
\cmidrule(lr){2-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}
Classifier & None & Weighting & SMOTE & MIRT & W/T/L & $p$ & W/T/L & $p$\\
\midrule
""" + '\n'.join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
num['class_weighting'] = CWT.drop(columns=['rope_smote_cw']).round(4).to_dict(orient='index')

# ======================================================================= E7/E8: diagnostic comparison
C = pd.read_csv(os.path.join(REV, 'E7', 'ALL_CORR.csv'))
KOF = C.groupby('dataset').K.first()
T7 = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(REV, 'E7', 'time_*.csv'))])
tmed = T7.groupby('estimator').seconds.median()
EST = ['ESDA', 'ESDA-noRF', 'ESDA-noSubgroups', 'ESDA-Euclidean', 'Centroid-Euclidean', 'Centroid-Mahalanobis',
       'SOUP', 'F1-overlap', 'N1', 'N3', 'R-value', 'kNN-overlap']
EST_LABEL = {'ESDA': 'ESDA', 'ESDA-noRF': 'ESDA, uniform weights',
             'ESDA-noSubgroups': 'ESDA, one subgroup', 'ESDA-Euclidean': 'ESDA, Euclidean',
             'Centroid-Euclidean': 'centroids, Euclidean', 'Centroid-Mahalanobis': 'centroids, Mahalanobis',
             'SOUP': 'SOUP (class sizes)', 'F1-overlap': "Fisher's F1", 'N1': 'N1',
             'N3': 'N3', 'R-value': 'R-value', 'kNN-overlap': '$k$-NN overlap'}
cons = C[C.target == 'consensus'].pivot(index='dataset', columns='estimator', values='pearson')
cons_s = C[C.target == 'consensus'].pivot(index='dataset', columns='estimator', values='spearman')
p1 = C[C.target == 'consensus'].pivot(index='dataset', columns='estimator', values='p_at_1')
lo_ = C[C.target == 'consensus'].pivot(index='dataset', columns='estimator', values='pearson_lo')
hi_ = C[C.target == 'consensus'].pivot(index='dataset', columns='estimator', values='pearson_hi')


def med_ci(x, B=4000):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    bs = np.median(rng.choice(x, size=(B, len(x)), replace=True), axis=1)
    return float(np.median(x)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


e7 = []
for e in EST:
    mmed, mlo, mhi = med_ci(cons[e])
    row = {'est': e, 'med': mmed, 'lo': mlo, 'hi': mhi, 'spear': float(cons_s[e].median()),
           'p_at_1': float(p1[e].mean()), 'time': float(tmed.get(e, np.nan))}
    if e != 'ESDA':
        ok = cons[[e, 'ESDA']].dropna()
        row['better'] = int((ok[e] > ok['ESDA']).sum()); row['n'] = len(ok)
        row['p'] = wilcoxon(ok[e], ok['ESDA'], zero_method='zsplit').pvalue
    e7.append(row)
E7 = pd.DataFrame(e7).set_index('est')
E7.loc[E7.index != 'ESDA', 'p_holm'] = holm(E7.loc[E7.index != 'ESDA', 'p'])
# ceilings: CART's confusion predicting the other four classifiers; split-half reliability
cart_ceiling = C[(C.estimator == 'CART-confusion') & (C.target == 'consensus-without-CART')].pearson
split = C[C.estimator.str.startswith('split-half')]
split_half = split.groupby('dataset').pearson.mean()
lines = []
for e, r in E7.iterrows():
    cmp_ = '--' if e == 'ESDA' else f"{int(r.better)}/{int(r.n)} & {r.p_holm:.3f}"
    if e == 'ESDA':
        cmp_ = '-- & --'
    nm = EST_LABEL[e] if e != 'ESDA' else r'\textbf{ESDA}'
    lines.append(f"{nm} & {r.med:.2f} [{r.lo:.2f}, {r.hi:.2f}] & {r.spear:.2f} & {100 * r.p_at_1:.0f} & {cmp_} & {r.time:.3f} \\\\")
cm_, cl_, ch_ = med_ci(cart_ceiling)
sm_, sl_, sh_ = med_ci(split_half)
write('tab_validity.tex', r"""\begin{table}[t]
\caption{How well inter-class similarity estimators predict classifier confusion (32 datasets). Target:
row-normalised confusion averaged over 5$\times$2 cross-validation and the five classifiers (no
resampling), symmetrised; unit: unordered class pairs. $r$: median over datasets of the per-dataset
Pearson correlation, with a bootstrap 95\% CI of the median; $\rho_S$: median Spearman correlation;
P@1: datasets (\%) on which the estimator's most similar pair is the most confused pair; Better: datasets
on which the estimator correlates more strongly than ESDA; $p$: two-sided Wilcoxon test against ESDA,
Holm-corrected over 11 comparisons; Time: median seconds per dataset. ESDA ablations: uniform feature
weights, one subgroup per class, Euclidean subgroup distances. Bottom: reference ceilings, i.e.\ CART's
cross-validated confusion as a predictor of the other four classifiers, and the agreement of each
classifier's confusion between the two repetitions}\label{tab:validity}
\centering\scriptsize\setlength{\tabcolsep}{2.4pt}
\begin{tabular}{@{}l c r r r r r@{}}
\toprule
Estimator & $r$ [95\% CI] & $\rho_S$ & P@1 & Better & $p$ & Time (s)\\
\midrule
""" + '\n'.join(lines) + r"""
\midrule
CART confusion $\rightarrow$ other four & """ + f"{cm_:.2f} [{cl_:.2f}, {ch_:.2f}]" + r""" & & & & & \\
split-half (same classifier) & """ + f"{sm_:.2f} [{sl_:.2f}, {sh_:.2f}]" + r""" & & & & & \\
\bottomrule
\end{tabular}
\end{table}
""")
per_clf = {c_: {e: float(C[(C.target == c_) & (C.estimator == e)].pearson.median()) for e in ['ESDA', 'kNN-overlap']}
           for c_ in CLFS}
k5 = KOF[KOF >= 5].index
old = C[(C.estimator == 'ESDA') & (C.target == 'CART-ordered-v1')].set_index('dataset').pearson
esda_ci_excl0 = int((lo_['ESDA'] > 0).sum())
num['validity'] = {'table': E7.round(4).to_dict(orient='index'), 'per_clf': per_clf,
                   'cart_ceiling': [cm_, cl_, ch_], 'split_half': [sm_, sl_, sh_],
                   'k5': {e: float(cons.loc[k5, e].median()) for e in ['ESDA', 'kNN-overlap']},
                   'old_measure_median': float(old.median()), 'old_measure_pos': int((old > 0).sum()),
                   'esda_ci_excludes_0': esda_ci_excl0,
                   'esda_worst': cons['ESDA'].sort_values().head(4).round(2).to_dict()}
not_sig = E7.index[(E7.index != 'ESDA') & (E7.p_holm >= 0.05)].tolist()

# Fig 4: per-dataset validity, ESDA vs k-NN overlap (95% subsampling intervals)
o = cons['ESDA'].sort_values().index
fig, ax = plt.subplots(figsize=(6.85, 2.9))
x = np.arange(len(o))
for e, col, dx, mk in [('ESDA', BLUE, -0.17, 'o'), ('kNN-overlap', DARK, 0.17, 's'), ('Centroid-Euclidean', GREY, 0.0, 'D')]:
    yv = cons.loc[o, e].values
    if e != 'Centroid-Euclidean':
        ax.errorbar(x + dx, yv, yerr=[np.clip(yv - lo_.loc[o, e].values, 0, None), np.clip(hi_.loc[o, e].values - yv, 0, None)], fmt='none',
                    ecolor=col, elinewidth=0.6, capsize=0, alpha=0.8)
    ax.scatter(x + dx, yv, s=10 if e != 'Centroid-Euclidean' else 7, marker=mk, color=col, zorder=3,
               label={'ESDA': 'ESDA', 'kNN-overlap': '$k$-NN overlap', 'Centroid-Euclidean': 'class centroids (Euclidean)'}[e])
ax.axhline(0, color=INK, lw=0.6)
ax.set_xticks(x, [d + (' *' if KOF[d] == 3 else '') for d in o], rotation=70, ha='right', fontsize=6.3)
ax.set_ylabel('Pearson r with the classifiers\'\nconsensus confusion'); ax.set_ylim(-1.05, 1.05)
ax.legend(frameon=False, fontsize=6.5, loc='lower right', ncol=3)
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)
save(fig, 'Fig3')

# ======================================================================= worked example (satimage, ecoli) + E9
TAB = os.path.join(EXP, 'results_ext', 'tables')
WORKED = ['satimage', 'ecoli']
WE = {d: {k: pd.read_csv(os.path.join(TAB, f'T_worked_{d}_{k}.csv'), **({'index_col': 0} if k in ('esda', 'confusion') else {}))
          for k in ('esda', 'confusion', 'classes', 'features')} for d in WORKED}


def pairs(d):
    S, Cf = WE[d]['esda'], WE[d]['confusion']
    out = [{'a': a, 'b': b, 'sim': S.loc[a, b], 'conf': (Cf.loc[a, b] + Cf.loc[b, a]) / 2}
           for i, a in enumerate(S.index) for b in S.index[i + 1:]]
    out = pd.DataFrame(out)
    return out.sort_values('sim', ascending=False).reset_index(drop=True)


PWk = {d: pairs(d) for d in WORKED}
lines = []
for d in WORKED:
    T = WE[d]['classes']
    lines.append(r'\multicolumn{9}{@{}l}{\emph{' + d + r'}}\\')
    for _, r in T.iterrows():
        lines.append(f"\\quad {tex_escape(r['class'])} & {r['n']} & {100 * r['share_S']:.0f} & {100 * r['share_B']:.0f} & "
                     f"{100 * r['share_R']:.0f} & {100 * r['share_O']:.0f} & {r['recall_NoResample']:.3f} & "
                     f"{r['recall_SMOTE']:.3f} & {r['recall_MIRT-v1']:.3f} \\\\")
write('tab_worked.tex', r"""\begin{table}[t]
\caption{Class profile for the two worked examples: share (\%) of safe (S), borderline (B), rare (R)
and outlier (O) examples in the feature-weighted space, and the recall of each class without resampling,
with SMOTE and with MIRT (mean over the 5$\times$2 folds and five classifiers of the benchmark)}\label{tab:worked}
\centering\scriptsize\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
 & & \multicolumn{4}{c}{Example types (\%)} & \multicolumn{3}{c}{Recall}\\
\cmidrule(lr){3-6}\cmidrule(l){7-9}
Class & $n$ & S & B & R & O & None & SMOTE & MIRT\\
\midrule
""" + '\n'.join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


def top_set(M, k):
    K_ = M.shape[0]
    pr = [(M[i, j] + M[j, i]) / 2 for i in range(K_) for j in range(i + 1, K_)]
    idx = [(i, j) for i in range(K_) for j in range(i + 1, K_)]
    return {idx[t] for t in np.argsort(pr)[::-1][:k]}


e9 = {}
for d, kk in [('satimage', 3), ('ecoli', 4)]:
    z = np.load(os.path.join(REV, 'E7', f'sim_{d}.npz'))
    e9[d] = {e: top_set(z[f'S__{e}'], kk) == top_set(z['T__consensus'], kk) for e in ['ESDA', 'kNN-overlap']}
num['e9_worked_top_pairs'] = e9
num['p_at_1'] = {e: float(p1[e].mean()) for e in ['ESDA', 'kNN-overlap']}


def wclass(d, name):
    return WE[d]['classes'].set_index('class').loc[name]


def recall_shift(d):
    T = WE[d]['classes'].set_index('class')
    return (T['recall_MIRT-v1'] - T['recall_NoResample']).sort_values()


def esda_neighbours(d, name, k):
    S = WE[d]['esda'].loc[name].drop(name)
    return S.sort_values(ascending=False).index[:k].tolist()


def top_pairs(d, key, k):
    P = PWk[d].sort_values(key, ascending=False).head(k)
    return {frozenset((a, b)) for a, b in zip(P.a, P.b)}


sat_d, eco_i = wclass('satimage', 'damp grey soil'), wclass('ecoli', 'inner membrane, uncleavable signal')
sat_vd, sat_g = wclass('satimage', 'very damp grey soil'), wclass('satimage', 'grey soil')
eco_im = wclass('ecoli', 'inner membrane')
sat_other_safe = WE['satimage']['classes'].set_index('class').drop('damp grey soil')['share_S']
mac.update({
    'SatR': f"{cons.loc['satimage', 'ESDA']:.2f}", 'EcoR': f"{cons.loc['ecoli', 'ESDA']:.2f}",
    'SatRknn': f"{cons.loc['satimage', 'kNN-overlap']:.2f}", 'EcoRknn': f"{cons.loc['ecoli', 'kNN-overlap']:.2f}",
    'SatPairConf': f"{PWk['satimage'].conf.iloc[0]:.2f}",
    'SatSafeDamp': f"{100 * sat_d.share_S:.0f}", 'SatSafeOtherMin': f"{100 * sat_other_safe.min():.0f}",
    'SatDampNone': f"{sat_d.recall_NoResample:.3f}", 'SatDampSmote': f"{sat_d.recall_SMOTE:.3f}",
    'SatDampMirt': f"{sat_d['recall_MIRT-v1']:.3f}",
    'SatVdNone': f"{sat_vd.recall_NoResample:.3f}", 'SatVdMirt': f"{sat_vd['recall_MIRT-v1']:.3f}",
    'SatGreyNone': f"{sat_g.recall_NoResample:.3f}", 'SatGreyMirt': f"{sat_g['recall_MIRT-v1']:.3f}",
    'EcoPairConf': f"{PWk['ecoli'].conf.iloc[0]:.2f}",
    'EcoSafeImu': f"{100 * eco_i.share_S:.0f}", 'EcoBorderImu': f"{100 * eco_i.share_B:.0f}",
    'EcoImuNone': f"{eco_i.recall_NoResample:.3f}", 'EcoImuSmote': f"{eco_i.recall_SMOTE:.3f}",
    'EcoImuMirt': f"{eco_i['recall_MIRT-v1']:.3f}",
    'EcoImNone': f"{eco_im.recall_NoResample:.3f}", 'EcoImMirt': f"{eco_im['recall_MIRT-v1']:.3f}",
    'PatOneEsda': f"{100 * p1['ESDA'].mean():.0f}", 'PatOneKnn': f"{100 * p1['kNN-overlap'].mean():.0f}",
})
claims.update({
    'satimage: top-3 ESDA pairs are the top-3 CART-confused pairs': top_pairs('satimage', 'sim', 3) == top_pairs('satimage', 'conf', 3),
    'ecoli: top-4 ESDA pairs are the top-4 CART-confused pairs': top_pairs('ecoli', 'sim', 4) == top_pairs('ecoli', 'conf', 4),
    'satimage: top-3 ESDA pairs all involve grey-soil classes': all(any('grey' in c for c in p) for p in top_pairs('satimage', 'sim', 3)),
    'E9: k-NN overlap finds the same top pairs (consensus target) on both worked examples': all(e9[d]['kNN-overlap'] for d in e9),
    'satimage: damp grey soil has the fewest safe examples': WE['satimage']['classes'].set_index('class').share_S.idxmin() == 'damp grey soil',
    'satimage: damp grey soil gains most recall with MIRT': recall_shift('satimage').index[-1] == 'damp grey soil',
    'satimage: the two largest losses are its two ESDA neighbours':
        set(recall_shift('satimage').index[:2]) == set(esda_neighbours('satimage', 'damp grey soil', 2)),
    'satimage: SMOTE raises damp grey soil recall more than MIRT': sat_d.recall_SMOTE > sat_d['recall_MIRT-v1'],
    'ecoli: imU has the fewest safe and most borderline examples':
        WE['ecoli']['classes'].set_index('class').share_S.idxmin() == 'inner membrane, uncleavable signal'
        and WE['ecoli']['classes'].set_index('class').share_B.idxmax() == 'inner membrane, uncleavable signal',
    'ecoli: largest loss is on im, the ESDA neighbour of imU':
        recall_shift('ecoli').index[0] == esda_neighbours('ecoli', 'inner membrane, uncleavable signal', 1)[0] == 'inner membrane',
})

# Fig 5: worked example - ESDA similarity next to the measured confusion (unchanged design)
fig, axes = plt.subplots(2, 2, figsize=(6.85, 6.3), gridspec_kw={'hspace': 0.75, 'wspace': 0.55})
for row, d in enumerate(WORKED):
    for col, (key, title, cmap) in enumerate([('esda', 'ESDA similarity $\\mu_{ij}$', 'Blues'),
                                              ('confusion', 'CV confusion $\\gamma_{ij}$ (row: true class)', 'Greys')]):
        M = WE[d][key].copy()
        if d == 'ecoli':
            M.index = M.columns = WE[d]['classes']['label'].tolist()
        V = M.values.astype(float).copy(); np.fill_diagonal(V, np.nan)
        ax = axes[row, col]
        ax.imshow(V, cmap=cmap, vmin=0, vmax=np.nanmax(V))
        for i in range(len(M)):
            for j in range(len(M)):
                if i != j:
                    ax.text(j, i, f'{V[i, j]:.2f}', ha='center', va='center', fontsize=5.8,
                            color='white' if V[i, j] > 0.6 * np.nanmax(V) else INK)
        ax.set_xticks(range(len(M)), M.columns, rotation=40, ha='right', fontsize=6.3)
        ax.set_yticks(range(len(M)), M.index, fontsize=6.3)
        ax.set_title(f'{d}: {title}', fontsize=7.5, loc='left')
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
save(fig, 'FigS2')

# ======================================================================= E6: ablation on the 5x2 protocol
A = R['abl']
A = A[A.method.str.startswith('ABL[')].copy()
A['variant'] = A.method.str.slice(4, -1)
assert np.allclose(A[A.variant == 'Full'].set_index(KEY).gmean.sort_index(),
                   R['abl'][R['abl'].method == 'MIRT-v1'].set_index(KEY).gmean.sort_index())
claims['ablation Full equals MIRT exactly'] = True
PA = A.groupby(['dataset', 'variant'])['gmean'].mean().unstack()
VAR = ['Full', '-FeatWeights', '-Subgroups', '-Mahalanobis', '-NoiseGate', '-ConfSteer']
lab = {'Full': 'MIRT (full)', '-FeatWeights': 'uniform weights', '-Subgroups': 'one subgroup',
       '-Mahalanobis': 'Euclidean', '-NoiseGate': r'$\eta_s=1$',
       '-ConfSteer': r'$\kappa_c=1$'}
VAL = {'Full': 'ESDA', '-FeatWeights': 'ESDA-noRF', '-Subgroups': 'ESDA-noSubgroups', '-Mahalanobis': 'ESDA-Euclidean',
       '-NoiseGate': 'ESDA', '-ConfSteer': None}
ra = ranks(PA[VAR])
abl = []
for v in VAR[1:]:
    d = (PA['Full'] - PA[v]).values
    pb = bayes(PA['Full'], PA[v])
    dh = (PA.loc[HARD, 'Full'] - PA.loc[HARD, v]).values
    abl.append({'v': v, 'p_two': wilcoxon(d, zero_method='zsplit').pvalue, 'p_tost': tost(d), 'rope': pb[1],
                'p_two_h': wilcoxon(dh, zero_method='zsplit').pvalue if np.any(np.abs(dh) > 0) else 1.0})
AB = pd.DataFrame(abl).set_index('v')
AB['holm_two'] = holm(AB.p_two); AB['holm_tost'] = holm(AB.p_tost); AB['holm_two_h'] = holm(AB.p_two_h)
chiA, pA = friedmanchisquare(*[PA[c] for c in VAR])
lines = []
for v in VAR:
    val = '--' if VAL[v] is None else f"{cons[VAL[v]].median():.2f}"
    if v == 'Full':
        lines.append(f"{lab[v]} & {PA[v].mean():.4f} & {ra[v]:.2f} & -- & -- & -- & {PA.loc[HARD, v].mean():.4f} & -- & {val} \\\\")
    else:
        a = AB.loc[v]
        lines.append(f"{lab[v]} & {PA[v].mean():.4f} & {ra[v]:.2f} & {a.holm_two:.3f} & {a.holm_tost:.3f} & {a.rope:.2f} & "
                     f"{PA.loc[HARD, v].mean():.4f} & {a.holm_two_h:.3f} & {val} \\\\")
write('tab_ablation.tex', r"""\begin{table}[t]
\caption{Ablation of MIRT on the same 5$\times$2 cross-validation, folds and classifiers as
Table~\ref{tab:main} (G-mean; the full method reproduces the MIRT results of Table~\ref{tab:main}
exactly). Each variant disables one component: uniform feature weights, one subgroup per class, Euclidean
instead of Mahalanobis distances, no noise gate ($\eta_s=1$), no similarity term ($\kappa_c=1$). $p$:
two-sided Wilcoxon test against the full method;
$p_{\equiv}$: TOST equivalence within $\pm 0.01$ (both Holm-corrected over five variants); P(equiv.):
Bayesian probability of practical equivalence (ROPE $\pm 0.01$). Validity: median Pearson $r$ between
the variant's similarity matrix and the classifiers' consensus confusion (Table~\ref{tab:validity});
the last two variants do not change $\mu$, and the last one does not use it}\label{tab:ablation}
\centering\scriptsize\setlength{\tabcolsep}{2.6pt}
\begin{tabular}{@{}l rrrrr rr r@{}}
\toprule
 & \multicolumn{5}{c}{All 32 datasets} & \multicolumn{2}{c}{Hard regime (11)} & \\
\cmidrule(lr){2-6}\cmidrule(lr){7-8}
Variant & G-mean & Rank & $p$ & $p_{\equiv}$ & P(equiv.) & G-mean & $p$ & Validity\\
\midrule
""" + '\n'.join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
num['ablation'] = {'friedman': [float(chiA), float(pA)], 'tab': AB.round(4).to_dict(orient='index'),
                   'means': PA[VAR].mean().round(4).to_dict()}

# ======================================================================= E3: sensitivity of the modulation
S = R['sens']
Ssm = S[S.method == 'SMOTE'].groupby('dataset').gmean.mean()
cfgs = [c for c in S.method.unique() if c.startswith('MIRT[')]


def parse(c):
    if c.startswith('MIRT[default'):
        return 0.15, 0.6, 6.0, 0.85
    if c.startswith('MIRT[mu-off'):
        return 0.0, np.nan, np.inf, 1.0
    mm = re.match(r'MIRT\[b=([\d.]+),kmin=([\d.]+),rho=([^,]+),eta=([\d.]+)\]', c)
    return float(mm[1]), float(mm[2]), float(mm[3]), float(mm[4])


K_files = sorted(glob.glob(os.path.join(REV, 'sens', 'kappa', '*.csv')))
KAP = pd.concat([pd.read_csv(f) for f in K_files], ignore_index=True)
sens = []
for c in cfgs:
    g = S[S.method == c].groupby('dataset').gmean.mean().loc[Ssm.index]
    d = (g - Ssm).values
    kp = KAP[KAP.method == c]
    b_, km, rho, eta = parse(c)
    pb = bayes(g, Ssm)
    sens.append({'cfg': c, 'beta': b_, 'kmin': km, 'rho': rho, 'eta': eta, 'gmean': g.mean(), 'diff': d.mean(),
                 'wtl': wtl(d), 'p_two': wilcoxon(d, zero_method='zsplit').pvalue if np.any(d != 0) else 1.0,
                 'P(better)': pb[0], 'P(rope)': pb[1], 'P(worse)': pb[2],
                 'share_k_lt1': float((kp.kappa < 1 - 1e-12).mean()) if len(kp) else np.nan,
                 'kappa_min': float(kp.kappa.min()) if len(kp) else np.nan,
                 'kappa_med_lt1': float(kp.kappa[kp.kappa < 1 - 1e-12].median()) if len(kp) and (kp.kappa < 1 - 1e-12).any() else 1.0,
                 'floor_share': float(kp.floor_active.astype(str).str.lower().eq('true').mean()) if len(kp) else np.nan})
SE = pd.DataFrame(sens).set_index('cfg')
SE['holm_two'] = holm(SE.p_two)
SE.round(5).to_csv(os.path.join(OUT, 'esm_sensitivity.csv'))
default = SE.loc['MIRT[default,cached]']
assert np.isclose(default.gmean, G['MIRT'].mean()), 'cached default differs from MIRT'
claims['sensitivity: cached default equals MIRT'] = True
grid_ = SE[SE.index.str.contains('kmin=') | SE.index.str.startswith('MIRT[default')]
best_cfg = SE['diff'].idxmax(); worst_cfg = SE['diff'].idxmin()
strong = SE[(SE.beta >= 1)]
num['sensitivity'] = {'n_cfg': len(SE), 'default': {k: (v if isinstance(v, str) else float(v)) for k, v in default.items()}, 'best': [best_cfg, float(SE.loc[best_cfg, 'diff'])],
                      'worst': [worst_cfg, float(SE.loc[worst_cfg, 'diff'])],
                      'n_sig_better_than_smote': int(((SE.holm_two < 0.05) & (SE['diff'] > 0)).sum()),
                      'n_sig_worse_than_smote': int(((SE.holm_two < 0.05) & (SE['diff'] < 0)).sum()),
                      'diff_range': [float(SE['diff'].min()), float(SE['diff'].max())]}
# compact main-text table: rho = 6 and rho = inf at kappa_min = 0.2 (weakest floor), plus defaults and mu-off
sel = ['MIRT[default,cached]', 'MIRT[mu-off: b=0,eta=1]'] + \
      [c for c in SE.index if 'kmin=0.2' in c and ('rho=6,' in c or 'rho=inf' in c)] + \
      [c for c in SE.index if c.startswith('MIRT[b=0,')]
sel = list(dict.fromkeys(sel))


def cfg_label(c):
    r = SE.loc[c]
    rho = r'$\infty$' if np.isinf(r.rho) else f'{r.rho:g}'
    km = '--' if np.isnan(r.kmin) else f'{r.kmin:g}'
    tag = '$^a$' if c.startswith('MIRT[default') else '$^b$' if c.startswith('MIRT[mu-off') else ''
    return f"{r.beta:g}{tag} & {km} & {rho}"


sel = sorted(sel, key=lambda c: (0 if 'default' in c else 1 if 'mu-off' in c else 2, np.isinf(SE.loc[c, 'rho']), SE.loc[c, 'beta']))
lines = [f"{cfg_label(c)} & {100 * SE.loc[c, 'share_k_lt1']:.0f} & {SE.loc[c, 'kappa_min']:.2f} & {100 * SE.loc[c, 'floor_share']:.0f} & "
         f"{SE.loc[c, 'gmean']:.4f} & {SE.loc[c, 'diff']:+.4f} & {SE.loc[c, 'wtl']} & {SE.loc[c, 'holm_two']:.3f} & "
         f"{SE.loc[c, 'P(rope)']:.2f} \\\\" for c in sel]
write('tab_sensitivity.tex', r"""\begin{table}[t]
\caption{Sensitivity of MIRT to the strength of the similarity modulation (5$\times$2 CV, five classifiers,
32 datasets; """ + str(len(SE)) + r""" configurations were run, the full grid $\beta\in\{0,0.15,0.5,1,2,5\}\times
\kappa_{\min}\in\{0.2,0.4,0.6\}\times\rho\in\{3,6,12,\infty\}$ is in Online Resource 1). $\kappa<1$: share
of oversampled classes whose reach is shortened; $\min\kappa$: smallest realised reach; floor: share of
classes at which $\kappa_{\min}$ binds. $\Delta$: mean G-mean difference to SMOTE; W/T/L against SMOTE;
$p$: two-sided Wilcoxon test against SMOTE, Holm-corrected over all configurations; P(equiv.): Bayesian
probability of practical equivalence with SMOTE (ROPE $\pm 0.01$). $^a$: the default configuration;
$^b$: similarity switched off ($\eta_s=1$), i.e.\ SMOTE in the feature-weighted space}\label{tab:sens}
\centering\scriptsize\setlength{\tabcolsep}{2.6pt}
\begin{tabular}{@{}lll rrr rrrrr@{}}
\toprule
\multicolumn{3}{@{}c}{Configuration} & \multicolumn{3}{c}{Realised modulation} & \multicolumn{5}{c}{G-mean}\\
\cmidrule(r){1-3}\cmidrule(lr){4-6}\cmidrule(l){7-11}
$\beta$ & $\kappa_{\min}$ & $\rho$ & $\kappa<1$ (\%) & $\min\kappa$ & floor (\%) & Mean & $\Delta$ & W/T/L & $p$ & P(equiv.)\\
\midrule
""" + '\n'.join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# Fig 6: mean difference to SMOTE as a function of beta (panels: rho = 6, rho = inf; lines: kappa_min)
fig, axes = plt.subplots(1, 2, figsize=(6.85, 2.5), sharey=True)
for ax, rho in zip(axes, [6.0, np.inf]):
    ax.axhspan(-0.01, 0.01, color='#eeeeea', zorder=0)
    ax.axhline(0, color=INK, lw=0.6)
    for km, col, mk in [(0.2, DARK, 'o'), (0.4, MUTED, 's'), (0.6, BLUE, '^')]:
        sub = SE[(SE.rho == rho) & ((SE.kmin == km) | ((SE.beta == 0) & SE.kmin.notna())) & (SE.eta == 0.85)]
        if rho == 6.0:
            sub = pd.concat([sub, SE.loc[['MIRT[default,cached]']]]) if km == 0.6 else sub
        sub = sub[(sub.kmin == km) | (sub.beta == 0)].drop_duplicates('beta').sort_values('beta')
        ax.plot(range(len(sub)), sub['diff'], marker=mk, ms=3.5, lw=0.9, color=col, label=f'$\\kappa_{{\\min}}$ = {km}')
        ax.set_xticks(range(len(sub)), [f'{b:g}' for b in sub.beta], fontsize=7)
    ax.set_title('$\\rho$ = 6 (rare classes: $\\kappa$ = 1)' if rho == 6.0 else '$\\rho$ = $\\infty$ (every class modulated)',
                 fontsize=7.5, loc='left')
    ax.set_xlabel('$\\beta$ (strength of the similarity term)')
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
axes[0].set_ylabel('Mean G-mean minus SMOTE')
axes[1].legend(frameon=False, fontsize=6.5, loc='lower left')
axes[0].text(0.02, 0.0105, 'ROPE $\\pm$0.01', fontsize=6, color=MUTED, transform=axes[0].get_yaxis_transform())
save(fig, 'Fig4')

# ======================================================================= E4: similarity-steered synthesis (MIRT-v2)
V = R['v2']
V['method'] = V.method.replace({'MIRT-v1': 'MIRT', 'NoResample': 'No resampling'})
V2M = ['No resampling', 'SMOTE', 'MIRT', 'MIRT-v2', 'MIRT-v2[uniform-mu]', 'MIRT-v2[no-clean]']
PV = {met: V.groupby(['dataset', 'method'])[met].mean().unstack()[V2M] for met in ['gmean', 'bacc', 'f1', 'mcc']}
rv = ranks(PV['gmean'])
v2lab = {'No resampling': 'No resampling', 'SMOTE': 'SMOTE', 'MIRT': 'MIRT',
         'MIRT-v2': r'MIRT-v2', 'MIRT-v2[uniform-mu]': r'v2, uniform $\mu$',
         'MIRT-v2[no-clean]': 'v2, no cleaning'}
cmp_v2 = [('MIRT-v2', 'SMOTE'), ('MIRT-v2', 'MIRT-v2[uniform-mu]'), ('MIRT-v2', 'MIRT-v2[no-clean]'), ('MIRT-v2', 'MIRT')]
v2s = []
for a, b in cmp_v2:
    d = (PV['gmean'][a] - PV['gmean'][b]).values
    hl, lo, hi = hodges_lehmann(d)
    pb = bayes(PV['gmean'][a], PV['gmean'][b])
    v2s.append({'a': a, 'b': b, 'diff': d.mean(), 'hl': hl, 'lo': lo, 'hi': hi, 'wtl': wtl(d),
                'p': wilcoxon(d, zero_method='zsplit').pvalue, 'P(better)': pb[0], 'P(rope)': pb[1], 'P(worse)': pb[2]})
V2S = pd.DataFrame(v2s)
V2S['holm'] = holm(V2S.p)
V2I = V2S.set_index('b')
l1 = []
for mm in V2M:
    cells = f"{v2lab[mm]} & {PV['gmean'][mm].mean():.4f} & {PV['mcc'][mm].mean():.4f} & {rv[mm]:.2f}"
    if mm in V2I.index:
        r = V2I.loc[mm]
        cells += (f" & {r['diff']:+.4f} & {r.wtl} & {r.holm:.3f} & "
                  f"{r['P(better)']:.2f}/{r['P(rope)']:.2f}/{r['P(worse)']:.2f}")
    else:
        cells += ' & & & &'
    l1.append(cells + r' \\')
write('tab_v2.tex', r"""\begin{table}[t]
\caption{Using $\mu$ to steer synthesis instead of shortening it. MIRT-v2: similarity-guided cleaning followed
by SMOTE in the feature-weighted space (configuration frozen on development datasets before this evaluation);
v2, uniform $\mu$: the same with $\mu_{ij}=1$; v2, no cleaning: SMOTE in the feature-weighted space. Mean G-mean
and MCC over 32 datasets (5$\times$2 CV, five classifiers) and average rank among the six strategies; right: MIRT-v2 minus
the strategy of the row on G-mean ($\Delta$: mean difference; W/T/L of MIRT-v2; $p$: two-sided Wilcoxon,
Holm-corrected over four comparisons; Bayesian probabilities that MIRT-v2 is better / equivalent (ROPE
$\pm0.01$) / worse)}\label{tab:v2}
\centering\scriptsize\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}l rrr r r r c@{}}
\toprule
 & \multicolumn{3}{c}{Mean over datasets} & \multicolumn{4}{c}{MIRT-v2 versus the row (G-mean)}\\
\cmidrule(lr){2-4}\cmidrule(l){5-8}
Strategy & G-mean & MCC & Rank & $\Delta$ & W/T/L & $p$ & P(b/e/w)\\
\midrule
""" + '\n'.join(l1) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
num['v2'] = {'means': {k: PV[k].mean().round(4).to_dict() for k in PV}, 'ranks': rv.round(2).to_dict(),
             'tests': V2S.round(4).to_dict(orient='records')}
v2_vs_smote = V2S[V2S.b == 'SMOTE'].iloc[0]
v2_vs_unif = V2S[V2S.b == 'MIRT-v2[uniform-mu]'].iloc[0]

# ======================================================================= E1, E2
E1 = pd.read_csv(os.path.join(REV, 'E1_lambda_invariance.csv'))
E2s = pd.read_csv(os.path.join(REV, 'E2_covariance_summary.csv'))
E2p = pd.read_csv(os.path.join(REV, 'E2_covariance_pairs.csv'))
E2v = pd.read_csv(os.path.join(REV, 'E2_validity_conditioning.csv'))
full_rank = E2s[E2s.share_rank_deficient == 0]
deficient = E2s[E2s.share_rank_deficient == 1]
single = E2p[(E2p.n_p == 1) | (E2p.n_q == 1)]
ev = E2v.set_index(['dataset', 'variant']).pearson
num['E1'] = {'max_dmu': float(E1[['maxdiff_mu_lam0.5', 'maxdiff_mu_lam0.85', 'maxdiff_mu_lam1.0']].max().max()),
             'identical': int(E1.resample_identical.sum()), 'n': len(E1)}
num['E2'] = {'fallbacks': int(E2s.fallbacks.sum()), 'n_any_deficient': int((E2s.share_rank_deficient > 0).sum()),
             'n_all_deficient': len(deficient), 'single_pairs': len(single),
             'single_datasets': sorted(single.dataset.unique().tolist())}
mac.update({
    'EOneMax': f"{num['E1']['max_dmu']:.1e}".replace('e-', r'\times 10^{-') + '}',
    'EOneIdentical': num['E1']['identical'],
    'ETwoAnyDef': num['E2']['n_any_deficient'], 'ETwoAllDef': num['E2']['n_all_deficient'],
    'ETwoFullRank': len(full_rank),
    'ETwoFullMax': f"{full_rank.median_rel_change_weighting.max():.0e}".replace('e-0', r'\times 10^{-') + '}',
    'ETwoDefMin': f"{deficient.median_rel_change_weighting.min():.0e}".replace('e-0', r'\times 10^{-') + '}',
    'ETwoDefMax': f"{deficient.median_rel_change_weighting.max():.2f}",
    'ETwoSingle': len(single), 'ETwoSingleDs': word(single.dataset.nunique()),
    'ETwoCondMin': f"{E2s.median_cond.min():.0f}", 'ETwoCondMax': f"{E2s.median_cond.max():.1e}".replace('e+0', r'\times 10^{') + '}',
    'SpliceDef': f"{ev[('splice', 'eps=1e-6 (default)')]:.2f}", 'SpliceEpsBig': f"{ev[('splice', 'eps=1e-1')]:.2f}",
    'SpliceEucl': f"{ev[('splice', 'Euclidean')]:.2f}", 'SpliceLW': f"{ev[('splice', 'Ledoit-Wolf')]:.2f}",
    'CarDef': f"{ev[('car', 'eps=1e-6 (default)')]:.2f}", 'CarEucl': f"{ev[('car', 'Euclidean')]:.2f}",
})
claims['E2: the Euclidean fallback never fires'] = num['E2']['fallbacks'] == 0
claims['E1: lambda does not change mu (< 1e-14)'] = num['E1']['max_dmu'] < 1e-14

# ======================================================================= cost (one definition: single-process profile)
CP = pd.read_csv(os.path.join(TAB, 'T_cost_profile.csv')).set_index('dataset')
STAGE = {'esda_rf_s': 'ESDA: random-forest feature weights', 'esda_kmeans_s': 'ESDA: subgroup search ($k$-means, silhouette)',
         'esda_other_s': 'ESDA: distances, aggregation, normalisation', 'typing_s': 'Difficulty typing ($k$-NN)',
         'synthesis_s': 'Synthesis'}
share = CP[list(STAGE)].div(CP.mirt_s, axis=0)
CP['speedup'] = CP.mirt_s / CP.fast_s
ratio = (CP.mirt_s / CP.smote_s)
lines = [f"{lab_} & {CP[c].median():.3f} & {100 * share[c].median():.0f} \\\\" for c, lab_ in STAGE.items()]
write('tab_cost.tex', r"""\begin{table}[t]
\caption{Where MIRT spends its time (single process, first training fold of every dataset; median over
""" + str(len(CP)) + r""" datasets of the median of five interleaved runs) and the median share of each stage.
The cost ratio quoted in the text is the median over datasets of the per-dataset ratio MIRT/SMOTE
(""" + f"{ratio.median():.0f}" + r"""), which differs from the ratio of the two medians below}\label{tab:cost}
\centering\scriptsize\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lrr@{}}
\toprule
Stage of MIRT & Time (s) & Share (\%)\\
\midrule
""" + '\n'.join(lines) + r"""
\midrule
Total MIRT & """ + f"{CP.mirt_s.median():.3f}" + r""" & 100 \\
SMOTE (for comparison) & """ + f"{CP.smote_s.median():.3f}" + r""" & \\
MIRT with cheaper ESDA estimators & """ + f"{CP.fast_s.median():.3f}" + r""" & \\
\bottomrule
\end{tabular}
\end{table}
""")
t = df.drop_duplicates(['dataset', 'rep', 'fold', 'method']).groupby('method')['resample_s']
cost = pd.DataFrame({'mean': t.mean(), 'median': t.median()})
F = pd.read_csv(os.path.join(EXP, 'results_fast', 'ALL_RESULTS.csv'))
Gf = F.groupby('dataset').gmean.mean()
pb_fast = bayes(G['MIRT'], Gf.loc[G.index])

# Fig S1 (Online Resource 1): cost vs rank
fig, ax = plt.subplots(figsize=(4.6, 3.2))
for mth in order:
    if mth == 'No resampling':
        continue
    is_m = mth == 'MIRT'
    xx, yy = cost.loc[mth, 'mean'], r_all[mth]
    ax.scatter(xx, yy, s=40 if is_m else 16, color=BLUE if is_m else GREY, zorder=3, edgecolor='white', lw=0.6)
    ax.annotate(mth, (xx, yy), xytext=(4, 2), textcoords='offset points', fontsize=6.2,
                color=INK if is_m else MUTED, fontweight='bold' if is_m else 'normal')
ax.set_xscale('log'); ax.invert_yaxis()
ax.set_xlabel('Mean resampling time per fold (s, log scale; 3 folds in parallel)')
ax.set_ylabel('Average rank on G-mean (1 = best)')
ax.grid(color='#e4e3df', lw=0.5); ax.set_axisbelow(True)
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)
save(fig, 'FigS1')

# ======================================================================= Fig 2: critical-difference diagram
rs = r_all.sort_values()
fig, ax = plt.subplots(figsize=(6.85, 2.9))
lo, hi = 1, int(np.ceil(rs.max()))
ax.set_xlim(lo - 0.3, hi + 0.3); ax.set_ylim(0, 1); ax.axis('off')
ax.plot([lo, hi], [0.86, 0.86], color=INK, lw=0.8)
for t_ in range(lo, hi + 1):
    ax.plot([t_, t_], [0.86, 0.885], color=INK, lw=0.8)
    ax.text(t_, 0.91, str(t_), ha='center', va='bottom', fontsize=7)
ax.plot([lo, lo + cd], [0.98, 0.98], color=INK, lw=1.2)
ax.text(lo + cd / 2, 1.0, f'CD = {cd:.2f}', ha='center', va='bottom', fontsize=7)
names = rs.index.tolist(); half = (len(names) + 1) // 2
for i, nm in enumerate(names):
    left = i < half
    y = 0.78 - (i if left else len(names) - 1 - i) * (0.72 / half)
    x_end = lo - 0.2 if left else hi + 0.2
    col = BLUE if nm == 'MIRT' else INK
    ax.plot([rs[nm], rs[nm], x_end], [0.86, y, y], color=col, lw=1.4 if nm == 'MIRT' else 0.7)
    ax.text(x_end + (-0.05 if left else 0.05), y, f"{nm}{'†' if nm in FALLBACK else ''} ({rs[nm]:.2f})",
            ha='right' if left else 'left', va='center', fontsize=7, color=col, fontweight='bold' if nm == 'MIRT' else 'normal')
cliques, vals = [], rs.values
for i in range(len(vals)):
    j = max(jj for jj in range(i, len(vals)) if vals[jj] - vals[i] < cd)
    if j > i and not any(a <= i and j <= b for a, b in cliques):
        cliques.append((i, j))
for c_i, (a, b) in enumerate(cliques):
    yy = 0.83 - 0.025 * c_i
    ax.plot([vals[a] - 0.04, vals[b] + 0.04], [yy, yy], color=MUTED, lw=2.0, solid_capstyle='round')
save(fig, 'FigS3')

# ======================================================================= macros
r_hard_sorted = r_hard.sort_values()
pclf = {c_: quiet(dls.analyse, per_ds('gmean', c_), 'MIRT')[1].set_index('baseline') for c_ in CLFS}
for c_, nm in [('KNN', 'Knn'), ('SVM', 'Svm'), ('CART', 'Cart'), ('RF', 'Rf'), ('LGBM', 'Lgbm')]:
    rc = ranks(per_ds('gmean', c_)).sort_values()
    mac[f'Mirt{nm}Pos'] = ORD[list(rc.index).index('MIRT') + 1]
    mac[f'Best{nm}'] = rc.index[0]
    ks = int((pclf[c_].holm_p < 0.05).sum())
    mac[f'NSig{nm}'] = word(ks)
    Pc = per_ds('gmean', c_)
    mac[f'Fried{nm}Exp'] = int(np.floor(np.log10(friedmanchisquare(*[Pc[mm] for mm in Pc.columns])[1]))) + 1
esm = E7
mac.update({
    'FriedmanChi': f'{chi2:.1f}', 'FriedmanExp': int(np.floor(np.log10(pF))) + 1, 'ImanF': f'{ff:.1f}', 'CD': f'{cd:.2f}',
    'MirtRank': f"{r_all['MIRT']:.2f}", 'MirtPos': ORD[order.index('MIRT') + 1],
    'FirstName': order[0], 'FirstRank': f'{r_all[order[0]]:.2f}',
    'SecondName': order[1], 'SecondRank': f'{r_all[order[1]]:.2f}',
    'ThirdName': order[2], 'ThirdRank': f'{r_all[order[2]]:.2f}',
    'NSigAll': word(len(sig_all)), 'SigAllList': nice(sorted(sig_all, key=lambda b: PW.loc[b, 'mean_diff'])),
    'NNotSigAll': word(17 - len(sig_all)),
    'SigRecentList': nice([b for b in RECENT if b in sig_all]),
    'NTost': word(len(tost_eq)), 'NTostBl': word(len(tost_eq)) + (' baseline' if len(tost_eq) == 1 else ' baselines'), 'TostList': nice(sorted(tost_eq, key=lambda b: r_all[b])),
    'NRope': word(len(rope_eq)), 'RopeList': nice(sorted(rope_eq, key=lambda b: r_all[b])),
    'NUndecided': word(len(undecided)), 'UndecidedList': nice(sorted(undecided, key=lambda b: r_all[b])),
    'NSigRev': word(len(sig_rev)),
    'SmoteDiff': f"{PW.loc['SMOTE', 'mean_diff']:+.4f}", 'SmoteHL': f"{PW.loc['SMOTE', 'hl']:+.4f}",
    'SmoteHLlo': f"{PW.loc['SMOTE', 'hl_lo']:+.4f}", 'SmoteHLhi': f"{PW.loc['SMOTE', 'hl_hi']:+.4f}",
    'SmoteWTL': PW.loc['SMOTE', 'W/T/L'], 'SmoteRope': f"{PW.loc['SMOTE', 'P(rope)']:.2f}",
    'SmoteWorse': f"{PW.loc['SMOTE', 'P(worse)']:.2f}", 'SmoteTost': f"{PW.loc['SMOTE', 'holm_tost']:.3f}",
    'SmoteRopeHalf': f"{rope_sens['SMOTE'][0.005]:.2f}", 'SmoteRopeTwo': f"{rope_sens['SMOTE'][0.02]:.2f}",
    'MccrRope': f"{PW.loc['MC-CCR', 'P(rope)']:.2f}", 'MccrRopeTwo': f"{rope_sens['MC-CCR'][0.02]:.2f}",
    'PowerMDE': f"{mde['unadjusted']:.3f}", 'PowerMDEHolm': f"{mde['holm_strictest']:.3f}",
    'MirtBacc': f"{means.loc['MIRT', 'bacc']:.3f}", 'MirtFone': f"{means.loc['MIRT', 'f1']:.3f}",
    'MirtMcc': f"{means.loc['MIRT', 'mcc']:.3f}", 'SmoteBacc': f"{means.loc['SMOTE', 'bacc']:.3f}",
    'SmoteFone': f"{means.loc['SMOTE', 'f1']:.3f}", 'SmoteMcc': f"{means.loc['SMOTE', 'mcc']:.3f}",
    'MirtG': f"{G['MIRT'].mean():.4f}", 'SmoteG': f"{G['SMOTE'].mean():.4f}",
    'SoupG': f"{means.loc['SOUP', 'gmean']:.3f}", 'SoupFone': f"{means.loc['SOUP', 'f1']:.3f}",
    'SoupMcc': f"{means.loc['SOUP', 'mcc']:.3f}",
    'PosBacc': ORD[other['bacc']['position']], 'PosFone': ORD[other['f1']['position']],
    'PosMcc': ORD[other['mcc']['position']], 'PosAuc': ORD[other['auc']['position']],
    'AboveMcc': nice(other['mcc']['better_than_mirt']), 'AboveAuc': nice(other['auc']['better_than_mirt']),
    'FirstBacc': other['bacc']['first'], 'FirstFone': other['f1']['first'],
    'HardMirtRank': f"{r_hard['MIRT']:.2f}", 'HardMirtPos': ORD[list(r_hard_sorted.index).index('MIRT') + 1],
    'HardAhead': nice([f'{mm} ({r_hard[mm]:.2f})' for mm in r_hard_sorted.index[:list(r_hard_sorted.index).index('MIRT')]]),
    'SigHardList': nice(sorted(sig_hard, key=lambda b: b.lower())),
    'MccrHardWTL': pw_hard.loc['MC-CCR', 'W/T/L'], 'MccrHardP': f"{pw_hard.loc['MC-CCR', 'holm_p']:.3f}",
    'NoFbPos': ORD[num['rank_without_fallback']['mirt_pos']], 'NoFbFirst': num['rank_without_fallback']['first'],
    'FailAdasyn': f"{fail['ADASYN']:.0f}", 'FailKmeans': f"{fail['KMeans-SMOTE']:.0f}",
    'NFailAdasynDs': int((fail_ds['ADASYN'] > 0).sum()), 'NFailKmeansDs': int((fail_ds['KMeans-SMOTE'] > 0).sum()),
    # combinations
    'NComb': CM['gmean'].shape[1], 'BestComb': (best_c.method if best_c.method not in REFM else best_c.method.lower()) + ' with ' + CLF_LABEL[best_c.clf],
    'BestCombRank': f"{best_c['rank']:.1f}", 'BestCombG': f"{best_c.gmean:.3f}",
    'TopTenSvm': word(int(top10_clf.get('SVM', 0))), 'TopTenRf': word(int(top10_clf.get('RF', 0))),
    'TopTenLgbm': word(int(top10_clf.get('LGBM', 0))), 'TopTenKnn': word(int(top10_clf.get('KNN', 0))),
    'TopTenCart': word(int(top10_clf.get('CART', 0))),
    'MirtBestCombPos': ORD.get(int(ctab[ctab.method == 'MIRT'].pos.min()), str(int(ctab[ctab.method == 'MIRT'].pos.min()))),
    'SmoteBestCombPos': ORD.get(int(ctab[ctab.method == 'SMOTE'].pos.min()), str(int(ctab[ctab.method == 'SMOTE'].pos.min()))),
    'GainKnn': f"{gain['KNN']['smote_gain']:.3f}", 'GainCart': f"{gain['CART']['smote_gain']:.3f}",
    'GainSvm': f"{gain['SVM']['smote_gain']:.3f}", 'GainRf': f"{gain['RF']['smote_gain']:.3f}",
    'GainLgbm': f"{gain['LGBM']['smote_gain']:.3f}",
    'NoneKnn': f"{gain['KNN']['none']:.3f}", 'NoneSvm': f"{gain['SVM']['none']:.3f}", 'NoneRf': f"{gain['RF']['none']:.3f}",
    'NoneLgbm': f"{gain['LGBM']['none']:.3f}", 'NoneCart': f"{gain['CART']['none']:.3f}",
    'GainRho': f"{rho_gain:.2f}",
    # class weighting
    'CwCartG': f"{CWT.loc['CART', 'cw']:.3f}", 'CwSvmG': f"{CWT.loc['SVM', 'cw']:.3f}",
    'CwRfG': f"{CWT.loc['RF', 'cw']:.3f}", 'CwLgbmG': f"{CWT.loc['LGBM', 'cw']:.3f}",
    'NCwSmoteSig': word(int(((CWT.p_smote_cw_holm < 0.05) & (CWT.smote > CWT.cw)).sum())),
    'NCwMirtSig': word(int(((CWT.p_mirt_cw_holm < 0.05) & (CWT.mirt > CWT.cw)).sum())),
    # validity
    'EsdaR': f"{E7.loc['ESDA', 'med']:.2f}", 'EsdaRlo': f"{E7.loc['ESDA', 'lo']:.2f}", 'EsdaRhi': f"{E7.loc['ESDA', 'hi']:.2f}",
    'KnnR': f"{E7.loc['kNN-overlap', 'med']:.2f}", 'KnnRlo': f"{E7.loc['kNN-overlap', 'lo']:.2f}",
    'KnnRhi': f"{E7.loc['kNN-overlap', 'hi']:.2f}", 'KnnBetter': int(E7.loc['kNN-overlap', 'better']),
    'KnnP': f"{E7.loc['kNN-overlap', 'p_holm']:.0e}".replace('e-0', r'\times 10^{-').replace('e-', r'\times 10^{-') + '}',
    'CentEuclR': f"{E7.loc['Centroid-Euclidean', 'med']:.2f}", 'CentMahaR': f"{E7.loc['Centroid-Mahalanobis', 'med']:.2f}",
    'NoSubR': f"{E7.loc['ESDA-noSubgroups', 'med']:.2f}", 'NoRfR': f"{E7.loc['ESDA-noRF', 'med']:.2f}",
    'EuclEsdaR': f"{E7.loc['ESDA-Euclidean', 'med']:.2f}", 'SoupR': f"{E7.loc['SOUP', 'med']:.2f}",
    'NThreeR': f"{E7.loc['N3', 'med']:.2f}", 'NOneR': f"{E7.loc['N1', 'med']:.2f}", 'RvalR': f"{E7.loc['R-value', 'med']:.2f}",
    'FOneR': f"{E7.loc['F1-overlap', 'med']:.2f}",
    'NotSigList': nice([{'ESDA-noRF': 'ESDA with uniform weights', 'ESDA-noSubgroups': 'ESDA with one subgroup per class',
                         'ESDA-Euclidean': 'ESDA with Euclidean distances',
                         'Centroid-Euclidean': 'the Euclidean centroid similarity',
                         'Centroid-Mahalanobis': 'the Mahalanobis centroid similarity', 'SOUP': 'the SOUP similarity',
                         'F1-overlap': "Fisher's F1", 'N1': 'N1', 'N3': 'N3', 'R-value': 'the R-value',
                         'kNN-overlap': 'the $k$-NN overlap'}[e] for e in not_sig]),
    'NNotSig': word(len(not_sig)),
    'CartCeil': f"{cm_:.2f}", 'SplitHalf': f"{sm_:.2f}",
    'OldEsdaMed': f"{old.median():.2f}", 'OldEsdaPos': int((old > 0).sum()),
    'EsdaCIpos': esda_ci_excl0,
    'KnnKfive': f"{num['validity']['k5']['kNN-overlap']:.2f}", 'EsdaKfive': f"{num['validity']['k5']['ESDA']:.2f}",
    'NKfive': len(k5),
    'EsdaTime': f"{tmed['ESDA']:.1f}", 'KnnTime': f"{tmed['kNN-overlap']:.2f}",
    'EsdaWorst': nice([f"{d} ($r={v:.2f}$)" for d, v in cons['ESDA'].sort_values().head(3).items()]),
    'PerClfText': '; '.join(f"{CLF_LABEL[c_]} {per_clf[c_]['kNN-overlap']:.2f} vs.\\ {per_clf[c_]['ESDA']:.2f}" for c_ in CLFS),
    # ablation
    'AblChi': f'{chiA:.2f}', 'AblP': f'{pA:.2f}', 'AblMinRope': f"{AB.rope.min():.2f}",
    'AblNTost': word(int((AB.holm_tost < 0.05).sum())),
    # sensitivity
    'NSens': len(SE), 'SensDiffMin': f"{SE['diff'].min():+.4f}", 'SensDiffMax': f"{SE['diff'].max():+.4f}",
    'SensNSigBetter': word(num['sensitivity']['n_sig_better_than_smote']),
    'SensNSigWorse': word(num['sensitivity']['n_sig_worse_than_smote']),
    'SensDefShare': f"{100 * default.share_k_lt1:.0f}", 'SensDefMin': f"{default.kappa_min:.2f}",
    'SensMuOffDiff': f"{SE.loc['MIRT[mu-off: b=0,eta=1]', 'diff']:+.4f}",
    'SensStrongShare': f"{100 * SE[(SE.beta == 5) & (SE.kmin == 0.2) & np.isinf(SE.rho)].share_k_lt1.iloc[0]:.0f}",
    'SensStrongMin': f"{SE[(SE.beta == 5) & (SE.kmin == 0.2) & np.isinf(SE.rho)].kappa_min.iloc[0]:.2f}",
    'SensStrongFloor': f"{100 * SE[(SE.beta == 5) & (SE.kmin == 0.2) & np.isinf(SE.rho)].floor_share.iloc[0]:.0f}",
    'SensStrongDiff': f"{SE[(SE.beta == 5) & (SE.kmin == 0.2) & np.isinf(SE.rho)]['diff'].iloc[0]:+.4f}",
    'SensMinRope': f"{SE['P(rope)'].min():.2f}",
    # v2
    'VtwoG': f"{PV['gmean']['MIRT-v2'].mean():.4f}", 'VtwoUnifG': f"{PV['gmean']['MIRT-v2[uniform-mu]'].mean():.4f}",
    'VtwoNoCleanG': f"{PV['gmean']['MIRT-v2[no-clean]'].mean():.4f}", 'VtwoSmoteG': f"{PV['gmean']['SMOTE'].mean():.4f}",
    'VtwoSmoteDiff': f"{v2_vs_smote['diff']:+.4f}", 'VtwoSmoteP': f"{v2_vs_smote.holm:.3f}",
    'VtwoSmoteWTL': v2_vs_smote.wtl, 'VtwoUnifDiff': f"{v2_vs_unif['diff']:+.4f}", 'VtwoUnifP': f"{v2_vs_unif.holm:.3f}",
    'VtwoUnifWTL': v2_vs_unif.wtl, 'VtwoUnifRope': f"{v2_vs_unif['P(rope)']:.2f}",
    'VtwoSmoteRope': f"{v2_vs_smote['P(rope)']:.2f}",
    'VtwoMcc': f"{PV['mcc']['MIRT-v2'].mean():.3f}", 'VtwoSmoteMcc': f"{PV['mcc']['SMOTE'].mean():.3f}",
    # cost
    'ProfMirt': f"{CP.mirt_s.median():.2f}", 'ProfMirtMin': f"{CP.mirt_s.min():.2f}", 'ProfMirtMax': f"{CP.mirt_s.max():.1f}",
    'ProfSmote': f"{CP.smote_s.median():.3f}", 'ProfRatio': f"{ratio.median():.0f}",
    'ShareRf': f"{100 * share['esda_rf_s'].median():.0f}", 'ShareKm': f"{100 * share['esda_kmeans_s'].median():.0f}",
    'ShareSyn': f"{100 * share['synthesis_s'].median():.0f}", 'ShareTyp': f"{100 * share['typing_s'].median():.0f}",
    'ShareEsda': f"{100 * (share['esda_rf_s'] + share['esda_kmeans_s'] + share['esda_other_s']).median():.0f}",
    'FastTrees': 20, 'FastSil': 1000, 'FastSpeed': f"{CP.speedup.median():.1f}",
    'FastG': f"{Gf.mean():.4f}", 'FastRope': f"{pb_fast[1]:.2f}",
    'CostMcrbo': f"{cost.loc['MC-RBO', 'mean']:.1f}", 'CostMwmote': f"{cost.loc['MWMOTE', 'mean']:.1f}",
    'CostMirt': f"{cost.loc['MIRT', 'mean']:.2f}", 'CostSmote': f"{cost.loc['SMOTE', 'mean']:.3f}",
    'AnchorRows': anc_rows, 'AnchorDs': f"{anc_ds:.4f}",
    'DriftN': word(len(drift_ds)), 'DriftDs': nice(drift_ds), 'DriftMax': f"{num['mirt_drift_dataset_mean_max']:.5f}",
})

# ======================================================================= qualitative statements checked against the data
claims.update({
    'MIRT is not first on G-mean': order[0] != 'MIRT',
    'SMOTE ranks first on G-mean': order[0] == 'SMOTE',
    'MIRT within the Nemenyi CD of the best': r_all['MIRT'] - r_all.min() < cd,
    'no baseline significantly better than MIRT on G-mean': len(sig_rev) == 0,
    'MIRT is not significantly better than SMOTE': 'SMOTE' not in sig_all,
    'MIRT mean G-mean below SMOTE': G['MIRT'].mean() < G['SMOTE'].mean(),
    'SOUP has the highest mean G-mean': means['gmean'].idxmax() == 'SOUP',
    'SOUP macro-F1 and MCC below SMOTE': means.loc['SOUP', 'f1'] < means.loc['SMOTE', 'f1'] and means.loc['SOUP', 'mcc'] < means.loc['SMOTE', 'mcc'],
    'no resampling ranks last on G-mean': order[-1] == 'No resampling',
    'no resampling has the best MCC': means['mcc'].idxmax() == 'No resampling',
    'MIRT not first in the hard regime': r_hard.idxmin() != 'MIRT',
    'MIRT position unchanged or similar without fallback methods': abs(num['rank_without_fallback']['mirt_pos'] - (order.index('MIRT') + 1)) <= 2,
    'k-NN and SVM: large Friedman differences': mac['FriedKnnExp'] <= -10 and mac['FriedSvmExp'] <= -10,
    'best combination is not MIRT': best_c.method != 'MIRT',
    'TOST establishes equivalence with at least one baseline': len(tost_eq) >= 1,
    'k-NN and SVM gain most from SMOTE': set(sorted(gain, key=lambda c_: -gain[c_]['smote_gain'])[:2]) == {'KNN', 'SVM'},
    'MDO, MC-RBO and SWIM lose to MIRT on most datasets': all(int(PW.loc[b, 'W/T/L'].split('/')[0]) > len(G) / 2
                                                             for b in ['MDO', 'MC-RBO', 'SWIM']),
    'class weighting improves on no resampling for at least three of four classifiers': int((CWT.cw > CWT.none).sum()) >= 3,
    'worked example: k-NN overlap agrees at least as well as ESDA on both datasets':
        all(cons.loc[d, 'kNN-overlap'] >= cons.loc[d, 'ESDA'] for d in ['satimage', 'ecoli']),
    'worked example: both datasets are above the median ESDA validity':
        all(cons.loc[d, 'ESDA'] > cons['ESDA'].median() for d in ['satimage', 'ecoli']),
    'weak classifiers gain more from resampling (negative rank correlation)': rho_gain < 0 and p_gain < 0.05,
    'k-NN overlap beats ESDA significantly': E7.loc['kNN-overlap', 'p_holm'] < 0.05 and E7.loc['kNN-overlap', 'med'] > E7.loc['ESDA', 'med'],
    'k-NN overlap beats ESDA for every classifier target': all(per_clf[c_]['kNN-overlap'] > per_clf[c_]['ESDA'] for c_ in CLFS),
    'centroid Euclidean not significantly different from ESDA': 'Centroid-Euclidean' in not_sig,
    'one subgroup per class is not worse than ESDA': E7.loc['ESDA-noSubgroups', 'med'] >= E7.loc['ESDA', 'med'],
    'SOUP similarity worse than ESDA': E7.loc['SOUP', 'med'] < E7.loc['ESDA', 'med'] and E7.loc['SOUP', 'p_holm'] < 0.05,
    'CART confusion predicts the other classifiers better than ESDA': cm_ > E7.loc['ESDA', 'med'],
    'ablation: no variant significantly different': (AB.holm_two >= 0.05).all() and (AB.holm_two_h >= 0.05).all(),
    'sensitivity: no configuration significantly better than SMOTE': num['sensitivity']['n_sig_better_than_smote'] == 0,
    'sensitivity: more than one configuration significantly worse (text: "are")': num['sensitivity']['n_sig_worse_than_smote'] > 1,
    'ADASYN and KMeans-SMOTE rank below MIRT': max(r_all['MIRT'], 0) < min(r_all['ADASYN'], r_all['KMeans-SMOTE']),
    'ablation: TOST establishes equivalence for all five variants': int((AB.holm_tost < 0.05).sum()) == 5 == len(AB),
    'sensitivity: strongest setting modulates most classes': SE[(SE.beta == 5) & (SE.kmin == 0.2) & np.isinf(SE.rho)].share_k_lt1.iloc[0] > default.share_k_lt1,
    'sensitivity: kappa_min never binds at the default': default.floor_share == 0,
    'v2 not significantly better than SMOTE': not (v2_vs_smote.holm < 0.05 and v2_vs_smote['diff'] > 0),
    'v2 not better than its uniform-mu control': not (v2_vs_unif.holm < 0.05 and v2_vs_unif['diff'] > 0),
    'MC-RBO and MWMOTE slower than MIRT': cost.loc['MC-RBO', 'mean'] > cost.loc['MIRT', 'mean'] < cost.loc['MWMOTE', 'mean'],
    'MIRT, SMOTE and multiclass methods never failed': all(fail[mm] == 0 for mm in ['MIRT', 'SMOTE', 'SOUP', 'MDO', 'MC-CCR', 'MC-RBO', 'SWIM', 'KNNOR', 'Static-SMOTE']),
    'MIRT takes about a second per training set': 0.5 <= CP.mirt_s.median() <= 1.5,
    'cheaper ESDA practically equivalent in accuracy': pb_fast[1] >= 0.95,
    'RF and k-means are the two most expensive stages': set(share.median().sort_values().index[-2:]) == {'esda_rf_s', 'esda_kmeans_s'},
})
num['claims'] = {k: bool(v) for k, v in claims.items()}
bad = [k for k, v in claims.items() if not v]
with open(os.path.join(OUT, 'numbers.tex'), 'w', encoding='utf-8') as f:
    f.write('% generated by make_assets.py from the result files - do not edit\n')
    for k, v in mac.items():
        # typographic minus for negative numbers (works in text and in maths); exponents like 10^{-6} are left alone
        v = re.sub(r'(?<![{\^\w])-(?=\d)', r'\\ensuremath{-}', str(v))
        f.write('\\newcommand{\\%s}{%s}\n' % (k, v))
num['macros'] = mac
json.dump(num, open(os.path.join(OUT, 'numbers.json'), 'w'), indent=1, default=str)
ESM_TABLES = [('esm_validity_per_dataset.csv', C[C.target == 'consensus'].pivot(index='dataset', columns='estimator', values='pearson')),
              ('esm_pairwise.csv', PW), ('esm_ablation_per_dataset.csv', PA), ('esm_v2_per_dataset.csv', PV['gmean']),
              ('esm_fallback_per_dataset.csv', fail_ds * 100), ('esm_covariance.csv', E2s.set_index('dataset')),
              ('esm_cost_benchmark.csv', cost.loc[order].assign(fail_pct=fail.loc[order])),
              ('esm_cw_per_dataset.csv', CM['gmean'][[c for c in CM['gmean'].columns if c.startswith(('Class weighting', 'No resampling'))]])]
ESM_TABLES += [(f'esm_{met}_per_dataset.csv', per_ds(met)[order]) for met in ['gmean', 'bacc', 'f1', 'mcc']]
for nm, T in ESM_TABLES:
    T.round(4).to_csv(os.path.join(OUT, nm))
print('written: tab_datasets, tab_main, tab_pairwise, tab_combinations, tab_cw, tab_validity, tab_worked, tab_ablation,',
      'tab_sensitivity, tab_v2, tab_cost | Fig2-Fig6, FigS1 | numbers.tex')
if bad:
    print('CLAIMS THAT DO NOT HOLD (fix the text before building):')
    for b in bad:
        print('  -', b)
    sys.exit(1)
print(f'all {len(claims)} claims hold')
