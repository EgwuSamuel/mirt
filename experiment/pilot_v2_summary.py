"""
Select the MIRT v2 configuration from the DEV-split pilot (results_pilot/).

Selection rule (fixed before looking at results):
  1. average the 10 CV folds per (dataset, classifier) block -> 7 x 5 = 35 blocks
  2. rank all variants within each block on multiclass G-mean (1 = best)
  3. choose the variant with the lowest mean rank; balanced accuracy breaks ties
The chosen configuration is then frozen in run_extended_benchmark.MIRT_V2_FINAL
and the EVAL split is run once.
"""
import os
import sys
import pandas as pd

here = os.path.dirname(os.path.abspath(__file__))
dirs = sys.argv[1:] or ['results_pilot', 'results_pilot2']
res = os.path.join(here, dirs[0])
files = [os.path.join(here, d, f) for d in dirs if os.path.isdir(os.path.join(here, d))
         for f in os.listdir(os.path.join(here, d)) if f.endswith('.csv') and '__' in f]
df = pd.concat([pd.read_csv(f) for f in files])
# anchors (NoResample, SMOTE) appear in both rounds with identical seeds -> keep one copy
df = df.drop_duplicates(['dataset', 'rep', 'fold', 'method', 'clf'])
blk = df.groupby(['dataset', 'clf', 'method'])[['gmean', 'bacc', 'f1', 'min_recall']].mean()
g = blk['gmean'].unstack()
ranks = g.rank(axis=1, ascending=False).mean()
summary = pd.DataFrame({
    'rank_gmean': ranks,
    'gmean': blk['gmean'].groupby('method').mean(),
    'bacc': blk['bacc'].groupby('method').mean(),
    'f1': blk['f1'].groupby('method').mean(),
    'min_recall': blk['min_recall'].groupby('method').mean(),
    'resample_s': df.drop_duplicates(['dataset', 'rep', 'fold', 'method'])
                    .groupby('method')['resample_s'].mean(),
}).sort_values(['rank_gmean', 'bacc'], ascending=[True, False])
print(f'{df.dataset.nunique()} dev datasets, {len(files)} folds, {g.shape[0]} blocks\n')
print(summary.round(4).to_string())
summary.round(4).to_csv(os.path.join(res, 'pilot_v2_summary.csv'))
print('\nper-dataset G-mean (classifiers pooled):')
print(df.groupby(['dataset', 'method'])['gmean'].mean().unstack().T
      .loc[summary.index].round(3).to_string())
