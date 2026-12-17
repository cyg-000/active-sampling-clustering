from pathlib import Path
BASE = Path(__file__).resolve().parents[2]
STATES = BASE / 'analysis/outputs/anchor_states.csv'
if not STATES.exists():
    STATES = BASE / 'data/anchor_states.csv'
from pathlib import Path
BASE = Path(__file__).resolve().parents[2]
STATES = BASE / 'analysis/outputs/anchor_states.csv'
if not STATES.exists():
    STATES = BASE / 'data/anchor_states.csv'
import pandas as pd,numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from threadpoolctl import threadpool_limits
threadpool_limits(1)
P=Path('model/runs/cells')
def read(arm):
 return pd.concat([pd.read_csv(f) for f in P.glob('p?s?/eval_'+arm+'/teacher_forced_predictions.csv')]).query('k>=2')
d=pd.concat([read('exp3'),read('exp4_frozen')]).sort_values(['source_trial_index','event_index']).reset_index(drop=True)
h=pd.read_csv(STATES)
print(len(h),len(d))
for key in ['base_uuid','event_index','k','stop','n_points','exp']:
 print(key,(h[key]!=d[key]).sum())
assert (h[['base_uuid','event_index','k','stop']]==d[['base_uuid','event_index','k','stop']]).all().all()
d['time']=np.log1p(h.elapsed_s.clip(lower=0));d['delete']=h.action.eq('delete').astype(int);d['view']=d.exp.eq('exp4').astype(int)
d['rev']=h.revisions_so_far;d['q']=h.silhouette;d['delta']=h.delta_silhouette.fillna(0)
for (p,s),g in d.groupby(['fold','stim_fold']):
 train=d[~d.fold.isin([p,(p+1)%5])&~d.stim_fold.isin([s,(s+1)%5])]
 for key,extra in [('progress',[]),('alternative',['q','delta'])]:
  cols=['event_index','time','k','rev','delete','n_points','view']+extra
  m=make_pipeline(SimpleImputer(),StandardScaler(),LogisticRegression(max_iter=2000)).fit(train[cols],train.stop)
  d.loc[g.index,key]=m.predict_proba(g[cols])[:,1]
for arm in ['bias','adapted']:
 b=read('exp4_'+arm).sort_values(['source_trial_index','event_index'])
 d.loc[d.exp=='exp4',arm]=b.p_stop.values
for e,g in d.groupby('exp'):
 print(e,[roc_auc_score(g.stop,g[c]) for c in ['progress','alternative','p_stop']])
d.to_csv('rebuilt/states.csv',index=False)
