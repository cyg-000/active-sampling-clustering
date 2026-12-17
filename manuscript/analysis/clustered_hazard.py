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
import pandas as pd,numpy as np,statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_cluster_2groups
from sklearn.preprocessing import StandardScaler
z=pd.read_csv(STATES).dropna(subset=['silhouette','compactness'])
print((z.event_index-z.k-2*z.revisions_so_far).value_counts(),z.person_hash.nunique())
x=z.assign(time=np.log1p(z.elapsed_s),delete=z.action.eq('delete').astype(int),view=z.exp.eq('exp4').astype(int))[['event_index','time','k','delete','n_points','view','silhouette','delta_silhouette']].fillna(0)
m=sm.Logit(z.stop,sm.add_constant(StandardScaler().fit_transform(x))).fit(disp=False)
se=np.sqrt(np.diag(cov_cluster_2groups(m,z.person_hash.factorize()[0],z.base_uuid.factorize()[0])[0]))
for b,s in zip(m.params.iloc[-2:],se[-2:]):print(b,b-1.96*s,b+1.96*s)
print(pd.read_csv(STATES)[['silhouette','compactness']].isna().sum())
