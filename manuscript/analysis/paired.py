from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import ttest_rel
from statsmodels.stats.multitest import multipletests
from threadpoolctl import threadpool_limits
from sklearn.metrics import roc_auc_score
threadpool_limits(1)
D=Path('rebuilt');d=pd.read_csv(D/'states.csv');act=pd.read_csv(D/'actions.csv')
rng=np.random.default_rng(412)
tests=[];out=[];points=[]
for panel,df,cols in [('c',d,['progress','alternative','p_stop']),('f',act,['no_action','given','policy'])]:
 for e,g in df.groupby('exp'):
  groups=list(g.groupby('person'));n=len(groups)
  W=rng.multinomial(n,np.ones(n)/n,size=10000).astype(float)
  stats=[]
  for col in cols:
   if panel=='c':
    pos=[u.loc[u.stop==1,col].values for _,u in groups];neg=[np.sort(u.loc[u.stop==0,col].values) for _,u in groups]
    H=np.array([[(np.searchsorted(y,x,'left').sum()+np.searchsorted(y,x,'right').sum())*.5 for y in neg] for x in pos])
    den=np.outer(list(map(len,pos)),list(map(len,neg)))
    val=H.sum()/den.sum();assert np.isclose(val,roc_auc_score(g.stop,g[col]))
    per=H.diagonal()/np.maximum(den.diagonal(),1);per[den.diagonal()==0]=np.nan
    b=((W@H)*W).sum(1)/((W@den)*W).sum(1)
   else:
    per=(g[col]-g.random).groupby(g.person).mean().values;val=per.mean();b=W@per/n
   out.append([panel,e,col,val,*np.quantile(b,[.025,.975])]);stats.append((val,b,per))
   points.extend([[panel,e,col,x] for x in per if np.isfinite(x)])
  for i,j in [(0,1),(1,2),(0,2)]:
   diff=stats[j][0]-stats[i][0];delta=stats[j][1]-stats[i][1]
   p=(1+(np.abs(delta-diff)>=abs(diff)).sum())/(len(W)+1)
   tests.append([panel,e,i,j,cols[i],cols[j],diff,p])
t=pd.DataFrame(tests,columns='panel exp i j first second difference p'.split())
t['adjusted']=t.groupby('panel').p.transform(lambda x:multipletests(x,method='holm')[1])
print(t);t.to_csv(D/'paired_tests.csv',index=False)
pd.DataFrame(out,columns='panel exp model mean low high'.split()).to_csv(D/'estimates.csv',index=False)
pd.DataFrame(points,columns='panel exp model value'.split()).to_csv(D/'dots.csv',index=False)
