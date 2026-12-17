from pathlib import Path
import pandas as pd,numpy as np
P=Path('model/runs/cells')
ref=pd.concat([pd.read_csv(f) for arm in ('exp3','exp4_frozen') for f in P.glob('p?s?/eval_'+arm+'/teacher_forced_predictions.csv')]).query('k>=1 and stop==0')
a=pd.read_csv('rebuilt/actions.csv')
z=ref.merge(a,validate='1:1')
print(len(ref),len(a),len(z),abs(z.p_stop-z.check).max())
assert len(ref)==len(a)==len(z) and abs(z.p_stop-z.check).max()<.0001
print(z.groupby('exp').person.nunique())
