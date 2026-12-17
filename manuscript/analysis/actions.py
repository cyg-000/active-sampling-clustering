from pathlib import Path
import sys,json,numpy as np,pandas as pd,torch
P=Path('model');sys.path.insert(0,str(P))
from model import AnchorRNN
from data import tensor_state
from geometry import cell_of,cell_center,nearest_labels
torch.set_num_threads(1)
ds=json.loads((P/'data/sequences_clean.json').read_text())
grid=np.stack([cell_center(i,24,16) for i in range(384)])
m=AnchorRNN(24,16,128,128,True).eval()
rng=np.random.default_rng(412)
@torch.no_grad()
def run(cell):
 ck=torch.load(cell/'stop_f/best.pt',map_location='cpu',weights_only=True);m.load_state_dict(ck['model'])
 rows=[]
 from data import tensor_states
 ids=[n for n,s in enumerate(ds) if (s['person_fold'],s['stimulus_fold'])==(ck['fold'],ck['stim_fold'])]
 h=torch.zeros(len(ids),128)
 for i in range(max(len(ds[n]['states']) for n in ids)):
  live=[j for j,n in enumerate(ids) if i<len(ds[n]['states'])]
  seq=[ds[ids[j]] for j in live];states=[s['states'][i] for s in seq]
  batch=m.step(tensor_states(seq,states,24,16,'cpu'),h[live],'shared');h[live]=batch['h']
  for idx,j in enumerate(live):
   n=ids[j];s=ds[n];st=states[idx];pts=np.asarray(s['points'])
   o={key:val[idx:idx+1] for key,val in batch.items()}
   a=np.asarray(st['anchors']);k=len(a)
   if k<1 or st['stop']:continue
   target=nearest_labels(pts,s['states'][i+1]['anchors'])
   l,r=np.triu_indices(len(pts),1);same=target[l]==target[r]
   dist=((pts[:,None]-a)**2).sum(2);cur=dist.argmin(1)
   valid=np.ones(384,bool);valid[[cell_of(v,24,16) for v in a]]=False
   add=np.where(valid,o['add'][0].numpy(),-np.inf).argmax();delete=int(o['delete'][0,:k].argmax())
   pred=int(o['type'][0].argmax());human=int(st['action']=='delete')
   def action(d,j):
    if d:return nearest_labels(pts,np.delete(a,j,0))
    return np.where(((pts-grid[j])**2).sum(1)<dist.min(1),k,cur)
   ys=[cur,action(human,[add,delete][human]),action(pred,[add,delete][pred])]
   for j in rng.choice(k if human else np.flatnonzero(valid),10):ys.append(action(human,j))
   y=np.stack(ys);p=y[:,l]==y[:,r];u=p.sum(1);v=same.sum();adj=u*v/len(l);den=(u+v)/2-adj
   ari=np.divide((p&same).sum(1)-adj,den,out=np.ones(len(y)),where=den!=0)
   rows.append([s['exp'],s['person'],n,i,*ari[:3],ari[3:].mean(),float(o['stop'].sigmoid()[0])])
 return rows
rows=[]
for cell in sorted((P/'runs/cells').glob('p?s?')):
 rows.extend(run(cell));print(cell,len(rows),flush=True)
pd.DataFrame(rows,columns='exp person source_trial_index event_index no_action given policy random check'.split()).to_csv('rebuilt/actions.csv',index=False)
