from matplotlib.font_manager import fontManager
FONT = next((n for n in ('Arial','Liberation Sans') if n in {f.name for f in fontManager.ttflist}), 'DejaVu Sans')
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'
OUT=ROOT/'rebuilt'
OUT.mkdir(exist_ok=True)
from pathlib import Path
import matplotlib.pyplot as plt,numpy as np,pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import t,ttest_rel,gaussian_kde
from statsmodels.stats.multitest import multipletests
B,O,I,G,T='#146fa7','#d47a00','#112e45','#708596','#008574'
plt.rcParams.update({'font.family':FONT,'font.size':6.5,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.55,'axes.labelcolor':I,'axes.edgecolor':I,'text.color':I,'xtick.color':I,'ytick.color':I,'xtick.major.size':2,'ytick.major.size':2,'xtick.major.width':.55,'ytick.major.width':.55,'xtick.labelsize':6,'ytick.labelsize':6,'legend.frameon':False,'legend.fontsize':6.3,'pdf.fonttype':42,'svg.fonttype':'none'})
a,b=[pd.read_csv(DATA/f'fig3{k}.csv',index_col=[0,1]) for k in 'ab']
c=pd.read_csv(DATA/'fig3c.csv',index_col=0)
keys=['process','linear_quality','threshold']
D=OUT
test=[]
for panel,df in zip('ab',[a,b]):
 for e,g in df.groupby(level=0):
  assert len(g)==56
  h,r=g.values.T;test.append([panel,e,(r-h).mean(),ttest_rel(r,h).pvalue])
for k in keys[1:]:
 assert len(c)==56
 test.append(['c',k,(c[k]-c.process).mean(),ttest_rel(c[k],c.process).pvalue])
stats=pd.DataFrame(test,columns=['panel','comparison','difference','p'])
stats['holm']=stats.groupby('panel').p.transform(lambda x:multipletests(x,method='holm')[1])
print(stats);stats.to_csv(D/'tests.csv',index=False)
def star(key):
 p=stats.set_index('comparison').loc[key,'holm'] if key in keys else None
 return '***' if p<.001 else '**' if p<.01 else '*' if p<.05 else 'n.s.'
def ci(v):return t.ppf(.975,len(v)-1)*np.std(v,ddof=1)/np.sqrt(len(v))
f=plt.figure(figsize=(183/25.4,68/25.4))
for x,l in zip([.009,.37,.679],'abc'):f.text(x,.922,l,size=8,weight='bold',color='black')
for j,df in enumerate([a,b]):
 ax=f.add_axes([.01 if not j else .364,.067,.351 if not j else .31,.808]);ax.axis('off')
 ax.set(xlim=(-.247,1.13),ylim=(-.15,1.36))
 dx,dy,w=(.266,.33,.72) if not j else (.454,.326,.49)
 lo,hi,ticks=(.15,.7,[.2,.3,.4,.5,.6,.7]) if not j else (1,8,[2,4,6,8])
 def scale(z):return (z-lo)*.9/(hi-lo)
 ax.fill([0,w,w+dx,dx],[0,0,dy,dy],color='#eef4f8',ec='#97afbe',lw=.55)
 ax.plot([0,0],[0,.9],lw=.55,c=I)
 for z in ticks:
  y=scale(z);ax.plot([-.014,0],[y,y],c=I,lw=.55);ax.text(-.036,y,f'{z:g}',ha='right',va='center',size=6)
  ax.text(w+dx+.043,y+dy,f'{z:g}',ha='left',va='center',size=6,color=G)
 ax.text(-.192,.485,['Endpoint silhouette','Actions to reveal all dots'][j],rotation=90,ha='center',va='center')
 for e,g in df.groupby(level=0):
  idx=int(e[-1])-1;back=int(idx<2);col=B if back else O
  x=dx*back+([.119,.601][idx%2] if not j else .245);y=dy*back
  width=.081 if not j else .151;xx=np.array([x-width,x+width])
  v=g.values;means=v.mean(0)
  ax.plot([x,x],[y,y+scale(means.mean())],color='#9caab5',lw=.65,zorder=1.5)
  ax.plot(x,y,'o',ms=2.3,mew=0,c=G,zorder=1.6)
  ax.plot(xx,y+scale(v.T),color=col,lw=.4,alpha=.19)
  for k in [0,1]:
   ax.scatter(np.repeat(xx[k],len(v)),y+scale(v[:,k]),s=2.3,c=col,alpha=.23,lw=0)
   ax.errorbar(xx[k],y+scale(means[k]),yerr=ci(v[:,k])*.9/(hi-lo),fmt='o',mfc='white' if k else col,mec=col,ms=4.3,lw=.95,capsize=1.9,c=col,zorder=5)
  ax.plot(xx,y+scale(means),color=col,lw=1.3,zorder=4)
  z=y+scale(v.max())+.032
  p=stats.query('comparison==@e and panel==@panel',local_dict={'panel':'ab'[j],'e':e}).holm.iloc[0]
  assert p<.001
  ax.text(x,z,'***',ha='center',va='bottom',weight='bold',color=col)
  if not back and not j:ax.text(x,-.085,['Full view','Aperture'][idx%2],ha='center',va='center')
 for x,y,l,color in [(w+dx+.02,dy,'Lasso',B),(w+.02,0,'Anchor',O)]:ax.text(x,y,l,ha='left',va='center',weight='bold',size=6.1,color=color)
 if j:ax.text(w/2,-.085,'Aperture',ha='center',va='center')
 ax.legend(handles=[Line2D([],[],marker='o',mfc=fc,mec=I,ms=4,lw=0,label=l) for fc,l in [(I,'Human'),('white',['Best found','Oracle'][j])]],loc='center',bbox_to_anchor=(.52,1.078),ncol=2,handlelength=.9,handletextpad=.4,columnspacing=1.2)
ax=f.add_axes([.762,.192,.224,.652])
ax.set(ylim=(-.033,.033),xlim=(-.46,1.46),xticks=[0,1],xticklabels=['Current\nquality','Segmented\nthreshold'],ylabel='Δ held-out log loss')
ax.axhline(0,c=I,lw=.7,ls=(0,(3,2)))
ax.text(.5,1.088,'Process-only baseline',ha='center',va='center',transform=ax.transAxes)
ax.plot([.035,.12],[1.088]*2,transform=ax.transAxes,clip_on=False,c=I,ls='--',lw=.7)
rng=np.random.default_rng(32)
for i,key in enumerate(keys[1:]):
 v=(c[key]-c.process).values;color=[T,'#70569a'][i]
 y=np.linspace(v.min(),v.max(),220);density=gaussian_kde(v)(y)
 ax.fill_betweenx(y,i-.04,i-.04-.32*density/density.max(),color=color,alpha=.3,lw=0)
 ax.scatter(i+rng.uniform(.09,.31,len(v)),v,c=color,s=5,lw=0,alpha=.53)
 ax.errorbar(i,v.mean(),yerr=ci(v),fmt='o',ms=5,mec='white',mew=.6,c=color,lw=1.35,capsize=2.5,zorder=5)
 ax.text(i,.026,star(key),ha='center',weight='bold',size=8)
for ext in ['pdf','svg','png']:f.savefig(OUT/('Figure3.'+ext),dpi=600)
