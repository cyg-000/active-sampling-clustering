from matplotlib.font_manager import fontManager
FONT = next((n for n in ('Arial','Liberation Sans') if n in {f.name for f in fontManager.ttflist}), 'DejaVu Sans')
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'
OUT=ROOT/'rebuilt'
OUT.mkdir(exist_ok=True)
import matplotlib.pyplot as plt,numpy as np,pandas as pd
from pathlib import Path
from scipy.stats import t
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde
rng=np.random.default_rng(41)
ct=pd.read_csv(DATA/'behavioral_slope_contrasts.csv')
pairs=pd.read_csv(DATA/'agreement.csv')
tr=pd.read_csv(DATA/'groups.csv')
tr['mean_size']=tr.n_points/tr.k
sl={(k,e):np.mean([np.polyfit(u.n_points,u[k],1)[0] for _,u in g.groupby('sid')]) for e,g in tr.groupby('exp') for k in ['k','mean_size']}
def curve(k):
 return tr.groupby(['exp','sid','n_points'])[k].mean().groupby(level=[0,2]).agg(['mean','sem']).rename(columns={'sem':'se'}).reset_index()
for v in ct.itertuples():assert abs(sl[v.outcome,v.group1]-sl[v.outcome,v.group2]-v.mean_difference)<.00001
I='#112e45';B='#146fa7';O='#d47a00';G='#708596';T='#008574'
plt.rcParams.update({'font.family':FONT,'font.size':6.5,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.55,'axes.labelcolor':I,'axes.edgecolor':I,'text.color':I,'xtick.color':I,'ytick.color':I,'xtick.major.size':2,'ytick.major.size':2,'xtick.major.width':.5,'ytick.major.width':.5,'xtick.labelsize':6,'ytick.labelsize':6,'legend.frameon':False,'legend.fontsize':6,'pdf.fonttype':42,'svg.fonttype':'none'})
fig=plt.figure(figsize=(183/25.4,135/25.4))
def txt(x,y,s,sz=6.5,c=I,w='normal',**kw):fig.text(x,y,s,ha='center',va='center',fontsize=sz,color=c,weight=w,**kw)
for x,y,k in [(.016,.965,'a'),(.351,.965,'b'),(.699,.965,'c'),(.016,.476,'d'),(.699,.476,'e')]:txt(x,y,k,8,'black','bold')
def drop(x,y,top):
 a.plot([x,x],[y,top],color='#9caab5',lw=.66,solid_capstyle='butt',zorder=1.6)
 a.plot(x,y,'o',ms=2.2,mec='none',mfc='#8596a3',zorder=1.7)
def plane(left,lo,hi,ticks,title,dx,dy,width):
 a=fig.add_axes([left,.556,.312,.37]);a.set(xlim=(-.23,1.1),ylim=(-.18,1.24));a.axis('off')
 a.fill([0,width,width+dx,dx],[0,0,dy,dy],color='#eef4f8',ec='#97afbe',lw=.55)
 a.plot([0,0],[0,.84],lw=.6,c=I,zorder=2)
 def scale(z):return (z-lo)*.84/(hi-lo)
 for z in ticks:
  y=scale(z);a.plot([-.014,0],[y,y],c=I,lw=.55);a.text(-.035,y,f'{z:g}',ha='right',va='center',size=6)
 a.text(-.194,.45,title,rotation=90,ha='center',va='center')
 return a,scale
a,S=plane(.014,0,1,[0,.2,.4,.6,.8,1],'Fowlkes–Mallows agreement',.285,.30,.62)
for n in [.2,.4,.6,.8,1]:a.text(.932,.30+S(n),f'{n:g}',va='center',size=5.5,color=G)
for j in [0,1,2,3]:
 e='exp'+str(j+1);u=pairs.query('exp==@e');r=j//2;c=[B,O][r]
 x=.10+.42*(j%2)+.285*(1-r);y=.30*(1-r)
 v=u[['across','observed']].values
 ref=pd.read_csv(DATA/'behavioral_reliability_contrasts.csv').query("experiment==@e and metric=='FM'").iloc[0]
 assert np.isclose((v[:,1]-v[:,0]).mean(),ref.mean_difference)
 xx=[x-.068,x+.068]
 drop(x,y,y+S(v.mean()))
 a.plot(xx,y+S(v.T),c=c,lw=.35,alpha=.17)
 a.plot(xx,y+S(v.mean(0)),c=c,lw=1.35)
 for h in range(2):
  z=v[:,h];a.errorbar(xx[h],y+S(z.mean()),yerr=.84*1.96*z.std(ddof=1)/len(z)**.5,fmt='o',ms=4,c=c,mfc=c if h else 'white',capsize=1.7,lw=.85,zorder=6)
 a.plot(x,y+S(u.n2_krand.mean()),'^',ms=4,mfc='white',mec=G)
 a.text(x,y+S(v[:,1].mean())+.099,'***',ha='center',color=c,weight='bold')
 if r:a.text(x,-.09,['Full view','Aperture'][j%2],ha='center')
for x,y,l,c in [(.92,.30,'Lasso',B),(.64,0,'Anchor',O)]:a.text(x,y,l,c=c,size=6,weight='bold')
fig.legend(handles=[Line2D([],[],marker=m,ls='',ms=4,mec=I,mfc=f,label=l) for m,f,l in [('o','white','Between'),('o',I,'Within'),('^','white','Null')]],loc='center',bbox_to_anchor=(.19,.96),ncol=3,columnspacing=.9,handlelength=.8,handletextpad=.3)
a,S=plane(.353,2,7,range(2,8),'Number of groups',.215,.34,.74)
for j,(e,u) in enumerate(curve('k').groupby('exp')):
 c=[B,O][j//2];back=1-j//2
 x=(u.n_points.values-10)*.61/30+.065+.215*back;y=S(u['mean'].values)+.34*back
 idx=1 if j%2==0 else -2
 drop(x[idx],.34*back,y[idx])
 a.fill_between(x,y-.168*u.se,y+.168*u.se,color=c,alpha=.14)
 a.errorbar(x,y,yerr=.168*u.se,fmt='o-' if j%2==0 else 's--',lw=.95,ms=3,mew=.75,c=c,mfc=c if j%2==0 else 'white')
for n in range(10,41,10):a.text((n-10)*.61/30+.065,-.07,str(n),ha='center',size=6)
a.text(.37,-.165,'Number of dots',ha='center')
a.text(.97,.34,'Lasso',size=6,c=B,weight='bold');a.text(.76,0,'Anchor',size=6,c=O,weight='bold')
for n in range(10,41,10):a.text(.215+(n-10)*.61/30+.065,.362,str(n),ha='center',size=5,color=G)
for n in range(3,8):a.text(.98,.34+S(n),str(n),va='center',size=5.5,color=G)
fig.legend(handles=[Line2D([],[],marker=m,ls=l,ms=3,c=I,mfc=f,label=t) for m,l,f,t in [('o','-',I,'Full view'),('s','--','white','Aperture')]],loc='center',bbox_to_anchor=(.53,.96),ncol=2,handlelength=1.5)
ax=fig.add_axes([.762,.607,.216,.272])
for i,(e,d) in enumerate(curve('mean_size').groupby('exp')):
 c=[B,O][i//2];ax.errorbar(d.n_points,d['mean'],yerr=d.se,fmt=['o-','s--'][i%2],ms=3,mfc='white' if i%2 else c,c=c,mew=.7,lw=1,label=['Lasso, full','Lasso, aperture','Anchor, full','Anchor, aperture'][i])
ax.set(xlabel='Number of dots',ylabel='Mean group size',xticks=[10,20,30,40])
ax.legend(loc='lower center',bbox_to_anchor=(.46,1.01),ncol=2,handlelength=1.5,handletextpad=.4,columnspacing=.8)
for k,key in enumerate(['k','mean_size']):
 a=fig.add_axes([.155+.283*k,.099,.226,.312]);a.set_ylim(-.48,3.72)
 a.axvline(0,ls='--',lw=.65,c=G)
 a.set_yticks(range(4),['Aperture','Full view','Anchor','Lasso'] if not k else ['']*4)
 a.tick_params(axis='y',length=0);a.spines['left'].set_visible(False)
 a.set_xlim([(-.116,.06),(-.123,.19)][k]);a.set_xlabel(['Δ group-count slope','Δ group-size slope'][k])
 for j,r in enumerate(ct.query('outcome==@key').itertuples()):
  y=3-j;c=[B,O,T,T][j]
  def boot(e):
   v=[np.polyfit(u.n_points,u[key],1)[0] for _,u in tr.query('exp==@e').groupby('sid')]
   return rng.choice(v,(4000,len(v))).mean(1)
  z=boot(r.group1)-boot(r.group2);x=np.linspace(*np.quantile(z,[.002,.998]),150);p=gaussian_kde(z)(x)
  a.fill_between(x,y+.05,y+.05+.38*p/p.max(),color=c,alpha=.32,lw=0)
  a.scatter(z[:120],y-rng.uniform(.085,.27,120),s=.65,color=c,alpha=.35,lw=0)
  a.plot([r.ci_low,r.ci_high],[y,y],lw=1.15,color=c);a.plot(r.mean_difference,y,'o',ms=4,c=c,mec='white',mew=.5)
  a.text(.986,y,'***' if r.p_two_sided<.001 else '**' if r.p_two_sided<.01 else 'n.s.',ha='right',va='center',transform=a.get_yaxis_transform(),size=6)
for y,l in [(.334,'Aperture\n− full view'),(.185,'Anchor\n− lasso')]:txt(.043,y,l,6,I,'bold')
a=fig.add_axes([.762,.097,.216,.32]);a.set_xscale('log',base=2);a.set_yscale('log',base=2);a.plot([1.8,26],[1.8,26],'--',color=G,lw=.7)
rng=np.random.default_rng(25)
for j,(e,u) in enumerate(pd.read_csv(DATA/'retest.csv').groupby('exp')):
 a.scatter(u.p1*2**rng.uniform(-.052,.052,len(u)),u.p2*2**rng.uniform(-.052,.052,len(u)),s=9,c=[B,O][j],alpha=.57,edgecolors='white',lw=.2,label=['Lasso','Anchor'][j])
for fn in [a.set_xticks,a.set_yticks]:fn([2,4,8,16,24],['2','4','8','16','24'])
a.set(xlim=(1.78,26),ylim=(1.78,26),xlabel='Median groups, presentation 1',ylabel='Median groups, presentation 2')
a.legend(loc='lower center',bbox_to_anchor=(.5,1.02),ncol=2,handletextpad=.2,columnspacing=1)
for ext in ['pdf','svg','png']:fig.savefig(OUT/('Figure2.'+ext),dpi=600)
