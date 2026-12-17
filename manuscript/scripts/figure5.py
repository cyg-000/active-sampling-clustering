from matplotlib.font_manager import fontManager
FONT = next((n for n in ('Arial','Liberation Sans') if n in {f.name for f in fontManager.ttflist}), 'DejaVu Sans')
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'
OUT=ROOT/'rebuilt'
OUT.mkdir(exist_ok=True)
import sys,numpy as np,pandas as pd,matplotlib.pyplot as plt,statsmodels.api as sm,statsmodels.formula.api as smf
from scipy.special import expit
from scipy.stats import t
from pathlib import Path
g=pd.read_csv(DATA/'acceptance.csv',float_precision='round_trip')
d=pd.read_csv(DATA/'continuation.csv',float_precision='round_trip')
assert len(g)==4608 and len(d)==8000
d['qt']=d.Q_t-d.Q_t.mean();d['qn']=d.Q_next-d.Q_next.mean()
def fit(form,data,c='person'):
 return smf.gee('y ~ '+form,groups=c,data=data,family=sm.families.Binomial()).fit()
m=fit('qt*qn+K_t',d);print(m.params,m.conf_int())
plt.rcParams.update({'font.family':FONT,'font.size':7,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'xtick.major.width':.55,'ytick.major.width':.55,'xtick.labelsize':6.5,'ytick.labelsize':6.5,'legend.frameon':False,'legend.fontsize':6.5,'pdf.fonttype':42,'svg.fonttype':'none'})
I='#102a41';T='#008976';O='#c25714';G='#718698'
plt.rcParams.update({'text.color':I,'axes.labelcolor':I,'xtick.color':I,'ytick.color':I,'axes.edgecolor':I})
fig=plt.figure(figsize=(183/25.4,170/25.4))
from pathlib import Path
import numpy as np,matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Polygon
from scipy.spatial.distance import cdist
from sklearn.metrics import silhouette_score
import matplotlib.colors as mc
P=np.array([[-99,182],[-80,161],[-56,175],[-77,193],[-96,211],[-53,207],[50,190],[68,166],[92,171],[78,197],[103,207],[60,214],[-73,302],[-49,288],[-30,305],[-61,324],[-35,335],[25,321],[39,292],[64,301],[70,327],[45,337]])
P[12:17,0] += 8
P[17:,0] -= 8

P[:,1]-=128
H=[[-78,48],[76,53],[-12,219]]
cases=[H,H+[[12,219]],H+[[-12,151]]]
colors=['#30679d','#008976','#86559a','#cd6214'];ink='#102a41'
def labels(A):return cdist(P,A).argmin(1)
for u in cases:print(labels(u),silhouette_score(P,labels(u)))
def cell(A,i):
 V=[np.array(v,float) for v in [(-140,0),(140,0),(140,238),(-140,238)]]
 for j,b in enumerate(A):
  if j==i:continue
  m=A[i];g=lambda z: (z-(b+m)/2)@(b-m)
  new=[]
  for x,y in zip(V,V[1:]+V[:1]):
   if g(x)<=0:new.append(x)
   if (g(x)<=0)!=(g(y)<=0):new.append(x+(y-x)*g(x)/(g(x)-g(y)))
  V=new
 return np.array(V)
scale=183/25.4/17.6
a=fig.add_axes([0,1-510*183/1760/170,1,510*183/1760/170],xlim=(0,1760),ylim=(510,0));a.axis('off')
def txt(x,y,s,sz=6.6,b=False,l=False,c=ink):a.text(x,y,s,fontsize=sz,weight='bold' if b else 'normal',ha='left' if l else 'center',va='center',color=c)
def box(x,y,A,fill=True):
 l=labels(A)
 if fill:
  for i,h in enumerate(A):
   rgb=np.array(mc.to_rgb(colors[i]))
   a.add_patch(Polygon(cell(np.array(A),i)+[x,y],fc=.84+.16*rgb,ec='white',lw=.7))
   a.plot(x+h[0],y+h[1],'x',ms=3.5,mew=.85,color=ink,zorder=5)
   if i==3:a.scatter(x+h[0],y+h[1],s=39,fc='none',ec=colors[3],lw=.57,zorder=4)
 a.add_patch(Rectangle((x-140,y),280,238,fill=False,ec='black',lw=.55,zorder=6))
 a.scatter(P[:,0]+x,P[:,1]+y,c=np.array(colors)[l],s=74*scale**2,edgecolors='none',zorder=3)

txt(27,32,'a',8,True,True,'black')
txt(507,32,'b',8,True,True,'black')
txt(240,66,'Can these groups be split further?',6.3)
txt(1120,66,'Is further grouping necessary?',6.3)
a.plot([470,470],[20,475],lw=.5,c='#ccd4d9')
box(240,111,H,False)
a.plot([240,240,159,240,321],[359,379,414,379,414],lw=.65,c=ink)
txt(159,449,'F  Continue',5.9);txt(321,449,'J  Stop',5.9)
box(1120,111,H)
txt(1120,397,'Current grouping',6.2)
for j,x in enumerate([670,1570]):
 box(x,111,cases[j+1])
 sign=2*j-1
 a.annotate('',(x-155*sign,230),(1120+155*sign,230),arrowprops=dict(arrowstyle='->',color=ink,lw=.8,mutation_scale=8))
 txt(x,397,['Better continuation','Worse continuation'][j],6.2)
def panel(rect,x,y,k,name):
 a=fig.add_axes(rect);fig.text(x,y,k,weight='bold',size=8,color='black');a.set_axisbelow(True);a.grid(False);return a
from scipy.stats import gaussian_kde
import numpy as np
rng=np.random.default_rng(55)

from scipy.stats import ttest_rel
from scipy.stats import gaussian_kde
rng=np.random.default_rng(55)
def top(ax,s):ax.text(.5,1.06,s,ha='center',transform=ax.transAxes,size=6.5)
a=panel([.081,.414,.36,.209],.015,.676,'c','Displayed quality and acceptance')
b=panel([.644,.414,.327,.209],.503,.676,'d','Adjusted quality estimates')
r=g.groupby('item')[['displayed_Q','y']].mean()

def sig(p):return '***' if p<.001 else '**' if p<.01 else '*' if p<.05 else 'n.s.'
model=fit('displayed_Q',g,'stimulus_id')
x=np.linspace(r.displayed_Q.min(),r.displayed_Q.max(),151)
X=np.c_[np.ones(len(x)),x];mu=X@model.params;se=np.sqrt((X@model.cov_params().values*X).sum(1))
a.fill_between(x,100*expit(mu-1.96*se),100*expit(mu+1.96*se),color=T,alpha=.16,lw=0)
a.scatter(r.displayed_Q,100*r.y,c=r.displayed_Q,cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list('quality',[O,'#7488a0',T]),s=17,lw=.38,ec='white',alpha=.9,zorder=3)
a.plot(x,100*expit(mu),lw=1.55,color=I,zorder=2)
a.set(ylim=(0,100),ylabel='Acceptance (%)',xlabel='Displayed silhouette')
top(a,sig(model.pvalues.iloc[1]))
print('c',model.pvalues.iloc[1])
b.grid(False);b.axvline(0,c=G,lw=.7,ls='--');res=[]
for j,cl in enumerate(['person','stimulus_id']):
 for i,f in enumerate(['q','q + K_effective + n_points','q + K_effective + n_points + size_cv','q + K_effective + n_points + size_cv + within_rms + between_rms']):
  z=fit(f,g,cl);v=z.params.q;l,h=z.conf_int().loc['q'];res.append([f,cl,v,l,h]);y=3-i+.16-j*.32
  b.text(.49,y+(.00 if j else -.065),sig(z.pvalues.q),va='center',ha='left',color=[T,I][j],fontsize=6)
  b.plot([l,h],[y,y],c=[T,I][j],lw=.95);b.plot(v,y,'os'[j],mfc=[T,'white'][j],mec=[T,I][j],ms=4,label=['Observer','Array'][j] if i==0 else None)
b.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,.99),handletextpad=.1)
b.set(xlim=(-.13,.56),yticks=[3,2,1,0],yticklabels=['Quality only','+ K and N','+ Size variation','+ Spatial extent'],xlabel='Log-odds change per s.d.',ylim=(-.46,3.46))
b.tick_params(axis='y',length=0);b.spines['left'].set_visible(False)
print(res);pd.DataFrame(res,columns=['formula','cluster','beta','low','high']).to_csv(OUT/'Fig5d_models.csv',index=False)

a=panel([.075,.077,.30,.205],.015,.337,'e','Paired continuation judgments')
b=panel([.692,.077,.276,.205],.635,.337,'f','Effect of continuation quality')
zoom=fig.add_axes([.44,.077,.165,.205])
zoom.set(ylim=(60,72),yticks=[60,63,66,69,72],xlim=(-.26,1.26),xticks=[0,1],xticklabels=['Worse','Better'])
zoom.grid(False)
top(zoom,'Mean (%)')
a.set(ylim=(-3,103),xlim=(-.66,3.76),yticks=[0,25,50,75,100],xticks=[0,.9,2.2,3.1],xticklabels=['Worse','Better']*2,ylabel='Judged necessary (%)')
a.axvline(1.55,color='#d1dbe2',lw=.55)
v=d.groupby(['person','Q_t_level','Q_next_level']).y.mean().unstack()*100
for j,k in enumerate(['poor','good']):
 z=v.xs(k,level='Q_t_level')[['poor','good']].values
 pos=np.array([0,.9])+j*2.2
 pv=ttest_rel(z[:,1],z[:,0]).pvalue
 a.text(pos.mean(),1.065,['Poor start','Good start'][j]+'   '+sig(pv),transform=a.get_xaxis_transform(),ha='center',size=6.4)
 y0,y1=z.mean(0)
 zoom.plot([0,1],[y0,y1],['o-','s--'][j],c=[O,T][j],lw=1.35,ms=4.2)
 for ii,yy in enumerate([y0,y1]):
  zoom.text(ii,yy+(.78 if not j else -.88),f'{yy:.1f}',va='center',ha='center',color=[O,T][j],fontsize=6,weight='bold')
 a.plot(pos,[y0,y1],lw=1.4,c=I,zorder=9)
 zoom.text(.51,[70.65,62.1][j],['Poor start','Good start'][j],ha='center',fontsize=5.8,color=[O,T][j])
 print(k,pv,z.mean(0))
 for row in z:
  xx=pos+rng.uniform(-.07,.07,2)
  a.plot(xx,row,color=G,alpha=.17,lw=.4)
  a.scatter(xx,row,c=[O,T][j],s=5,lw=0,alpha=.55)
 for i,c in enumerate([[O,T][j]]*2):
  y=np.linspace(0,100,250);p=gaussian_kde(z[:,i])(y);side=2*i-1
  x=pos[i]+side*.14;u=x+side*.43*p/p.max()
  a.fill_betweenx(y,x,u,color=c,lw=0,alpha=.24);a.plot(u,y,color=c,lw=.85)
  a.errorbar(pos[i],z[:,i].mean(),yerr=t.ppf(.975,79)*z[:,i].std(ddof=1)/np.sqrt(80),fmt='o',color=I,elinewidth=1.2,ms=4.4,mec='white',mew=.6,capsize=2.5,zorder=10)
a.set_xlabel('Continuation quality')
zoom.set_xlabel('Continuation quality')

pair=d.groupby(['group','Q_next_level']).y.mean().unstack()
pair['effect']=100*(pair.good-pair.poor)
pair['Q']=d.groupby('group').Q_t.mean()
pair['n']=d.groupby('group').size()/2
print(pair.effect.describe(),len(pair))
pair.reset_index(drop=True).to_csv(OUT/'Fig5f_states.csv',index=False)
b.grid(False)
x=np.linspace(d.Q_t.min(),d.Q_t.max(),200)
ys=[];grad=[]
for k in ['good','poor']:
 X=np.c_[np.ones(len(x)),x-d.Q_t.mean(),np.full(len(x),d.loc[d.Q_next_level==k,'qn'].mean()),(x-d.Q_t.mean())*d.loc[d.Q_next_level==k,'qn'].mean(),np.full(len(x),d.K_t.mean())]
 y=expit(X@m.params.values);ys.append(y);grad.append(X*(y*(1-y))[:,None])
gr=grad[0]-grad[1];se=100*np.sqrt((gr@m.cov_params().values*gr).sum(1));y=100*(ys[0]-ys[1])
b.fill_between(x,y-1.96*se,y+1.96*se,color=I,lw=0,alpha=.14)
for k,c in [('poor',O),('good',T)]:
 z=d[d.Q_t_level==k].Q_t;w=pair.loc[d[d.Q_t_level==k].group.unique()]
 b.scatter(w.Q,w.effect,s=15,fc=c,ec='white',lw=.35,alpha=.72)
 b.axvspan(z.min(),z.max(),color=c,alpha=.045,lw=0)
 mask=(x>=z.min())&(x<=z.max());b.plot(x[mask],y[mask],c=I,lw=1.45)
b.plot(x,y,ls='--',lw=1.1,c=I)
b.set(ylabel='Better − worse (pp)',xlabel='Current silhouette')
top(b,sig(m.pvalues.iloc[3]))

for ax0 in fig.axes[1:]:
 ax0.tick_params(labelsize=6,length=2,pad=2)
 ax0.xaxis.label.set_size(6.5);ax0.yaxis.label.set_size(6.5)
fig.axes[2].tick_params(axis='y',length=0)
for ext in ['pdf','svg','png']:fig.savefig(OUT/('Figure5.'+ext),dpi=600)
