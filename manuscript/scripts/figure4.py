from matplotlib.font_manager import fontManager
FONT = next((n for n in ('Arial','Liberation Sans') if n in {f.name for f in fontManager.ttflist}), 'DejaVu Sans')
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'
OUT=ROOT/'rebuilt'
OUT.mkdir(exist_ok=True)
from pathlib import Path
import numpy as np,pandas as pd,matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Rectangle
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import roc_auc_score
D=R=DATA
ink='#182e40';blue='#126da0';orange='#ce7205';green='#008172';gray='#748896'
rng=np.random.default_rng(120)
plt.rcParams.update({'font.family':FONT,'font.size':7,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.55,'axes.labelcolor':ink,'axes.edgecolor':ink,'text.color':ink,'xtick.color':ink,'ytick.color':ink,'xtick.major.size':2,'ytick.major.size':2,'xtick.major.width':.55,'ytick.major.width':.55,'xtick.labelsize':6.5,'ytick.labelsize':6.5,'legend.frameon':False,'legend.fontsize':6.5,'pdf.fonttype':42,'svg.fonttype':'none'})
f=plt.figure(figsize=(183/25.4,157/25.4))

# Original schematic functions from mainfig/scripts/build_anchor_rnn_abcdef_nhbstyle.py.
# Output labels follow mainfig/scripts/compose_figure4_eligible.py.
from matplotlib.patches import FancyArrowPatch
C={'grey':'#8A8A8A','anchor':'#DE8F05'}
def dotset(ax, x, y, n=24, seed=4, radius=.012):
    rng = np.random.default_rng(seed)
    pts = rng.uniform([x-.10, y-.10], [x+.10, y+.10], size=(n, 2))
    ax.scatter(pts[:, 0], pts[:, 1], s=7, c=C["grey"],
               edgecolors="white", linewidths=.25, zorder=3)
    return pts


def arrow(ax, a, b, color="#777777"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7,
                                lw=.8, color=color))


def schematic_a(ax):
    ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis("off")

    xs = [.115, .365, .625, .875]
    dotset(ax, xs[0], .57, seed=7)
    dotset(ax, xs[1], .57, seed=7)
    ax.scatter([xs[1]-.05, xs[1]+.04], [.62, .51], s=45,
               c=C["anchor"], edgecolors="white", linewidths=.5, zorder=5)
    grid = np.arange(6)
    mat = np.exp(-((grid[:, None]-3.8)**2+(grid[None, :]-2)**2)/5)
    ax.pcolormesh(np.linspace(xs[2]-.10,xs[2]+.10,7),np.linspace(.47,.67,7),mat,cmap='Blues',vmin=0,vmax=1,edgecolors='face',linewidth=.05)
    for i, w in enumerate((.14, .10, .065, .12)):
        ax.plot([xs[3]-.08, xs[3]-.08+w], [.64-i*.045]*2,
                color="#9AA7B0", lw=2.5, solid_capstyle="round")
    for x, name in zip(xs, ("Point set", "Anchors", "Reveal map", "Globals")):
        ax.text(x, .31, name, ha="center", va="center", fontsize=7)


def schematic_b(ax):
    ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis("off")

    xs = [.115, .37, .63, .885]
    rng = np.random.default_rng(14)
    points = rng.uniform([-.075, -.085], [.075, .085], size=(20, 2))
    for i, x in enumerate(xs):
        ax.scatter(x+points[:, 0], .58+points[:, 1], s=6.5, c=C["grey"],
                   edgecolors="white", linewidths=.2, zorder=3)
        for dx, dy in ((-.035, .03), (.035, -.02), (.045, .045))[:i]:
            ax.scatter([x+dx], [.58+dy], s=28, c=C["anchor"],
                       edgecolors="white", linewidths=.4, zorder=5)
        ax.text(x, .78, f"s{['0','1','2','T'][i]}", ha="center", fontsize=7)
        ax.text(x, .30, "stop = 1" if i == 3 else "stop = 0", ha="center",
                fontsize=6.4, color="#CC3311" if i == 3 else C["grey"])
        if i < 3:
            arrow(ax, (x+.10, .58), (xs[i+1]-.10, .58))
            ax.text((x+xs[i+1])/2, .70, "add" if i < 2 else "edit",
                    ha="center", fontsize=6.4, color=C["grey"])



for x,l in zip([.019,.518],'ab'):
 f.text(x,.963,l,weight='bold',size=8,color='black')
aa=f.add_axes([.075,.833,.406,.146])
bb=f.add_axes([.593,.786,.382,.184])
schematic_a(aa);schematic_b(bb)
for ax in (aa,bb):
 for label in ax.texts:
  if label.get_color()=='#8A8A8A':label.set_color('#626b70')
  if label.get_text() in ['s0','s1','s2','sT']:
   label.set_text('$s_{'+label.get_text()[1:]+'}$')
   label.set_fontsize(7.5)
   label.set_y(.81)
 for obj in ax.collections:
  if hasattr(obj,'get_sizes'):obj.set_sizes(obj.get_sizes()*.78)
branch=f.add_axes([.075,.763,.406,.096],xlim=(0,1),ylim=(0,1))
branch.axis('off')
branch.text(.445,.5,'Shared GRU',ha='right',va='center',weight='bold',color=ink)
branch.plot([.465,.565],[.5,.5],color='#788590',lw=.7)
branch.plot([.565,.565],[.275,.725],color='#788590',lw=.7)
for y,l,c in [(.725,'STOP head','#1677B7'),(.275,'Action head','#DF9200')]:
 branch.plot([.565,.625],[y,y],color='#788590',lw=.7)
 branch.text(.647,y,l,ha='left',va='center',weight='bold',color=c)
for i,l in enumerate('cdef'):f.text([.019,.518][i%2],[.744,.367][i//2],l,weight='bold',size=8,color='black')
t=pd.read_csv(D/'paired_tests.csv');m=pd.read_csv(D/'estimates.csv');pts=pd.read_csv(D/'dots.csv')
def paired(panel,rect,labels,ylab,limits,base):
 a=f.add_axes(rect);a.set(xlim=(-.54,6.04),ylim=limits,ylabel=ylab)
 a.axhline(base,c=gray,ls='--',lw=.55)
 scale=limits[1]-limits[0]
 ticks=[]
 for k,(exp,g) in enumerate(m[m.panel==panel].groupby('exp')):
  color=[blue,orange][k];start=k*3.5
  a.text(start+1,1.035,['Full view','Aperture'][k],color=color,weight='bold',ha='center',transform=a.get_xaxis_transform(),size=6.8)
  for j,r in enumerate(g.itertuples()):
   x=start+j;ticks.append(x)
   u=pts[(pts.panel==panel)&(pts.exp==exp)&(pts.model==r.model)].value
   a.scatter(x+rng.uniform(-.21,.21,len(u)),u,c=color,s=4.4,lw=0,alpha=.24)
   a.plot([x,x],[r.low,r.high],c=ink,lw=1.25,zorder=4)
   a.plot(x,r.mean,['o','s'][k],ms=4.8,mec='white',mew=.55,c=color,zorder=5)
  for q in t[(t.panel==panel)&(t.exp==exp)].itertuples():
   y=limits[1]-scale*(.095 if q.j-q.i==2 else .19)
   x1=start+q.i;x2=start+q.j
   if q.j-q.i==1:x1+=.05;x2-=.05
   a.plot([x1,x1,x2,x2],[y-.02*scale,y,y,y-.02*scale],lw=.55,c=ink)
   a.text((x1+x2)/2,y+.003*scale,'***' if q.adjusted<.001 else '**' if q.adjusted<.01 else '*' if q.adjusted<.05 else 'n.s.',ha='center',va='bottom',size=7)
 a.set_xticks(ticks,labels*2,fontsize=6)
 return a
a=paired('c',[.075,.467,.406,.25],['Progress-\nonly','Alternative\nstopping rule','Anchor-\nRNN'],'Held-out STOP AUC',(.1,1.26),.5)
a.set_yticks([.2,.4,.6,.8,1.])
def ci(x):
 return np.quantile(rng.choice(x,(4000,len(x))).mean(1),[.025,.975])
a=f.add_axes([.593,.467,.382,.25])
loss=pd.read_csv(DATA/'loss.csv')
assert np.allclose(-np.diff(loss.mean()),[.07275442558,.05312336894])

for j,z in enumerate(loss.values.T):
 lo,hi=ci(z);a.scatter(j+rng.uniform(-.145,.145,len(z)),z,s=5,c=green,lw=0,alpha=.26)
 a.plot([j,j],[lo,hi],c=ink,lw=1.25,zorder=4);a.plot(j,z.mean(),'o',ms=5,c=green,mec='white',mew=.55,zorder=5)
a.set(xticks=range(3),xticklabels=['Full-view\nreadout','Intercept-adjusted','Refit readout'],ylabel='Aperture log loss',xlim=(-.47,2.47))
p=pd.read_csv(R/'probe_state_level.csv').dropna(subset=['r','b_Q_partial_sizecv'])
a=f.add_axes([.083,.088,.33,.245])
cm=LinearSegmentedColormap.from_list('density',['#dce9f1','#71b9bd','#14818b','#102d51'])
im=a.hexbin(p.r,np.arcsinh(p.b_Q_partial_sizecv/.5),gridsize=(42,27),cmap=cm,bins='log',mincnt=1,linewidths=.08)
a.axhline(0,color=ink,ls='--',lw=.5);a.axvline(0,color=ink,ls='--',lw=.5)
ticks=np.array([-10,-2,-.5,0,.5,2,10]);a.set(yticks=np.arcsinh(ticks/.5),yticklabels=['−10','−2','−0.5','0','0.5','2','10'],xlabel='Quality–STOP correlation (r)',ylabel='Adjusted quality slope',xlim=(-1.04,1.04))
cb=f.colorbar(im,cax=f.add_axes([.426,.088,.012,.245]));cb.set_label('Source states');cb.ax.minorticks_off()

a=paired('f',[.593,.088,.382,.245],['No\naction','Type\ngiven','Full\npolicy'],'ARI gain over random action',(-.6,.77),0)
a.set_yticks([-.6,-.4,-.2,0,.2,.4])
for ext in ['pdf','svg','png']:f.savefig(OUT/('Figure4.'+ext),dpi=600)
