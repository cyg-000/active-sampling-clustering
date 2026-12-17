from matplotlib.font_manager import fontManager
FONT = next((n for n in ('Arial','Liberation Sans') if n in {f.name for f in fontManager.ttflist}), 'DejaVu Sans')
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'
OUT=ROOT/'rebuilt'
OUT.mkdir(exist_ok=True)
from pathlib import Path
import numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Polygon
import matplotlib.patheffects as pe
import xml.etree.ElementTree as ET
plt.rcParams.update({'font.family':FONT,'svg.fonttype':'none','pdf.fonttype':42})
from matplotlib.patches import Ellipse,Circle
fig=plt.figure(figsize=(10.4,17.78))
a=fig.add_axes([0,0,1,1],xlim=(0,1040),ylim=(1778,0));a.axis('off')
ink='#102a41';orange='#c36812'
def txt(x,y,s,size,b='normal',c=ink):a.text(x,y,s,ha='center',va='center',fontsize=size,weight=b,color=c)
for x,t in [(23,'a'),(708,'b')]:a.text(x,34,t,weight='bold',fontsize=16,va='center',color='black')
for x,t in [(61,'Which is better?'),(746,'Is this good enough?')]:a.text(x,34,t,weight='bold',fontsize=16,va='center',color=ink)
a.plot([693,693],[14,443],color='#ccd4d9',lw=.7)
P=np.array([[-99,182],[-80,161],[-56,175],[-77,193],[-96,211],[-53,207],[50,190],[68,166],[92,171],[78,197],[103,207],[60,214],[-73,302],[-49,288],[-30,305],[-61,324],[-35,335],[25,321],[39,292],[64,301],[70,327],[45,337]])
P[12:17,0] += 8
P[17:,0] -= 8
for x,k in [(175,'A'),(520,'B'),(865,'A')]:
 txt(x,95,k,14,'bold')
 a.add_patch(Rectangle((x-140,128),280,238,fill=False,edgecolor='black',lw=.9))
 for dx,y,w,h in [(-76,188,98,91),(77,189,101,92)]+([(-1,313,186,94)] if k=='A' else [(-43,313,74,89),(40,314,76,89)]):
  a.add_patch(Ellipse((x+dx,y),w,h,fc='#e2f6ef',ec='#008976',lw=1.4))
 a.scatter(P[:,0]+x,P[:,1],s=74,c=ink,edgecolors='none')
a.plot([505,516,539],[412,423,396],lw=4,c=orange,solid_capstyle='round')
a.plot([865,865,781,865,935],[373,388,418,388,418],c=ink,lw=1.25)
txt(781,435,'Stop',11);txt(935,435,'Keep searching',11);txt(833,435,'?',20,'bold',orange)
P[:,1]-=128
ink='#102a41';teal='#008976';amber='#ce650d'
def text(x,y,s,size=11,w='normal',ha='center',c=ink):
 a.text(x,y,s,ha=ha,va='center',fontsize=size,weight=w,color=c)
def cursor(x,y):
 u=np.array([[0,0],[2,25],[8,19],[14,30],[19,27],[13,16],[22,15]])
 a.add_patch(Polygon(u+[x,y],fc=ink,ec='white',lw=1.1,zorder=10))
H=np.array([[-34,60],[34,60],[0,199]])
assert np.array_equal(np.linalg.norm(P[:,None]-H,axis=2).argmin(1),np.repeat([0,1,2],[6,6,10]))
for row in range(2):
 y=530+328*row
 text(23,y-35,'cd'[row],16,'bold','left','black');text(61,y-35,['Lasso','Anchor'][row],16,'bold','left')
 for j,x in enumerate([175,520,865]):
  a.add_patch(Rectangle((x-140,y),280,238,fc='none',ec='black',lw=.9,zorder=5))
  if not row:
   for i,(cx,cy,rx,ry) in enumerate([(-76,60,49,45),(77,61,50,46),(-1,184,92,43)][:j+1]):
    t=np.linspace(.25,2*np.pi+(.25 if j==2 or i<j else -.7),160)
    w=1+.03*np.sin(3*t+i)+.022*np.cos(5*t)
    xx=x+cx+rx*np.cos(t)*w; yy=y+cy+ry*np.sin(t)*w
    if j==2 or i<j:a.fill(xx,yy,color='#e2f6ef')
    a.plot(xx,yy,color=teal,lw=1.55)
    if j<2 and i==j:cursor(xx[-1],yy[-1])
  else:
   if j==1:a.plot([x,x],[y,y+238],color=teal,lw=1.4)
   if j==2:
    def b(u):return (199**2-60**2-34**2+68*abs(u))/278
    a.plot([x,x],[y,y+b(0)],color=teal,lw=1.4)
    a.plot([x-140,x,x+140],[y+b(140),y+b(0),y+b(140)],color=teal,lw=1.4)
   for i,(u,v) in enumerate(H[:j+1]):
    a.plot(x+u,y+v,'+',ms=13,mew=2.2,color=amber,zorder=7,path_effects=[pe.Stroke(linewidth=4,foreground='white'),pe.Normal()])
    if i==j and j<2:cursor(x+u+4,y+v+6)
  a.scatter(P[:,0]+x,P[:,1]+y,s=74,c=ink,edgecolors='none',zorder=4)
  if j<2:a.annotate('',(x+193,y+119),(x+152,y+119),arrowprops=dict(arrowstyle='->',color=ink,lw=1.1,mutation_scale=13))
ink='#102a41';green='#008976';orange='#ce650d';gray='#e5eaee'
C=np.array([[-42,76],[42,76],[0,158]])
def txt(x,y,t,sz=11,c=ink,w='normal',ha='center'):
 a.text(x,y,t,fontsize=sz,color=c,weight=w,ha=ha,va='center',zorder=10)
def arrow(x,y,u,v,c=ink):
 a.annotate('',(u,v),(x,y),arrowprops=dict(arrowstyle='->',color=c,lw=1.1,mutation_scale=13),zorder=6)
def panel(x,y,i,trail=False):
 box=Rectangle((x-140,y),280,238,fc=gray if i>=0 else 'white',ec='none')
 a.add_patch(box)
 if i>=0:
  u,v=C[i]+[x,y]
  ring=Circle((u,v),84,fc='white',ec=green,lw=1.35)
  a.add_patch(ring);ring.set_clip_path(box)
  if trail:
   for j in [0,1]:
    b=Circle(C[j]+[x,y],84,fc='none',ec='#72899a',lw=1.05,ls=(0,(4,3)));a.add_patch(b);b.set_clip_path(box)
   arrow(x-29,y+76,x+29,y+76);arrow(x+35,y+87,x+7,y+147)
   for j,(m,n) in enumerate(C):
    a.add_patch(Circle((x+m,y+n),11,color=[ink,ink,green][j],zorder=8));txt(x+m,y+n,str(j+1),10,'white','bold')
  else:
   poly=np.array([[0,0],[2,25],[8,19],[14,30],[19,27],[13,16],[22,15]])
   if i==1:poly[:,0]*=-1
   if i==2:poly=poly-[0,0];poly[:,1]*=-1
   a.add_patch(Polygon(poly+[u,v],fc=ink,ec='white',lw=1.1,zorder=9))
  z=P[np.linalg.norm(P-C[i],axis=1)<=84]
 else:z=P
 a.scatter(x+z[:,0],y+z[:,1],s=74,c=ink,edgecolors='none',zorder=5)
 a.add_patch(Rectangle((x-140,y),280,238,fill=False,ec='black',lw=.9,zorder=7))

for y in [464,792,1120]:a.plot([23,1017],[y,y],lw=.65,color='#cbd5da')
text(23,1151,'e',16,'bold','left','black')
text(61,1151,'Aperture',16,'bold','left')
for i,x in enumerate([175,520,865]):
 panel(x,1186,i)
 if i<2:arrow(x+152,1305,x+193,1305)
text(61,1470,'Full view',16,'bold','left')
panel(175,1505,-1)
boxes=[r for r in a.patches if isinstance(r,Rectangle) and r.get_linewidth()==.9]
assert len(boxes)==13
for r,z in zip(boxes,a.collections):
 assert (r.get_width(),r.get_height())==(280,238)
 xy=z.get_offsets()-[r.get_x()+140,r.get_y()]
 assert all(u.get_width()==280 for u in boxes)
 assert z.get_sizes()[0]==74 and all(any((P==pt).all(1)) for pt in xy)
print([len(z.get_offsets()) for z in a.collections])
scale=170/(25.4*17.78)
fig.set_size_inches(10.4*scale,17.78*scale)
for t in a.texts:
 t.set_fontsize(8 if t.get_text() in list('abcde') else 7 if t.get_text() not in ['Stop','Keep searching','A','B'] else 6.3 if t.get_text() in ['A','B'] else 5.4)
for obj in [*a.lines,*a.patches]:
 obj.set_linewidth(obj.get_linewidth()*scale)
 if hasattr(obj,'get_markersize'):
  obj.set_markersize(obj.get_markersize()*scale)
  if obj.get_marker()=='+':
   obj.set_markeredgewidth(2.2*scale)
   obj.set_path_effects([pe.Stroke(linewidth=4*scale,foreground='white'),pe.Normal()])
for t in a.texts:
 if getattr(t,'arrow_patch',None):
  t.arrowprops['mutation_scale']=13*scale
  t.arrow_patch.set_linewidth(1.1*scale)
for z in a.collections:z.set_sizes([74*scale**2])
for ext in ['pdf','svg','png']:fig.savefig(OUT/('Figure1.'+ext),dpi=600)
