"""Build measurement figures from the two archived panels and corrected graph code."""
from pathlib import Path
import itertools
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from transfer import values, closure, design

from locations import DATA as root, RESULTS
initial, atomic = [json.loads((root/f).read_text())["items"] for f in ("pilot.json","atomic.json")]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"pdf.fonttype":42})
navy, teal, orange, red = "#173752","#086c74","#a94d0a","#9b2340"
silver = next(i for i in atomic if i["subject"]=="silver")
cross = next(r["cross"] for r in silver["patches"] if (r["block"],r["recipient"],r["donor"])==(14,0,1))
recipient,donor=silver["natural"][:2]
fig,(left,right)=plt.subplots(1,2,figsize=(7.3,2.3),sharex=True)
panels=[
    (left,"a   Which answer wins?",["Recipient","Patched recipient","Donor"],
     [recipient,cross,donor],[navy,teal,navy],"Answer margin (47 minus 48)"),
    (right,"b   What changed the margin?",["Site exchange","Context exchange","Full prompt edit"],
     [cross-recipient,donor-cross,donor-recipient],[teal,orange,navy],"Change in answer margin")
]
for axis,title,labels,values_,colors,xlabel in panels:
    axis.barh(range(3),values_,height=.5,color=colors,zorder=2)
    axis.axvline(0,color="0.25",lw=1)
    axis.set_yticks(range(3),labels)
    axis.set_ylim(2.65,-.65)
    axis.set_xlim(-2.65,2.1)
    axis.set_xticks([-2,-1,0,1,2])
    axis.tick_params(axis="y",length=0)
    axis.set_xlabel(xlabel+" (logits)")
    axis.set_title(title,loc="left",weight="bold",fontsize=9,color="black")
    axis.spines[["left","top","right"]].set_visible(False)
    for y,val in enumerate(values_):
        axis.text(val+(.06 if val>=0 else -.06),y,f"{val:+.3f}",
                  ha="left" if val>=0 else "right",va="center",fontsize=7.5)
fig.subplots_adjust(left=.14,right=.99,top=.85,bottom=.24,wspace=.55)
fig.savefig(RESULTS/"silver.pdf"); plt.close(fig)

fig,(ax,bx)=plt.subplots(1,2,figsize=(7.3,3.4),gridspec_kw={"width_ratios":[1.05,1.2]})
all_x,all_y=[],[]
for items,marker,color,label in [(initial,"o",teal,"Capitals / symbols"),(atomic,"^",orange,"Atomic numbers")]:
    xs,ys=[],[]
    for item in items:
        m,p,_=values(item)
        for u,v in itertools.permutations(range(4),2):
            xs.append(m[v]-m[u]); ys.append(p[u,v])
    ax.scatter(xs,ys,s=11,marker=marker,color=color,alpha=.54,linewidths=0,label=label)
    all_x.extend(xs); all_y.extend(ys)
ax.set_xlim(min(all_x)-.2,max(all_x)+.2)
ax.set_ylim(min(all_y)-.06,max(all_y)+.10)
ax.set(xlabel="Intact margin change (logits)",ylabel="Site patch contrast (logits)")
ax.axhline(0,color="0.8",lw=.7,zorder=-1)
ax.legend(frameon=False,fontsize=7,loc="upper left")
bx.axvline(0,color="0.28",ls="--",lw=.9)
budget = max(abs(m[None,:]-m[:,None]-p).max() for m,p,_ in map(values,initial))
assert budget==3.25
covered=resolved=valid=0
for i,item in enumerate(atomic):
    m,p,_=values(item); d=closure(p,budget)
    a=list(design((d+d.T)/2,list(itertools.combinations(range(4),2))))
    within=abs(m[None,:]-m[:,None]-p).max()<=budget
    valid += within
    for j,v in enumerate(k for k in range(4) if k not in a):
        y=i+(-.18 if j==0 else .18)
        lo=max(m[a]-d[v,a]); hi=min(m[a]+d[a,v])
        covered+=lo<=m[v]<=hi; resolved+=lo>0 or hi<0
        c=navy if within else red
        bx.plot([lo,hi],[y,y],lw=1.25,color=c)
        bx.plot(m[v],y,marker="o" if lo<=m[v]<=hi else "X",ms=3.5,color=c)
bx.set_yticks(range(12),[i["subject"].capitalize() for i in atomic],fontsize=7.2)
for tick,item in zip(bx.get_yticklabels(),atomic):
    if item["subject"]=="molybdenum": tick.set_color(red)
bx.invert_yaxis()
bx.set_xlabel("Withheld intact margin (logits)")
for a,title in [(ax,"a   Directed paraphrase edits"),(bx,"b   Two withheld phrasings per question")]:
    a.set_title(title,loc="left",fontsize=9,weight="bold",color="black")
    a.spines[["top","right"]].set_visible(False)
fig.subplots_adjust(left=.082,right=.99,top=.90,bottom=.17,wspace=.52)
fig.savefig(RESULTS/"pilot-summary.pdf"); plt.close(fig)
assert (covered,resolved,valid)==(23,0,11)
