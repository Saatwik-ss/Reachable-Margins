"""Generate the pilot figure from the archived contrast measurements."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from analyze import cycle_floor

from locations import DATA as root, RESULTS
plt.rcParams["svg.hashsalt"] = "reachable-margins"
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.1,2.85), layout="constrained")
for file, label, color, marker in [("pilot.json","Capitals and symbols","#155a75","o"),
                                   ("atomic.json","Atomic numbers","#b75b1d","^")]:
    items = json.loads((root/file).read_text())["items"]
    patches, totals, floors, maxima = [], [], [], []
    for item in items:
        m = item["natural"]
        edges, p = [], []
        rows = [r for r in item["patches"] if r["block"] == 14 and r["recipient"]!=r["donor"]]
        for r in rows:
            u,v = r["recipient"],r["donor"]
            edges.append((u,v))
            p.append(r["cross"]-m[u])
            totals.append(m[v]-m[u])
        patches.extend(p)
        floors.append(cycle_floor(4,edges,p))
        maxima.append(max(abs(m[v]-r["cross"]) for (_,v),r in zip(edges,rows)))
    ax.scatter(totals,patches,s=14,marker=marker,alpha=.52,color=color,linewidths=0)
    bx.scatter(maxima,floors,s=29,marker=marker,alpha=.8,color=color,linewidths=0,label=label)
for a in [ax,bx]:
    a.axline((0,0),(1,1),color="0.52",ls="--",linewidth=.9,zorder=0)
    a.spines[["top","right"]].set_visible(False)
    a.tick_params(labelsize=8)
ax.set_xlabel("Intact donor − recipient margin",fontsize=9)
ax.set_ylabel("Site patch contrast",fontsize=9)
bx.set_xlabel("Largest observed context effect",fontsize=9)
bx.set_ylabel("Cycle lower bound",fontsize=9)
ax.set_title("a   Directed prompt edits",loc="left",fontsize=10)
bx.set_title("b   Four-prompt families",loc="left",fontsize=10)
ax.set(xlim=(-4.2,4.2),ylim=(-4.2,4.2),aspect="equal")
bx.set(xlim=(-.15,4.3),ylim=(-.15,4.3),aspect="equal")
bx.legend(fontsize=7,loc="upper left",frameon=False)
with (RESULTS/"pilot-figure.svg").open("w", encoding="utf-8", newline="\n") as stream:
    fig.savefig(stream,format="svg",bbox_inches="tight")
