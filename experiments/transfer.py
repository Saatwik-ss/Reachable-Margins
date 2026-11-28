"""Descriptive transfer of a single bypass tolerance between the two Qwen panels."""
import itertools
import json
from pathlib import Path

import numpy as np

from locations import DATA as ROOT


def values(item):
    m = np.array(item["natural"])
    patches, norms = np.zeros((4,4)), np.zeros((4,4))
    for row in item["patches"]:
        if row["block"] == 14:
            u, v = row["recipient"], row["donor"]
            patches[u,v] = row["cross"] - m[u]
            norms[u,v] = row["norm"]
    return m,patches,norms


def closure(p,budget):
    d = np.minimum(p+budget,-p.T+budget)
    np.fill_diagonal(d,0)
    for k in range(4):
        d = np.minimum(d,d[:,k,None]+d[None,k,:])
    return d


def evaluate(m,d,anchors):
    a = list(anchors)
    v = [i for i in range(4) if i not in a]
    lo = (m[a][None,:]-d[np.ix_(v,a)]).max(axis=1)
    hi = (m[a][:,None]+d[np.ix_(a,v)]).min(axis=0)
    return dict(covered=int(((lo <= m[v]) & (m[v] <= hi)).sum()),
                signed=int(((lo > 0) | (hi < 0)).sum()),
                false=int((((lo > 0) & (m[v] <= 0)) | ((hi < 0) & (m[v] >= 0))).sum()),
                max_error=float(np.abs((lo+hi)/2-m[v]).max()),
                mean_width=float((hi-lo).mean()))


def design(distance, pairs):
    return min(pairs, key=lambda a: (distance[:,list(a)].min(axis=1).max(),a))


def main():
    initial = json.loads((ROOT/"pilot.json").read_text())["items"]
    holdout = json.loads((ROOT/"atomic.json").read_text())["items"]
    assert len(initial) == len(holdout) == 12
    budget = max(np.abs(m[None,:]-m[:,None]-p).max()
                 for m,p,_ in map(values,initial))
    print("Budget from initial panel",budget)
    pairs = list(itertools.combinations(range(4),2))
    summaries = {k:[] for k in ("round-trip","Euclidean","uniform design")}
    certified = {k:[] for k in summaries}
    incompatible = {k:[] for k in summaries}
    valid = 0
    for item in holdout:
        m,p,norms = values(item)
        d = closure(p,budget)
        if np.any(np.diag(d)<-1e-8):
            raise ValueError("Infeasible transfer budget: negative cycle")
        valid_item = bool(np.all(np.abs(m[None,:]-m[:,None]-p)<=budget))
        valid += valid_item
        for method,designs in (("round-trip",[design((d+d.T)/2,pairs)]),
                               ("Euclidean",[design(norms,pairs)]),("uniform design",pairs)):
            out = []
            for a in designs:
                if any(m[j]-m[i] > d[i,j] for i,j in itertools.permutations(a,2)):
                    incompatible[method].append((item["subject"],tuple(i+1 for i in a)))
                    continue
                out.append(evaluate(m,d,a))
                if method == "round-trip" and not valid_item:
                    for j in range(len(m)):
                        if j not in a:
                            print(item["subject"], "anchors",tuple(i+1 for i in a),
                                  "template",j+1,"intact",m[j],
                                  "interval",(max(m[i]-d[j,i] for i in a),
                                              min(m[i]+d[i,j] for i in a)))
            if len(out) == len(designs):
                row = {k:np.mean([r[k] for r in out]) for k in out[0]}
                summaries[method].append(row)
                if valid_item:
                    certified[method].append(row)
            elif valid_item:
                raise AssertionError("Valid graph cannot have incompatible intact anchors")
        mixed = min(m)<0<max(m)
        if mixed:
            print("Mixed:",item["subject"],m.tolist())
            for v in range(4):
                if m[v]<0:
                    u = int(np.argmax(m))
                    print("  edge",u,v,"patch",p[u,v],"remainder",m[v]-m[u]-p[u,v],
                          "within-item nearest distance",min(norms[v,j] for j in range(4) if j!=v))
        if item["subject"] == "silver":
            squared = (norms[2,:2]**2 + norms[3,:2]**2)/2 - norms[2,3]**2/4
            print("Silver: distances from midpoint of templates 3 and 4 to templates 1 and 2",
                  np.sqrt(squared))
    print("All edges within budget on",valid,"of",len(holdout),"items")
    for method,rows in summaries.items():
        print(method,"incompatible anchor sets:",incompatible[method])
        for stratum,selected in (("all designs compatible",rows),
                                 ("all edges within budget",certified[method])):
            print(method,stratum,len(selected),"items; sum of counts",
                  {k:sum(r[k] for r in selected) for k in ("covered","signed","false")},
                  "mean of per-item metrics",
                  {k:np.mean([r[k] for r in selected]) for k in ("max_error","mean_width")})


if __name__=="__main__":
    main()
