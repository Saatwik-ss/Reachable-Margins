"""Independent exact-arithmetic checks on the transferred intervals and release claims."""
import csv
import itertools
import json
from fractions import Fraction as F

import numpy as np
from locations import DATA, RESULTS


def rows(name):
    with (RESULTS/name).open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def simple_distance(weights, u, v):
    if u==v:
        return F(0)
    interior = sorted(set(range(4))-{u,v})
    lengths = []
    for size in range(len(interior)+1):
        for visit in itertools.permutations(interior,size):
            path = [u,*visit,v]
            lengths.append(sum(weights[i,j] for i,j in zip(path,path[1:])))
    return min(lengths)


def main():
    summary = json.loads((RESULTS/"summary.json").read_text())
    atomic = json.loads((DATA/"atomic.json").read_text())
    expected = [r for r in rows("intervals.csv") if r["method"]=="round_trip"]
    assert len(expected)==24
    budget = F(13,4)
    pairs = list(itertools.combinations(range(4),2))
    failures = []
    for item in atomic["items"]:
        m = list(map(F,item["natural"]))
        p = {(r["recipient"],r["donor"]):F(r["cross"])-m[r["recipient"]] for r in item["patches"] if r["block"]==14}
        w = {(i,j):min(budget+p[i,j],budget-p[j,i]) for i in range(4) for j in range(4)}
        for length in range(2,5):
            for cycle in itertools.permutations(range(4),length):
                assert sum(w[i,j] for i,j in zip(cycle,cycle[1:]+cycle[:1]))>=0
        d = {(i,j):simple_distance(w,i,j) for i in range(4) for j in range(4)}
        a = min(pairs, key=lambda pair: (max(min(d[v,i]+d[i,v] for i in pair) for v in range(4)),pair))
        for i,j in pairs:
            if m[j]-m[i]>d[i,j] or m[i]-m[j]>d[j,i]:
                failures.append([item["subject"],i+1,j+1])
        targets = [r for r in expected if r["subject"]==item["subject"]]
        assert {int(r["template"])-1 for r in targets}==set(range(4))-set(a)
        for r in targets:
            v = int(r["template"])-1
            assert (int(r["a"])-1,int(r["b"])-1)==a
            assert F(r["low"])==max(m[i]-d[v,i] for i in a)
            assert F(r["high"])==min(m[i]+d[i,v] for i in a)
    assert failures==summary["transfer"]["incompatible"]==[["molybdenum",1,4],["molybdenum",2,4]]
    s = summary["transfer"]["strata"]
    assert [tuple(s[k][i] for i in ("questions","covered","margins","signed")) for k in ("valid","invalid","all")]==[(11,22,22,0),(1,1,2,0),(12,23,24,0)]
    assert len(rows("patches.csv"))==768 and len(rows("prompts.csv"))==96
    for panel, counts in (("initial",(48,0,0)),("atomic",(21,1,26))):
        p = summary["panels"][panel]
        assert tuple(p[k] for k in ("positive","ties","negative"))==counts
        assert (p["self_controls"],p["final_controls"],p["max_self_error"],p["max_final_error"])==(96,192,0,0)
    o = summary["order"]
    assert [o[k] for k in ("replayed","mixed","swapped_mixed","both","opposite","retained","same_direction")]==[48,6,3,3,18,5,2]
    rank = summary["ranking"]
    np.testing.assert_allclose(rank["ap"],[.53833,.89132,.90612,.89770],atol=.000005,rtol=0)
    assert (rank["negative"],rank["nontied"])==(20,35)
    assert summary["theory_check"]["lp_solves"]==780
    print("Release checks passed, including exhaustive rational paths for all atomic graphs.")


if __name__=="__main__":
    main()
