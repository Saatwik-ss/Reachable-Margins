"""Materialize the finite experimental record in tidy tables and a JSON summary."""
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from analyze import cycle_floor
from check_theory import main as check_theory
from locations import DATA, RESULTS, REPOSITORY
from ranking import main as ranking
from transfer import closure, design, evaluate, values


def read(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def write_table(name, rows):
    with (RESULTS / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def measure_panel(panel, prompts, edges, families):
    name = panel["panel"]
    scores, self_errors, final_errors = [], [], []
    for item in panel["items"]:
        m = item["natural"]
        assert len(m) == len(item["prompts"]) == len(item["token_lengths"]) == 4
        scores.extend(m)
        identity = dict(panel=name, subject=item["subject"])
        for v, text in enumerate(item["prompts"]):
            prompts.append(dict(**identity, relation=item["relation"], template=v+1, prompt=text,
                                tokens=item["token_lengths"][v], correct=item["correct"],
                                correct_label=item["correct_label"], margin=m[v]))
        for block in panel["blocks_one_based"]:
            rows = [r for r in item["patches"] if r["block"] == block]
            pairs = [(r["recipient"], r["donor"]) for r in rows]
            assert sorted(pairs) == list(itertools.product(range(4), repeat=2))
            effects, directions, omissions = [], [], []
            for r in rows:
                u, v, cross = r["recipient"], r["donor"], r["cross"]
                site, omitted = cross-m[u], m[v]-cross
                assert np.isclose(site+omitted, m[v]-m[u], rtol=0, atol=1e-10)
                if u == v:
                    self_errors.append(abs(cross-m[u]))
                else:
                    directions.append((u,v))
                    effects.append(site)
                    omissions.append(abs(omitted))
                if block == 28:
                    final_errors.append(abs(cross-m[v]))
                edges.append(dict(**identity, block=block, recipient=u+1, donor=v+1,
                                  recipient_margin=m[u], donor_margin=m[v], crossed=cross,
                                  intact_change=m[v]-m[u], site=site, omitted=omitted,
                                  derivative=r.get("linear"), distance=r.get("norm"),
                                  gradient_norm=r.get("gradient_norm")))
            families.append(dict(**identity, block=block, cycle_floor=cycle_floor(4,directions,effects),
                                 max_abs_omitted=max(omissions)))
    block_summaries = {}
    for block in panel["blocks_one_based"]:
        subset = [e for e in edges if e["panel"] == name and e["block"] == block and e["recipient"] != e["donor"]]
        graphs = [g for g in families if g["panel"] == name and g["block"] == block]
        s = {key:float(np.median([abs(e[key]) for e in subset])) for key in ("intact_change","site","omitted")}
        block_summaries[str(block)] = dict(edges=len(subset), median_abs=s,
            median_floor=float(np.median([g["cycle_floor"] for g in graphs])),
            median_graph_max=float(np.median([g["max_abs_omitted"] for g in graphs])),
            max_abs_omitted=max(g["max_abs_omitted"] for g in graphs))
    return dict(questions=len(panel["items"]), positive=sum(v>0 for v in scores),
                ties=scores.count(0), negative=sum(v<0 for v in scores),
                mixed=sum(min(i["natural"])<0<max(i["natural"]) for i in panel["items"]),
                self_controls=len(self_errors), max_self_error=max(self_errors),
                final_controls=len(final_errors), max_final_error=max(final_errors), blocks=block_summaries)


def transfer_analysis(items, budget):
    pairs = list(itertools.combinations(range(4),2))
    intervals, placements = [], []
    for item in items:
        m,p,norms = values(item)
        d = closure(p,budget)
        assert np.all(np.diag(d) >= -1e-8)
        valid = bool(np.abs(m[None,:]-m[:,None]-p).max() <= budget)
        methods = {"round_trip":[design((d+d.T)/2,pairs)], "euclidean":[design(norms,pairs)], "uniform":pairs}
        for method, designs in methods.items():
            for a in designs:
                compatible = all(m[j]-m[i] <= d[i,j] for i,j in itertools.permutations(a,2))
                key = dict(subject=item["subject"], budget_valid=valid, method=method, a=a[0]+1, b=a[1]+1)
                metrics = dict.fromkeys(("covered","signed","false","max_error","mean_width"))
                if compatible:
                    metrics = evaluate(m,d,a)
                    for v in sorted(set(range(4)).difference(a)):
                        lo = max(m[i]-d[v,i] for i in a)
                        hi = min(m[i]+d[i,v] for i in a)
                        assert lo <= hi
                        intervals.append(dict(**key, template=v+1, low=lo, high=hi, margin=m[v],
                                              covered=bool(lo<=m[v]<=hi), signed=bool(lo>0 or hi<0)))
                placements.append(dict(**key, compatible=compatible, **metrics))
    write_table("intervals.csv",intervals)
    write_table("anchor-sets.csv",placements)
    primary = [row for row in intervals if row["method"]=="round_trip"]
    strata = {}
    for label, sample in [("valid",[r for r in primary if r["budget_valid"]]),
                          ("invalid",[r for r in primary if not r["budget_valid"]]), ("all",primary)]:
        strata[label] = dict(questions=len({r["subject"] for r in sample}), margins=len(sample),
                             covered=sum(r["covered"] for r in sample), signed=sum(r["signed"] for r in sample))
    comparisons = {}
    for method in methods:
        sample = [r for r in placements if r["budget_valid"] and r["method"]==method]
        # On this stratum every question has the same number of designs per method.
        assert all(r["compatible"] for r in sample)
        comparisons[method] = {k:float(np.mean([r[k] for r in sample])) for k in ("max_error","mean_width")}
    incompatible = [[r["subject"],r["a"],r["b"]] for r in placements if not r["compatible"]]
    return dict(budget=budget,strata=strata,comparison=comparisons,incompatible=incompatible)


def order_control(items, swaps):
    by_key = {(r["subject"],r["template"]):r for r in swaps}
    assert len(swaps) == len(by_key) == sum(len(i["prompts"]) for i in items)
    rows, mixed, swapped_mixed, both, opposite, retained, preserved = [],0,0,0,0,0,0
    for item in items:
        orig, swap = item["natural"], []
        for v,prompt in enumerate(item["prompts"],1):
            r = by_key[item["subject"],v]
            stem,a,b,last = prompt.split("\n")
            assert r["prompt"] == "\n".join((stem,"A. "+b[3:],"B. "+a[3:],last))
            assert orig[v-1] == r["original"]
            swap.append(r["swapped"])
        first, second = min(orig)<0<max(orig), min(swap)<0<max(swap)
        mixed += first
        swapped_mixed += second
        both += first and second
        for u,v in itertools.combinations(range(4),2):
            if orig[u]*orig[v]<0:
                opposite += 1
                if swap[u]*swap[v]<0:
                    retained += 1
                    preserved += orig[u]*swap[u]>0
        def signs(values):
            return "".join("+" if v>0 else "-" if v<0 else "0" for v in values)
        rows.append(dict(subject=item["subject"],original=signs(orig),swapped=signs(swap)))
    write_table("order-signs.csv",rows)
    return dict(replayed=len(swaps), mixed=mixed, swapped_mixed=swapped_mixed, both=both,
                opposite=opposite, retained=retained, same_direction=preserved, items=rows)


def precision_summary(initial):
    keys = {(item["subject"],v) for item in initial["items"] for v in range(1,5)}
    checks = {}
    for mode in ("fp16","mixed"):
        source = REPOSITORY/"diagnostics"/f"{mode}.json"
        sample = json.loads(source.read_text(encoding="utf-8"))
        assert sample["mode"]==mode and sample["revision"]==initial["revision"]
        records = sample["records"]
        if mode=="fp16":
            assert len(records)==len(keys) and {(r["subject"],r["template"]) for r in records}==keys
            checks["fp16"] = dict(prompts=len(records),nonfinite=sum(not r["finite"] for r in records))
        else:
            for block in initial["blocks_one_based"]:
                rows = [r for r in records if r["block"]==block]
                assert len(rows)==len(keys) and {(r["subject"],r["template"]) for r in rows}==keys
                assert all(r["error"]==abs(r["batched_self"]-r["singleton"]) for r in rows)
                checks[str(block)] = dict(controls=len(rows),changed=sum(r["error"]>0 for r in rows),
                                          max_self_error=max(r["error"] for r in rows))
    return checks


def main():
    initial, atomic = read("pilot.json"), read("atomic.json")
    initial.setdefault("panel","initial")  # The first archive predates the panel field.
    prompts, edges, graphs = [], [], []
    panels = {p["panel"]:measure_panel(p,prompts,edges,graphs) for p in (initial,atomic)}
    write_table("prompts.csv",prompts)
    write_table("patches.csv",edges)
    write_table("graphs.csv",graphs)
    silver = next(i for i in atomic["items"] if i["subject"]=="silver")
    m,p,norms = values(silver)
    mid = np.sqrt((norms[2,:2]**2 + norms[3,:2]**2)/2 - norms[2,3]**2/4)
    budget = panels["initial"]["blocks"]["14"]["max_abs_omitted"]
    summary = dict(checkpoint=initial["revision"], panels=panels,
                   silver=dict(recipient=m[0], donor=m[1], crossed=m[0]+p[0,1], patch=p[0,1],
                               omitted=m[1]-m[0]-p[0,1], midpoint_distances=mid.tolist()),
                   transfer=transfer_analysis(atomic["items"],budget),
                   order=order_control(atomic["items"], read("swapped.json")),
                   ranking=ranking(), theory_check=check_theory(),
                   reconstructed_diagnostics=precision_summary(initial))
    (RESULTS/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",
                                        encoding="utf-8",newline="\n")


if __name__ == "__main__":
    main()
