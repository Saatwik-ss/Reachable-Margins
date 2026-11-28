"""Summarize the saved finite Qwen experiment. Requires NumPy and SciPy."""
import json
from pathlib import Path
import sys

import numpy as np
from locations import DATA
from scipy.optimize import linprog


def cycle_floor(n, edges, estimates):
    # Minimize the largest discrepancy from a difference of vertex scores.
    rows, upper = [], []
    for (u, v), p in zip(edges, estimates):
        row = np.zeros(n + 1)
        row[u], row[v] = -1, 1
        for sign in (1, -1):
            r = sign * row
            r[-1] = -1
            rows.append(r)
            upper.append(sign * p)
    sol = linprog([0] * n + [1], A_ub=rows, b_ub=upper,
                  bounds=[(0, 0)] + [(None, None)] * (n - 1) + [(0, None)])
    assert sol.success, sol.message
    return sol.fun


def main(path):
    data = json.loads(Path(path).read_text())
    print("Run environment", {k: v for k, v in data.items() if k != "items"})
    assert len(data["items"]) == 12
    print("Items with any incorrect forced choice",
          [i["subject"] for i in data["items"] if min(i["natural"]) < 0])
    margins = np.array([i["natural"] for i in data["items"]])
    print("Positive / total", (margins > 0).sum(), margins.size, "ties", (margins == 0).sum())
    for block in data["blocks_one_based"]:
        records, floors, maxima, diagonals, signs = [], [], [], [], []
        for item in data["items"]:
            m = np.array(item["natural"])
            rows = [r for r in item["patches"] if r["block"] == block]
            diagonal = {r["recipient"]: r["cross"] for r in rows if r["recipient"] == r["donor"]}
            diagonals.extend(abs(diagonal[i] - m[i]) for i in diagonal)
            edges, estimates, bypass = [], [], []
            for r in rows:
                u, v = r["recipient"], r["donor"]
                if u == v:
                    continue
                p = r["cross"] - m[u]
                b = m[v] - r["cross"]
                d = m[v] - m[u]
                edges.append((u,v))
                estimates.append(p)
                bypass.append(b)
                record = [abs(d), abs(p), abs(b)]
                if "linear" in r:
                    record.extend((abs(r["linear"]-p), abs(r["linear"]-d)))
                records.append(record)
                if d and p:
                    signs.append(np.sign(p) == np.sign(d))
            floors.append(cycle_floor(len(m),edges,estimates))
            maxima.append(max(np.abs(bypass)))
            if block == data["blocks_one_based"][0]:
                print(item["subject"], m.tolist(), "floor", round(floors[-1],4),
                      "actual maximum bypass", round(maxima[-1],4))
        fields = "total,patch,bypass,linear-patch,linear-total" if len(records[0])==5 else "total,patch,bypass"
        print("Block", block, "edges", len(records), f"absolute medians [{fields}]",
              np.median(records, axis=0), "max bypass", max(maxima),
              "median graph floor, median graph max", np.median(floors), np.median(maxima),
              "max self-patch error", max(diagonals), "nonzero sign agreement", sum(signs),len(signs))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv)>1 else DATA / "pilot.json")
