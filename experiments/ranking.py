"""Exploratory ranking diagnostic on unanchored atomic prompts; ties grouped."""
import json
from pathlib import Path
import numpy as np
from locations import DATA


def average_precision(y, score):
    order = np.argsort(-score,kind="stable")
    y, score = y[order], score[order]
    ends = np.r_[np.where(np.diff(score)!=0)[0],len(score)-1]
    hits = np.cumsum(y)[ends]
    return np.sum(np.diff(np.r_[0,hits])*hits/(ends+1))/hits[-1]


def main():
    data = json.loads((DATA / "atomic.json").read_text(encoding="utf-8"))["items"]
    ys, scores = [], []
    for item in data:
        m = item["natural"]
        rows = [r for r in item["patches"] if r["block"]==14]
        labels, predictors = [], []
        for row in rows:
            u,v = row["recipient"],row["donor"]
            if u!=0 or v==0 or m[v]==0:
                continue
            isolation = min(r["norm"] for r in rows if r["recipient"]==v and r["donor"]!=v)
            labels.append(m[v]<0)
            predictors.append((isolation,-m[0],-(m[0]+row["linear"]),-row["cross"]))
        ys.append(np.array(labels))
        scores.append(np.array(predictors))
    def evaluate(ids):
        y = np.concatenate([ys[i] for i in ids])
        s = np.concatenate([scores[i] for i in ids])
        if not (0 < y.sum() < len(y)):
            return None
        return np.array([average_precision(y,col) for col in s.T])
    result = evaluate(range(len(ys)))
    print("Negative margins / nonties",sum(map(np.sum,ys)),sum(map(len,ys)))
    print("AP [isolation, anchor margin, derivative, patch]",result)
    rng = np.random.default_rng(1701)
    replicates = [evaluate(rng.integers(len(ys),size=len(ys))) for _ in range(10000)]
    b = np.array([r for r in replicates if r is not None])
    print("Valid replicates",len(b),"paired percentile intervals for improvements over anchor")
    print(np.quantile(b-b[:,1:2],[.025,.975],axis=0))
    return dict(negative=int(sum(map(np.sum,ys))), nontied=sum(map(len,ys)),
                ap=result.tolist(), bootstrap_seed=1701, draws=10000, valid=len(b),
                gains_over_anchor=np.quantile(b-b[:,1:2],[.025,.975],axis=0).tolist())


if __name__=="__main__":
    main()
