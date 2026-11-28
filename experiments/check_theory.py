"""Cross-check Theorems 3 and 5 with independent linear programs on finite graphs."""
import itertools
import numpy as np
from scipy.optimize import linprog


def optimum(c, rows, limits, equalities=None, levels=None):
    solution = linprog(c, A_ub=rows, b_ub=limits, A_eq=equalities,
                       b_eq=levels, bounds=(None,None))
    if not solution.success:
        raise AssertionError(solution.message)
    return solution.fun


def main():
    rng = np.random.default_rng(1701)
    checks = 0
    for _ in range(50):
        n = int(rng.integers(3, 9))
        m = rng.normal(size=n)
        pairs = [(u,v) for u,v in itertools.permutations(range(n),2)
                 if v == u+1 or rng.random() < .32]
        d = np.full((n,n), np.inf)
        np.fill_diagonal(d,0)
        rows, limits = [], []
        eye = np.eye(n)
        for u,v in pairs:
            p = m[v]-m[u]+rng.normal()
            budget = abs(m[v]-m[u]-p) + rng.uniform(0,.7)
            for i,j,b in ((u,v,p+budget),(v,u,-p+budget)):
                d[i,j] = min(d[i,j],b)
                rows.append(eye[j]-eye[i])
                limits.append(b)
        for k in range(n):
            d = np.minimum(d,d[:,k,None]+d[None,k,:])
        anchors = sorted(rng.choice(n, size=int(rng.integers(1,n)), replace=False))
        aa = eye[anchors]
        rows = np.array(rows)
        # Two independent feasible potentials with the *same*, freely chosen anchors.
        zero = np.zeros_like(rows)
        twin = np.block([[rows,zero],[zero,rows]])
        agree = np.hstack([aa,-aa])
        for v in range(n):
            low = optimum(eye[v],rows,limits,aa,m[anchors])
            high = -optimum(-eye[v],rows,limits,aa,m[anchors])
            expected = [max(m[anchors]-d[v,anchors]),min(m[anchors]+d[anchors,v])]
            np.testing.assert_allclose([low,high],expected,atol=1e-8,rtol=0)
            diameter = -optimum(np.r_[-eye[v],eye[v]],twin,limits+limits,
                                agree,np.zeros(len(anchors)))
            np.testing.assert_allclose(diameter,min(d[v,anchors]+d[anchors,v]),atol=1e-8,rtol=0)
            checks += 1
    print(f"50 graphs, {checks} vertices checked against three LPs per vertex.")
    return dict(seed=1701, graphs=50, vertices=checks, lp_solves=3*checks, atol=1e-8)


if __name__ == "__main__":
    main()
