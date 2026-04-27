import numpy as np
import scipy as sp
from itertools import chain, combinations, product
import pprint
from tqdm import tqdm
import warnings

#A DAG is represented as a list where each element gives the indices of the parents
#e.g. [[], [2], [0], [1,4], [0]] represents 0 (-> 2 -> 1 -> 3) -> 4 -> 3
#A prob distribution is represented as a n-index array where X[is] = P(xs = is)

def random_dag(n, rng=None):
    """Random DAG on n variables respecting topological order 0..n-1."""
    rng = np.random.default_rng(rng)
    parents = [[]]
    for i in range(1, n):
        # each predecessor is included independently with prob 0.5
        pars = [j for j in range(i) if rng.random() < 0.5]
        parents.append(pars)
    return parents

def powerset(lst):
    return chain.from_iterable(combinations(lst, r) for r in range(len(lst)+1))

def enumerate_dags(n):
    choices = [list(powerset(range(i))) for i in range(n)]
    for combo in product(*choices):
        yield [list(c) for c in combo]

def combine_dags_random(dag1, dag2, rng=None):
    """For each variable, randomly pick all incoming edges from dag1 or dag2."""
    rng = np.random.default_rng(rng)
    return [dag1[i] if rng.random() < 0.5 else dag2[i] for i in range(len(dag1))]

def combine_dags_enumerate(D1, D2):
    n = len(D1)
    for choices in product([0, 1], repeat=n):
        yield [D1[i] if choices[i] == 0 else D2[i] for i in range(n)]

def marg(X, is_, i_vals):
    #computes P(X_is = i_vals), that is, sums up all indexes such that the indexes in is equal the vals in i_vals
    idx = [slice(None)] * X.ndim
    for i,v in zip(is_, i_vals):
        idx[i] = v
    return X[tuple(idx)].sum()


def dag_distro_old(X, D):
    out = np.empty_like(X)
    for idx in np.ndindex(out.shape):
        running_prod = 1
        for i in range(len(idx)):
            parents = D[i]
            #we need to calculate P(X_i|X_pa(i))
            #that is, P(X_i=idx[i], X_pa(i) = idx[pa(i)]) / P(X_pa(i) = idx[pa(i)])
            i_val = idx[i]
            parents_vals = np.array(idx)[parents]
            joint = marg(X,[i, *parents], [i_val, *parents_vals])
            givens = 1 if len(parents_vals)==0 else marg(X, parents, parents_vals)
            if givens != 0:
                cond_prob = joint/givens 
            else:
                running_prod = np.inf
                break
            running_prod *= cond_prob
        out[idx]=running_prod
    return out

def dag_distro(X, D): #written by claude, need to check if correct
    n = X.ndim
    all_axes = set(range(n))
    result = np.ones(X.shape)

    for i, parents in enumerate(D):
        parents = list(parents)
        relevant = sorted([i] + parents)
        non_relevant = sorted(all_axes - set(relevant))

        # P(x_i, x_pa(i)) — sum over irrelevant axes
        joint = X.sum(axis=tuple(non_relevant)) if non_relevant else X.copy()

        if not parents:
            cond = joint  # just P(x_i)
        else:
            # P(x_pa(i)) — sum over all axes except parents
            parent_sum_axes = tuple(sorted(all_axes - set(parents)))
            givens = X.sum(axis=parent_sum_axes)

            # Insert axis for x_i to align shapes for division
            i_pos = relevant.index(i)
            givens_expanded = np.expand_dims(givens, axis=i_pos)

            with np.errstate(divide='ignore', invalid='ignore'):
                cond = np.where(givens_expanded > 0,
                                joint / givens_expanded,
                                np.inf)

        # Expand back to full n-dim shape and accumulate
        for ax in non_relevant:
            cond = np.expand_dims(cond, axis=ax)
        result = result * np.broadcast_to(cond, X.shape)

    return result


def kl(P, Q):
    #P,Q given as arrays again
    #kl divergence
    if np.any(np.isinf(P)) or np.any(np.isinf(Q)):
        return np.inf

    mask = P > 0
    out = (P[mask] * np.log(P[mask]/Q[mask])).sum()
    if out < 0:
        #print(f"kl < 0!! namely, {out}")
        out = 0
    return out

def js(P, Q):
    #jensen shannon divergence
    if np.any(np.isinf(P)) or np.any(np.isinf(Q)):
        return np.inf

    M = 1/2 * (P + Q)
    p_mask = P > 0
    q_mask = Q > 0
    out = 1/2 * (P[p_mask] * np.log(P[p_mask]/M[p_mask])).sum() + 1/2 * (Q[q_mask] * np.log(Q[q_mask]/M[q_mask])).sum()
    if out < 0:
        #print(f"js < 0!! namely, {out}")
        out = 0
    return out

def dagkl(P,D):
    #kl divergence error of diagram D
    return kl(P, dag_distro(P,D))

def dagjs(P,D):
    #js div error of diag D
    return js(P, dag_distro(P,D))

def axerrs(P, axDs, err_func=dagkl):
    axerrs_sum = 0
    for di in axDs:
        this_axerr = err_func(P, di)
        if np.isinf(this_axerr):
            return np.inf
        axerrs_sum += this_axerr
    return axerrs_sum

def err_ratio(P, axerrs_sum, D, err_func=dagkl, big=1e9):
    if np.isinf(axerrs_sum):
        return -big #0?

    derr = err_func(P, D)
    if np.isinf(derr):
        return -big

    if axerrs_sum == 0:
        if derr == 0:
            return 0
        return big
    return derr/axerrs_sum

def max_err_ratio(dims, axDs, Ds, err_func=dagkl, maxiter=1000, big=1e9, rng=None):
    def obj(p, big=big):
        p = p.reshape(dims)

        axerrs_sum = axerrs(p, axDs, err_func=err_func)
        if np.isinf(axerrs_sum):
            return big #0?

        running_err_rat_max = 0
        for D in Ds:
            this_err_rat = err_ratio(p, axerrs_sum, D, err_func, big=big)
            running_err_rat_max = max(running_err_rat_max, this_err_rat)
        return -running_err_rat_max
    
    n = np.prod(dims)

    constraints = sp.optimize.LinearConstraint(np.ones((1, n)), 1, 1)
    bounds = [(0,1)] * n

    rng = np.random.default_rng(rng)
    x0 = rng.dirichlet(np.ones(n)) 
    result = sp.optimize.minimize(obj, x0, method="SLSQP", bounds=bounds, constraints=constraints, options={"maxiter": maxiter})

    return result.x.reshape(dims), -result.fun, result



bias_0 = .25
bias_1 = .75
bias_prob = .5
#latent L is the bias, which is either .25 or .75, controlling two independent coin flips.

def franken_test(D1, D2, n=4, levels=2, maxiter=300, err_func=dagjs):
    dims = [levels]*n
    axD = [D1, D2]
    D3s = list(combine_dags_enumerate(D1, D2))

    optX, err_rat, res = max_err_ratio(dims, axD, D3s, err_func, maxiter=maxiter)
    d1err = err_func(optX, D1)
    d2err = err_func(optX, D2)
    d3errs = np.array([err_func(optX, D3) for D3 in D3s])
    max_i = np.argmax(d3errs)
    max_d3 = D3s[max_i]
    max_d3err = d3errs[max_i]
    err_rat = -res['fun']#max_d3err/(d1err + d2err)

    dags = {"D1": D1, "D2": D2, "D3": max_d3}
    errs = {"d1err": d1err, "d2err": d2err, "d3err": max_d3err, "err_rat": err_rat} 
    return optX, dags, errs, res


def search_franken(n_trials=None, n=4, levels=2, maxiter=300, err_func=dagjs, rng=None):
    rng = np.random.default_rng(rng)

    all_dags = list(enumerate_dags(n))
    pairs = list(combinations(all_dags,2))
    rng.shuffle(pairs)
    best = None
    for D1, D2 in tqdm(pairs[:n_trials]): #note that None in slice gives entire list
        optX, dags, errs, res = franken_test(D1, D2, n=n, levels=levels, maxiter=maxiter, err_func=err_func) 
        if best is None or errs["err_rat"] > best["err_rat"]:
            best = dags | errs | {"optX": optX}
            print("New best!")
            pprint.pprint(best)
    return best

def ex1():
    X = np.array([[[bias_prob*bias_0**2, bias_prob*bias_0*(1-bias_0)], [bias_prob*bias_0*(1-bias_0), bias_prob*(1-bias_0)**2]], [[bias_prob*bias_1**2, bias_prob*bias_1*(1-bias_1)], [bias_prob*bias_1*(1-bias_1), bias_prob*(1-bias_1)**2]]])
    X = np.transpose(X, axes=range(X.ndim)[::-1]) #woops, need to reverse axis order
    med_D = [[2], [2], []]
    med_dist = dag_distro(X, med_D)
    med_kl = kl(X,med_dist)
    collider_D = [[], [], [0,1]]
    collider_dist = dag_distro(X, collider_D)
    collider_kl = kl(X, collider_dist)
    print(med_D, med_dist, med_kl, colidder_D, collider_dist, collider_kl)

rng = np.random.default_rng(42)

def testdag():
    for _ in range(100000):
        # Random shape
        n = rng.integers(2, 6)
        levels = rng.integers(2, 4)
        dims = [int(levels)] * int(n)

        # Random valid probability distribution
        p = rng.dirichlet(np.ones(np.prod(dims))).reshape(dims)

        # Random DAG
        D = random_dag(n, rng=rng)

        expected = dag_distro_old(p, D)
        actual = dag_distro(p, D)

        if not np.allclose(expected, actual, atol=1e-10):
            print(f"MISMATCH: dims={dims}, D={D}")
            print("expected:", expected)
            print("actual:  ", actual)
            break
    else:
        print("All tests passed!")

#search_franken(n_trials=None, rng=100)
#search_franken(n_trials=None, n=4, levels=3, rng=100)
