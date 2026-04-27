import math
import numpy as np
from numpy import floating
from typing import Any
from numpy.typing import NDArray
floatarr = NDArray[floating]

"""
The jth order divided differences are stored in a list. We will
progressively update the same list to the (j+1)th order by being
slightly clever, because we can. Let i be the index of the divided
differences of the same order.

             iter j
        - - - - - - - - - - - - ->
       | 0    0,1    0,1,2
       |
       |
i      | 1    1,2    1,2,3
       |
in     |
       | 2    2,3    2,3,4
list   |           | - -
       |           |
       | 3    3,4  |
       |     | - - |
       |     |  n_j = n - j
       | 4   |
       | - - |

where k_0, k_1, k_2, ..., k_j is the divided difference on
the points y_{k_0}, y_{k_1}, y_{k_2}, ..., y_{k_j}.

We no longer need diff[i,j-1] after computing diff[i,j].

Now, diff[i,j] = (diff[i,j-1] - diff[i+1,j])/(x_last(i,j) - x_first(i,j))
where first(i,j) gets the first point index in the divided difference and
likewise for last(i,j).

first(i,j) is just i and last(i,j) is just i+j.

To do interpolation, we need diff[0,0], diff[0,1], ... , diff[0,j_last]
So, we store those at the end of the working array.

For example, if the indices for diff[i, 0] is [(0), (1), (2), (3), (4)], then
diff[i,1] = [(0,1), (1,2), (2,3), (3,4), (0)] and
diff[i,2] = [(0,1,2), (1,2,3), (2,3,4), (1), (0)] where the divided differences
are represented by the elements in tuples.
"""


def div_diffs(xs: floatarr, ys: floatarr) -> floatarr:
    diffs: floatarr = np.array([ys[i] for i in range(len(ys))])
    for j in range(len(ys)):
        n = len(diffs) - j
        first_element = diffs[0]
        for i in range(n-1):
            diffs[i] = (diffs[i+1] - diffs[i]) / (xs[i+j+1] - xs[i])
        diffs[n-j-1] = first_element
    
    print(diffs)
    return diffs


def make_interp(xs, ys):
    coeffs = div_diffs(xs, ys)  # in backwards order

    def interp(x,
               xs: floatarr = xs, coeffs: floatarr = coeffs) -> Any:

        ith_newton_poly_at_x = 1
        out: float = 0.
        n = len(coeffs) - 1
        for i in range(len(xs)):
            coeff = coeffs[n - i]
            out += coeff * ith_newton_poly_at_x

            ith_newton_poly_at_x *= x-xs[i]
        return out

    return interp


def make_poly(coeffs: floatarr):
    def poly(x, coeffs: floatarr = coeffs):
        n: int = len(coeffs)-1
        acc = 0
        for i in range(n):
            acc += coeffs[n-i]
            acc *= x
        acc += coeffs[0]
        return acc

    return poly


def main():
    N = 3

    coeffs: NDArray[floating] = np.array(range(N), dtype='float64')
    poly = make_poly(coeffs)
    xs: NDArray[floating] = np.array(range(len(coeffs) + 1), dtype="float64")
    ys = poly(xs)

    interp = make_interp(xs, ys)
    yhats = interp(xs)

    resids = yhats - ys

    totvar = 0
    for resid in resids:
        totvar += resid**2

    round_to = 2
    rounded_xs = np.round(xs, round_to)
    rounded_ys = np.round(ys, round_to)
    rounded_yhats = np.round(yhats, round_to)
    rounded_resids = np.round(resids, round_to)

    print(f"xs: {rounded_xs}")
    print(f"ys: {rounded_ys}")
    print(f"yhats: {rounded_yhats}")
    print(f"resids: {rounded_resids}")


main()
