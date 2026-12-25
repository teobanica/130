"""Claude's central-sector example. Verify three rows by rational inertia.

Run python3 central.py for the theorem. With --plot-data the optional
floating point calculation prints the data for Figure 1 (NumPy and SciPy).
"""
from fractions import Fraction as Q
import sys

d, J, K = Q(1, 2), Q(161, 2), Q(321, 2)
F = [d+j for j in range(161)]
e = [Q(0)]+[69+Q(k, 1000) for k in range(11)]+[Q(10**6+1000*k) for k in range(149)]
assert len(e) == len(F) and all(a < b for a, b in zip(e, e[1:]))
projections = [1-d, -d, -1-d]  # R,C,L


def entries(M):
    first = int(abs(M)-d)
    for k in range(first, len(F)):
        f = F[k]
        z = M*(1+d*(K+1)/(f*(f+1)))/2
        q = (0 if k == first else
             ((K+1)**2-f*f)*(f*f-d*d)*(f*f-M*M)/(4*f*f*(4*f*f-1)))
        yield f, e[k], z, q


def negatives(M, t, x):
    pivot, neg = Q(1), []
    for f, energy, z, q in entries(M):
        pivot = energy+t*z-x-t*t*q/pivot
        assert (abs(pivot) > 5 if f <= Q(23, 2) else pivot > 990000)
        if pivot < 0:
            neg.append(f)
    return neg


def plot_data():
    import numpy as np
    from scipy.linalg import eigh_tridiagonal
    from scipy.optimize import brentq
    blocks = [np.array(list(entries(m)), dtype=float).T for m in projections]

    def levels(t):
        result = []
        for i, (_, energy, z, q) in enumerate(blocks):
            index = int(i == 1)
            w = eigh_tridiagonal(energy+t*z, -t*np.sqrt(q[1:]),
                                 select='i', select_range=(index, index),
                                 eigvals_only=True)
            result.append(w[0])
        return np.array(result)

    def diff(t):
        v = levels(t)
        return v-v[2]

    print('Three levels at t=1:', levels(1.))
    print('Numerical R,C and C,L crossings:',
          brentq(lambda t: diff(t)[0]-diff(t)[1], .9, 1.),
          brentq(lambda t: diff(t)[1], 1., 1.45))
    for k in range(900, 1451, 25):
        t = k/1000
        print(f'{t:.3f} {diff(t)[0]:.5f} {diff(t)[1]:.5f}')


if __name__ == '__main__':
    last = Q(23, 2)
    for t, x, expected in [(Q(9, 10), Q(-2), [[last], [d], []]),
                           (Q(1), Q(-9), [[], [d, last], []]),
                           (Q(3, 2), Q(-239, 5), [[], [3*d], [last]])]:
        got = [negatives(m, t, x) for m in projections]
        assert got == expected
        print(f't={t} x={x}  R,C,L negative pivots:', [[str(f) for f in row] for row in got])
    if '--plot-data' in sys.argv:
        plot_data()
