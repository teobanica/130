"""Exact certificate for the axial 165Ho crossing. Run python3 certificate.py.

Only rational arithmetic is used. Frequencies are in GHz and fields in T.
The decimal model inputs are fixed, so these are mathematical enclosures,
not experimental uncertainties. See holmium.py for the input references.
"""
from fractions import Fraction as Q
from math import comb, isqrt

I, J = Q(7, 2), Q(15, 2)
A, C, g, r, mu = map(Q, ('0.800583173', '-1.66807870', '1.1951429',
                       '0.0006423', '13.996244917'))
L = Q('0.2254574960025628713892')
U = L + Q('1e-22')
rho, tol = Q('1e-18'), Q('1e-16')
q0, q1 = Q('-51.44434866515334636903'), Q('-46.34365323635406511147')


def check(ok):
    if not ok:
        raise ArithmeticError('certificate failed')


def show(name, a, b, places=14):
    """Decimal enclosure rounded outwards at both ends."""
    d = 10**places
    def fmt(x):
        return f'{x//d}.{x%d:0{places}d}'
    check(0 <= a <= b)
    print(f'{name}: [{fmt(a*d//1)}, {fmt(-(-b*d//1))}]')


# A monomial product basis indexed by m = m_J, with m_I = M-m.
# Its squared norms make J_+ and J_- (and I_+ and I_-) adjoints.
ms, weights = {}, {}
for M in (-4, -3, -5):
    ms[M] = [j-J for j in range(16) if abs(M-(j-J)) <= I]
    weights[M] = [Q(1, comb(15, int(J+m))*comb(7, int(I+M-m))) for m in ms[M]]


def dot(M, v, w):
    return sum(a*x*y for a, x, y in zip(weights[M], v, w))


def matrix(M, B):
    """Rational matrix of the hyperfine operator plus the Zeeman term."""
    j = ms[M]
    n = len(j)
    X = [[Q(0)]*n for _ in j]
    for k, m in enumerate(j):
        i = M-m
        X[k][k] = i*m
        if k:
            X[k-1][k] = (J+m)*(I-i)/2
        if k+1 < n:
            X[k+1][k] = (J-m)*(I+i)/2
    H = []
    for k, m in enumerate(j):
        row = []
        for l, x in enumerate(X[k]):
            x2 = sum(t*y[l] for t, y in zip(X[k], X))
            h = A*x+C*(3*x2+3*x/2-(k == l)*J*(J+1)*I*(I+1))/(2*I*(2*I-1)*J*(2*J-1))
            row.append(h+(k == l)*mu*B*(g*m-r*(M-m)))
        H.append(row)
    w = weights[M]
    check(all(w[k]*H[k][l] == w[l]*H[l][k] for k in range(n) for l in range(n)))
    return H


def eliminate(H, shift):
    """Check that the compression deleting coordinate 0 exceeds shift.

    Positive pivots are tested from the last row to row 1. The matrix is
    diagonally similar to a symmetric one with the same pivots. Also solve
    (H-shift)v = 0 in precisely these rows, with first coordinate fixed.
    """
    t = [row[:] for row in H]
    for k in range(len(t)-1, 0, -1):
        t[k][k] -= shift
        check(t[k][k] > 0)
        for i in range(1, k):
            ratio = t[i][k]/t[k][k]
            for l in range(k):
                t[i][l] -= ratio*t[k][l]
    v = [Q(1)]
    for k in range(1, len(t)):
        v.append(-sum(a*b for a, b in zip(t[k], v))/t[k][k])
    return v


vectors, norms, roots, moments = {}, {}, {}, {}
for M, q in [(-4, q0), (-3, q1), (-5, q1)]:
    v = vectors[M] = eliminate(matrix(M, (L+U)/2), q)
    n = norms[M] = dot(M, v, v)
    moments[M] = dot(M, v, [(r*(M-m)-g*m)*x for m, x in zip(ms[M], v)])/n
    for B in (L, U):
        H = matrix(M, B)
        eliminate(H, q+2)
        Hv = [sum(a*b for a, b in zip(row, v)) for row in H]
        R = roots[M, B] = dot(M, v, Hv)/n
        err = [a-R*b for a, b in zip(Hv, v)]
        check(abs(R-q) < tol and dot(M, err, err) <= n*rho**2)

# Interlacing gives second eigenvalue > q+2, and the separation from R
# exceeds 1. The compression bound, Rayleigh bound and residual bound hold
# throughout [L,U] by affinity and convexity. Temple gives R-rho^2 <= E <= R.
# Hence the following two comparisons certify opposite endpoint signs.
check(roots[-3, L] < roots[-5, L]-rho**2)
check(roots[-5, U] < roots[-3, U]-rho**2)
show('B* (T)', L, U, 22)
lo, hi = q1-q0-3*tol, q1-q0+3*tol
show('Gap (GHz)', lo, hi)
# The norm off the lowest eigenspace is at most rho, so, after phase
# adjustment, unit vectors differ by at most 2*rho. Here ||gJ_z-rI_z|| < 10.
mlo, mhi = moments[-4]-40*rho, moments[-4]+40*rho
show('Ground moment (Bohr units)', mlo, mhi)
slope = moments[-5]-moments[-3]
show('Slope difference (Bohr units)', slope-80*rho, slope+80*rho)


def squared(M, N, offset, action, bound):
    """Squared matrix element from M to N. Entries of action are
    the monomial coefficients mapping m to m+offset. The matrix element
    changes by <=4*rho*bound, hence its square by <=8*rho*bound^2.
    """
    v = dict(zip(ms[M], vectors[M]))
    trial = [v.get(m-offset, 0)*action(m-offset) for m in ms[N]]
    a = dot(N, vectors[N], trial)**2/(norms[M]*norms[N])
    return a, 8*rho*bound**2


# J_+^2 has norm at most 8^2. The tensor splitting coefficient is
# 3 |<u_-3,J_+^2 u_-5>| / (2 J (2 J-1)).
a, e = squared(-5, -3, 2, lambda m: (J-m)*(J-m-1), 64)
c = (3/(2*J*(2*J-1)))**2
show('Tensor coefficient squared', (a-e)*c, (a+e)*c)
d = 10**15
show('Tensor coefficient', Q(isqrt((a-e)*c*d*d//1), d),
     Q(1+isqrt((a+e)*c*d*d//1), d))

# Magnetic ladder gJ_+ - rI_+, or its adjoint. Since the contribution
# from I changes m_I alone, add it BEFORE taking the squared amplitude.
# Divide |magnetic amplitude|^2 / gap by the full sum 2*m/(mu*B).
sl = sh = 0
for sign in (1, -1):
    N = -4+sign
    v = dict(zip(ms[-4], vectors[-4]))
    w = [g*(J-sign*(m-sign))*v.get(m-sign, 0)
         - r*(I-sign*(-4-m))*v.get(m, 0) for m in ms[N]]
    a = dot(N, vectors[N], w)**2/(norms[-4]*norms[N])
    e = 8*rho*10**2  # g*8+r*4 < 10
    low, high = (a-e)*mu*L/(2*mhi*hi), (a+e)*mu*U/(2*mlo*lo)
    show(f'M={N} share', low, high)
    sl += low
    sh += high
show('Combined share', sl, sh)
check(sl > Q('0.9996') and sh < 1)

# Partial derivatives with respect to the seven independent splittings.
# Project with a product polynomial in X=I.J (rational on this basis).
def projection(M, F):
    j = ms[M]
    X = [[Q(0)]*len(j) for _ in j]
    for k, m in enumerate(j):
        i = M-m
        X[k][k] = i*m
        if k:
            X[k-1][k] = (J+m)*(I-i)/2
        if k+1 < len(j):
            X[k+1][k] = (J-m)*(I+i)/2
    xi = [(f*(f+1)-J*(J+1)-I*(I+1))/2 for f in range(4, 12)]
    v = vectors[M]
    for k, y in enumerate(xi):
        if k != F-4:
            v = [(sum(a*b for a, b in zip(row, v))-y*z)/(xi[F-4]-y)
                 for row, z in zip(X, v)]
    return dot(M, v, v)/norms[M]


prob = {M: [projection(M, f) for f in range(4, 12)] for M in (-3, -5)}
check(all(sum(p) == 1 for p in prob.values()))
for k in range(7):
    diff = sum(prob[-5][k+1:])-sum(prob[-3][k+1:])
    a = (diff-8*rho)/((slope+80*rho)*mu)
    b = (diff+8*rho)/((slope-80*rho)*mu)
    check(a > 0)
    show(f'd B* / d interval {4+k} (T/GHz)', a, b, 19)
