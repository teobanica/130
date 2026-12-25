"""Finite rational proof of the scaled neighbor comparison for holmium.

Run python3 ho_ratio.py. No external dependencies. Every comparison uses
exact fractions, including at the boundary of the ordered cube.
"""
from fractions import Fraction as Q
from functools import lru_cache

ZERO, ONE, HALF = Q(0), Q(1), Q(1, 2)
F = range(6, 12)


class Block:
    """The sector M with E4 = E5 = 0 and field coefficient t = 1."""

    def __init__(self, M):
        self.M = M
        self.z = {i: M*(HALF+Q(24, i*(i+1))) for i in range(4, 12)}
        self.b = {i: Q((144-i*i)*(i*i-16)*(i*i-M*M), 4*i*i*(4*i*i-1))
                  for i in range(5, 13)}
        self.bottom = Q(-15, 2) if M == -5 else Q(-13, 2)
        # A trial space with F <= 5 gives the upper bounds.
        self.top = Q(-13, 2) if M == -5 else Q(-59, 10)
        self.free = {12: ZERO}
        for i in reversed(F):
            self.free[i] = 1/(self.z[i]-self.bottom-self.b[i+1]*self.free[i+1])

    @lru_cache(None)
    def energy(self, x):
        """Enclose the lowest eigenvalue by testing positive definiteness."""
        low, high = self.bottom, self.top
        for _ in range(10):
            t = (high+low)/2
            # At x_i=1 the row is absent and the reciprocal pivot is zero.
            r = ZERO
            for i in reversed(F):
                h = 1-x[i-6]
                p = x[i-6]+h*(self.z[i]-t-self.b[i+1]*r)
                if p <= 0:
                    break
                r = h/p
            else:
                p = self.z[5]-t-self.b[6]*r
                if self.M == -3:
                    p -= self.b[5]/(self.z[4]-t)
            if p > 0:
                low = t
            else:
                high = t
        return low, high

    def coefficients(self, lo, hi):
        """Bound u(i)^2/(1-x_i)^2 from below for L, from above for R."""
        left = self.M == -5
        a, b = self.energy(lo)[0], self.energy(hi)[1]
        rlo = rhi = ZERO
        pi, scaled = {}, {}
        for i in reversed(F):
            l, h = lo[i-6], hi[i-6]
            c = self.z[i]-b-self.b[i+1]*rhi
            d = self.z[i]-a-self.b[i+1]*rlo
            if c <= 0:
                raise ArithmeticError('reciprocal pivot bound')
            # r = (1-x)/(x+(1-x)*y), with c <= y <= d
            rlo = (1-h)/(h+(1-h)*d)
            rhi = min(self.free[i], (1-l)/(l+(1-l)*c))
            # The scaled ratio r/(1-x) is monotone in x for fixed y.
            if left:
                p = max(l+(1-l)*d, h+(1-h)*d)
            else:
                p = min(l+(1-l)*c, h+(1-h)*c)
            pi[i] = self.b[i]*rlo*rlo, self.b[i]*rhi*rhi
            scaled[i] = self.b[i]/(p*p)
        # Normalize by the squared norm relative to component 5.
        w = ONE if left else 1+self.b[5]/(self.z[4]-a)**2
        wterm = term = ONE
        result = []
        for i in F:
            result.append(term*scaled[i])
            term *= pi[i][0 if left else 1]
            wterm *= pi[i][1 if left else 0]
            w += wterm
        return [v/w for v in result]


L, R = Block(-5), Block(-3)


def check_compression():
    """Strict diagonal dominance after scaling the F=5 coordinate by 1/2.

    Each off-diagonal is the difference of two square roots. The second
    squaring is performed only after the sign of the first side is known.
    """
    bounds = [Q(k, 1000) for k in (375, 243, 166, 115, 77, 46)]
    sums = [ZERO]*7
    for i, limit in zip(range(6, 12), bounds):
        a = Q((144-i*i)*(i*i-16)**2, 4*i*i*(4*i*i-1))
        b = L.b[i]
        z = a+b-limit**2
        if not (a > b and (z < 0 or z*z < 4*a*b)):
            raise ArithmeticError('off-diagonal upper bound')
        weight = limit/2 if i == 6 else limit
        sums[i-6] += weight
        sums[i-5] += weight
    for i, total in enumerate(sums, 5):
        diag = Q(24, i*(i+1))*(HALF**2 if i == 5 else ONE)
        if diag <= total:
            raise ArithmeticError('diagonal dominance')

    # At zero potential the lowest right mass on F=4 is 3/10.
    p = ONE
    norm = ONE
    for i in range(5, 12):
        if i == 5:
            p *= (R.z[4]-R.bottom)**2/R.b[5]
        else:
            p *= R.b[i]*R.free[i]**2
        norm += p
    if 1/norm != Q(3, 10):
        raise ArithmeticError('free limit')
    if (R.z[4]-R.top)*(R.z[5]-R.top) >= R.b[5] or L.z[5] != L.top:
        raise ArithmeticError('trial upper bounds')
    print('Compression, sharp constant and trial bounds verified.')



def positive(lo, hi):
    u = L.coefficients(lo, hi)
    v = R.coefficients(lo, hi)
    c = [a-b for a, b in zip(u, v)]
    # On [1/2,1], x(1-x) decreases. Transfer negative terms to the
    # preceding index if both variables lie in that range.
    for j in range(5, 0, -1):
        if c[j] < 0 and lo[j-1] >= HALF:
            c[j-1] += c[j]
            c[j] = ZERO
    if min(c) >= 0:
        return True
    lower = ZERO
    for a, l, h in zip(c, lo, hi):
        p, q = l*(1-l), h*(1-h)
        if a >= 0:
            lower += a*min(p, q)
        else:
            lower += a*(Q(1, 4) if l <= HALF <= h else max(p, q))
    return lower > 0


def verify(lo=(ZERO,)*6, hi=(ONE,)*6, depth=0):
    if positive(lo, hi):
        return 1, depth
    if depth >= 50:
        raise ArithmeticError('unresolved box')
    j = max(range(6), key=lambda k: (hi[k]-lo[k])/(2**k))
    m = (lo[j]+hi[j])/2
    new_hi = tuple(min(h, m) for h in hi[:j+1])+hi[j+1:]
    new_lo = lo[:j]+tuple(max(l, m) for l in lo[j:])
    n1, d1 = verify(lo, new_hi, depth+1)
    n2, d2 = verify(new_lo, hi, depth+1)
    return n1+n2, max(d1, d2)


if __name__ == '__main__':
    check_compression()
    n, d = verify()
    if (n, d) != (2651, 39):
        raise ArithmeticError('certificate tree mismatch')
    print(f'Certified {n} terminal boxes, maximum depth {d}.')
