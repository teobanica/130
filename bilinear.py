"""Check the differential representation of Section 4 with symbolic t and eta.

Run with Python 3 and SymPy. The tests below check every column in the
specified examples. The proof for all spins is algebraic in the paper.
"""
import sympy as sp

x, t, eta = sp.symbols("x t eta")
p = x*(1-x)
gamma = 1-2*eta


def check(N, L):
    """N = twice I, L = twice J. Assume 0 < N <= L."""
    d = sp.Rational(L-N, 2)
    K = sp.Rational(L+N, 2)
    V = -N-t+2*(K+1)*t*x+t*t*p
    # displacement from the central projection, m, l, a, c, extra potential
    cases = [(0, N, L, 0, 2*d, 0),
             (-1, N-1, L, 1, 2*d+1, 2*d+2-gamma*t)]
    if L > N:
        cases.append((1, N, L-1, 1, 2*d-1, gamma*t))
    for offset, m, ell, a, c, shift in cases:
        def poly(k):
            # The common exponential exp(-tx) is stripped from each column.
            if not 0 <= k <= m:
                return 0
            scale = sp.binomial(m, k)*sp.binomial(ell, k)/(k+1)**a
            return (-1)**k*x**k*(1-x)**(m-k)*sp.sqrt(scale)

        for k in range(m+1):
            j = k+(offset == 1)
            i = k+(offset == -1)
            y = poly(k)
            dy = sp.diff(y, x)-t*y
            ddy = sp.diff(dy, x)-t*dy
            image = -p*ddy-(a+1-(a+c+2)*x)*dy+(V+shift)*y
            target = (poly(k-1)*sp.sqrt(j*i*(L-j+1)*(N-i+1))
                      + poly(k+1)*sp.sqrt((j+1)*(i+1)*(L-j)*(N-i))
                      + y*(j*N+i*L-2*i*j+2*t*(j-eta*(j-i))))
            assert sp.expand(image-target) == 0, (offset, N, L, k)
    print(f"2I={N}, 2J={L}: all columns agree.")


if __name__ == "__main__":
    for N, L in [(1, 1), (2, 3), (3, 6), (4, 7), (1, 3), (5, 5), (7, 15)]:
        check(N, L)
