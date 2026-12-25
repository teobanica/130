"""Supplementary calculations for Sections 6 and 8.

Run python3 physics.py, with NumPy and SciPy installed. Frequencies are
in GHz. The fitted hyperfine energies use discrete orthogonal polynomials.
The magnetic interaction calculation uses the direct 128-state product basis.
"""
import numpy as np
from scipy.optimize import brentq
import holmium as ho


def multiplets(I, J, A, B, C=0., D=0.):
    """Trace-orthogonal scalar multipoles normalized on the stretched state."""
    f = np.arange(J-I, I+J+1)
    x = (f*(f+1)-I*(I+1)-J*(J+1))/2
    weight = 2*f+1
    polynomials = [np.ones_like(x)]
    for k in range(1, 5):
        y = x*polynomials[-1]
        for p in polynomials:
            y -= ((p*weight)@y/((p*weight)@p))*p
        polynomials.append(y/y[-1])
    return np.array([I*J*A, B/4, C, D])@np.array(polynomials[1:])


def compare(I, J, e, g, r, upper=0.4):
    assert np.all(np.diff(e) > 0)
    d, K = J-I, I+J

    def eig(M, B):
        f = np.arange(max(d, abs(M)), K+1)
        z = M*(1+d*(K+1)/(f*(f+1)))/2
        h = f[1:]
        off = -np.sqrt(((K+1)**2-h**2)*(h**2-d**2)*(h**2-M**2) /
                       (4*h**2*(4*h**2-1)))
        Z = np.diag(z)+np.diag(off, 1)+np.diag(off, -1)
        E, U = np.linalg.eigh(np.diag(e[-len(f):])+ho.mu*B*(g+r)*Z)
        return E[0]-ho.mu*B*M*r, np.pad(U[:, 0]**2, (len(e)-len(f), 0))

    def difference(B):
        return eig(1-d,B)[0]-eig(-1-d,B)[0]
    B = brentq(difference, 0., upper, xtol=2.e-15)
    nu = eig(1-d, B)[0]-eig(-d, B)[0]
    right, left = eig(1-d, B)[1], eig(-1-d, B)[1]
    return np.array([B, nu]), np.cumsum(right[:0:-1])/np.cumsum(left[:0:-1])


def fits():
    e0 = multiplets(ho.I, ho.J, ho.A, ho.Q)
    assert np.allclose(e0, ho.blocks[-4][0])
    base = compare(ho.I, ho.J, e0, ho.g, ho.r)[0]
    eta = ho.r/(ho.g+ho.r)
    phi_l = np.linalg.eigh(ho.blocks[-5][1])[1][:,0]
    lower = (e0[1]-e0[0])/((2.4-2*eta)*ho.mu*(ho.g+ho.r))
    upper = np.dot(phi_l**2,e0[1:]-e0[0])/(ho.mu*(ho.g-ho.r))
    assert lower < base[0] < upper
    print('Trial field interval (T):',lower,upper)
    ep = multiplets(ho.I, ho.J, .800583645, -1.66800527, -1.504e-6, -.137e-6)
    print("B (T), nu (GHz) in reference model:", *base)
    for name,e,g,r in [('effective fit',ep,ho.g,ho.r),
                       ('g + 25e-7',e0,ho.g+25e-7,ho.r),
                       ('r + 42e-7',e0,ho.g,ho.r+42e-7)]:
        result = compare(ho.I,ho.J,e,g,r)[0]
        print(name, *result, 'shifts (microtesla, kHz)', *(1e6*(result-base)))
    dy = multiplets(2.5, 8., .162754272, 1.1528635)
    print("Dy-163 intervals:", np.diff(dy))
    print("Dy-163 B (T), nu (GHz):", *compare(2.5,8.,dy,1.2415867,.000147)[0])
    for n in [10,100,1000]:
        en = np.r_[0., 1.+n*np.arange(7)]
        shifted,ratios = compare(ho.I,ho.J,en,ho.g,0.)
        print("N =",n,"t* =",shifted[0]*ho.mu*ho.g,"right/left tails:",ratios[::-1])
    assert np.all(ratios[:4] > 1) and np.all(ratios[4:] < 1)
    return base[0]


def pair(B):
    """C2 at cos^2(chi)=1/3 without constructing a two-atom matrix."""
    def matrices(s):
        m = np.arange(-s,s+1)
        p = np.diag(np.sqrt((s-m[:-1])*(s+m[:-1]+1)), -1)
        return np.array([(p+p.T)/2,(p-p.T)/(2j),np.diag(m)])
    j = np.kron(np.eye(8),matrices(ho.J))
    i = np.kron(matrices(ho.I),np.eye(16))
    X = sum(jk@ik for jk,ik in zip(j,i))
    G = ho.g*j-ho.r*i
    D = ho.A*X+ho.Q*(3*X@X+1.5*X-ho.II*ho.JJ*np.eye(128))/(
        2*ho.I*(2*ho.I-1)*ho.J*(2*ho.J-1))
    b = ho.mu*B
    w, U = np.linalg.eigh((D+b*G[2]).real)
    nu = w-w[0]
    V = np.array([U.T@g@U[:,0] for g in G])
    m = -V[2,0].real
    n = np.sqrt([2/3,0.,1/3])
    amp = V.T@(np.eye(3)-3*np.outer(n,n))@V
    assert abs(amp[0,0]) < 1.e-11
    single = 2*np.sum(abs(amp[0,1:])**2/nu[1:])
    double = np.sum(abs(amp[1:,1:])**2/(nu[1:,None]+nu[None,1:]))
    assert np.isclose(single,2*m**3/b,rtol=1.e-12)
    print("Single, double (1/GHz), fraction:",single,double,double/(single+double))


if __name__ == '__main__':
    pair(fits())
