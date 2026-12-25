"""First hyperfine excitation of neutral 165Ho in an axial magnetic field.

Run with Python 3, NumPy and SciPy:
    python3 holmium.py
This prints checks, finds the crossing and reports data for the plots.
All frequencies are E/h in GHz. Magnetic fields are in tesla.

Model and inputs
----------------
Keep only the ground electronic term 4I°(15/2). Include magnetic dipole and
electric quadrupole hyperfine terms, plus electronic and nuclear Zeeman terms.
No fine-structure mixing, higher hyperfine multipoles, collisions, trap light
or line broadening enter the plot. Numbers are estimates for this model.
* R. M. Heinke, Mainz dissertation (2019), Table 6.4, literature
  values for A and B_Q for stable 165Ho, from
  W. Dankwort et al., Z. Phys. 267 (1974), 229 and 239.
* W. Dankwort and J. Ferch, Z. Phys. 267 (1974), 239, effective g factors.
* C. Yip, Wisconsin dissertation (2021), ch. 3, for the optical trap context.
The observed trapping data are not used to fit this calculation.

The accompanying TeX gives the general proof. This script checks the Ho
instance independently in two bases. The separate script certificate.py uses
exact arithmetic for the enclosures. The formula for the tensor light
shift uses kappa [3(J.e)^2-J(J+1)]/[J(2J-1)], in GHz. Its avoided
crossing coefficient refers to the minimum after retuning the field.
"""
import numpy as np
from scipy.constants import h, hbar, physical_constants, mu_0, k, atomic_mass
from scipy.optimize import brentq

I, J = 3.5, 7.5
A, Q = 0.800583173, -1.66807870
g = 1.1951429
r = 0.0006423
mu = 13.996244917
JJ, II = J*(J+1), I*(I+1)
sectors = range(-11, 12)


def hyperfine(x):
    return A*x + Q*(3*x*x + 1.5*x - JJ*II)/(2*I*(2*I-1)*J*(2*J-1))


def coupled(M):
    """Return zero-field frequencies and J_z in the |F,M> basis."""
    F = np.arange(max(4, abs(M)), 12, dtype=float)
    u = F*(F+1)
    e = hyperfine((u-JJ-II)/2)
    f = F[1:]
    z = np.diag(M*(u+JJ-II)/(2*u))
    v = -np.sqrt(((I+J+1)**2-f*f)*(f*f-(J-I)**2)*(f*f-M*M)
                 / (4*f*f*(4*f*f-1)))
    return e, z + np.diag(v, 1) + np.diag(v, -1)


blocks = {M: coupled(M) for M in sectors}


def levels(M, field):
    e, z = blocks[M]
    return np.linalg.eigvalsh(np.diag(e)+field*mu*(g+r)*z)-field*mu*r*M


def product(M, field):
    """Independent uncoupled-basis check and magnetic matrix elements."""
    j = np.arange(max(-J, M-I), min(J, M+I)+1)
    i = M-j
    v = np.sqrt((JJ-j[:-1]*(j[:-1]+1))*(II-i[:-1]*(i[:-1]-1)))/2
    x = np.diag(i*j)+np.diag(v, 1)+np.diag(v, -1)
    H = A*x + Q*(3*x@x+1.5*x-JJ*II*np.eye(len(j)))/(2*I*(2*I-1)*J*(2*J-1))
    w, U = np.linalg.eigh(H+field*mu*np.diag(g*j-r*i))
    return w, U[:, 0], j


def gaps(field):
    e0 = levels(-4, field)[0]
    return np.array([levels(M, field)[0]-e0 for M in (-3, -5)])


def checks():
    e0 = blocks[-4][0]
    assert sum(len(e) for e, _ in blocks.values()) == 128
    assert min(np.diff(e0)) > 4.30
    eta = r/(g+r)
    D = blocks[-4][1][1:, 1:] - blocks[-5][1] - eta*np.eye(7)
    margins = 2*np.diag(D)-np.abs(D).sum(axis=1)
    e, z = blocks[-5]
    chord = np.linalg.eigvalsh(np.diag(e[:2]-e[0])+z[:2, :2])[0]
    assert min(margins) > .45 and chord < -6.67 and 2*eta < .17
    print('Dominance margins:', margins, '\nChord upper bound:', chord)
    print('Zero-field adjacent splittings (GHz):', np.diff(e0))
    for B in np.geomspace(1e-6, 10, 161):
        minima, spectrum = [], []
        for M in sectors:
            w = levels(M, B)
            assert np.max(np.abs(w-product(M, B)[0])) < 2e-10
            minima.append(w[0])
            spectrum.extend((x, M) for x in w)
        d = np.diff(minima)
        assert np.all(d[:7] < -B*mu*r) and np.all(d[7:] > B*mu*g)
        lo, hi = sorted(spectrum)[:2]
        assert lo[1] == -4 and hi[1] in (-3, -5)
    print('All 128 levels agree in both bases at 161 fields.')
    B = brentq(lambda x: np.subtract(*gaps(x)), .20, .25, xtol=1e-14)
    print('B (T), gap (GHz):', B, gaps(B)[0])
    data = {M: product(M, B) for M in (-5, -4, -3)}
    def raising(M):
        j = data[M][2]
        return (data[M+1][2][:, None] == j+1)*np.sqrt(JJ-j*(j+1))
    for M in (-5, -4):
        j = data[M][2]
        i = M-j
        Iplus = (data[M+1][2][:, None] == j)*np.sqrt(II-i*(i+1))
        moment = data[M+1][1] @ (g*raising(M)-r*Iplus) @ data[M][1]
        print('Magnetic ladder amplitude between', M, 'and', M+1, ':', abs(moment))
        assert abs(moment) > 0.01
    c = abs(data[-3][1] @ raising(-4) @ raising(-5) @ data[-5][1])
    print('Tensor splitting coefficient:', 3*c/(2*J*(2*J-1)))
    tilt_check(B, 3*c/(2*J*(2*J-1)))
    response(B, 3*c/(2*J*(2*J-1)))
    comparisons(B)
    return B


def tilt_check(B, coefficient):
    """Check the linear splitting by direct 128-state diagonalization.

    The modulation kappa is a model parameter in GHz, not an estimate of
    the operating intensity of an experimental trap. Minimize over field
    locally so that the diagonal shift does not enter the splitting.
    """
    from scipy.optimize import minimize_scalar

    def spin(s):
        m = np.arange(-s, s+1)
        plus = np.diag(np.sqrt((s-m[:-1])*(s+m[:-1]+1)), -1)
        return np.diag(m), plus

    iz, ip = spin(I)
    jz, jp = spin(J)
    unit = np.eye(128)
    X = np.kron(iz, jz) + (np.kron(ip, jp.T) + np.kron(ip.T, jp))/2
    D = A*X+Q*(3*X@X+1.5*X-JJ*II*unit)/(2*I*(2*I-1)*J*(2*J-1))
    Z = mu*(g*np.kron(np.eye(8), jz) - r*np.kron(iz, np.eye(16)))
    w = np.linalg.eigvalsh(D+B*Z)
    assert abs(w[2]-w[1]) < 1e-10 and w[3]-w[2] > .1
    for theta in (np.pi/2, np.pi/4, 0.):
        along = np.cos(theta)*jz+np.sin(theta)*(jp+jp.T)/2
        V = np.kron(np.eye(8), (3*along@along-JJ*np.eye(16))/(J*(2*J-1)))
        kappa = .0001
        def split(u):
            eig = np.linalg.eigvalsh(D + (B+kappa*u)*Z + kappa*V)
            return (eig[2]-eig[1])/kappa
        fit = minimize_scalar(split, bounds=(-.2, .2), method='bounded',
                              options={'xatol': 1e-9})
        predicted = coefficient*np.sin(theta)**2
        print(f'Tilt {np.degrees(theta):.0f} deg, splitting / |kappa|: '
              f'{fit.fun:.7f} (linear theory {predicted:.7f})')
        assert fit.success and abs(fit.fun-predicted) < 1e-4


def response(B, coefficient):
    factor = (mu_0*164.93033*atomic_mass*physical_constants['Bohr magneton'][0]**2/
              (12*np.pi*hbar**2*physical_constants['Bohr radius'][0]))
    def m(M, x):
        _, u, j = product(M, x)
        return -np.dot(u**2, g*j-r*(M-j))
    def transition_share(x):
        # Coupled basis amplitudes follow from [H,F_+].
        def eig(M):
            e, z = blocks[M]
            a, V = np.linalg.eigh(np.diag(e)+x*mu*(g+r)*z)
            return a-x*mu*r*M, V
        w, U = eig(-4)
        weight = []
        for M in (-3, -5):
            F = np.arange(max(4, abs(M)), 12)
            c = np.sqrt(F*(F+1)-4*abs(M))
            a, V = eig(M)
            mel = V.T @ (U[-len(c):, 0]*c)
            weight.append((a-w[0])*mel**2/(mu*x)**2)
        total = sum(v.sum() for v in weight)
        assert np.isclose(total, 2*m(-4,x)/(mu*x), rtol=2e-8)
        return [v[0]/total for v in weight]
    for x in [0., .001, .01, .05, .1, .2, B, .3, .4, .5, 1., 5.]:
        mom = m(-4, x)
        print('%9.6f T, moment %.6f, dipolar length %.5f, gaps %.6f %.6f' %
              (x, mom, factor*mom*mom, *gaps(x)), transition_share(x) if x else '')
    lim = g*J+r*I
    print('Strong-field limit:', lim, factor*lim**2)
    diff = m(-5, B) - m(-3, B)
    print('Slope (Bohr units), GHz/T:', diff, diff*mu)
    print('Toy trap gap (Hz), field scale (mG):')
    gap = coefficient*3.5/187*k*1.e-4/h
    print(gap, gap/(diff*mu*1e9)*1e7)
    D2 = 0.
    for M in [-3,-5]:
        w,u,j = product(M, B)
        print('Axial tensor expectation, next gap:', M,
              np.dot(u**2,(3*j*j-JJ))/(J*(2*J-1)), w[1]-w[0])
        D2 += (1 if M == -3 else -1)*np.dot(u**2,(3*j*j-JJ))/(J*(2*J-1))
    print('D2, leading splitting-to-displacement ratio:', D2, 2*coefficient/(3*abs(D2)))
    energies = sorted((x, M) for M in sectors for x in levels(M, B))
    print('Four lowest levels at the crossing:', energies[:4])
    print('Field     gap right  gap left  moment    dipolar length')
    for x in np.linspace(0, .4, 21):
        mom = m(-4,x)
        print('%.3f %.5f %.5f %.5f %.5f' % (x,*gaps(x),mom, factor*mom**2))


def comparisons(B):
    """Bilinear comparison, seven sensitivities, and the 100 nm example."""
    def bilinear_low(M, x):
        _, z = blocks[M]
        F = np.arange(max(4, abs(M)), 12)
        e = A*(F*(F+1)-JJ-II)/2
        return np.linalg.eigvalsh(np.diag(e)+x*mu*(g+r)*z)[0]-x*mu*r*M

    u = brentq(lambda x: bilinear_low(-3, x)-bilinear_low(-5, x), 0., .4)
    assert 4 < u*mu*(g-r)/A < 5
    print('Q=0 field (T) and gap (GHz):', u, bilinear_low(-3, u)-bilinear_low(-4, u))

    def branch(M):
        e, z = blocks[M]
        _, U = np.linalg.eigh(np.diag(e)+B*mu*(g+r)*z)
        v = U[:, 0]
        m = -(g+r)*(v @ z @ v)+r*M
        return m, np.pad(v**2, (8-len(v), 0))

    mL, pL = branch(-5)
    mR, pR = branch(-3)
    s = (mL-mR)*mu
    grad = np.cumsum((pL-pR)[:0:-1])[::-1]/s
    parts = grad*np.diff(blocks[-4][0])/B
    assert min(grad) > 0 and abs(sum(parts)-1) < 1e-12
    print('Gradient (T/GHz):', grad)
    print('Fractional contributions:', parts)

    mom = branch(-4)[0]
    lam = mu_0*physical_constants['Bohr magneton'][0]**2/(4*np.pi*h*(100e-9)**3)
    w = 4*lam*(g*J+r*I)**2
    nu = min(gaps(B))*1.e9
    print('100 nm: lambda, lambda*m^2 (Hz), w/nu, error bound (Hz):',
          lam, lam*mom**2, w/nu, w*w/(nu-2*w))


if __name__ == '__main__':
    checks()
