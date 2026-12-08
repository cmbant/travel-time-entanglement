#!/usr/bin/env python3
"""Check the relative-profile comparison for the exact Krawtchouk/Hahn Heun matrices.

Finite matrix and quadrature checks; the uniform turning-layer argument is analytic.
"""
import numpy as np
from numpy.polynomial import Polynomial as Poly
from numpy.polynomial.legendre import leggauss
from scipy.linalg import eigh_tridiagonal

z, w = leggauss(32)
z, w = (1+z)/2, w/2
calerr = {}
for family in ('Krawtchouk', 'Hahn'):
    for N in (200, 400, 800):
        h = 1/N
        t = Poly([0., 1.])
        if family == 'Krawtchouk':
            p = .35
            a2 = p*(1-p)*(t+h)*(1-t)
            bp = p*(1-t)+(1-p)*t
            energy = np.arange(N+1)*h
            target, tc0 = .07, .37
        else:
            alpha, beta = 1.5, 2.5
            B = (t+(alpha+1)*h)*(1-t)
            D = t*(1+(beta+1)*h-t)
            a2 = B*(t+h)*(1+beta*h-t)
            bp = B+D
            k = np.arange(N+1)
            energy = k*(k+alpha+beta+1)*h*h
            target, tc0 = .4, .42
        R = np.searchsorted(energy, target)
        mu = (energy[R-1]+energy[R])/2
        disc = 4*a2-(mu-bp)**2
        roots = sorted(r.real for r in disc.roots() if abs(r.imag)<1e-10 and 0<r.real<1)
        assert len(roots) == 2
        tm, tp = roots
        c, r = (tm+tp)/2, (tp-tm)/2
        kap, rem = divmod(disc, (t-tm)*(tp-t))
        assert np.max(np.abs(rem.coef)) < 1e-10
        def time(u, fun):
            return u*np.dot(w, 1/np.sqrt(kap(fun(u*z))))
        T = time(np.pi, lambda v:c-r*np.cos(v))
        def G(x):
            if x < tm:
                v = np.arccosh((c-x)/r)
                return np.cosh(np.pi*time(v, lambda s:c-r*np.cosh(s))/T)
            if x > tp:
                v = np.arccosh((x-c)/r)
                return -np.cosh(np.pi*time(v, lambda s:c+r*np.cosh(s))/T)
            u = np.arccos(np.clip((c-x)/r, -1, 1))
            return np.cos(np.pi*time(u, lambda s:c-r*np.cos(s))/T)
        grid = np.arange(N+1)*h
        lo, hi = np.ceil((tm-.04)*N)*h, np.floor((tp+.04)*N)*h
        cl = np.clip(grid, lo, hi)
        n0 = int(tc0*N)
        sl = slice(0, n0+1)
        a = np.sqrt(a2(grid[:-1]))
        b = bp(grid)-mu
        sf = np.sqrt(1-(b[n0]/(2*np.sqrt(a[n0-1]*a[n0])))**2)
        def block(Gvec):
            g = Gvec-(Gvec[n0]+Gvec[n0+1])/2
            om = 2*sf*(g[n0-1]+g[n0])*a[n0-1]
            return g[sl]/om, 2*g[sl]*b[sl]/om, (g[:n0]+g[1:n0+1])*a[:n0]/om
        Gt = np.array([G(x) for x in cl])
        ge, be, ae = block((c-grid)/r)
        gc, bc, ac = block((c-cl)/r)
        gt, bt, at = block(Gt)
        ratio = gc/gt
        assert np.max(abs(ratio-1)) <= 2*h
        assert np.max(abs(np.diff(ratio))) <= 5*h*h
        # A_cl - diag(ratio) A_T is the commutator term [H,ratio]diag(g_T)/Omega_T, of size O(h).
        d = np.diag(bc-ratio*bt)+np.diag(ac-ratio[:-1]*at, 1)+np.diag(ac-ratio[1:]*at, -1)
        assert np.linalg.norm(d, ord=np.inf) < h
        x, U = eigh_tridiagonal(bt, at)
        y, V = eigh_tridiagonal(be, ae)
        _, Pvec = eigh_tridiagonal(b+mu, a, select='i', select_range=(0,R-1))
        C = Pvec[sl]@Pvec[sl].T
        cmax = 0.
        for i in np.flatnonzero(abs(x)<2):
            j = np.argmin(abs(y-x[i]))
            err = abs(y[j]-x[i])
            assert err < 12*h*(1+abs(x[i]))
            overlap = abs(U[:, i]@V[:, j])
            assert np.sqrt(max(0, 2-2*overlap)) < 20*h*(1+abs(x[i]))*np.log(N)
            lam = V[:, j]@C@V[:, j]
            assert np.linalg.norm(C@V[:,j]-lam*V[:,j]) < 1e-9
            cmax = max(cmax, abs(lam-1/(1+np.exp(2*np.pi*y[j]))))
        assert cmax < h
        calerr[family, N] = cmax
        # Converse nearest matching in the interior.
        for j in np.flatnonzero(abs(y)<1.9):
            i = np.argmin(abs(x-y[j]))
            assert np.argmin(abs(y-x[i])) == j
        print(f'PASS: {family}, N={N}: profile, commutator identity, central eigenvalues/modes, calibration error {cmax:.2e} < 1/N')
for family in ('Krawtchouk', 'Hahn'):
    assert calerr[family, 200] >= 3*calerr[family, 800], family
    print(f'PASS: {family}: calibration error decays, ratio N=200/N=800 = {calerr[family, 200]/calerr[family, 800]:.2f} >= 3')
print('All exact-Heun comparison regressions passed.')
