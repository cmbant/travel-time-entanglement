#!/usr/bin/env python3
"""Numerical evidence for conj:tbe-symres and conj:tbe-layer (notes/trap_balls_entropy.tex; cited there as V22 [A]--[D]): the Airy layer of a ball.

The edge channels alpha_l = R + s R^(1/3) of a ball are governed by the Airy kernel K_u on L^2(u, oo), u = gamma(xi) s,
gamma(xi) = 2^(1/3) ((1 - xi^2)/|1 - 2 xi^2|)^(2/3): C_l (xi^2 < 1/2, cut at the inner turning point) or 1 - C_l (xi^2 > 1/2, outer turning point).
 [A] channels against the Airy kernel: Tr f(C_l) for f = p_2 - t at channels with |u| <= 5 (d = 3, nmax = 400) against sign(1 - 2xi^2) Tr f(K_u) at the WKB Airy argument;
     negative control: without the sign (particle-hole) flip.
 [B] the universal integrals I_f = int Tr f(K_u) du for f = p_2 - t and k_3 = t(1-t)(1-2t) (odd weights), by quadrature on u in [-U, 8] with U at the zeros of cos(2 pi N(u)),
     N(u) = 2(-u)^(3/2)/(3 pi), and a fit I + b U^(-1/2) (the non-oscillatory tail c (-u)^(-3/2)); two fit forms are printed and their spread is the stated precision.
 [C] the regularised even integrals I_h^reg = int [Tr h(K_u) - 1_{u<0}(A_h log(8 (-u)^(3/2)) + E_h)] du for h = t(1-t) (consistent with 0) and the entropy H_1 (nonzero).
 [D] whole balls (d = 3, xi^2 = 0.3, nmax = 100, 200, 400): Tr(p_2 - t)(C_A)/R^(4/3) approaches 2 sign gamma^(-1) I_{p_2} like a + b R^(-1/3).
Exits nonzero if a check fails."""
import sys
import math
import numpy as np
import mpmath as mp
from numpy.polynomial.legendre import leggauss
from scipy.special import airy, gammaln

FAIL = []
EG = 0.5772156649015329


def check(ok, msg):
    print(('PASS ' if ok else 'FAIL ') + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def airy_spec(u):
    """Eigenvalues of the Airy kernel on L^2(u, oo) (Nystrom, Gauss-Legendre on (u, u + L))."""
    a, b = u, (u + max(14.0, -u + 14.0)) if u < 0 else u + 14.0
    m = int(60 + 12 * max(1.0, -u))
    x, w = leggauss(m)
    x = 0.5 * (b - a) * x + 0.5 * (b + a)
    w = 0.5 * (b - a) * w
    Ai, Aip, _, _ = airy(x)
    X, Y = np.meshgrid(x, x, indexing='ij')
    with np.errstate(all='ignore'):
        K = (np.outer(Ai, Aip) - np.outer(Aip, Ai)) / (X - Y)
    K[np.diag_indices(m)] = Aip ** 2 - x * Ai ** 2
    sw = np.sqrt(w)
    return np.clip(np.linalg.eigvalsh(sw[:, None] * K * sw[None, :]), 0, 1)


def p2(t):
    return t * t / (t * t + (1 - t) ** 2) - t


def k3(t):
    return t * (1 - t) * (1 - 2 * t)


def hvar(t):
    return t * (1 - t)


def H1(t):
    t = np.clip(t, 1e-300, 1 - 1e-16)
    return -t * np.log(t) - (1 - t) * np.log1p(-t)


def gamma_xi(xi2):
    return 2 ** (1 / 3) * ((1 - xi2) / abs(1 - 2 * xi2)) ** (2 / 3)


# ------------------------------------------------------------------ channels (as in V21)
def lag_funcs(K, alpha, r):
    u = r * r
    ls = 0.5 * (np.log(2.0) + (2 * alpha + 1) * np.log(r) - u - gammaln(alpha + 1))
    F = np.zeros((K, len(r)))
    a = np.ones_like(r)
    F[0] = np.exp(ls)
    b = ((alpha + 1) - u) / np.sqrt(alpha + 1)
    if K > 1:
        F[1] = b * np.exp(ls)
    for k in range(1, K - 1):
        c = ((2 * k + alpha + 1 - u) * b - np.sqrt(k * (k + alpha)) * a) / np.sqrt((k + 1) * (k + alpha + 1))
        a, b = b, c
        mm = np.abs(b)
        big = mm > 1e100
        if big.any():
            a[big] /= mm[big]
            b[big] /= mm[big]
            ls[big] += np.log(mm[big])
        F[k + 1] = b * np.exp(ls)
    return F


def chan(nmax, d, xi2, l):
    EF = nmax + (d + 1) / 2
    r0 = math.sqrt(2 * EF * xi2)
    K = (nmax - l) // 2 + 1
    xg, wg = leggauss(2 * K + 120)
    F = lag_funcs(K, l + d / 2 - 1, 0.5 * r0 * (xg + 1))
    return np.clip(np.linalg.eigvalsh((F * (0.5 * r0 * wg)) @ F.T), 0, 1)


def u_wkb(nmax, d, xi2, l):
    """Langer argument at the cut: sign * (3/2 S)^(2/3), S the action between the cut u_0 and the near turning point."""
    EF = nmax + (d + 1) / 2
    K = (nmax - l) // 2 + 1
    al = l + d / 2 - 1
    mu = 2 * K + al
    u0 = 2 * EF * xi2
    disc = mu * mu - al * al
    um, up = mu - math.sqrt(disc), mu + math.sqrt(disc)
    ust = um if xi2 < 0.5 else up
    g = lambda v: math.sqrt(abs((v - um) * (up - v))) / v
    S = 0.5 * abs(float(mp.quad(g, [min(u0, ust), max(u0, ust)])))
    forbidden = (al * al + u0 * u0 - 2 * mu * u0) > 0
    return (1 if forbidden else -1) * (1.5 * S) ** (2 / 3)


# ------------------------------------------------------------------ [A]
print('[A] edge channels against the Airy kernel (d = 3, nmax = 400)')
worst, ctrl = 0.0, 1e9
for xi2 in (0.3, 0.7):
    nmax, d = 400, 3
    EF = nmax + 2
    R = 2 * EF * math.sqrt(xi2 * (1 - xi2))
    sg = 1 if xi2 < 0.5 else -1
    for s in (-2.0, -1.0, 0.0, 1.0):
        l = int(round(R + s * R ** (1 / 3) - (d / 2 - 1)))
        lam = chan(nmax, d, xi2, l)
        u = u_wkb(nmax, d, xi2, l)
        tc = float(p2(lam).sum())
        ta = sg * float(p2(airy_spec(u)).sum())
        worst = max(worst, abs(tc - ta))
        ctrl = min(ctrl, abs(tc + ta)) if abs(ta) > 0.02 else ctrl
        print('   xi^2=%.1f l=%d u=%+.3f: Tr(p_2-t)(C_l) = %+.5f, sign*Tr(p_2-t)(K_u) = %+.5f' % (xi2, l, u, tc, ta))
check(worst < 0.01, 'Tr(p_2 - t)(C_l) = sign(1-2xi^2) Tr(p_2 - t)(K_u) to %.1e on edge channels (WKB Airy argument)' % worst)
check(ctrl > 5 * worst, 'negative control: without the particle-hole sign flip the match fails by >= %.3f' % ctrl)

# ------------------------------------------------------------------ [B], [C]
print('[B], [C] Airy-kernel integrals')
us = np.arange(-25.0 + 0.01, 8.0, 0.02)         # offset grid: u = 0 is not a node
vals = {k: [] for k in ('p2', 'k3', 'var', 'H1')}
for u in us:
    lam = airy_spec(u)
    vals['p2'].append(p2(lam).sum())
    vals['k3'].append(k3(lam).sum())
    vals['var'].append(hvar(lam).sum())
    vals['H1'].append(H1(lam).sum())
vals = {k: np.array(v) for k, v in vals.items()}
nu = lambda s: 1 / (1 + mp.exp(2 * mp.pi * s))


def H1s(s):
    v = nu(s)
    return -v * mp.log(v) - (1 - v) * mp.log1p(-v) if 0 < v < 1 else mp.mpf(0)


E1 = float(-mp.quad(lambda s: H1s(s) * mp.re(mp.digamma(0.5 + 1j * s)), [-40, -2, 0, 2, 40]) / mp.pi)
ends = [(1.5 * math.pi * (m + o)) ** (2 / 3) for m in range(2, 40) for o in (-0.25, 0.25)]
ends = [U for U in ends if 8 < U < 24.9]


def integral(key, A=0.0, E=0.0):
    """int_{-U}^{8} [Tr h(K_u) - 1_{u<0}(A log(8(-u)^(3/2)) + E)] du: trapezoid on the nodes, a linear end cell at -U, the subtraction exactly."""
    Fs = []
    for U in ends:
        m = us >= -U
        x, z = us[m], vals[key][m]
        z0 = np.interp(-U, us, vals[key])
        tr = np.trapezoid(z, x) + 0.5 * (z0 + z[0]) * (x[0] + U)
        sub = A * 1.5 * (U * math.log(U) - U) + (A * math.log(8) + E) * U
        Fs.append(tr - sub)
    Us, Fs = np.array(ends), np.array(Fs)
    fits = [np.linalg.lstsq(np.vstack([Us ** (-0.5 * j) for j in range(k)]).T, Fs, rcond=None)[0][0] for k in (2, 3)]
    return 0.5 * (fits[0] + fits[1]), abs(fits[0] - fits[1]) / 2


I = {}
for key, A, E in (('p2', 0, 0), ('k3', 0, 0), ('var', 1 / (2 * math.pi ** 2), (1 + EG) / (2 * math.pi ** 2)), ('H1', 1 / 6, E1)):
    I[key] = integral(key, A, E)
    print('   I_%s = %+.4f +- %.4f' % (key, *I[key]))
check(abs(I['p2'][0] + 0.207) < 0.003 and abs(I['k3'][0] - 0.1645) < 0.003, '[B] I_{p_2 - t} = %.4f, I_{k_3} = %.4f (precision about 1e-3, set by the tail fit)' % (I['p2'][0], I['k3'][0]))
check(abs(I['var'][0]) < 3e-3 and I['H1'][0] > 5e-3, '[C] regularised even integrals: I_var^reg = %+.4f (consistent with 0), I_{H_1}^reg = %+.4f (nonzero)' % (I['var'][0], I['H1'][0]))

# ------------------------------------------------------------------ [D]
print('[D] whole balls d = 3, xi^2 = 0.3: Tr(p_2 - t)(C_A)/R^(4/3)')
xi2, d = 0.3, 3
pred = 2 * gamma_xi(xi2) ** -1 * I['p2'][0]
Rs, ys = [], []
for nmax in (100, 200, 400):
    EF = nmax + 2
    R = 2 * EF * math.sqrt(xi2 * (1 - xi2))
    tot = sum((2 * l + 1) * float(p2(chan(nmax, d, xi2, l)).sum()) for l in range(nmax + 1))
    Rs.append(R)
    ys.append(tot / R ** (4 / 3))
    print('   nmax=%d R=%.0f: %+.5f' % (nmax, R, ys[-1]), flush=True)
a, b = np.linalg.lstsq(np.vstack([np.ones(3), np.array(Rs) ** (-1 / 3)]).T, np.array(ys), rcond=None)[0]
print('   fit a + b R^(-1/3): a = %+.4f; prediction 2 gamma^(-1) I_{p_2} = %+.4f' % (a, pred))
check(abs(a - pred) < 0.15 * abs(pred), '[D] the extrapolated whole-ball coefficient %.4f is within 15%% of the Airy-layer prediction %.4f (numerical evidence; the approach is slow, R^(-1/3))' % (a, pred))

print('RESULT=' + ('PASS' if not FAIL else 'FAIL (%d)' % len(FAIL)))
sys.exit(1 if FAIL else 0)
