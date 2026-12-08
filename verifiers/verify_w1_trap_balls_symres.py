#!/usr/bin/env python3
"""Verifier for the symmetry-resolved entropies of a ball (notes/trap_balls_entropy.tex, Lemma lem:tbe-llt and Corollary cor:tbe-symres; cited there as V21 [A]--[D]).

 [A] lem:tbe-llt (exact distributions of Bernoulli sums by convolution): sigma^2 sup_q |P(N=q) - Gaussian| stays bounded (part (a)), and the remainder r of part (b)
     against |q-mu|^3/sigma^4 + |q-mu|/sigma^2 + 1/sigma; negative control: the Gaussian with sigma^2 scaled by 1.1.
 [B] the constants: A_{u_n} = 1/(2 pi^2 n) and E_{u_n} = -(1/pi) int u_n(nu(2 pi s)) Re psi(1/2 + i s) ds = c_n/(2 pi^2 n) with c_n of eq:cn (n = 1/2, 1, 2, 3);
     p_n(nu(x)) = nu(n x) (so p_n - t is odd in the logit: A = E = 0).
 [C] whole balls d = 2, 3, xi^2 = 0.3, 0.7, nmax = 100, 200, 400: sigma_n^2 = Tr u_n(C_A) against cor:tbe-symres(ii) (n = 1/2, 2), negative control c_1 in place of c_n;
     the centre shift Delta_n = q_n - <N_A> against R^(d-5/3) and sigma_1 (numerical evidence for conj:tbe-symres).
 [D] exact S_n(q) - S_n^A (characteristic function on a grid, exact up to rounding) against cor:tbe-symres(iii) for d = 2 (nmax = 200) and d = 3 (nmax = 100),
     n = 1/2, 2, q in the windows around <N_A> and q_n; negative control: the equipartition form with q_n replaced by <N_A>.
Exits nonzero if a check fails."""
import sys
import math
import numpy as np
import mpmath as mp
from numpy.polynomial.legendre import leggauss
from scipy.special import gammaln

FAIL = []
EG = 0.5772156649015329
mp.mp.dps = 20


def check(ok, msg):
    print(('PASS ' if ok else 'FAIL ') + msg, flush=True)
    if not ok:
        FAIL.append(msg)


# ------------------------------------------------------------------ [A]
print('[A] lem:tbe-llt on exact Bernoulli sums')
rng = np.random.default_rng(7)
worst_a, worst_b, ctrl = 0.0, 0.0, 1e9
for target in (25.0, 100.0, 400.0):
    # occupations spread like a calibrated lattice: p = nu(x), x uniform with density proportional to sigma^2
    m = int(24 * target)                     # sigma^2 = m/24 on average
    p = 1 / (1 + np.exp(rng.uniform(-12, 12, m)))
    dist = np.zeros(m + 1)
    dist[0] = 1.0
    for pj in p:
        dist[1:] = dist[1:] * (1 - pj) + dist[:-1] * pj
        dist[0] *= 1 - pj
    mu, s2 = p.sum(), (p * (1 - p)).sum()
    qs = np.arange(m + 1)
    G = np.exp(-(qs - mu) ** 2 / (2 * s2)) / math.sqrt(2 * math.pi * s2)
    worst_a = max(worst_a, s2 * np.abs(dist - G).max())
    G2 = np.exp(-(qs - mu) ** 2 / (2 * 1.1 * s2)) / math.sqrt(2 * math.pi * 1.1 * s2)
    ctrl = min(ctrl, s2 * np.abs(dist - G2).max())
    win = np.abs(qs - mu) <= s2 / 4
    x = np.abs(qs[win] - mu)
    r = np.log(dist[win]) - (-0.5 * math.log(2 * math.pi * s2) - x ** 2 / (2 * s2))
    worst_b = max(worst_b, float(np.max(np.abs(r) / (x ** 3 / s2 ** 2 + x / s2 + 1 / math.sqrt(s2)))))
    print('   sigma^2 = %6.1f: sigma^2 sup|P - G| = %.3f; window |q - mu| <= sigma^2/4 has %d points, max |r| = %.3f' % (s2, s2 * np.abs(dist - G).max(), win.sum(), np.abs(r).max()))
check(worst_a < 1.0, 'lem:tbe-llt(a): sigma^2 sup_q |P(N=q) - (2 pi sigma^2)^(-1/2) e^(-(q-mu)^2/2sigma^2)| <= %.3f for sigma^2 = 25..400 (bounded)' % worst_a)
check(worst_b < 1.0, 'lem:tbe-llt(b): |r| / (|q-mu|^3/sigma^4 + |q-mu|/sigma^2 + 1/sigma) <= %.3f on the whole window |q - mu| <= sigma^2/4' % worst_b)
check(ctrl > 5 * worst_a, 'negative control: the Gaussian with variance 1.1 sigma^2 misses by sigma^2 sup|P - G| >= %.2f' % ctrl)


# ------------------------------------------------------------------ [B]
print('[B] the constants of u_n = p_n(1 - p_n), p_n = t^n/(t^n + (1-t)^n)')


def cn(n):
    f = lambda t: (mp.exp(-t) - mp.exp(-t / 2) * (t / (2 * n)) / mp.sinh(t / (2 * n))) / (1 - mp.exp(-t))
    return float(EG - mp.quad(f, [0, 1, 10, mp.inf]))


def Eu(n):
    return float(-mp.quad(lambda s: mp.re(mp.digamma(0.5 + 1j * s)) / (4 * mp.cosh(mp.pi * n * s) ** 2), [-mp.inf, -1, 0, 1, mp.inf]) / mp.pi)


def Au(n):
    return float(mp.quad(lambda x: 1 / (4 * mp.cosh(n * x / 2) ** 2), [-mp.inf, 0, mp.inf]) / (2 * mp.pi ** 2))


ok_c = True
for n in (0.5, 1.0, 2.0, 3.0):
    e, c = Eu(n), cn(n) / (2 * math.pi ** 2 * n)
    ok_c &= abs(e - c) < 1e-12 and abs(Au(n) - 1 / (2 * math.pi ** 2 * n)) < 1e-14
    print('   n = %.1f: E_{u_n} = %.12f, c_n/(2 pi^2 n) = %.12f, c_n = %.10f' % (n, e, c, cn(n)))
check(ok_c and abs(cn(1.0) - 1 - EG) < 1e-12, 'A_{u_n} = 1/(2 pi^2 n), E_{u_n} = c_n/(2 pi^2 n) with c_n of eq:cn (1e-12), c_1 = 1 + gamma_E')
xs = np.linspace(-8, 8, 33)
nu = lambda y: 1 / (1 + np.exp(y))
ok_p = all(np.allclose(nu(xs) ** n / (nu(xs) ** n + (1 - nu(xs)) ** n), nu(n * xs), atol=1e-14) for n in (0.5, 2.0, 3.0))
check(ok_p, 'p_n(nu(x)) = nu(n x), so (p_n - t)(nu(2 pi s)) = nu(2 pi n s) - nu(2 pi s) is odd in s: A = E = 0 for the centre shift')


# ------------------------------------------------------------------ channels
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


def deg(d, l):
    return math.comb(l + d - 1, d - 1) - (math.comb(l + d - 3, d - 1) if l >= 2 else 0)


def ball(nmax, d, xi2):
    EF = nmax + (d + 1) / 2
    r0 = math.sqrt(2 * EF * xi2)
    out = []
    for l in range(nmax + 1):
        K = (nmax - l) // 2 + 1
        xg, wg = leggauss(2 * K + 120)
        F = lag_funcs(K, l + d / 2 - 1, 0.5 * r0 * (xg + 1))
        out.append((deg(d, l), np.clip(np.linalg.eigvalsh((F * (0.5 * r0 * wg)) @ F.T), 0, 1)))
    return out, 2 * EF * math.sqrt(xi2 * (1 - xi2)), EF


def pn(t, n):
    t = np.clip(t, 1e-300, 1)
    return t ** n / (t ** n + (1 - t) ** n)


def Qd(d, kap):
    cdp = 2 / math.factorial(d - 2)
    return cdp * float(mp.quad(lambda u: u ** (d - 2) * (1.5 * mp.log(1 - u * u) - 0.5 * mp.log(1 - kap * kap * u * u)), [0, 1]))


# ------------------------------------------------------------------ [C]
print('[C] whole balls: sigma_n^2 against cor:tbe-symres(ii); the centre shift Delta_n = q_n - <N_A>')
C = {n: cn(n) for n in (0.5, 1.0, 2.0)}
err, err3, errc, shift, cache, layer = 0.0, 0.0, 1e9, {}, {}, {}
for d in (2, 3):
    cd = 2 / math.factorial(d - 1)
    for xi2 in (0.3, 0.7):
        for nmax in (100, 200, 400):
            lams, R, EF = ball(nmax, d, xi2)
            if nmax == (200 if d == 2 else 100) and xi2 == 0.3:
                cache[d] = lams
            L, Q = math.log(4 * R * (1 - xi2)), Qd(d, R / EF)
            q1 = sum(g * lm.sum() for g, lm in lams)
            s1 = sum(g * (lm * (1 - lm)).sum() for g, lm in lams)
            row = []
            for n in (0.5, 2.0):
                sn = sum(g * (pn(lm, n) * (1 - pn(lm, n))).sum() for g, lm in lams)
                qn = sum(g * pn(lm, n).sum() for g, lm in lams)
                # the Airy layer |alpha_l/R - 1| < 4 R^(-2/3) (alpha_l = l + d/2 - 1)
                lay = sum(g * (pn(lm, n) - lm).sum() for l, (g, lm) in enumerate(lams) if abs((l + d / 2 - 1) / R - 1) < 4 * R ** (-2 / 3))
                if d == 3 and n == 2.0:
                    layer[(xi2, nmax)] = lay / (qn - q1)
                pred = (cd * R ** (d - 1) * (L + C[n]) + Q * R ** (d - 1)) / (2 * math.pi ** 2 * n)
                bad = (cd * R ** (d - 1) * (L + C[1.0]) + Q * R ** (d - 1)) / (2 * math.pi ** 2 * n)
                if nmax == 400:
                    err = max(err, abs(sn - pred) / R ** (d - 1))
                    if d == 3:
                        err3 = max(err3, abs(sn - pred) / R ** (d - 1))
                        errc = min(errc, abs(sn - bad) / R ** (d - 1))
                shift[(d, xi2, nmax, n)] = ((qn - q1) / R ** (d - 5 / 3), (qn - q1) / math.sqrt(s1))
                row.append('n=%.1f: (sigma_n^2 - (ii))/R^(d-1) = %+.4f, Delta_n = %+9.2f, Delta_n/R^(d-5/3) = %+.3f, Delta_n/sigma_1 = %+.3f' % (n, (sn - pred) / R ** (d - 1), qn - q1, *shift[(d, xi2, nmax, n)]))
            print('   d=%d xi^2=%.1f nmax=%d R=%.0f: ' % (d, xi2, nmax, R) + ';  '.join(row), flush=True)
check(err < 0.01, 'cor:tbe-symres(ii): |sigma_n^2 - [c_d R^(d-1)(log 4R(1-xi^2) + c_n) + Q_d R^(d-1)]/(2 pi^2 n)| <= %.4f R^(d-1) at nmax = 400 (n = 1/2, 2; d = 2, 3; the d = 2 error, '
      'about 0.006, comes from the edge strip and decreases slowly)' % err)
check(errc > 3 * err3, 'negative control (d = 3, error %.4f R^(d-1)): c_1 in place of c_n misses sigma_n^2 by >= %.4f R^(d-1)' % (err3, errc))
spread = max(abs(shift[(d, x, 400, n)][0] - shift[(d, x, 200, n)][0]) / abs(shift[(d, x, 400, n)][0]) for d in (3,) for x in (0.3, 0.7) for n in (2.0,))
grow = min(abs(shift[(3, x, 400, n)][1]) / abs(shift[(3, x, 100, n)][1]) for x in (0.3, 0.7) for n in (2.0,))
print('   (numerical evidence for conj:tbe-symres; n = 2 only: for n < 1 the shift is sensitive to rounding in the tiny eigenvalues, p_n(t) ~ t^n) d = 3: Delta_2/R^(4/3) changes by at most %.0f%% from nmax = 200 to 400, and |Delta_2|/sigma_1 grows by a factor >= %.2f from nmax = 100 to 400' % (100 * spread, grow))
print('   d = 3, n = 2: fraction of Delta_2 from the layer |alpha_l/R - 1| < 4R^(-2/3): ' + ', '.join('xi^2=%.1f nmax=%d: %.2f' % (k[0], k[1], v) for k, v in sorted(layer.items())))
check(spread < 0.15 and grow > 1.3, 'd = 3, n = 2: Delta_n = q_n - <N_A> scales like R^(d-5/3) (relative change <= 15%%) and |Delta_n|/sigma_1 grows: the n-sector centre leaves the window |q - <N_A>| <= M sigma_1 (numerical evidence)')


# ------------------------------------------------------------------ [D]
print('[D] exact S_n(q) - S_n^A against cor:tbe-symres(iii)')


def logP(lams, n, qgrid, M):
    """log P(N^(n) = q) for q in qgrid, by the characteristic function on M points (centred at q0 to avoid aliasing)."""
    q0 = int(round(sum(g * pn(lm, n).sum() for g, lm in lams)))
    th = 2 * math.pi * np.arange(M) / M
    th[th > math.pi] -= 2 * math.pi
    lphi = -1j * th * q0
    for g, lm in lams:
        p = pn(lm, n)
        p = p[(p > 1e-17)]
        for chunk in np.array_split(p, max(1, len(p) // 400 + 1)):
            if len(chunk):
                lphi = lphi + g * np.log(1 - chunk[:, None] + chunk[:, None] * np.exp(1j * th)[None, :]).sum(0)
    P = np.real(np.fft.fft(np.exp(lphi))) / M          # P[k] = P(N = q0 + k mod M)
    return np.log(np.maximum(P[(qgrid - q0) % M], 1e-300))


worst, worst_ctrl = {}, {}
for d, M in ((2, 1024), (3, 4096)):
    lams = cache[d]
    q1 = sum(g * lm.sum() for g, lm in lams)
    s1 = sum(g * (lm * (1 - lm)).sum() for g, lm in lams)
    for n in (0.5, 2.0):
        qn = sum(g * pn(lm, n).sum() for g, lm in lams)
        sn = sum(g * (pn(lm, n) * (1 - pn(lm, n))).sum() for g, lm in lams)
        qgrid = np.unique(np.round(np.concatenate([q1 + np.linspace(-1, 1, 5) * math.sqrt(s1), qn + np.linspace(-1, 1, 5) * math.sqrt(sn)]))).astype(int)
        lp1, lpn = logP(lams, 1.0, qgrid, M), logP(lams, n, qgrid, M)
        exact = (lpn - n * lp1) / (1 - n)
        form = -0.5 * math.log(2 * math.pi * s1) + math.log(s1 / sn) / (2 * (1 - n)) + (n * (qgrid - q1) ** 2 / s1 - (qgrid - qn) ** 2 / sn) / (2 * (1 - n))
        naive = -0.5 * math.log(2 * math.pi * s1) + math.log(s1 / sn) / (2 * (1 - n)) + (n * (qgrid - q1) ** 2 / s1 - (qgrid - q1) ** 2 / sn) / (2 * (1 - n))
        bound = sum(np.abs(qgrid - qk) ** 3 / s1 ** 2 + np.abs(qgrid - qk) / s1 for qk in (q1, qn)) + 1 / math.sqrt(s1)
        worst[(d, n)] = float(np.max(np.abs(exact - form) / bound))
        worst_ctrl[(d, n)] = float(np.max(np.abs(exact - naive)))
        print('   d=%d n=%.1f: Delta_n/sigma_1 = %+.2f; max |S_n(q) - S_n^A - (iii)| = %.3f (ratio to the error bound <= %.3f); equipartition form with q_n -> <N_A> misses by up to %.2f'
              % (d, n, (qn - q1) / math.sqrt(s1), np.max(np.abs(exact - form)), worst[(d, n)], worst_ctrl[(d, n)]), flush=True)
check(max(worst.values()) < 1.0, 'cor:tbe-symres(iii): exact S_n(q) - S_n^A within the stated remainder (constant <= %.3f) on both windows, d = 2, 3, n = 1/2, 2' % max(worst.values()))
check(min(worst_ctrl[(3, n)] for n in (0.5, 2.0)) > 0.5, 'negative control (d = 3): centring the n-sector at <N_A> instead of q_n misses S_n(q) by >= %.2f' % min(worst_ctrl[(3, n)] for n in (0.5, 2.0)))

print('RESULT=' + ('PASS' if not FAIL else 'FAIL (%d)' % len(FAIL)))
sys.exit(1 if FAIL else 0)
