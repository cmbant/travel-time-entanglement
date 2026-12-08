#!/usr/bin/env python3
"""Verifier for the calibration (CAL^s)(ii) of the strip block (notes/trap_balls_entropy.tex, subsection 'The calibration of the strip block'; cited there as V17 [A]--[F]).

Channel l: alpha = l + d/2 - 1, K occupied levels, mu = 2K + alpha, u0 = r0^2, P = 2 mu u0 - u0^2 - alpha^2, beta = mu^2 - alpha^2, lambda = P/u0, s = sin 2phi = sqrt(P/beta), J = lambda/4,
LF = Lambda = 8 J s, 2phi = arccos((u0 - mu)/sqrt(beta)).  Corner coordinate j = K-1-n, sign gauge (-1)^j: Ct_{jk} = (-1)^{j+k} C_{K-1-j,K-1-k}; Parc = arc kernel of angle 2phi.
 [A] (lem:tbe-sc-ker(a), exact) C_{ln} = A_{ln}/(4(l-n)), A_{ln} = y_l y_n' - y_n y_l', y = F(r0), y' = F'(r0) (lowering relation for F'); negative control: 2(l-n).
 [B] (lem:tbe-sc-ker(c),(d)) off-diagonal |Ct_jk - Parc(j,k)|/(N s/J) and diagonal |Ct_jj - (1 - 2phi/pi)| on j,k <= N = 0.2 J; negative controls: angle 1.1 * 2phi; diagonal branch phi/pi instead of 1 - phi/pi.
 [C] (lem:tbe-sc-ker(e)) J sum_{k > W0} Ct_jk^2 for j <= W0/2, W0 = J/4, bounded and flat in J; negative control: the sum over k > j + 2 (not small).
 [D] (lem:tbe-sc-ker(d), Step 2) the projection identity g(1-g) = sum_{m != n} Ccal_nm^2 on the infinite matrix of the cut r0 and of the cut sqrt(mu), g_n(mu) near 1/2, g_n(r0) near 1 - tau_n(u0); monotonicity of g in the cut.
 [E] (thm:tbe-sc-cal, numerical evidence) Lambda max_{|x_r|<=2.5} |lambda_r - nu(2 pi x_r)|; negative controls: Omega -> 1.1 Omega, nu(2 pi * 1.1 x).
 [F] (thm:tbe-sc-cal, Steps 1--2) the six-term identity (lambda - nu) chi u = ... with q = 0 (exact commutant) for the eigenvector in |x| <= 1.5, v the Meixner--Pollaczek solution (scaled to u on [n_*, N_1]),
     residual = the defect of P_arc v = nu v at the truncation kmax; sizes of the six terms over ||chi u||; negative control: angle 1.1 * 2phi in P_arc.
Exits nonzero if a check fails."""
import sys
import math
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import gammaln

FAIL = []


def check(ok, msg):
    print(('PASS ' if ok else 'FAIL ') + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def lag_funcs(K, alpha, r):
    r = np.asarray(r, float)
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
        m = np.abs(b)
        big = m > 1e100
        if big.any():
            a[big] /= m[big]
            b[big] /= m[big]
            ls[big] += np.log(m[big])
        F[k + 1] = b * np.exp(ls)
    return F


def channel(nmax, d, xi2, l, N=None, cut=None):
    """data, C (N x N overlap matrix of the cut r<cut, default r0), T (occupied block), y = F(r0), y' = F'(r0) on N levels"""
    EF = nmax + (d + 1) / 2
    u0 = 2 * EF * xi2
    al = l + d / 2 - 1
    K = (nmax - l) // 2 + 1
    mu = 2 * K + al
    P = 2 * mu * u0 - u0 * u0 - al * al
    beta = mu * mu - al * al
    N = K if N is None else N
    rc = math.sqrt(u0) if cut is None else cut
    x, w = leggauss(5 * N + 500)
    F = lag_funcs(N, al, 0.5 * rc * (x + 1))
    Cf = (F * (0.5 * rc * w)) @ F.T
    k = np.arange(K)
    E = 2 * k + al + 1
    Tl = -4 * (k[:-1] + 1 - K) * np.sqrt((k[:-1] + 1) * (k[:-1] + al + 1))
    T = np.diag(2 * (E - u0) * (E - mu)) + np.diag(Tl, 1) + np.diag(Tl, -1)
    ch = dict(K=K, al=al, mu=mu, u0=u0, P=P, beta=beta, s=math.sqrt(P / beta), J=P / (4 * u0), lam=P / u0, Cf=Cf, T=T,
              phi2=math.acos((u0 - mu) / math.sqrt(beta)))
    ch['LF'] = 8 * ch['J'] * ch['s']
    return ch


def cauchy(ch, N):
    """y_k = F_k(r0), y_k' = F_k'(r0), k < N (r F' = (E_k - 1/2 - r^2) F_k - sqrt((E_k-1)^2 - alpha^2) F_{k-1})"""
    r0 = math.sqrt(ch['u0'])
    F = lag_funcs(N, ch['al'], np.array([r0]))[:, 0]
    E = 2 * np.arange(N) + ch['al'] + 1
    Fm = np.concatenate(([0.0], F[:-1]))
    cc = np.sqrt(np.maximum((E - 1) ** 2 - ch['al'] ** 2, 0.0))
    return F, ((E - 0.5 - ch['u0']) * F - cc * Fm) / r0


def pick(nmax, d, xi2, targets):
    EF = nmax + (d + 1) / 2
    u0 = 2 * EF * xi2
    R = math.sqrt(u0 * (2 * EF - u0))
    best = {}
    for l in range(nmax + 1):
        al = l + d / 2 - 1
        if al >= R or al < 0.5 * R:
            continue
        K = (nmax - l) // 2 + 1
        mu = 2 * K + al
        P = 2 * mu * u0 - u0 * u0 - al * al
        if P <= 0:
            continue
        LF = 2 * P ** 1.5 / (u0 * math.sqrt(mu * mu - al * al))
        for t in targets:
            if t not in best or abs(math.log(LF / t)) < abs(math.log(best[t][1] / t)):
                best[t] = (l, LF)
    return [best[t][0] for t in targets if t in best]


def arc(phi, n):
    k = np.arange(n)[:, None] - np.arange(n)[None, :]
    Kk = np.where(k == 0, 1 - phi / np.pi, 0.0)
    m = k != 0
    Kk[m] = -np.sin(phi * k[m]) / (np.pi * k[m])
    return Kk


def nu(e):
    return 0.5 * (1 - np.tanh(0.5 * e))


def tilde(C):
    K = C.shape[0]
    j = np.arange(K)
    return C[::-1, ::-1] * ((-1.0) ** (j[:, None] + j[None, :]))


def mp_seq(x, phi, n):
    s, c = math.sin(phi), math.cos(phi)
    P = np.zeros(n + 2)
    P[0], P[1] = 1.0, 2 * s * x + c
    for j in range(1, n + 1):
        P[j + 1] = ((2 * s * x + (2 * j + 1) * c) * P[j] - j * P[j - 1]) / (j + 1.0)
    return P


CASES = [(1600, 0.3, [30, 90, 270, 800]), (1600, 0.7, [30, 270]), (3200, 0.3, [90, 800]), (3200, 0.5, [270]), (12800, 0.3, [12, 30, 90])]
CH = [(nmax, xi2, l) for (nmax, xi2, tg) in CASES for l in pick(nmax, 2, xi2, tg)]
print('channels:', len(CH), flush=True)
DATA = []
for (nmax, xi2, l) in CH:
    ch = channel(nmax, 2, xi2, l)
    ch['C'] = ch['Cf'][:ch['K'], :ch['K']]
    ch['Ct'] = tilde(ch['C'])
    ch['id'] = (nmax, xi2, l)
    DATA.append(ch)
print('s range %.2f..%.2f, LF range %.1f..%.1f, K range %d..%d' % (
    min(c['s'] for c in DATA), max(c['s'] for c in DATA), min(c['LF'] for c in DATA), max(c['LF'] for c in DATA),
    min(c['K'] for c in DATA), max(c['K'] for c in DATA)), flush=True)

# [A] exact entry formula
r_ok, r_bad = 0.0, 1e9
for ch in DATA:
    K = ch['K']
    y, yp = cauchy(ch, K)
    A = np.outer(y, yp) - np.outer(yp, y)
    l = np.arange(K)
    D = l[:, None] - l[None, :]
    m = D != 0
    pred = np.where(m, A / np.where(m, 4.0 * D, 1.0), 0.0)
    off = ch['C'] - np.diag(np.diag(ch['C']))
    r_ok = max(r_ok, np.abs(pred - off).max())
    r_bad = min(r_bad, np.abs(2.0 * pred - off).max() / max(1e-30, np.abs(off).max()))
check(r_ok < 1e-9, '[A] C_ln = A_ln/(4(l-n)) on %d channels, max error %.1e' % (len(DATA), r_ok))
check(r_bad > 0.4, '[A] control A_ln/(2(l-n)): relative error >= %.2f' % r_bad)

# [B] kernel (K): off-diagonal and diagonal
worst_off, worst_dg, c1, c2 = 0.0, 0.0, 1e9, 1e9
for ch in DATA:
    N = int(min(ch['K'] - 1, 0.2 * ch['J']))
    if N < 2:
        continue
    D = ch['Ct'][:N + 1, :N + 1] - arc(ch['phi2'], N + 1)
    off = np.abs(D - np.diag(np.diag(D))).max()
    dg = np.abs(np.diag(D)).max()
    sc = N * ch['s'] / ch['J']
    worst_off = max(worst_off, off / sc)
    worst_dg = max(worst_dg, dg / (sc + ch['LF'] ** -0.25))
    DD = ch['Ct'][:N + 1, :N + 1] - arc(1.5 * ch['phi2'], N + 1)
    c1 = min(c1, np.abs(DD - np.diag(np.diag(DD))).max() / max(off, 1e-12))
    if ch['s'] < 0.8:
        c2 = min(c2, np.abs(np.diag(ch['Ct'])[:N + 1] - ch['phi2'] / np.pi).max())
print('   [B] max off/(N s/J) = %.3f, max diag/(N s/J + Lambda^-1/4) = %.3f' % (worst_off, worst_dg), flush=True)
check(worst_off < 1.0 and worst_dg < 1.0, '[B] |Ct - Parc| <= N s/J off the diagonal and <= N s/J + Lambda^{-1/4} on it (all channels)')
check(c1 > 3, '[B] control angle 1.5*2phi: off-diagonal error is >= %.1f times the actual one on every channel' % c1)
check(c2 > 0.05, '[B] control diagonal branch phi/pi (channels with s < 0.8): error >= %.2f' % c2)

# [C] off-window weight
vals = []
for ch in DATA:
    W0 = int(0.25 * ch['J'])
    if W0 < 4 or W0 + 2 >= ch['K']:
        continue
    jj = np.arange(0, W0 // 2 + 1)
    vals.append((ch['J'], ch['J'] * (ch['Ct'][jj][:, W0 + 1:] ** 2).sum(axis=1).max(),
                 ch['J'] * (ch['Ct'][jj][:, jj.max() + 3:] ** 2).sum(axis=1).max()))
vmax = max(v[1] for v in vals)
print('   [C] J*max_j sum_{k>W0} Ct^2: ' + ', '.join('%.2f@J=%.0f' % (v[1], v[0]) for v in vals), flush=True)
check(vmax < 2.0, '[C] J sum_{k>W0} Ct_jk^2 <= %.2f over %d channels (J from %.0f to %.0f)' % (vmax, len(vals), min(v[0] for v in vals), max(v[0] for v in vals)))
check(min(v[2] for v in vals if v[0] > 50) > 2 * vmax, '[C] control sum over k > j+2: J * sum >= %.1f' % min(v[2] for v in vals if v[0] > 50))

# [D] projection identity and the branch (infinite matrix, N = 3K levels)
ch = [c for c in DATA if 30 < c['J'] < 70][0]
K = ch['K']
N = 3 * K + 40
nm_, x2_, l_ = ch['id']
Cf = channel(nm_, 2, x2_, l_, N=N)['Cf']
Cm = channel(nm_, 2, x2_, l_, N=N, cut=math.sqrt(ch['mu']))['Cf']
Cu = channel(nm_, 2, x2_, l_, N=N, cut=math.sqrt(ch['u0'] + 0.5 * (ch['mu'] - ch['u0'])))['Cf']
errs, g0err, gm = [], [], []
Es = 2 * np.arange(N) + ch['al'] + 1
for j in range(0, int(0.3 * ch['J']) + 1):
    n = K - 1 - j
    b = math.sqrt(Es[n] ** 2 - ch['al'] ** 2)
    errs.append(max(abs(Cf[n, n] * (1 - Cf[n, n]) - (Cf[n] ** 2).sum() + Cf[n, n] ** 2),
                    abs(Cm[n, n] * (1 - Cm[n, n]) - (Cm[n] ** 2).sum() + Cm[n, n] ** 2)))
    g0err.append(abs(Cf[n, n] - (1 - math.acos((ch['u0'] - Es[n]) / b) / math.pi)))
    gm.append(abs(Cm[n, n] - 0.5))
mono = all(Cf[n, n] <= Cu[n, n] + 1e-12 <= Cm[n, n] + 2e-12 or Cm[n, n] <= Cu[n, n] + 1e-12 <= Cf[n, n] + 2e-12 for n in range(K - 1 - int(0.3 * ch['J']), K))
check(max(errs) < 2e-3, '[D] g(1-g) = sum_{m != n} Ccal_nm^2 (infinite matrix truncated at %d levels; the tail is O(N^{-1/2})) for both cuts, max error %.1e' % (N, max(errs)))
check(max(gm) < 0.1 and max(g0err) < 0.05, '[D] anchor |g_n(mu) - 1/2| <= %.3f, |g_n(r0) - (1 - tau_n)| <= %.3f (J = %.1f)' % (max(gm), max(g0err), ch['J']))
check(mono, '[D] g_n(u) is monotone along r0^2 -> (r0^2 + mu)/2 -> mu')

# [E] calibration
rat, ctl = 0.0, 1e9
for ch in DATA:
    Om = 4 * math.sqrt(ch['P'])
    w, V = np.linalg.eigh(ch['T'])
    x = -w / Om
    lam = np.clip(np.einsum('ij,ij->j', V, ch['C'] @ V), 0, 1)
    m = np.abs(x) <= 2.5
    act = np.abs(lam[m] - nu(2 * np.pi * x[m])).max()
    rat = max(rat, act * ch['LF'])
    if ch['LF'] < 250:
        continue
    ctl = min(ctl, np.abs(lam[m] - nu(2 * np.pi * 1.1 * x[m])).max() / act, np.abs(lam[m] - nu(2 * np.pi * x[m] / 1.1)).max() / act)
check(rat < 1.5, '[E] Lambda max_{|x|<=2.5} |lambda_r - nu(2 pi x_r)| <= %.3f on %d channels (the proved rate is Lambda^{-e}, e < 1/11)' % (rat, len(DATA)))
check(ctl > 3, '[E] controls nu(2 pi 1.1 x), nu(2 pi x/1.1): the error is >= %.1f times the actual one on every channel with Lambda >= 250' % ctl)

# [F] six-term identity; fractions (n_*, N_0, N_1)/J' as in the mesoscopic verifier ('wide') and a tighter set
KMAX = 300000
FR = {'wide': (0.08, 0.18, 0.45), 'tight': (0.04, 0.08, 0.2)}
rows = {k: [] for k in FR}
for ch in DATA:
    if ch['J'] < 60:
        continue
    Jp = int(0.75 * ch['J'] - 0.5)
    K = ch['K']
    Om = 4 * math.sqrt(ch['P'])
    w, V = np.linalg.eigh(ch['T'])
    x = -w / Om
    r = int(np.argmin(np.abs(x - 0.4)))
    u = V[::-1, r] * (-1.0) ** np.arange(K)
    u = u / np.linalg.norm(u)
    Ct = ch['Ct']
    lam = float(u @ Ct @ u)
    xr = float(x[r])
    assert np.abs(Ct @ u - lam * u).max() < 1e-9
    nuv = float(nu(2 * np.pi * xr))
    phi = ch['phi2']
    v0 = mp_seq(xr, phi, KMAX)[:KMAX]
    kk = np.arange(KMAX)
    uf = np.zeros(KMAX)
    uf[:K] = u
    for key, (fa, fb, fc) in FR.items():
        ns = max(6, int(round(fa * Jp)))
        N0 = max(ns + 4, int(round(fb * Jp)))
        N1 = max(2 * N0 + 4, int(round(fc * Jp)))
        Ej = np.arange(ns, N1 + 1)
        v = v0 * ((uf[Ej] @ v0[Ej]) / (v0[Ej] @ v0[Ej]))
        jN = np.arange(N0, 2 * N0 + 1)

        def parc_rows(ph):
            dd = jN[:, None] - kk[None, :]
            return np.where(dd == 0, 1 - ph / np.pi, -np.sin(ph * dd) / (np.pi * np.where(dd == 0, 1, dd)))
        PA, PB = parc_rows(phi), parc_rows(1.5 * phi)
        A_, E_, T_ = (kk < ns), (kk >= ns) & (kk <= N1), (kk > N1)
        uA, uE, uT, vA, vE, vT = uf * A_, uf * E_, uf * T_, v * A_, v * E_, v * T_
        Cp = np.zeros((len(jN), KMAX))
        Cp[:, :K] = Ct[jN, :]
        terms = [(Cp - PA) @ uE, PA @ (uE - vE) - nuv * (uE - vE)[jN], Cp @ uA, -PA @ vA, Cp @ uT, -PA @ vT]
        nrm = np.linalg.norm(u[jN])
        rows[key].append((np.abs((lam - nuv) * u[jN] - sum(terms)).max(), np.abs(PA @ v - nuv * v[jN]).max(),
                          [np.linalg.norm(t) / nrm for t in terms], np.linalg.norm((Cp - PB) @ uE) / nrm))
for key in FR:
    res = max(r_[0] for r_ in rows[key])
    dfx = max(r_[1] for r_ in rows[key])
    check(res < 3 * dfx + 1e-9, '[F] %s: six-term identity residual %.1e <= 3 * defect of P_arc v = nu v at kmax = %d (%.1e), %d channels' % (key, res, KMAX, dfx, len(rows[key])))
    sizes = [max(r_[2][i] for r_ in rows[key]) for i in range(6)]
    print('   [F] %s: max term/||chi u||: (C-Parc)u_E %.3f, (Parc-nu)(u_E-v_E) %.3f, C u_A %.3f, Parc v_A %.3f, C u_T %.3f, Parc v_T %.3f' % ((key,) + tuple(sizes)), flush=True)
    check(all(sz < 1.0 for sz in sizes), '[F] %s: every term is below ||chi u||' % key)
    cm = min(r_[3] / r_[2][0] for r_ in rows[key])
    if key == 'tight':
        check(cm > 1.5, '[F] %s: control angle 1.5*2phi in P_arc: the term (C-P_arc)u_E is >= %.1f times larger on every channel' % (key, cm))
if FAIL:
    print('FAILED:', FAIL)
    sys.exit(1)
print('all checks passed')
