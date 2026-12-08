#!/usr/bin/env python3
"""Verifier for the R^{d-1} term of trace functionals of balls (notes/trap_balls_entropy.tex, Section 'The R^{d-1} term': cited there as V11 [A]--[F]).

Channel l: alpha = l + d/2 - 1, K occupied levels, mu = 2K + alpha, u0 = r0^2, P = 2 mu u0 - u0^2 - alpha^2, Omega = 4 sqrt(P), LF = 2 P^{3/2}/(u0 sqrt(mu^2-alpha^2)),
T = {r^2 - u0, H - mu} on the occupied block, x_r = eigenvalues of -T/Omega, lambda_r = <u_r, C u_r> the paired eigenvalues of C (exact commutant, prop:tb-comm).
 [A] (high-precision numerics, class P constants) A_h = (1/pi) int h(nu(2 pi s)) ds and E_h = -(1/pi) int h(nu(2 pi s)) Re psi(1/2 + i s) ds for the variance, the entropy, S^(2), S^(3):
     E_1 = 0.24750895..., E_n against the Barnes formula; negative control: (pi^2/3)(1 + gamma_E)/(2 pi^2) is not E_1.
 [B] (exact algebra, lem:tbe-block) the occupied block of T in corner coordinates j = K-1-k has a_j = 4(j+1) sqrt((K-j-1)(K-j-1+alpha))/Omega, b_j = -(j+1/2) cot 2phi - 8 (j+1/2)^2/Omega exactly;
     corner form |a_j - a_j^MP| + |b_j - b_j^MP| <= C (j+1)^2/K; negative control: Omega -> 1.05 Omega destroys it.
 [C] (numerical evidence for (CAL)) level-by-level calibration |lambda_r - nu(2 pi x_r)|, the lattice spacing G(x_{r+1}) - G(x_r) = pi and the offset G(x_r)/pi + Tr C + 1/2 in Z, G(x) = x log LF - arg Gamma(1/2 + i x);
     negative controls: Omega -> 1.1 Omega (calibration), LF -> 1.25 LF (spacing and offset).
 [D] (numerical evidence for (TAIL) and the far spectrum) sup_r |x_r| sqrt(lambda_r(1-lambda_r)) = ||B Ahat|| and sum_r x_r^2 lambda_r(1-lambda_r)/log K stay bounded over all channels, nmax = 100..400.
 [E] (numerical evidence for (CH)) |S_l - (log LF_l/6 + E_1)| over bulk, hard-end and strip channels; negative controls E_1 -> (1+gamma_E)/6, E_1 -> 0, LF -> 1.25 LF.
 [F] (numerical evidence for thm:tbe-R) whole balls d = 2, 3: S_A, S_A^(2) against the closed forms c_d R^{d-1}[A_h log(4R(1-xi^2)) + E_h] + A_h R^{d-1} Q_d(kappa); negative controls.
Exits nonzero if a check fails."""
import sys
import math
import numpy as np
import mpmath as mp
from numpy.polynomial.legendre import leggauss
from scipy.special import gammaln, loggamma
from scipy.integrate import quad

FAIL = []
EG = 0.5772156649015329
mp.mp.dps = 25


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


def setup(nmax, d, xi2):
    EF = nmax + (d + 1) / 2
    u0 = 2 * EF * xi2
    return EF, u0, math.sqrt(u0 * (2 * EF - u0))


def deg(d, l):
    return math.comb(l + d - 1, d - 1) - (math.comb(l + d - 3, d - 1) if l >= 2 else 0)


def chan(nmax, d, xi2, l):
    """C (K x K, by Gauss-Legendre in r), the occupied block T, and the channel data"""
    EF, u0, R = setup(nmax, d, xi2)
    r0 = math.sqrt(u0)
    al = l + d / 2 - 1
    K = (nmax - l) // 2 + 1
    mu = 2 * K + al
    x, w = leggauss(2 * K + 120)
    F = lag_funcs(K, al, 0.5 * r0 * (x + 1))
    C = (F * (0.5 * r0 * w)) @ F.T
    k = np.arange(K)
    E = 2 * k + al + 1
    Tl = -4 * (k[:-1] + 1 - K) * np.sqrt((k[:-1] + 1) * (k[:-1] + al + 1))
    T = np.diag(2 * (E - u0) * (E - mu)) + np.diag(Tl, 1) + np.diag(Tl, -1)
    P = 2 * mu * u0 - u0 * u0 - al * al
    LF = 0.0 if P <= 0 else 2 * P ** 1.5 / (u0 * math.sqrt(mu * mu - al * al))
    return dict(al=al, K=K, mu=mu, u0=u0, R=R, EF=EF, P=P, LF=LF, C=C, T=T)


def hent(lam):
    lam = lam[(lam > 1e-300) & (lam < 1 - 1e-16)]
    return float(-(lam * np.log(lam) + (1 - lam) * np.log1p(-lam)).sum())


def renyi(lam, n):
    return float(np.log(lam ** n + (1 - lam) ** n).sum() / (1 - n))


def nu(e):
    return 0.5 * (1 - np.tanh(0.5 * e))


def eig_pairs(ch, omega_scale=1.0):
    """x_r (eigenvalues of -T/Omega) and the paired eigenvalues lambda_r of C"""
    Om = 4 * math.sqrt(ch['P']) * omega_scale
    w, V = np.linalg.eigh(ch['T'])
    lam = np.clip(np.einsum('ij,ij->j', V, ch['C'] @ V), 0.0, 1.0)
    return -w / Om, lam


def Gphase(x, LF):
    return x * np.log(LF) - np.imag(loggamma(0.5 + 1j * x))


def chan_list(nmax, d, xi2, ts):
    EF, u0, R = setup(nmax, d, xi2)
    th = u0 / R                                    # hard end alpha = r0^2 (xi^2 < 1/2 only)
    out = []
    for t in ts:
        l = int(round(t * R - d / 2 + 1))
        out.append((t, max(l, 0)))
    if th < 0.97:
        out.append((th, max(int(round(u0 - d / 2 + 1)), 0)))
    return out


# ------------------------------------------------------------------ [A]
print('[A] constants of the trace functionals (thm:tracecore main term: A_h log LF + E_h)')
H1 = lambda s: mp.log(1 + mp.e ** (-2 * mp.pi * abs(s))) + 2 * mp.pi * abs(s) / (mp.e ** (2 * mp.pi * abs(s)) + 1)


def Hn(n):
    def f(s):
        t = 1 / (1 + mp.e ** (2 * mp.pi * abs(s)))
        return mp.log(t ** n + (1 - t) ** n) / (1 - n)
    return f


def AE(h):
    A = mp.quad(h, [-mp.inf, -2, 0, 2, mp.inf]) / mp.pi
    E = -mp.quad(lambda s: h(s) * mp.re(mp.digamma(mp.mpf(1) / 2 + 1j * s)), [-mp.inf, -2, 0, 2, mp.inf]) / mp.pi
    return float(A), float(E)


hv = lambda s: (lambda t: t * (1 - t))(1 / (1 + mp.e ** (2 * mp.pi * s)))
A_v, E_v = AE(hv)
A_1, E_1 = AE(H1)
A_2, E_2 = AE(Hn(2))
A_3, E_3 = AE(Hn(3))


def Ebar(n):
    s = 0
    for k in range(n):
        b = (mp.mpf(k) - mp.mpf(n - 1) / 2) / n
        s += mp.log(mp.barnesg(1 + b) * mp.barnesg(1 - b))
    return float(s / (1 - n))


print('   variance: A = %.8f (1/2pi^2 = %.8f), E = %.8f ((1+gamma_E)/2pi^2 = %.8f)' % (A_v, 1 / (2 * math.pi ** 2), E_v, (1 + EG) / (2 * math.pi ** 2)))
print('   entropy : A = %.8f (1/6), E_1 = %.10f' % (A_1, E_1))
print('   Renyi 2 : A = %.8f (1/8), E_2 = %.10f (Barnes %.10f);  Renyi 3: A = %.8f (1/9), E_3 = %.10f (Barnes %.10f)' % (A_2, E_2, Ebar(2), A_3, E_3, Ebar(3)))
check(abs(A_v - 1 / (2 * math.pi ** 2)) < 1e-12 and abs(E_v - (1 + EG) / (2 * math.pi ** 2)) < 1e-12, 'variance: A_h = 1/(2 pi^2), E_h = (1+gamma_E)/(2 pi^2) (lem:VI)')
check(abs(A_1 - 1 / 6) < 1e-12 and abs(A_2 - 1 / 8) < 1e-12 and abs(A_3 - 1 / 9) < 1e-12, 'A_h = <h>/(2 pi^2): 1/6, 1/8, 1/9 for S, S^(2), S^(3)')
check(abs(E_1 - 0.2475089541) < 1e-9 and abs(E_2 - Ebar(2)) < 1e-12 and abs(E_3 - Ebar(3)) < 1e-12, 'E_1 = %.10f; E_n of eq:entropyconstant equals the Barnes form eq:entropyBarnes (n = 2, 3)' % E_1)
check(abs((1 + EG) / 6 - E_1) > 0.015, 'negative control: (pi^2/3)(1+gamma_E)/(2 pi^2) = %.6f is not E_1 (difference %.4f)' % ((1 + EG) / 6, (1 + EG) / 6 - E_1))

# ------------------------------------------------------------------ [B]
print('[B] lem:tbe-block: the occupied block in corner coordinates (exact), corner form')
worst_ex, worst_a, worst_b, neg_a = 0.0, 0.0, 0.0, 0.0
for (nmax, d, xi2, l) in ((200, 2, 0.3, 0), (200, 2, 0.3, 60), (400, 2, 0.7, 100), (200, 3, 0.5, 70), (400, 3, 0.3, 30), (300, 2, 0.5, 150)):
    ch = chan(nmax, d, xi2, l)
    K, al, mu, u0, P = ch['K'], ch['al'], ch['mu'], ch['u0'], ch['P']
    Om = 4 * math.sqrt(P)
    j = np.arange(K)
    k = K - 1 - j
    T = ch['T']
    bj = -np.diag(T)[k] / Om                                  # diagonal of -T/Omega at site j
    aj = np.abs(np.diag(T, 1)[k[1:] - 1]) / Om if K > 1 else None   # link between k=K-1-j and k+1 ... below
    # link between sites j and j+1 (levels k and k-1): |T_{k-1,k}|
    aj = np.array([abs(T[k[i] - 1, k[i]]) / Om for i in range(K - 1)])
    s2 = math.sqrt(P) / math.sqrt(mu * mu - al * al)           # sin 2 phi = r0 p / sqrt(mu^2 - alpha^2)
    cot = (mu - u0) / math.sqrt(P)                             # -cot 2 phi... cos2phi = (u0-mu)/sqrt(mu^2-al^2)
    cot2 = -(mu - u0) / math.sqrt(P)                           # cot 2 phi = cos/sin = (u0-mu)/sqrt(P)
    a_ex = 4 * (j[:-1] + 1) * np.sqrt((K - j[:-1] - 1) * (K - j[:-1] - 1 + al)) / Om
    b_ex = -(j + 0.5) * cot2 - 8 * (j + 0.5) ** 2 / Om
    worst_ex = max(worst_ex, np.abs(aj - a_ex).max() / aj.max(), np.abs(bj - b_ex).max() / np.abs(bj).max())
    a_mp = (j[:-1] + 1) / (2 * s2)
    b_mp = -(j + 0.5) * cot2
    J = int(K ** 0.5)
    worst_a = max(worst_a, K * np.max(np.abs(aj - a_mp)[:J] / (j[:J] + 1) ** 2))
    worst_b = max(worst_b, K * np.max(np.abs(bj - b_mp)[:J] / (j[:J] + 1) ** 2))
    a_bad = 4 * (j[:-1] + 1) * np.sqrt((K - j[:-1] - 1) * (K - j[:-1] - 1 + al)) / (1.05 * Om)
    neg_a = max(neg_a, K * np.max(np.abs(a_bad - a_mp)[:J] / (j[:J] + 1) ** 2))
check(worst_ex < 1e-12, 'a_j, b_j of lem:tbe-block reproduce -T/Omega entrywise (relative error %.1e), Omega = 4 sqrt(P), cot 2phi = (u0 - mu)/sqrt(P)' % worst_ex)
check(worst_a < 3.0 and worst_b < 3.0 and neg_a > 4 * max(worst_a, worst_b), 'corner form: K |a_j - a_j^MP|/(j+1)^2 <= %.2f, K |b_j - b_j^MP|/(j+1)^2 <= %.2f (j <= sqrt K); Omega -> 1.05 Omega gives %.1f' % (worst_a, worst_b, neg_a))

# ------------------------------------------------------------------ [C] + [D] + [E] on channels
print('[C]/[D]/[E] channels, d = 2: calibration, lattice, far spectrum, per-channel entropy')
rows_E, rows_C = [], []
sup_far, sum_far, tail_max = 0.0, 0.0, 0.0
ts = (0.0, 0.2, 0.4, 0.6, 0.8, 0.9)
for nmax in (100, 200, 400):
    for xi2 in (0.3, 0.5, 0.7):
        for t, l in chan_list(nmax, 2, xi2, ts):
            ch = chan(nmax, 2, xi2, l)
            K, LF = ch['K'], ch['LF']
            x, lam = eig_pairs(ch)
            dd = lam * (1 - lam)
            m = np.abs(x) <= 1.5
            e = np.abs(lam[m] - nu(2 * np.pi * x[m])).max()
            x2, lam2 = eig_pairs(ch, 1.1)
            m2 = np.abs(x2) <= 1.5
            e_om = np.abs(lam2[m2] - nu(2 * np.pi * x2[m2])).max()
            xs = np.sort(x[np.abs(x) <= 2.5])
            tc = np.trace(ch['C']) + 0.5

            def off(LFx):
                v = Gphase(xs, LFx) / np.pi + tc
                return np.max(np.abs(v - np.round(v)))
            sp = np.abs(np.diff(Gphase(xs, LF)) / np.pi - 1).max()
            rows_C.append((K, LF, e, e_om, sp, off(LF), off(1.25 * LF)))
            sup_far = max(sup_far, np.max(np.abs(x) * np.sqrt(dd)))
            sum_far = max(sum_far, np.sum(x * x * dd) / np.log(K))
            tail_max = max(tail_max, dd[np.abs(x) >= 3].max() if (np.abs(x) >= 3).any() else 0.0)
            S = hent(lam)
            rows_E.append((nmax, xi2, t, K, LF, S - (np.log(LF) / 6 + E_1), S - (np.log(LF) / 6 + (1 + EG) / 6), S - np.log(LF) / 6, S - (np.log(1.25 * LF) / 6 + E_1)))
RC = np.array([r for r in rows_C if r[0] >= 20 and r[1] >= 30])
RB = RC[RC[:, 0] >= 100]
print('   %d channels with K >= 20, LF >= 30 (nmax = 100, 200, 400; bulk, hard end, strip): max K|lambda_r - nu(2 pi x_r)| = %.3f, max K*spacing error = %.2f, max K*offset error = %.2f' %
      (len(RC), (RC[:, 0] * RC[:, 2]).max(), (RC[:, 0] * RC[:, 4]).max(), (RC[:, 0] * RC[:, 5]).max()))
check((RC[:, 0] * RC[:, 2]).max() < 0.5, '(CAL) calibration: |lambda_r - nu(2 pi x_r)| <= 0.5/K for |x_r| <= 1.5')
check(RB[:, 2].mean() * 10 < RB[:, 3].mean(), 'negative control Omega -> 1.1 Omega (K >= 100): mean calibration error %.4f against %.5f' % (RB[:, 3].mean(), RB[:, 2].mean()))
check((RC[:, 0] * RC[:, 4]).max() < 4 and (RC[:, 0] * RC[:, 5]).max() < 9 and RB[:, 5].mean() * 4 < RB[:, 6].mean(),
      'lattice (|x_r| <= 2.5): K max|(G(x_{r+1}) - G(x_r))/pi - 1| <= %.2f, K max dist(G(x_r)/pi + Tr C + 1/2, Z) <= %.2f; LF -> 1.25 LF (K >= 100): mean offset error %.3f against %.3f' %
      ((RC[:, 0] * RC[:, 4]).max(), (RC[:, 0] * RC[:, 5]).max(), RB[:, 6].mean(), RB[:, 5].mean()))
check(sup_far < 0.15 and sum_far < 0.03, '(TAIL) ||B Ahat|| = sup_r |x_r| sqrt(d_r) = %.3f and max_l sum_r x_r^2 d_r/log K = %.4f (bounded); max d_r over |x_r| >= 3: %.1e' % (sup_far, sum_far, tail_max))
R_ = np.array([(r[0], r[5], r[6], r[7], r[8], r[4]) for r in rows_E if r[4] >= 30])
for nmax in (100, 200, 400):
    s = R_[R_[:, 0] == nmax]
    print('   nmax=%3d: %3d channels with LF >= 30: max |S_l - (log LF/6 + E_1)| = %.4f ; mean %.4f' % (nmax, len(s), np.abs(s[:, 1]).max(), np.abs(s[:, 1]).mean()))
mx = np.abs(R_[:, 1]).max()
check(mx < 0.03 and np.abs(R_[R_[:, 0] == 400, 1]).max() < 0.02, '(CH) per-channel entropy law |S_l - (log LF_l/6 + E_1)| <= %.4f (LF >= 30; bulk, hard end, strip), smaller at larger nmax' % mx)
check(np.abs(R_[:, 2]).mean() > 3 * np.abs(R_[:, 1]).mean() and np.abs(R_[:, 3]).mean() > 20 * np.abs(R_[:, 1]).mean() and np.abs(R_[:, 4]).mean() > 5 * np.abs(R_[:, 1]).mean(),
      'negative controls (mean error): E_1 -> (1+gamma_E)/6: %.4f; E_1 -> 0: %.4f; LF -> 1.25 LF: %.4f; against %.4f' % tuple(np.abs(R_[:, i]).mean() for i in (2, 3, 4, 1)))

# strip alpha >= 0.75 R, LF >= 10
mxs = 0.0
for xi2 in (0.3, 0.7):
    for nmax in (200, 400):
        EF, u0, R = setup(nmax, 2, xi2)
        for l in range(int(0.75 * R), nmax + 1):
            if l > R:
                break
            ch = chan(nmax, 2, xi2, l)
            if ch['LF'] >= 10:
                lam = np.clip(np.linalg.eigvalsh(ch['C']), 0, 1)
                mxs = max(mxs, abs(hent(lam) - (np.log(ch['LF']) / 6 + E_1)))
check(mxs < 0.06, 'strip alpha >= 0.75 R (xi^2 = 0.3, 0.7; nmax = 200, 400; LF >= 10): max |S_l - (log LF_l/6 + E_1)| = %.4f' % mxs)

# ------------------------------------------------------------------ [F]
print('[F] whole balls: S_A, S_A^(2) against the closed forms')
J2 = lambda k: ((1 + k) * np.log(1 + k) - (1 - k) * np.log(1 - k)) / k - 2
J3 = lambda k: -(1 - k * k) * np.log(1 - k * k) / k ** 2 - 1


def closed(d, xi2, EF, R, A, E, edge=1.0):
    k = R / EF
    cd, cdp = 2 / math.factorial(d - 1), 2 / math.factorial(d - 2)
    Q = quad(lambda t: t ** (d - 2) * (1.5 * edge * np.log(1 - t * t) - 0.5 * np.log(1 - k * k * t * t)), 0, 1)[0]
    return R ** (d - 1) * (cd * (A * np.log(4 * R * (1 - xi2)) + E) + A * cdp * Q)


k = 0.7
Q2 = 2 * quad(lambda t: 1.5 * np.log(1 - t * t) - 0.5 * np.log(1 - k * k * t * t), 0, 1)[0]
Q3 = 2 * quad(lambda t: t * (1.5 * np.log(1 - t * t) - 0.5 * np.log(1 - k * k * t * t)), 0, 1)[0]
check(abs(Q2 - (6 * np.log(2) - 6 - J2(k))) < 1e-10 and abs(Q3 - (-1.5 - 0.5 * J3(k))) < 1e-10, 'Q_2(kappa) = 6 log 2 - 6 - J_2(kappa), Q_3(kappa) = -3/2 - J_3(kappa)/2')
EF, R_b = 400.5, 300.0
s_formula = (R_b / 3) * (np.log(R_b) + np.log(4 * (1 - 0.3)) + 6 * E_1 + 3 * np.log(2) - 3 - 0.5 * J2(R_b / EF))
check(abs(s_formula - closed(2, 0.3, EF, R_b, 1 / 6, E_1)) < 1e-9 * R_b, 'd = 2 closed form: S_A = (R/3)[log R + log(4(1-xi^2)) + 6 E_1 + 3 log 2 - 3 - J_2(kappa)/2] (identity with the integral form)')
worst = {}
ctrl = 0.0
ctrl_e = 0.0
for d in (2, 3):
    for xi2 in (0.3, 0.7):
        for nmax in (100, 200, 400):
            EF, u0, R = setup(nmax, d, xi2)
            S = S2 = 0.0
            for l in range(nmax + 1):
                ch = chan(nmax, d, xi2, l)
                lam = np.clip(np.linalg.eigvalsh(ch['C']), 0, 1)
                S += deg(d, l) * hent(lam)
                S2 += deg(d, l) * renyi(lam, 2)
            e1 = (S - closed(d, xi2, EF, R, 1 / 6, E_1)) / R ** (d - 1)
            e2 = (S2 - closed(d, xi2, EF, R, 1 / 8, E_2)) / R ** (d - 1)
            worst[(d, nmax)] = (max(abs(e1), worst.get((d, nmax), (0, 0))[0]), max(abs(e2), worst.get((d, nmax), (0, 0))[1]))
            if nmax == 400:
                ctrl = max(ctrl, abs(S - closed(d, xi2, EF, R, 1 / 6, (1 + EG) / 6)) / R ** (d - 1))
                ctrl_e = max(ctrl_e, abs(S - closed(d, xi2, EF, R, 1 / 6, E_1, edge=0.0)) / R ** (d - 1))
    print('   d=%d  max over xi^2 of |S_A - closed|/R^(d-1), |S_A^(2) - closed|/R^(d-1):  nmax=100: %.1e, %.1e   200: %.1e, %.1e   400: %.1e, %.1e' %
          ((d,) + worst[(d, 100)] + worst[(d, 200)] + worst[(d, 400)]))
check(all(worst[(d, 400)][0] < 5e-4 for d in (2, 3)), 'entropy: |S_A - c_d R^(d-1)[log(4R(1-xi^2))/6 + E_1] - R^(d-1) Q_d/6| <= 5e-4 R^(d-1) at nmax = 400, d = 2, 3, xi^2 = 0.3, 0.7')
check(all(worst[(d, 400)][1] < 7e-3 for d in (2, 3)), 'Renyi 2 (E_2 = %.6f, oscillating LF^(-1/2) terms averaged by the channel sum): error <= 7e-3 R^(d-1) at nmax = 400' % E_2)
check(ctrl > 0.012 and ctrl_e > 0.05, 'negative controls (nmax = 400): E_1 -> (1+gamma_E)/6 misses by %.3f R^(d-1); dropping the edge factor (3/2) log(1-t^2) by %.3f R^(d-1)' % (ctrl, ctrl_e))

print('RESULT=' + ('PASS' if not FAIL else 'FAIL (%d)' % len(FAIL)))
sys.exit(1 if FAIL else 0)
