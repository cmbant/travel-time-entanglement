#!/usr/bin/env python3
"""Verifier for (CAL) of the regular bulk channels of balls (notes/trap_balls_entropy.tex, sec:tbe-cal; cited there as V13 [A]--[G]).

Channel l of the d-dimensional ball: alpha = l + d/2 - 1, K occupied levels, mu = 2K + alpha, u0 = r0^2, P = 2 mu u0 - u0^2 - alpha^2, Omega = 4 sqrt(P), e_t = (u0^2 + alpha^2)/(2 u0), Wt = mu - e_t = P/(2 u0),
Jt = Wt/2 = K - k_t - 1/2, LF = 4 Wt sin 2phi = 2 P^{3/2}/(u0 sqrt(mu^2 - alpha^2)).  Corner block Ahat_j (gauge (-1)^j): a_j, b_j of lem:tbe-block; C~ the gauged correlation matrix.
Regular bulk class: 1 <= alpha <= b R, |alpha - u0| >= eta R (b = 0.9, eta = 0.15 below; finite-size filter: K >= 30, turning site >= 15 sites from the cut and from the chain end); J' = last corner site with e_j = mu - 2 (j + 1/2) >= e_t + delta0 E_F (delta0 = 0.1 Wt/E_F), q^2 = 1 - (J'+1/2)/Jt.
 [A] lem:tbe-reg(a), (b), prop:tbe-sp-H2 (the slope sum), prop:tb-LF: 4 a_j a_{j-1} - b_j^2 = y^2 (1 - y/Jt) + rho_j, |rho_j| <= C; the variations e_j; slope sum = log(4 Jt/n_*) - log((1+q)/(1-q)) + O(1/n_* + n_*/K); LF identity.
 [B] lem:tbe-turn: lambda_D(x) = sum_{j>J'} f_j^2/flux = log((1+q)/(1-q)) + O(K^{-1/3}); control: the Dirichlet value 0.
 [C] prop:tbe-phase, (CAL)(i): lattice spacing and offset of the eigenvalues of Ahat against G(x) = x log LF - arg Gamma(1/2 + i x); controls LF -> 1.25 LF and LF -> LF (1-q)/(1+q) (turning mass dropped).
 [D] prop:tbe-cal, (CAL)(ii): Jt |lambda_r - nu(2 pi x_r)| (errors are normalised by the length Jt of the elliptic block, Jt <= K); control Omega -> 1.1 Omega.
 [E] lem:tbe-eig, (E'), (M'): envelope ratio of |Psi_n| on [n_1, J'], mass beyond J', mass off the bulk levels, for the eigenvectors with |x| <= 1.5; control: the corner solution at a non-eigenvalue.
 [F] lem:tbe-kernel, lem:tbe-diag: corner kernel C~ - P_arc (angle 2phi), the diagonal against 1 - 2 t_+(E_n)/pi, the pair-sum identity g(1-g) = tau(1-tau) + O(K^{-1/2}) at the cuts u0 and E_n and the branch; controls.
 [G] prop:tbe-CH: |S_l - (log LF_l/6 + E_1)| over the class; control LF -> 1.25 LF.
Exits nonzero if a check fails."""
import os as _os_pin
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os_pin.environ[_v] = "1"  # BLAS thread count changes rounding-level output
import sys
import math
import numpy as np
np.seterr(over="ignore", invalid="ignore")   # warnings would print an absolute script path into the log
from numpy.polynomial.legendre import leggauss
from scipy.special import gammaln, loggamma

FAIL = []
E1 = 0.2475089541         # V11 [A]: E_1 of eq:entropyconstant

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

def corr(K, al, u, Kmax=None):
    """C_{kk'} = int_0^{sqrt u} F_k F_k' for k, k' < Kmax (Gauss-Legendre in r)"""
    Kmax = Kmax or K
    r0 = math.sqrt(u)
    x, w = leggauss(4 * Kmax + 200)
    F = lag_funcs(Kmax, al, 0.5 * r0 * (x + 1))
    return (F * (0.5 * r0 * w)) @ F.T

def chan(nmax, d, xi2, l):
    EF = nmax + (d + 1) / 2
    u0 = 2 * EF * xi2
    R = math.sqrt(u0 * (2 * EF - u0))
    al = l + d / 2 - 1
    K = (nmax - l) // 2 + 1
    mu = 2 * K + al
    P = 2 * mu * u0 - u0 * u0 - al * al
    Om = 4 * math.sqrt(P)
    k = np.arange(K)
    E = 2 * k + al + 1
    Tl = 4 * (K - 1 - k[:-1]) * np.sqrt((k[:-1] + 1) * (k[:-1] + al + 1))      # T_{k,k+1} > 0
    T = np.diag(2 * (E - u0) * (E - mu)) + np.diag(Tl, 1) + np.diag(Tl, -1)
    s = (-1.0) ** np.arange(K)
    A = (-T / Om)[::-1, ::-1] * np.outer(s, s)                                   # corner coordinate j = K-1-k, gauge (-1)^j
    C = corr(K, al, u0)[::-1, ::-1] * np.outer(s, s)
    et = (u0 ** 2 + al ** 2) / (2 * u0)
    Wt = mu - et
    Jt = Wt / 2
    e = mu - 2 * (np.arange(K) + 0.5)
    Jp = int(np.max(np.where(e >= et + 0.1 * Wt)[0]))
    q = math.sqrt(1 - (Jp + 0.5) / Jt)
    s2 = math.sqrt(P / (mu * mu - al * al))
    c2 = (u0 - mu) / math.sqrt(mu * mu - al * al)
    return dict(nmax=nmax, d=d, xi2=xi2, al=al, K=K, mu=mu, u0=u0, R=R, P=P, Om=Om, A=A, C=C, et=et, Wt=Wt, Jt=Jt, Jp=Jp, q=q,
                LF=4 * Wt * s2, phi2=math.atan2(s2, c2), a=np.diag(A, 1), b=np.diag(A))

def regular_class(nmax_list=(100, 200, 400, 800), ds=(2, 3), xis=(0.2, 0.3, 0.5, 0.7, 0.85), ts=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8), b=0.9, eta=0.15):
    out = []
    for nmax in nmax_list:
        for d in ds:
            for xi2 in xis:
                EF = nmax + (d + 1) / 2
                u0 = 2 * EF * xi2
                R = math.sqrt(u0 * (2 * EF - u0))
                seen = set()
                for t in ts:
                    l = max(int(round(t * R - d / 2 + 1)), 0)
                    al = l + d / 2 - 1
                    if l in seen or al < 0.4 or al > b * R or abs(al - u0) < eta * R:
                        continue
                    seen.add(l)
                    ch = chan(nmax, d, xi2, l)
                    if ch['K'] >= 30 and ch['Jt'] >= 15 and (ch['et'] - al - 1) / 2 >= 15:   # asymptotic regime: K >= 30, turning site >= 15 sites from the cut and from the chain end
                        out.append(ch)
    return out

def nu(e):
    return 0.5 * (1 - np.tanh(0.5 * e))

def Gphase(x, LF):
    return x * np.log(LF) - np.imag(loggamma(0.5 + 1j * x))

CH = regular_class()
print('regular bulk class (b = 0.9, eta = 0.15): %d channels, d = 2, 3, xi^2 in {0.2, 0.3, 0.5, 0.7, 0.85}, nmax = 100, ..., 800, K from %d to %d' % (len(CH), min(c['K'] for c in CH), max(c['K'] for c in CH)))

# ---------------------------------------------------------------- [A]
print('[A] lem:tbe-reg(a), (b), prop:tbe-sp-H2: discriminant, slope sum, scale')
worst, worst_bad, slope_err, lf_err, ex_err = 0.0, 0.0, 0.0, 0.0, 0.0
for c in CH:
    K, al, mu, u0, Om, Jt, Jp, q = c['K'], c['al'], c['mu'], c['u0'], c['Om'], c['Jt'], c['Jp'], c['q']
    a, b = c['a'], c['b']
    j = np.arange(1, Jp + 1)
    y = j + 0.5
    disc = 4 * a[j] * a[j - 1] - b[j] ** 2
    worst = max(worst, np.abs(disc - y ** 2 * (1 - y / Jt)).max())
    worst_bad = max(worst_bad, np.abs(disc - y ** 2 * (1 - y / (1.1 * Jt))).max() / K)
    e = mu - 2 * (np.arange(K) + 0.5)
    ex_err = max(ex_err, np.abs(b - 4 * (np.arange(K) + 0.5) * (e - u0) / Om).max() / np.abs(b).max())
    ns = int(math.ceil(K ** (1 / 3)))
    S = sum(1 / math.sqrt(disc[jj - 1]) for jj in range(ns + 1, Jp + 1))
    slope_err = max(slope_err, abs(S - (math.log(4 * Jt / ns) - math.log((1 + q) / (1 - q)))) * min(ns, K / ns))
    lf_err = max(lf_err, abs(c['LF'] - 2 * c['P'] ** 1.5 / (u0 * math.sqrt(mu * mu - al * al))) / c['LF'])
ev_max, ev_sum = 0.0, 0.0
for c in CH:
    a, b, Jp, K = c['a'], c['b'], c['Jp'], c['K']
    for x in (0.0, 1.5):
        j = np.arange(8, Jp + 1)
        t = (x - b[j]) / np.sqrt(a[j] * a[j - 1])
        if np.abs(t).max() >= 1.98:
            continue
        th = np.arccos(t / 2)
        r = np.sqrt(a[j] / a[j - 1])
        ej = np.abs(np.diff(th)) + np.abs(np.diff(r))
        ev_max = max(ev_max, (ej / ((1 + abs(x)) * j[1:] ** -2.0 + 1.0 / K)).max())
        ev_sum = max(ev_sum, ej.sum())
check(ev_max < 10 and ev_sum < 1.5, 'lem:tbe-reg(b): e_j = |theta_j - theta_{j-1}| + |r_j - r_{j-1}| <= %.2f [(1+|x|) j^-2 + 1/K] (8 <= j <= J\', x = 0, 1.5), sum_j e_j <= %.2f' % (ev_max, ev_sum))
check(ex_err < 1e-12, 'exact diagonal b_j = 4 y_j (e_j - u0)/Omega (lem:tbe-block form), relative error %.1e' % ex_err)
check(worst < 3.0 and worst_bad > 3 * worst, 'max_j |4a_j a_{j-1} - b_j^2 - y^2(1 - y/Jt)| = %.3f <= 3 over all channels (j <= J\'); control Jt -> 1.1 Jt: %.1f K (not bounded)' % (worst, worst_bad))
check(slope_err < 5.0, 'slope sum = log(4Jt/n_*) - log((1+q)/(1-q)) + O(1/n_* + n_*/K) with n_* = ceil(K^(1/3)): max (error)*min(n_*, K/n_*) = %.2f' % slope_err)
check(lf_err < 1e-12, 'LF = 4 (mu - e_t) sin 2phi = 2 P^(3/2)/(u0 sqrt(mu^2 - alpha^2)) (prop:tb-LF), relative error %.1e' % lf_err)

# ---------------------------------------------------------------- [B]
print('[B] lem:tbe-turn: lambda_D(x) = log((1+q)/(1-q)) + O(K^(-1/3))')
rows = []
for c in CH:
    K, Jp, q = c['K'], c['Jp'], c['q']
    a, b = c['a'], c['b']
    aa = np.append(a, a[-1])
    for x in (0.0, 1.0, -1.0):
        f = np.zeros(K + 1)
        f[K - 1] = 1.0
        for j in range(K - 1, 0, -1):               # a_j f_{j+1} + a_{j-1} f_{j-1} + b_j f_j = x f_j, f_K = 0
            f[j - 1] = ((x - b[j]) * f[j] - aa[j] * f[j + 1]) / aa[j - 1]
            if abs(f[j - 1]) > 1e100:
                f[j - 1:] /= 1e100
        cth = (x - b[Jp]) / (2 * math.sqrt(a[Jp] * a[Jp - 1]))
        if abs(cth) > 0.98:                                     # site J' not yet elliptic at this x (small K): outside the asymptotic regime
            continue
        flux = a[Jp] * (f[Jp + 1] ** 2 + f[Jp] ** 2 - 2 * cth * f[Jp] * f[Jp + 1]) / math.sqrt(1 - cth ** 2)
        lamD = np.sum(f[Jp + 1:K] ** 2) / flux
        rows.append((c['Jt'], abs(lamD - math.log((1 + q) / (1 - q))), lamD, abs(x)))
R_ = np.array(rows)
e13 = (R_[:, 1] * R_[:, 0] ** (1 / 3)).max()
lo, hi = R_[R_[:, 0] < 40], R_[R_[:, 0] >= 100]
x0 = R_[R_[:, 3] == 0]
x0h = x0[x0[:, 0] >= 100]
check(e13 < 2.6 and hi[:, 1].max() < 0.5 * lo[:, 1].max() and x0h[:, 1].max() < 0.1, 'lambda_D(x), x in {0, +-1}: max |lambda_D - log((1+q)/(1-q))| Jt^(1/3) = %.2f; max error %.3f for Jt < 40, %.3f for Jt >= 100 (x = 0 only, Jt >= 100: %.3f)' % (e13, lo[:, 1].max(), hi[:, 1].max(), x0h[:, 1].max()))
check(x0[:, 2].min() > 0.4, 'control (Dirichlet end, lambda_* = 0): error lambda_D(0) >= %.2f' % x0[:, 2].min())

# ---------------------------------------------------------------- [C], [D], [G]
print('[C]/[D]/[G] lattice, calibration, per-channel entropy over the class')
rC = []
for c in CH:
    x, V = np.linalg.eigh(c['A'])
    lam = np.clip(np.einsum('ij,ij->j', V, c['C'] @ V), 0, 1)
    x2, V2 = np.linalg.eigh(c['A'] * 1 / 1.1)
    lam2 = np.clip(np.einsum('ij,ij->j', V2, c['C'] @ V2), 0, 1)
    comm = np.abs(c['A'] @ c['C'] - c['C'] @ c['A']).max()
    m = np.abs(x) <= 1.5
    m2 = np.abs(x2) <= 1.5
    xs = np.sort(x[np.abs(x) <= 2.5])
    tc = np.trace(c['C']) + 0.5

    def off(LFx):
        v = Gphase(xs, LFx) / np.pi + tc
        return np.abs(v - np.round(v)).max()
    LF, q = c['LF'], c['q']
    S = float(-(lam[(lam > 1e-300) & (lam < 1 - 1e-16)] * np.log(lam[(lam > 1e-300) & (lam < 1 - 1e-16)])).sum()
              - ((1 - lam[(lam > 1e-300) & (lam < 1 - 1e-16)]) * np.log1p(-lam[(lam > 1e-300) & (lam < 1 - 1e-16)])).sum())
    rC.append((c['Jt'], np.abs(lam[m] - nu(2 * np.pi * x[m])).max(), np.abs(lam2[m2] - nu(2 * np.pi * x2[m2])).max(), np.abs(np.diff(Gphase(xs, LF)) / np.pi - 1).max(),
               off(LF), off(1.25 * LF), off(LF * (1 - q) / (1 + q)), comm, abs(S - (np.log(LF) / 6 + E1)), abs(S - (np.log(1.25 * LF) / 6 + E1))))
R_ = np.array(rC)
Kk = R_[:, 0]                                  # the length of the elliptic block, Jt = K - k_t - 1/2 (comparable to K on the class, constants depend on the class)
print('   Jt max|lambda - nu|: %.3f; Jt max spacing err: %.2f; Jt max offset err: %.2f; max |[A,C]| = %.1e' % ((Kk * R_[:, 1]).max(), (Kk * R_[:, 3]).max(), (Kk * R_[:, 4]).max(), R_[:, 7].max()))
check(R_[:, 7].max() < 1e-9, 'exact commutant [Ahat, C~] = 0 (prop:tb-comm(iv)), max %.1e' % R_[:, 7].max())
check((Kk * R_[:, 1]).max() < 0.4, '(CAL)(ii) calibration: Jt max_{|x_r| <= 1.5} |lambda_r - nu(2 pi x_r)| = %.3f <= 0.4' % (Kk * R_[:, 1]).max())
B = Kk >= 60
check(R_[B, 1].mean() * 10 < R_[B, 2].mean(), 'control Omega -> 1.1 Omega (Jt >= 60): mean calibration error %.4f against %.5f' % (R_[B, 2].mean(), R_[B, 1].mean()))
check((Kk * R_[:, 3]).max() < 2.5 and (Kk * R_[:, 4]).max() < 6, '(CAL)(i) phase lattice (|x_r| <= 2.5): Jt max|(G(x_{r+1}) - G(x_r))/pi - 1| = %.2f, Jt max dist(G(x_r)/pi + Tr C + 1/2, Z) = %.2f' % ((Kk * R_[:, 3]).max(), (Kk * R_[:, 4]).max()))
check(R_[B, 4].mean() * 4 < R_[B, 5].mean() and R_[B, 4].mean() * 4 < R_[B, 6].mean(), 'controls (Jt >= 60): mean offset error %.3f; LF -> 1.25 LF: %.3f; turning mass dropped, LF -> LF (1-q)/(1+q): %.3f' % (R_[B, 4].mean(), R_[B, 5].mean(), R_[B, 6].mean()))
check(R_[:, 8].max() < 0.03 and R_[B, 9].mean() > 3 * R_[B, 8].mean(), '(CH) entropy: max |S_l - (log LF_l/6 + E_1)| = %.4f over the class (mean %.4f); control LF -> 1.25 LF: mean %.4f' % (R_[:, 8].max(), R_[:, 8].mean(), R_[B, 9].mean()))

# ---------------------------------------------------------------- [E]
print('[E] lem:tbe-eig: envelope (E\'), mass beyond J\' and off the bulk levels (M\') of the eigenvectors, |x| <= 1.5')
env, tail, nb, ctrl_t = 0.0, 0.0, 0.0, []
for c in CH:
    K, Jp, Jt, mu, et, Wt = c['K'], c['Jp'], c['Jt'], c['mu'], c['et'], c['Wt']
    a, b = c['a'], c['b']
    x, V = np.linalg.eigh(c['A'])
    n1 = 6
    nonbulk = (mu - 2 * (np.arange(K) + 0.5)) < et + 0.5 * Wt

    def stats(u):
        Psi = np.sqrt(a[:Jp + 1]) * np.sqrt(u[1:Jp + 2] ** 2 + u[:Jp + 1] ** 2)
        return Psi[n1:Jp + 1].max() / Psi[n1:Jp + 1].min(), np.sum(u[Jp + 1:] ** 2) / Psi[n1] ** 2, np.sum(u[nonbulk] ** 2) / Psi[n1] ** 2
    for r in np.where(np.abs(x) <= 1.5)[0]:
        s = stats(V[:, r])
        env, tail, nb = max(env, s[0]), max(tail, s[1]), max(nb, s[2])
    # control: corner solution (u_{-1} = 0, u_0 = 1) at a non-eigenvalue between two eigenvalues
    xm = 0.5 * (x[np.searchsorted(x, 0.0) - 1] + x[np.searchsorted(x, 0.0)])
    u = np.zeros(K + 1)
    u[0] = 1.0
    u[1] = (xm - b[0]) * u[0] / a[0]
    for j in range(1, K - 1):
        u[j + 1] = ((xm - b[j]) * u[j] - a[j - 1] * u[j - 1]) / a[j]
    if c['K'] >= 100:
        ctrl_t.append(stats(u[:K])[1])
check(env < 8 and tail < 3 and nb < 8, '(E\'): max over eigenvectors of max|Psi_n|/min|Psi_n| on [n_1, J\'] = %.2f; (tail) sum_{j>J\'} u_j^2/|Psi_{n_1}|^2 <= %.2f; (M\') sum over non-bulk levels / |Psi_{n_1}|^2 <= %.2f' % (env, tail, nb))
check(min(ctrl_t) > 100 * max(tail, 1), 'control: the corner solution at a non-eigenvalue has tail mass / |Psi_{n_1}|^2 >= %.1e (K >= 100) against %.2f for eigenvectors' % (min(ctrl_t), tail))

# ---------------------------------------------------------------- [F]
print('[F] lem:tbe-kernel, lem:tbe-diag: corner kernel and its diagonal')
off_err, dg_err, dg_phi, nrm, ctl_off, ctl_dg, ctl_nrm = 0.0, 0.0, 0.0, 0.0, [], 0.0, []
ratio_off = []
for c in CH:
    K, al, u0, mu = c['K'], c['al'], c['u0'], c['mu']
    N1 = int(K ** 0.5)
    jj = np.arange(N1 + 1)
    D = jj[:, None] - jj[None, :]
    with np.errstate(all='ignore'):
        def parc(ph):
            return np.where(D == 0, 1 - ph / np.pi, -np.sin(ph * D) / (np.pi * D))
    Cw = c['C'][:N1 + 1, :N1 + 1]
    Er = Cw - parc(c['phi2'])
    off_err = max(off_err, np.abs(Er - np.diag(np.diag(Er))).max() * K / N1)
    EE = mu - 2 * (jj + 0.5)
    tp = 0.5 * np.arccos((u0 - EE) / np.sqrt(EE ** 2 - al ** 2))
    dg_err = max(dg_err, K * np.abs(np.diag(Cw) - (1 - 2 * tp / np.pi)).max())
    dg_phi = max(dg_phi, np.abs(np.diag(Er)).max() / (N1 / K))
    nrm = max(nrm, np.linalg.norm(Er, 2) / ((N1 + 1) * N1 / K))
    Eb = Cw - parc(1.1 * c['phi2'])
    ctl_off.append(np.abs(Eb - np.diag(np.diag(Eb))).max() * K / N1)
    ratio_off.append(ctl_off[-1] / (np.abs(Er - np.diag(np.diag(Er))).max() * K / N1))
    ctl_dg = max(ctl_dg, np.abs(np.diag(Cw) - 2 * tp / np.pi).max())
    ctl_nrm.append(np.linalg.norm(Eb, 2) / np.linalg.norm(Er, 2))
check(off_err < 1.0 and dg_err < 2.0 and dg_phi < 1.5 and nrm < 1.0, '(K): off-diagonal |C~_{jj\'} - P_arc| K/N_1 <= %.2f; diagonal: K |C_nn - (1 - 2 t_+(E_n)/pi)| <= %.2f, |C_nn - (1 - 2 phi/pi)| <= %.2f N_1/K (N_1 = sqrt K); ||block - P_arc||/(N_1^2/K) <= %.2f' % (off_err, dg_err, dg_phi, nrm))
check(np.median(ratio_off) > 2 and np.median(ctl_nrm) > 2 and ctl_dg > 0.1, 'controls: angle 2phi -> 1.1 (2phi): median ratio of the off-diagonal error to the true one %.1f, of the block norm error %.1f; diagonal branch 2 t_+/pi: error up to %.2f' % (np.median(ratio_off), np.median(ctl_nrm), ctl_dg))

pair_err, br_err, win_err, ctl_br = 0.0, 0.0, 0.0, 0.0
for c in CH:
    if not (60 <= c['K'] <= 160):
        continue
    K, al, u0, mu = c['K'], c['al'], c['u0'], c['mu']
    Mw = int(K ** 0.5)
    for n in (K - 1, K - 1 - Mw):
        E = 2 * n + al + 1
        s_E = math.sqrt(E * E - al * al)
        res = {}
        for name, u in (('u0', u0), ('uc', E)):
            Cm = corr(K, al, u, Kmax=n + Mw + 4)
            g = Cm[n, n]
            tau = math.acos((u - E) / s_E) / math.pi
            ms = np.array([m for m in range(n - Mw, n + Mw + 1) if m != n])
            th = math.pi * tau
            win = (Cm[n, ms] ** 2).sum()
            pair_err = max(pair_err, abs(g * (1 - g) - tau * (1 - tau)) * math.sqrt(K))
            win_err = max(win_err, abs(win - th * (math.pi - th) / math.pi ** 2) * math.sqrt(K))
            res[name] = (g, tau)
        g0, t0 = res['u0']
        br_err = max(br_err, abs(g0 - (1 - t0)) * K)
        ctl_br = max(ctl_br, abs(g0 - t0))
check(pair_err < 3 and win_err < 3, 'pair-sum identity: sqrt(K) |g(1-g) - tau(1-tau)| <= %.2f at the cuts u0 and E_n; window sum: sqrt(K) |sum_{0<|m-n|<=sqrt K} C_nm^2 - theta(pi - theta)/pi^2| <= %.2f (theta = pi tau = 2 t_+)' % (pair_err, win_err))
check(br_err < 2.0 and ctl_br > 0.1, 'branch (monotone in the cut): K |g - (1 - tau)| <= %.2f at u0; control g = tau misses by up to %.2f' % (br_err, ctl_br))

print('RESULT=' + ('PASS' if not FAIL else 'FAIL (%d)' % len(FAIL)))
sys.exit(1 if FAIL else 0)
