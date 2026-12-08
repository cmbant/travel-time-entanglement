#!/usr/bin/env python3
"""Verifier for the edge strip of the trapped-ball channel law (notes/trap_balls_entropy.tex, subsection 'The edge strip: the near-bulk range'; cited there as V15 [A]--[E]).

Channel l: alpha = l + d/2 - 1, K occupied levels, mu = 2K + alpha, u0 = r0^2, P = 2 mu u0 - u0^2 - alpha^2, beta = mu^2 - alpha^2 = 4K(K+alpha), lambda = P/u0, s = sin 2phi = sqrt(P/beta),
LF = 2 lambda s, J = K - khat the distance of the turning site from the corner (khat = (u0-alpha)^2/(4u0)), Omega = 4 sqrt(P), x_r the eigenvalues of Ahat = -T/Omega, lambda_r the paired eigenvalues of C.
 [A] (exact algebra, lem:tbe-strip-dict) J = lambda/4, LF = 8 J s, s^3 = u0 LF/(2 beta), Lambda = 8 (J/ell_Ai)^{3/2} with ell_Ai = (beta/4u0)^{1/3} (the Airy matching of cor:matching), LF <= 2 lambda <= C K,
     and the corner form |a_j - a_j^MP| <= (mu/2u0)(j+1)^2 s/J, |b_j - b_j^MP| <= (sqrt(beta)/2u0)(j+1)^2 s/J for all j <= K-2; negative control J -> lambda/2.
 [B] (lem:tbe-strip-count) the number of channels R/2 <= alpha < R with LF < E_F^gamma is <= C E_F^{(1+2 gamma)/3}, a vanishing fraction of the strip; negative control: the exponent (1+gamma)/3 is violated.
 [C] (prop:tbe-strip-tail, numerical) the exact identity Omega Btilde Ahat = main term + two commutator terms on the truncated infinite matrix; on the window pairs |k_ln| <= c (1/lambda + 1/(s (l-n))),
     the Hilbert-Schmidt norm of the weighted far block ||Btilde Ahat||_HS^2 = sum_r x_r^2 lambda_r(1-lambda_r), ||Btilde Ahat|| = max |x_r| sqrt(lambda_r(1-lambda_r)); negative control: a non-commuting block (midgap mu + K/3).
 [D] (numerical evidence for (CAL^s)) calibration |lambda_r - nu(2 pi x_r)|, lattice spacing and offset with G(x) = x log LF - arg Gamma(1/2 + i x), against LF; negative controls Omega -> 1.1 Omega, LF -> 1.25 LF.
 [E] (numerical evidence for (CH) on the strip) |S_l - (log LF/6 + E_1)| LF and |Var_l - (log LF + 1 + gamma_E)/(2 pi^2)| LF; negative controls E_1 -> (1+gamma_E)/6, LF -> 1.25 LF.
Exits nonzero if a check fails."""
import sys
import math
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import gammaln, loggamma, digamma
from scipy.integrate import quad

FAIL = []
EG = 0.5772156649015329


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


def chan_data(nmax, d, xi2, l):
    EF, u0, R = setup(nmax, d, xi2)
    al = l + d / 2 - 1
    K = (nmax - l) // 2 + 1
    mu = 2 * K + al
    P = 2 * mu * u0 - u0 * u0 - al * al
    beta = mu * mu - al * al
    LF = 0.0 if P <= 0 else 2 * P ** 1.5 / (u0 * math.sqrt(beta))
    return dict(EF=EF, u0=u0, R=R, al=al, K=K, mu=mu, P=P, beta=beta, LF=LF)


def chan(nmax, d, xi2, l, Nlev=None):
    """C on the occupied levels (and on Nlev >= K levels), the occupied block T, channel data; Gauss-Legendre with nq = 5 N + 500 nodes (checked by [T, C] = 0)."""
    c = chan_data(nmax, d, xi2, l)
    K, al, mu, u0, P = c['K'], c['al'], c['mu'], c['u0'], c['P']
    N = K if Nlev is None else Nlev
    r0 = math.sqrt(u0)
    x, w = leggauss(5 * N + 500)
    F = lag_funcs(N, al, 0.5 * r0 * (x + 1))
    Cf = (F * (0.5 * r0 * w)) @ F.T
    k = np.arange(K)
    E = 2 * k + al + 1
    Tl = -4 * (k[:-1] + 1 - K) * np.sqrt((k[:-1] + 1) * (k[:-1] + al + 1))
    T = np.diag(2 * (E - u0) * (E - mu)) + np.diag(Tl, 1) + np.diag(Tl, -1)
    c.update(Cf=Cf, C=Cf[:K, :K], T=T)
    return c


def eig_pairs(ch, om=1.0):
    Om = 4 * math.sqrt(ch['P']) * om
    w, V = np.linalg.eigh(ch['T'])
    lam = np.clip(np.einsum('ij,ij->j', V, ch['C'] @ V), 0.0, 1.0)
    return -w / Om, lam


def hent(lam):
    lam = lam[(lam > 1e-300) & (lam < 1 - 1e-16)]
    return float(-(lam * np.log(lam) + (1 - lam) * np.log1p(-lam)).sum())


def nu(e):
    return 0.5 * (1 - np.tanh(0.5 * e))


def Gphase(x, LF):
    return x * np.log(LF) - np.imag(loggamma(0.5 + 1j * x))


def pick(nmax, d, xi2, targets):
    """strip channels R/2 <= alpha < R with LF closest to each target"""
    EF, u0, R = setup(nmax, d, xi2)
    best = {}
    for l in range(nmax + 1):
        al = l + d / 2 - 1
        if al >= R or al < 0.5 * R:
            continue
        c = chan_data(nmax, d, xi2, l)
        if c['P'] <= 0 or c['LF'] <= 0:
            continue
        for t in targets:
            if t not in best or abs(math.log(c['LF'] / t)) < abs(math.log(best[t][1] / t)):
                best[t] = (l, c['LF'])
    return [best[t][0] for t in targets if t in best]


H1 = lambda s: np.log1p(np.exp(-2 * np.pi * abs(s))) + 2 * np.pi * abs(s) / (np.exp(2 * np.pi * abs(s)) + 1)
E_1 = -quad(lambda s: H1(s) * digamma(0.5 + 1j * s).real, -40, 40, limit=400, points=[0])[0] / np.pi
check(abs(E_1 - 0.2475089541) < 1e-7, 'E_1 = %.9f (eq:entropyconstant)' % E_1)

CASES = [(1600, 0.3), (1600, 0.5), (1600, 0.7), (3200, 0.3), (3200, 0.7), (12800, 0.3)]
TARGETS = [12, 30, 90, 270, 800]
CH = []   # (nmax, d, xi2, l)
for (nmax, xi2) in CASES:
    for l in pick(nmax, 2, xi2, TARGETS):
        CH.append((nmax, 2, xi2, l))

# ------------------------------------------------------------------ [A]
print('[A] strip dictionary (exact algebra) on %d strip channels, d = 2, alpha in [R/2, R), LF = 12..800' % len(CH))
err_J = err_LF = err_s3 = err_Ai = 0.0
maxLFK = 0.0
ra, rb, ra_ctrl = 0.0, 0.0, 0.0
for (nmax, d, xi2, l) in CH:
    ch = chan(nmax, d, xi2, l)
    K, al, mu, u0, P, beta, LF = ch['K'], ch['al'], ch['mu'], ch['u0'], ch['P'], ch['beta'], ch['LF']
    lam, s = P / u0, math.sqrt(P / beta)
    khat = (u0 - al) ** 2 / (4 * u0)
    J = K - khat
    err_J = max(err_J, abs(J - lam / 4) / J)
    err_LF = max(err_LF, abs(LF - 8 * J * s) / LF, abs(LF - 2 * lam * s) / LF)
    err_s3 = max(err_s3, abs(s ** 3 - u0 * LF / (2 * beta)) / s ** 3)
    ellAi = (beta / (4 * u0)) ** (1 / 3)
    err_Ai = max(err_Ai, abs(LF - 8 * (J / ellAi) ** 1.5) / LF)
    maxLFK = max(maxLFK, LF / K)
    Om = 4 * math.sqrt(P)
    T = ch['T']
    j = np.arange(K - 1)
    kk = K - 1 - j
    aj = np.array([abs(T[kk[i] - 1, kk[i]]) for i in range(K - 1)]) / Om
    bj = -np.diag(T)[K - 1 - np.arange(K)] / Om
    amp = (j + 1) / (2 * s)
    cot2 = (u0 - mu) / math.sqrt(P)
    bmp = -(np.arange(K) + 0.5) * cot2
    ra = max(ra, np.max(np.abs(aj - amp) / ((mu / (2 * u0)) * (j + 1) ** 2 * s / J)))
    rb = max(rb, np.max(np.abs(bj - bmp) / ((math.sqrt(beta) / (2 * u0)) * (np.arange(K) + 1) ** 2 * s / J)))
    ra_ctrl = max(ra_ctrl, np.max(np.abs(aj - (j + 1) / (2 * 1.1 * s)) / ((mu / (2 * u0)) * (j + 1) ** 2 * s / J)))
check(err_J < 1e-9 and err_LF < 1e-12 and err_s3 < 1e-12, 'J = K - khat = lambda/4 (rel. %.1e), LF = 2 lambda s = 8 J s (rel. %.1e), s^3 = u0 LF/(2 beta) (rel. %.1e)' % (err_J, err_LF, err_s3))
check(err_Ai < 1e-12, 'Airy matching: LF = 8 (J/ell_Ai)^{3/2}, ell_Ai = (beta/4u0)^{1/3} (rel. %.1e), the form of cor:matching with u = -J/ell_Ai' % err_Ai)
check(ra <= 1 + 1e-9 and rb <= 1 + 1e-9, 'corner form on all j <= K-2: |a_j - a_j^MP|/[(mu/2u0)(j+1)^2 s/J] <= %.3f, |b_j - b_j^MP|/[(sqrt(beta)/2u0)(j+1)^2 s/J] <= %.3f (the constants are sharp up to the factor)' % (ra, rb))
check(ra_ctrl > 1.5, 'negative control: the Meixner--Pollaczek link with the angle s -> 1.1 s violates the corner form (ratio %.2f > 1)' % ra_ctrl)
check(maxLFK <= 8.0 + 1e-9, 'LF = 8 J s <= 8 J <= 8 K (so LF <= 2 lambda <= 8 K, (S3)): max LF/K = %.3f over the sample' % maxLFK)

# ------------------------------------------------------------------ [B]
print('[B] lem:tbe-strip-count: channels R/2 <= alpha < R with LF < E_F^gamma')
worst = {}
ctrl_ratio = {}
for d in (2, 3):
    for xi2 in (0.3, 0.5, 0.7):
        rows = {}
        for nmax in (10 ** 3, 10 ** 4, 10 ** 5):
            EF, u0, R = setup(nmax, d, xi2)
            l = np.arange(0, nmax + 1)
            al = l + d / 2 - 1
            K = (nmax - l) // 2 + 1
            mu = 2 * K + al
            P = 2 * mu * u0 - u0 * u0 - al * al
            m = (al >= 0.5 * R) & (al < R) & (P > 0)
            LF = 2 * P[m] ** 1.5 / (u0 * np.sqrt(mu[m] ** 2 - al[m] ** 2))
            for g in (0.5, 0.8, 0.95):
                n = int((LF < EF ** g).sum())
                rows[(nmax, g)] = (n / EF ** ((1 + 2 * g) / 3), n / R, n / EF ** ((1 + g) / 3))
        for g in (0.5, 0.8, 0.95):
            worst[(d, xi2, g)] = [rows[(nm, g)][0] for nm in (10 ** 3, 10 ** 4, 10 ** 5)]
            ctrl_ratio[(d, xi2, g)] = [rows[(nm, g)][2] for nm in (10 ** 3, 10 ** 4, 10 ** 5)]
            fr = [rows[(nm, g)][1] for nm in (10 ** 3, 10 ** 4, 10 ** 5)]
            check(fr[0] > fr[1] > fr[2], 'd=%d xi^2=%.1f gamma=%.2f: count/R = %.3f, %.3f, %.3f at nmax = 1e3, 1e4, 1e5 (vanishing fraction); count/E_F^((1+2g)/3) = %.2f, %.2f, %.2f' % ((d, xi2, g) + tuple(fr) + tuple(worst[(d, xi2, g)])))
mx = max(max(v) for v in worst.values())
check(mx < 3.0, 'count <= %.2f E_F^{(1+2 gamma)/3} over d = 2, 3, xi^2 = 0.3, 0.5, 0.7, gamma = 0.5, 0.8, 0.95, nmax <= 1e5' % mx)
check(all(v[2] > v[0] * 1.2 for k_, v in ctrl_ratio.items() if k_[2] == 0.95 and k_[1] != 0.5), 'negative control: against the exponent (1+gamma)/3 the ratio grows with nmax (gamma = 0.95, xi^2 != 1/2)')

# ------------------------------------------------------------------ [C]
print('[C] prop:tbe-strip-tail: the weighted far block of the strip')
rowsC = []
sel = [(1600, 2, 0.3), (1600, 2, 0.5), (1600, 2, 0.7), (3200, 2, 0.3), (3200, 2, 0.7), (12800, 2, 0.3)]
idC = {}
for c in CH:
    idC.setdefault((c[0], c[1], c[2]), []).append(c[3])
id_err, c_I, hsI_max, hs_max, nrm_max, ctrl_min, hs_over, comm_max = 0.0, 0.0, 0.0, 0.0, 0.0, 1e9, 0.0, 0.0
for key in sel:
    for l in idC[key][1:4]:
        nmax, d, xi2 = key
        c0 = chan_data(nmax, d, xi2, l)
        lam0 = c0['P'] / c0['u0']
        W = int(0.06 * lam0) + 6
        N = c0['K'] + W + 2
        ch = chan(nmax, d, xi2, l, Nlev=N)
        K, al, mu, u0, P, beta, LF = ch['K'], ch['al'], ch['mu'], ch['u0'], ch['P'], ch['beta'], ch['LF']
        lam, s, Om = P / u0, math.sqrt(P / beta), 4 * math.sqrt(P)
        Cf, T = ch['Cf'], ch['T']
        comm = np.abs(ch['C'] @ T - T @ ch['C']).max() / np.abs(T).max()
        k = np.arange(N)
        E = 2 * k + al + 1
        U = np.diag(E) - np.diag(np.sqrt((k[:-1] + 1) * (k[:-1] + al + 1)), 1) - np.diag(np.sqrt((k[:-1] + 1) * (k[:-1] + al + 1)), -1)
        Up = U - u0 * np.eye(N)
        Mfull = -(Cf[K:, :K] @ T) / Om                              # rows l = K..N-1 of Btilde Ahat
        F = (Up @ Cf)[K:N - 1, :K]
        jj = K - 1 - np.arange(K)
        main = 2 * (2 * jj + 1)[None, :] * F / Om                   # main term, rows l = K..N-2
        Xp = np.diag(E[:K] - mu)
        XU = np.zeros((K, K))
        for n in range(K - 1):
            XU[n, n + 1] = (E[n] - E[n + 1]) * U[n, n + 1]
            XU[n + 1, n] = (E[n + 1] - E[n]) * U[n + 1, n]
        Bt = Cf[K:, :K]
        com1 = -(Bt @ XU) / Om
        com2 = np.zeros((N - K, K))
        e0 = np.zeros(N - K)
        e0[0] = 1.0
        # last commutator term: single column n = K-1 with entry 2 U_{K,K-1} on row m = K, multiplied by C(1-P) on the left
        com2[:, K - 1] = -(Cf[K:, K:] @ e0) * (E[K] - E[K - 1]) * U[K, K - 1] / Om
        id_err = max(id_err, np.abs((Mfull - com1 - com2)[:-1] - main).max() / np.abs(Mfull).max())
        x, lamr = eig_pairs(ch)
        g = lamr * (1 - lamr)
        hs = float((x ** 2 * g).sum())
        nrm = float(np.max(np.abs(x) * np.sqrt(g)))
        # region I: |E - mu| <= 0.1 lam (window pairs), l - n >= 2
        lidx = np.arange(K, N - 1)
        inI_l = (E[K:N - 1] - mu) <= 0.1 * lam
        inI_n = (mu - E[:K]) <= 0.1 * lam
        L_, N_ = np.meshgrid(lidx, np.arange(K), indexing='ij')
        mask = inI_l[:, None] & inI_n[None, :] & ((L_ - N_) >= 2)
        sig = (L_ - N_).astype(float)
        ratio = np.abs(main) / (1.0 / lam + 1.0 / (s * sig))
        if mask.any():
            c_I = max(c_I, ratio[mask].max())
        hsI = float((main[mask] ** 2).sum())
        hsI_max = max(hsI_max, hsI * s * s / (1 + math.log(lam)))
        hs_over = max(hs_over, hs * s * s / (1 + math.log(ch['EF'])))
        hs_max, nrm_max = max(hs_max, hs), max(nrm_max, nrm)
        Ebad = 2 * (E[:K] - u0) * (E[:K] - (mu + K / 3.0))
        Tl = -2 * (2 * (k[:K - 1] + 1) - (2 * K + K / 3.0)) * np.sqrt((k[:K - 1] + 1) * (k[:K - 1] + al + 1))
        Tbad = np.diag(Ebad) + np.diag(Tl, 1) + np.diag(Tl, -1)
        cbad = np.abs(ch['C'] @ Tbad - Tbad @ ch['C']).max() / np.abs(Tbad).max()
        ctrl_min = min(ctrl_min, cbad)
        comm_max = max(comm_max, comm)
        rI = ratio[mask].max() if mask.any() else float('nan')
        rowsC.append((nmax, xi2, LF, s, lam, comm, hs, nrm, hsI * s * s / (1 + math.log(lam)), rI))
        print('   nmax=%d xi2=%.1f LF=%6.1f s=%.3f lam=%6.1f |[T,C]|=%.0e  ||BA||=%.4f HS^2=%.4f  HS^2 s^2/(1+log EF)=%.4f  region-I HS^2 s^2/(1+log lam)=%.4f  max|k|/(1/lam+1/(s sigma))=%.3f' % (
            nmax, xi2, LF, s, lam, comm, nrm, hs, hs * s * s / (1 + math.log(ch['EF'])), hsI * s * s / (1 + math.log(lam)), rI))
check(id_err < 1e-8, 'exact identity Omega Btilde Ahat = -2 (1-P) U\' C X\' P - Btilde P[X\',U\']P - (1-P) C (1-P) [X\',U\'] P on the truncated matrices: relative error %.1e' % id_err)
check(c_I < 3.0, 'window pairs: |k_ln| <= %.2f (1/lambda + 1/(s (l-n))) (proof of prop:tbe-strip-tail, region I)' % c_I)
check(hs_over < 0.2, 'HS norm: sum_r x_r^2 lambda_r(1-lambda_r) <= %.3f (1 + log E_F)/s^2 (the proved bound has an unspecified C; observed far below, and no growth as s decreases)' % hs_over)
check(nrm_max < 0.12, '||Btilde Ahat|| = max_r |x_r| sqrt(lambda_r (1-lambda_r)) <= %.4f on the strip (lattice value max |x|/(2 cosh pi x) = 0.1055)' % nrm_max)
check(comm_max < 1e-12 and ctrl_min > 1e-4, 'negative control: [T, C] = 0 to %.0e, whereas the block with midgap mu + K/3 (not a commutant) has [T\', C]/||T\'|| >= %.1e' % (comm_max, ctrl_min))

# ------------------------------------------------------------------ [D] + [E]
print('[D]/[E] (CAL^s) and the channel law on the strip, errors times LF')
cal, spc, off, offc, calc, dS, dV, dSc, dSe = [], [], [], [], [], [], [], [], []
for (nmax, d, xi2, l) in CH:
    ch = chan(nmax, d, xi2, l)
    K, LF = ch['K'], ch['LF']
    comm = np.abs(ch['C'] @ ch['T'] - ch['T'] @ ch['C']).max() / np.abs(ch['T']).max()
    assert comm < 1e-9, (nmax, xi2, l, comm)
    x, lam = eig_pairs(ch)
    m = np.abs(x) <= 1.5
    cal.append(LF * np.abs(lam[m] - nu(2 * np.pi * x[m])).max())
    x2, lam2 = eig_pairs(ch, 1.1)
    m2 = np.abs(x2) <= 1.5
    calc.append(LF * np.abs(lam2[m2] - nu(2 * np.pi * x2[m2])).max())
    xs = np.sort(x[np.abs(x) <= 2.5])
    tc = np.trace(ch['C']) + 0.5

    def offe(LFx):
        v = Gphase(xs, LFx) / np.pi + tc
        return np.max(np.abs(v - np.round(v)))
    spc.append(LF * np.abs(np.diff(Gphase(xs, LF)) / np.pi - 1).max())
    off.append(LF * offe(LF))
    offc.append(LF * offe(1.25 * LF))
    S = hent(lam)
    g = lam * (1 - lam)
    dS.append(LF * abs(S - (np.log(LF) / 6 + E_1)))
    dSc.append(LF * abs(S - (np.log(LF) / 6 + (1 + EG) / 6)))
    dSe.append(LF * abs(S - (np.log(1.25 * LF) / 6 + E_1)))
    dV.append(LF * abs(g.sum() - (np.log(LF) + 1 + EG) / (2 * np.pi ** 2)))
LFs = np.array([ch[3] for ch in CH])
cal, spc, off, offc, calc, dS, dV, dSc, dSe = map(np.array, (cal, spc, off, offc, calc, dS, dV, dSc, dSe))
print('   %d strip channels: LF max|lambda_r - nu(2 pi x_r)| <= %.2f, LF*spacing error <= %.2f, LF*offset error <= %.2f, LF |S - (log LF/6 + E_1)| <= %.2f, LF |Var - f(LF)| <= %.2f' % (len(CH), cal.max(), spc.max(), off.max(), dS.max(), dV.max()))
check(cal.max() < 3.0 and spc.max() < 15.0 and off.max() < 40.0, '(CAL^s) numerically: calibration, lattice spacing and offset errors are O(1/LF) on the strip (LF = 12..800, |x_r| <= 1.5, 2.5), with LF, not K, as the scale')
check(np.mean(calc) > 3 * np.mean(cal) and np.mean(offc) > 3 * np.mean(off), 'negative controls: Omega -> 1.1 Omega raises the mean LF*calibration error from %.2f to %.2f; LF -> 1.25 LF raises the mean LF*offset error from %.2f to %.2f' % (np.mean(cal), np.mean(calc), np.mean(off), np.mean(offc)))
check(dS.max() < 2.5 and dV.max() < 3.0, '(CH) on the strip: LF |S_l - (log LF/6 + E_1)| <= %.2f and LF |Var_l - (log LF + 1 + gamma_E)/(2 pi^2)| <= %.2f' % (dS.max(), dV.max()))
check(np.mean(dSc) > 3 * np.mean(dS) and np.mean(dSe) > 2 * np.mean(dS), 'negative controls: E_1 -> (1+gamma_E)/6 gives mean LF*error %.1f, LF -> 1.25 LF gives %.1f, against %.2f' % (np.mean(dSc), np.mean(dSe), np.mean(dS)))

print('RESULT=' + ('PASS' if not FAIL else 'FAIL (%d)' % len(FAIL)))
sys.exit(1 if FAIL else 0)
