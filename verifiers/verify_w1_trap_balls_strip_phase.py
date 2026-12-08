#!/usr/bin/env python3
"""Verifier for the Sturm phase of the strip block (notes/trap_balls_entropy.tex, subsection 'The Sturm phase of the strip block', cited there as V16 [A]--[F]).

Channel l of a ball: alpha, K occupied levels, mu = 2K + alpha, u0 = r0^2, P = 2 mu u0 - u0^2 - alpha^2, beta = mu^2 - alpha^2 = 4K(K+alpha), s = sqrt(P/beta), Jt = P/(4 u0) (the elliptic length),
LF = 8 Jt s, kappa = u0/(K+alpha), varkappa = K/(K+alpha), c = cos 2phi = (u0 - mu)/sqrt(beta), y_j = j + 1/2, Ahat = the block with a_j, b_j of lem:tbe-block.  Everything is computed from the exact (K, alpha, u0).
 [A] (lem:tbe-sp-sym) exact symbol: a_j = (j+1)/(2s) sqrt((1-t_j)(1-varkappa t_j)), b_j = -(y_j/s)(c + sqrt(varkappa) y_j/K), kappa = (c+sqrt(varkappa))^2 + s^2, Jt = s^2 K/kappa, cos theta_j(x) = Cos_j + x xi_j,
     (1-t)(1-varkappa t) - (c + sqrt(varkappa) t)^2 = kappa (t_* - t), D_j = 4 a_j a_{j-1} - b_j^2 <= y^2 (1 - y/Jt) (rho_j <= 0) and |rho_j| s^2 <= C for y <= 3 Jt/4; kappa in [c, C] on the strip.  Negative control: Jt -> 1.1 Jt.
 [B] (lem:tbe-sp-reg, prop:tbe-sp-H2) on n_* <= j <= J' (n_* = ceil(LF^0.4/s), 1 - (J'+1/2)/Jt = 1/4): sin theta_j(0)/s and xi_j y_j/s bounded above and below, the slope sum
     sum 1/sqrt(D_j) = log(4 Jt/n_*) - log((1+q)/(1-q)) + O(1/n_* + n_*/Jt), q = 1/2; negative control: the Meixner--Pollaczek slope (no turning factor).
 [C] (prop:tbe-sp-far) the turning mass lambda_D(x) = sum_{j>J'} f_j^2/N_{J'} of the Dirichlet solution against I = log((1+q)/(1-q)), LF^{1/3} |lambda_D - I| bounded, the hard end (khat/K small, s ~ 1, K << E_F) included; negative control: lambda_* = 0.
 [D] (lem:tbe-sp-margin) the forbidden side: |b_j| - a_j - a_{j-1} - |x| >= (LF/128) tau (tau - 1) for tau = y/Jt >= 1 + max(3 LF^{-2/3}, 256/LF), |x| <= 2; b_j has one sign there.
 [E] (thm:tbe-sp-phase) the phase law: the eigenvalues x_r of Ahat in |x| <= 2.5 satisfy LF max |(G(x_{r+1}) - G(x_r))/pi - 1| <= C and LF (max - min)(G(x_r)/pi - r) <= C', G = x log LF - arg Gamma(1/2 + i x);
     negative controls: LF -> 1.25 LF and the Meixner--Pollaczek value log(2 n_* s) + slope sum without the turning mass.
 [F] (lem:tbe-sp-corner, numerical) the corner angle: the Sturm phase alpha_{n_*}(x) - alpha_{n_*}(x') of the block against (x - x') log(2 n_* s) - arg Gamma + arg Gamma, error (1+M)^2 LF^{-0.4} bounded.
Exits nonzero if a check fails."""
import sys
import math
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.special import loggamma

FAIL = []


def check(ok, msg):
    print(('PASS ' if ok else 'FAIL ') + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def block(K, al, u0, jt_scale=1.0):
    mu = 2 * K + al
    beta = mu * mu - al * al
    P = 2 * mu * u0 - u0 * u0 - al * al
    s = math.sqrt(P / beta)
    Jt = P / (4 * u0)
    Om = 4 * math.sqrt(P)
    j = np.arange(K)
    k = K - 1 - j
    a = 4 * (j[:-1] + 1) * np.sqrt(k[:-1] * (k[:-1] + al)) / Om
    b = -(j + 0.5) * (u0 - mu) / math.sqrt(P) - 8 * (j + 0.5) ** 2 / Om
    return a, b, dict(K=K, al=al, u0=u0, mu=mu, beta=beta, P=P, s=s, Jt=Jt, LF=8 * Jt * s, kap=u0 / (K + al), vk=K / (K + al),
                      c=(u0 - mu) / math.sqrt(beta), khat=(u0 - al) ** 2 / (4 * u0))


def strip_channels(nmax, d, xi2, targets):
    """strip channels R/2 <= alpha < R with LF closest to each target"""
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
            if t not in best or abs(math.log(LF / t)) < abs(math.log(best[t][3] / t)):
                best[t] = (K, al, u0, LF)
    return [v[:3] for v in best.values()]


def Gphase(x, LF):
    return x * np.log(LF) - np.imag(loggamma(0.5 + 1j * x))


def Ifun(q):
    return math.log((1 + q) / (1 - q))


def lamD(a, b, c, x, frac=0.25):
    """sum_{j>J'} f_j^2/N_{J'} for the solution with f_K = 0, f_{K-1} = 1 (fictitious link a_{K-1} = a_{K-2}); 1-(J'+1/2)/Jt = frac"""
    K, Jt = c['K'], c['Jt']
    Jp = int(math.floor((1 - frac) * Jt - 0.5))
    ae = np.concatenate([a, [a[-1]]])
    ratio = (x - b[K - 1]) / ae[K - 2]
    S, jc = 0.0, K - 1
    while jc > Jp + 1:
        S = (S + 1.0) / ratio ** 2
        jc -= 1
        ratio = ((x - b[jc]) - ae[jc] / ratio) / ae[jc - 1]
    S_Jp = (S + 1.0) / ratio ** 2
    aj, ajm = ae[Jp], ae[Jp - 1]
    r = math.sqrt(aj / ajm)
    cth = (x - b[Jp]) / (2 * math.sqrt(aj * ajm))
    if abs(cth) >= 0.999:
        return None, None            # J' is not elliptic at this x (LF too small for the window)
    sth = math.sqrt(1 - cth ** 2)
    P1, P2 = math.sqrt(aj), math.sqrt(aj) * ratio
    N = (r * r * P1 * P1 - 2 * r * cth * P1 * P2 + P2 * P2) / (r * sth)
    q = math.sqrt(1 - (Jp + 0.5) / Jt)
    return S_Jp * ratio ** 2 / N, Ifun(q)


def make_cases():
    cs = []
    for (nmax, d, xi2, T) in [(4000, 2, 0.3, [30, 100, 300]), (20000, 2, 0.3, [30, 100, 300, 1000]), (20000, 3, 0.7, [40, 150, 600]), (200000, 2, 0.35, [40, 200, 1000, 3000]), (50000, 3, 0.4, [100, 1000, 5000]),
                              (20000, 2, 0.5, [30, 100, 300, 1000, 3000]), (20000, 2, 0.49, [60, 400]), (20000, 3, 0.51, [60, 400]), (4000, 2, 0.5, [100, 800])]:
        for (K, al, u0) in strip_channels(nmax, d, xi2, T):
            cs.append((K, al, u0))
    return cs


CASES = make_cases()
print('%d strip channels (d = 2, 3; xi^2 = 0.3 ... 0.7 and 0.5 +- 0.01 (hard end); LF = 30 ... 3000; s from %.3f to 1)' % (len(CASES), min(block(*cs)[2]['s'] for cs in CASES)), flush=True)

# ------------------------------------------------------------------ [A]
print('[A] exact symbol of the strip block')
e_a = e_b = e_k = e_J = e_t = e_c = 0.0
kmin, kmax, vkmax, rho_pos, rho_s2 = 9.0, 0.0, 0.0, 0.0, 0.0
ctrl_pos = 0.0
for cs in CASES:
    a, b, c = block(*cs)
    K, s, kap, vk, cc, Jt = c['K'], c['s'], c['kap'], c['vk'], c['c'], c['Jt']
    j = np.arange(K - 1)
    t = (j + 1) / K
    e_a = max(e_a, np.max(np.abs(a - (j + 1) / (2 * s) * np.sqrt((1 - t) * (1 - vk * t))) / a))
    y = np.arange(K) + 0.5
    e_b = max(e_b, np.max(np.abs(b + (y / s) * (cc + math.sqrt(vk) * y / K)) / (np.abs(b) + 1)))
    jj0 = np.arange(2, K - 1)
    yy0 = jj0 + 0.5
    t0 = yy0 / K
    PiK = np.sqrt((1 - (jj0 + 1) / K) * (1 - jj0 / K) * (1 - vk * (jj0 + 1) / K) * (1 - vk * jj0 / K))
    for xv in (0.0, 1.3):
        lhs = (xv - b[jj0]) / (2 * np.sqrt(a[jj0] * a[jj0 - 1]))
        rhs = yy0 * (cc + math.sqrt(vk) * t0) / (np.sqrt(yy0 ** 2 - 0.25) * np.sqrt(PiK)) + xv * s / (np.sqrt(yy0 ** 2 - 0.25) * np.sqrt(PiK))
        e_c = max(e_c, np.max(np.abs(lhs - rhs)))
    e_k = max(e_k, abs(kap - (cc + math.sqrt(vk)) ** 2 - s * s))
    e_J = max(e_J, abs(Jt - s * s * K / kap) / Jt)
    tt = np.linspace(0, 1, 7)
    e_t = max(e_t, np.max(np.abs((1 - tt) * (1 - vk * tt) - (cc + math.sqrt(vk) * tt) ** 2 - kap * (s * s / kap - tt))))
    kmin, kmax, vkmax = min(kmin, kap), max(kmax, kap), max(vkmax, vk)
    jj = np.arange(1, K - 1)
    D = 4 * a[jj] * a[jj - 1] - b[jj] ** 2
    yy = jj + 0.5
    rho = D - yy ** 2 * (1 - yy / Jt)
    rho_pos = max(rho_pos, np.max(rho / (yy ** 2 * np.abs(1 - yy / Jt) + 1)))
    m = yy <= 0.75 * Jt
    rho_s2 = max(rho_s2, np.max(np.abs(rho[m]) * s * s))
    rho_c = D - yy ** 2 * (1 - yy / (0.9 * Jt))
    ctrl_pos = max(ctrl_pos, np.max(rho_c / (yy ** 2)))
check(e_a < 1e-11 and e_b < 1e-11, 'a_j = (j+1)/(2s) sqrt((1-t)(1-vk t)) (rel. %.1e), b_j = -(y/s)(c + sqrt(vk) y/K) (rel. %.1e)' % (e_a, e_b))
check(e_c < 1e-10, 'cos theta_j(x) = Cos_j + x xi_j with the closed forms of lem:tbe-sp-sym(c) (x = 0, 1.3; abs. %.1e)' % e_c)
check(e_k < 1e-11 and e_J < 1e-11 and e_t < 1e-10, 'kappa = u0/(K+alpha) = (c + sqrt(vk))^2 + s^2 (%.1e), Jt = s^2 K/kappa (rel. %.1e), the linear discriminant kappa (t_* - t) (%.1e)' % (e_k, e_J, e_t))
check(rho_pos < 1e-9, 'D_j <= y^2 (1 - y/Jt) (rho_j <= 0) for all 1 <= j <= K-2: max rho/y^2|1-tau| = %.1e' % rho_pos)
check(rho_s2 < 10, '|rho_j| s^2 <= %.2f for y <= 3 Jt/4' % rho_s2)
check(0.4 < kmin and kmax < 4 and vkmax < 0.99, 'kappa in [%.2f, %.2f], vk <= %.2f on the sample (strip: u0, K+alpha ~ E_F)' % (kmin, kmax, vkmax))
check(ctrl_pos > 0.05, 'negative control: Jt -> 0.9 Jt breaks rho_j <= 0 (max rho_j/y^2 = %.3f)' % ctrl_pos)

# ------------------------------------------------------------------ [B]
print('[B] regular side: data and slope sum on n_* <= j <= Jp (a_1 = 0.4)')
smin, smax, xmin, xmax, eslope, ectrl = 9.0, 0.0, 9.0, 0.0, 0.0, 9.0
for cs in CASES:
    a, b, c = block(*cs)
    K, s, Jt, LF = c['K'], c['s'], c['Jt'], c['LF']
    ns = math.ceil(LF ** 0.4 / s)
    Jp = int(math.floor(0.75 * Jt - 0.5))
    if ns + 5 >= Jp:
        continue
    j = np.arange(ns, Jp + 1)
    y = j + 0.5
    aa = np.sqrt(a[j] * a[j - 1])
    cth = -b[j] / (2 * aa)
    sth = np.sqrt(1 - cth ** 2)
    xi = 1 / (2 * aa)
    smin, smax = min(smin, np.min(sth / s)), max(smax, np.max(sth / s))
    xmin, xmax = min(xmin, np.min(xi * y / s)), max(xmax, np.max(xi * y / s))
    D = 4 * aa ** 2 - b[j] ** 2
    S = np.sum(1 / np.sqrt(D[1:]))
    ref = math.log(4 * Jt / ns) - Ifun(0.5)
    eslope = max(eslope, abs(S - ref) * min(ns, Jt / ns))
    ectrl = min(ectrl, abs(np.sum(1 / y[1:]) - ref))
check(0.3 < smin and smax < 1.0, 'sin theta_j(0)/s in [%.3f, %.3f] on the stretch' % (smin, smax))
check(0.9 < xmin and xmax < 2.5, 'xi_j y_j/s in [%.3f, %.3f] (xi_j = 1/(2 sqrt(a_j a_{j-1})) ~ s/y)' % (xmin, xmax))
check(eslope < 6, '|sum 1/sqrt(D_j) - [log(4 Jt/n_*) - log 3]| min(n_*, Jt/n_*) <= %.2f' % eslope)
check(ectrl > 0.4, 'negative control: the Meixner--Pollaczek slope sum_j 1/y_j (no turning factor) misses by >= %.2f' % ectrl)

# ------------------------------------------------------------------ [C]
print('[C] turning mass lambda_D(x) against I = log 3 (1 - (Jp + 1/2)/Jt = 1/4, Jp = J-prime)')
worst, wctrl, worst_hard, nh, nskip, nrun = 0.0, 9.0, 0.0, 0, 0, 0
for cs in CASES:
    a, b, c = block(*cs)
    for x in (0.0, 1.0, -2.0, 2.0):
        if c['LF'] < 100:
            continue
        lam, I = lamD(a, b, c, x)
        if lam is None:
            nskip += 1
            continue
        w = c['LF'] ** (1 / 3) * abs(lam - I)
        worst, nrun = max(worst, w), nrun + 1
        wctrl = min(wctrl, abs(0.0 - I))
        if c['khat'] < 0.2 * c['K']:
            worst_hard, nh = max(worst_hard, w), nh + 1
check(worst < 3.0, 'LF^{1/3} |lambda_D - I| <= %.2f over %d runs (channels with LF >= 100 x |x| <= 2; %d runs skipped: Jp not elliptic at x)' % (worst, nrun, nskip))
check(nh > 0 and worst_hard < 3.0, 'the hard end (khat < K/5, K << E_F; %d runs): LF^{1/3} |lambda_D - I| <= %.2f' % (nh, worst_hard))
check(wctrl > 1.0, 'negative control: no turning mass (lambda_* = 0) misses by %.2f' % wctrl)

# ------------------------------------------------------------------ [D]
print('[D] forbidden side: the margin |b_j| - a_j - a_{j-1} - |x|')
rmin, signok, ctrl_m = 9.0, True, 0.0
for cs in CASES:
    a, b, c = block(*cs)
    K, Jt, LF = c['K'], c['Jt'], c['LF']
    j = np.arange(1, K - 1)
    y = j + 0.5
    tau = y / Jt
    m = tau >= 1 + max(3 * LF ** (-2 / 3), 128 * 2.0 / LF)
    if not m.any():
        continue
    marg = np.abs(b[j]) - a[j] - a[j - 1] - 2.0
    ref = LF / 128 * tau * (tau - 1)
    rmin = min(rmin, np.min(marg[m] / ref[m]))
    signok &= bool(np.all(np.sign(b[j][m]) == np.sign(b[j][m][0])))
    ctrl_m = max(ctrl_m, np.max(np.abs(b[j][tau > 0.5]) - a[j][tau > 0.5] - a[j - 1][tau > 0.5] - 2.0 < 0))
check(rmin >= 1.0, 'margin >= (LF/128) tau (tau - 1) for tau - 1 >= max(3 LF^{-2/3}, 256/LF), |x| <= 2: min ratio %.2f' % rmin)
check(signok, 'b_j has one sign on the forbidden side')
check(ctrl_m > 0, 'negative control: the margin is negative inside the allowed region (tau > 1/2 includes it)')

# ------------------------------------------------------------------ [E]
print('[E] the phase law of the eigenvalues of Ahat in |x| <= 2.5')
esp, eoff, esp1, eoff1, ctrl_off, ctrl_mp, mt, mc, nm = 0.0, 0.0, 0.0, 0.0, 9.0, 9.0, 0.0, 0.0, 0
for cs in CASES:
    a, b, c = block(*cs)
    if c['K'] > 60000:
        continue
    x = eigh_tridiagonal(b, a, eigvals_only=True, select='v', select_range=(-2.5, 2.5))
    LF = c['LF']
    if len(x) < 3:
        continue
    g = Gphase(x, LF) / math.pi
    r = np.arange(len(x))
    esp, esp1 = max(esp, LF ** (2 / 3) * np.max(np.abs(np.diff(g) - 1))), max(esp1, LF * np.max(np.abs(np.diff(g) - 1)))
    eoff, eoff1 = max(eoff, LF ** (2 / 3) * (np.max(g - r) - np.min(g - r))), max(eoff1, LF * (np.max(g - r) - np.min(g - r)))
    g2 = Gphase(x, 1.25 * LF) / math.pi
    if LF > 300:
        mt, mc, nm = mt + LF * (np.max(g - r) - np.min(g - r)), mc + LF * (np.max(g2 - r) - np.min(g2 - r)), nm + 1
    ns = math.ceil(LF ** 0.4 / c['s'])
    gmp = (x * (math.log(2 * ns * c['s']) + math.log(4 * c['Jt'] / ns) - math.log(3)) - np.imag(loggamma(0.5 + 1j * x))) / math.pi
    ctrl_mp = min(ctrl_mp, (np.max(gmp - r) - np.min(gmp - r)) if LF > 100 else 9.0)
check(esp < 6 and esp1 < 60, 'max |(G(x_{r+1}) - G(x_r))/pi - 1| <= %.2f LF^{-2/3} and <= %.1f/LF (the slope is log LF; the proved rate is LF^{-b_0}, b_0 < 2/9)' % (esp, esp1))
check(eoff < 6 and eoff1 < 60, '(max - min)(G(x_r)/pi - r) <= %.2f LF^{-2/3} and <= %.1f/LF (the offset is a constant: Theta = G + O(LF^{-b_0}))' % (eoff, eoff1))
check(nm > 0 and mc > 3 * mt, 'negative control: LF -> 1.25 LF gives mean LF*spread %.1f against %.1f (LF > 300, %d channels)' % (mc / max(nm, 1), mt / max(nm, 1), nm))
check(ctrl_mp > 0.2, 'negative control: the slope without the turning mass, log(2 n_* s) + sum (the Meixner--Pollaczek value up to Jp) gives spread >= %.2f' % ctrl_mp)

# ------------------------------------------------------------------ [F]
print('[F] corner phase: alpha_{n_*}(x) - alpha_{n_*}(xp) against (x - xp) log(2 n_* s) - arg Gamma + arg Gamma')


def prufer_angle(a, b, x, n):
    """angle of Z_n = S_n^{-1} Psi_n for the regular solution u_{-1} = 0, u_0 = 1 (z1 = sqrt(a_{n-1}) u_n, z2 = (sqrt(a_n) u_{n+1} - cos(theta) sqrt(a_{n-1}) u_n)/sin(theta))"""
    um, uc = 0.0, 1.0
    for j in range(0, n + 1):
        un = ((x - b[j]) * uc - (a[j - 1] * um if j > 0 else 0.0)) / a[j]
        um, uc = (uc, un) if j < n else (um, uc)
        if j == n:
            u_n1 = un
    # after the loop: uc = u_n, u_n1 = u_{n+1}
    cth = (x - b[n]) / (2 * math.sqrt(a[n] * a[n - 1]))
    sth = math.sqrt(1 - cth * cth)
    z1 = math.sqrt(a[n - 1]) * uc
    z2 = (math.sqrt(a[n]) * u_n1 - cth * math.sqrt(a[n - 1]) * uc) / sth
    return math.atan2(z2, z1)


ef, nf, ef_ctrl = 0.0, 0, 9.0
for cs in CASES:
    a, b, c = block(*cs)
    K, s, LF = c['K'], c['s'], c['LF']
    if LF < 1000:
        continue
    ns = math.ceil(LF ** 0.4 / s)
    if ns + 3 >= K - 2:
        continue
    xs = np.linspace(-1.0, 1.0, 21)
    al = np.unwrap([prufer_angle(a, b, x, ns) for x in xs])
    pred = np.array([x * math.log(2 * ns * s) - float(np.imag(loggamma(0.5 + 1j * x))) for x in xs])
    # alpha_n increases like -(Phi_n) : the sign of the lift is fixed by the comparison of the increments
    d_up = (al - al[0]) - (pred - pred[0])
    d_dn = (al - al[0]) + (pred - pred[0])
    err = min(np.max(np.abs(d_up)), np.max(np.abs(d_dn)))
    ef, nf = max(ef, err * LF ** 0.4 / 4.0), nf + 1
    ef_ctrl = min(ef_ctrl, min(np.max(np.abs((al - al[0]) - (pred - pred[0]) * 1.25)), np.max(np.abs((al - al[0]) + (pred - pred[0]) * 1.25))) * LF ** 0.4 / 4.0)
check(nf > 0 and ef < 3.0, 'corner phase: max_{|x| <= 1} |alpha_{n_*}(x) - alpha_{n_*}(-1) -+ [pred(x) - pred(-1)]| LF^0.4/(1+M)^2 <= %.2f over %d channels (LF >= 1000)' % (ef, nf))
check(ef_ctrl > ef, 'negative control: the slope log(2 n_* s) -> 1.25 log(2 n_* s) gives %.2f > %.2f' % (ef_ctrl, ef))

print('FAILED: %d' % len(FAIL) if FAIL else 'ALL CHECKS PASSED')
sys.exit(1 if FAIL else 0)
