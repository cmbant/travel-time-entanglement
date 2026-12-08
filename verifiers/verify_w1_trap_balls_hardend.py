#!/usr/bin/env python3
"""Verifier for the hard end |alpha - u0| < eta R of the ball channels (notes/trap_balls_entropy.tex, sec:tbe-cal, lem:tbe-disc, lem:tbe-stretch, lem:tbe-turn
regimes II, III; cited there as V14 [A]--[E]).

Channel: alpha = l + d/2 - 1, K levels, mu = 2K + alpha, u0 = r0^2, P = 2 mu u0 - u0^2 - alpha^2, Omega = 4 sqrt(P), Wt = mu - e_t = P/(2 u0), Jt = Wt/2 = K - khat,
khat = k_t + 1/2 = (u0 - alpha)^2/(4 u0) (the hard end is khat << E_F), p = i - 1/2 = k + 1/2, y = K - p = j + 1/2, i = k + 1, J' = last corner site with e_j >= e_t + 0.1 Wt, q^2 = 1 - (J'+1/2)/Jt.
Corner block Ahat (gauge (-1)^j) built from the exact commutant T_l; a_j, b_j are its entries.  Channels: d = 2, 3, nmax = 200, 400, 800, u0 chosen so that khat takes the
values 0, 0.3, 1, 3, 10, 30 with both signs of u0 - alpha (u0 = (sqrt(alpha + khat) +- sqrt(khat))^2), alpha/E_F in {0.3, 0.6, 0.8}; finite-size filter K >= 40, khat <= min(0.05 E_F, K/16), alpha <= 0.9 R.
 [A] exact algebra: (sympy) 4p(p+alpha) - (2p+alpha-u0)^2 = 4 u0 (p - khat) and the derivative c_0'; (numerical, 1e-12) lem:tbe-disc, the scaled coefficients and D_0 of regime II, the conversion Omega s_0 khat D_0^(-1/2) dt = dy/(y sqrt(1-y/Jt)) (y = K - khat t, dy = khat dt).
 [B] lem:tbe-stretch: the block on the stretch nu <= i <= K - J' (theta, r, i e_i, i^2 (d_i + |dr_i|), the discriminant to relative p^-2); control: the bound of lem:tbe-reg(b) in j fails there.
 [C] lem:tbe-turn: lambda_D(x) = log((1+q)/(1-q)) + O(K^(-1/3)) (|x| <= 3); regime II: mass of the sites i < 3 khat against I(K - 3 khat); regime III: unit-flux vectors on i <= n_0 and their mass; controls.
 [D] (CAL), (CH) on the hard end: calibration, lattice spacing and offset, commutant, envelope (E'), tail mass, entropy against (1/6) log LF + E_1; controls.
 [E] lem:tbe-kernel on the hard end: corner kernel against the arc kernel and its diagonal; control.
Exits nonzero if a check fails."""
import sys
import math
import numpy as np
import sympy as sp
from numpy.polynomial.legendre import leggauss
from scipy.special import gammaln, loggamma

FAIL = []
E1 = 0.2475089541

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
        big = np.abs(b) > 1e100
        if big.any():
            a[big] /= np.abs(b[big]); ls[big] += np.log(np.abs(b[big])); b[big] /= np.abs(b[big])
        F[k + 1] = b * np.exp(ls)
    return F

def corr(K, al, u):
    r0 = math.sqrt(u)
    x, w = leggauss(4 * K + 200)
    F = lag_funcs(K, al, 0.5 * r0 * (x + 1))
    return (F * (0.5 * r0 * w)) @ F.T

def hchan(nmax, d, l, khat, sgn):
    EF = nmax + (d + 1) / 2
    al = l + d / 2 - 1
    K = (nmax - l) // 2 + 1
    u0 = (sgn * math.sqrt(khat) + math.sqrt(khat + al)) ** 2
    mu = 2 * K + al
    P = 2 * mu * u0 - u0 * u0 - al * al
    Om = 4 * math.sqrt(P)
    k = np.arange(K)
    E = 2 * k + al + 1
    Tl = 4 * (K - 1 - k[:-1]) * np.sqrt((k[:-1] + 1) * (k[:-1] + al + 1))
    T = np.diag(2 * (E - u0) * (E - mu)) + np.diag(Tl, 1) + np.diag(Tl, -1)
    s = (-1.0) ** np.arange(K)
    A = (-T / Om)[::-1, ::-1] * np.outer(s, s)
    et = (u0 ** 2 + al ** 2) / (2 * u0)
    Wt = mu - et
    e = mu - 2 * (np.arange(K) + 0.5)
    Jp = int(np.max(np.where(e >= et + 0.1 * Wt)[0]))
    s2 = math.sqrt(P / (mu * mu - al * al))
    c2 = (u0 - mu) / math.sqrt(mu * mu - al * al)
    a = np.diag(A, 1).copy()
    a = np.append(a, a[-1])
    return dict(nmax=nmax, d=d, EF=EF, al=al, K=K, mu=mu, u0=u0, P=P, Om=Om, A=A, et=et, Wt=Wt, Jt=Wt / 2, kh=(u0 - al) ** 2 / (4 * u0), sg=sgn, Jp=Jp,
                q=math.sqrt(1 - (Jp + 0.5) / (Wt / 2)), LF=4 * Wt * s2, phi2=math.atan2(s2, c2), a=a, b=np.diag(A).copy(), R=math.sqrt(u0 * (2 * EF - u0)))

def make_class():
    out = []
    for nmax in (200, 400, 800, 1600, 3200):
        for d in ((2,) if nmax == 3200 else (2, 3)):
            EF = nmax + (d + 1) / 2
            for f in ((0.3,) if nmax == 3200 else (0.3, 0.6, 0.8)):
                l = max(int(round(f * EF - d / 2 + 1)), 1)
                for khat in (0.0, 0.3, 1.0, 3.0, 10.0, 30.0):
                    for sgn in ((1,) if khat == 0 else (1, -1)):
                        if nmax == 3200 and khat not in (0.0, 1.0, 10.0, 30.0):
                            continue
                        K = (nmax - l) // 2 + 1
                        al = l + d / 2 - 1
                        u0 = (sgn * math.sqrt(khat) + math.sqrt(khat + al)) ** 2
                        R = math.sqrt(max(u0 * (2 * EF - u0), 1e-9))
                        if K >= 40 and khat <= min(0.05 * EF, K / 16) and al <= 0.9 * R and u0 < EF:
                            out.append(hchan(nmax, d, l, khat, sgn))
    return out

def solve_f(c, x):
    K, a, b = c['K'], c['a'], c['b']
    f = np.zeros(K + 1)
    f[K - 1] = 1.0
    for j in range(K - 1, 0, -1):
        f[j - 1] = ((x - b[j]) * f[j] - a[j] * f[j + 1]) / a[j - 1]
        if abs(f[j - 1]) > 1e100:
            f[j - 1:] /= 1e100
    return f

def flux(c, f, j, x):
    a, b = c['a'], c['b']
    ct = (x - b[j]) / (2 * math.sqrt(a[j] * a[j - 1]))
    return a[j] * (f[j + 1] ** 2 + f[j] ** 2 - 2 * ct * f[j] * f[j + 1]) / math.sqrt(1 - ct * ct), ct

def Ifun(y1, Jt):
    q = math.sqrt(max(1 - y1 / Jt, 0.0))
    return math.log((1 + q) / (1 - q))

def nu(e):
    return 0.5 * (1 - np.tanh(0.5 * e))

def Gphase(x, LF):
    return x * np.log(LF) - np.imag(loggamma(0.5 + 1j * x))

K0 = 10
CH = make_class()
print('hard end class: %d channels, d = 2, 3, nmax = 200, ..., 3200, K from %d to %d, khat from %.2f to %.1f' % (len(CH), min(c['K'] for c in CH), max(c['K'] for c in CH),
      min(c['kh'] for c in CH), max(c['kh'] for c in CH)))

# ---------------------------------------------------------------- [A]
print('[A] exact algebra of the hard end')
p, al_, u0_, kh_ = sp.symbols('p alpha u0 khat', positive=True)
lhs = 4 * p * (p + al_) - (2 * p + al_ - u0_) ** 2
check(sp.expand(lhs.subs(kh_, (u0_ - al_) ** 2 / (4 * u0_)) - 4 * u0_ * (p - (u0_ - al_) ** 2 / (4 * u0_))) == 0, 'sympy: 4p(p+alpha) - (2p+alpha-u0)^2 = 4 u0 (p - khat), khat = (u0-alpha)^2/(4 u0)')
c0 = -(2 * p + al_ - u0_) / (2 * sp.sqrt(p * (p + al_)))
c0p = (al_ ** 2 - u0_ * (2 * p + al_)) / (4 * (p * (p + al_)) ** sp.Rational(3, 2))
pts = [(sp.Rational(37, 3), sp.Rational(101, 7), sp.Rational(90, 7)), (sp.Rational(5, 2), sp.Rational(400, 3), sp.Rational(250, 3)), (sp.Rational(1000, 3), sp.Rational(12, 5), sp.Rational(7, 2))]
dmax = max(abs(sp.N((sp.diff(c0, p) - c0p).subs({p: a1, al_: a2, u0_: a3}), 30)) for a1, a2, a3 in pts)
check(dmax < 1e-25, "sympy: c_0'(p) = (alpha^2 - u0 (2p+alpha))/(4 (p(p+alpha))^(3/2)), c_0 = cos of the classical angle, sin^2 = u0 (p-khat)/(p(p+alpha)); max difference %.1e at 3 points" % dmax)
err_disc, err_sc, err_D, err_conv, worst_eps, sgn_ok = 0.0, 0.0, 0.0, 0.0, 0.0, True
for c in CH:
    K, al, u0, mu, Om, Jt, kh = c['K'], c['al'], c['u0'], c['mu'], c['Om'], c['Jt'], c['kh']
    a, b = c['a'], c['b']
    i = np.arange(2, K)
    j = K - i
    pp, y = i - 0.5, j + 0.5
    Pi = np.sqrt((pp ** 2 - 0.25) * ((pp + al) ** 2 - 0.25))
    eps = 1 - Pi / (pp * (pp + al))
    rhs = 64 * u0 * y ** 2 * (pp - kh) - 64 * y ** 2 * pp * (pp + al) * eps - 16 * Pi
    lh = Om ** 2 * (4 * a[j] * a[j - 1] - b[j] ** 2)
    err_disc = max(err_disc, np.abs(lh - rhs).max() / np.abs(lh).max())
    worst_eps = max(worst_eps, (eps * 2 * pp ** 2).max())
    sgn_ok = sgn_ok and (eps >= -1e-15).all()
    if kh >= 1:                                                     # regime II scaled forms, i = khat t, h = 1/khat, s0 = 1/(4 K sqrt(alpha khat)); b_i of T is -Omega b_j
        h = 1 / kh
        g1, g3, sg = kh / K, math.sqrt(kh / u0), (1 if u0 > al else -1)
        ii = np.arange(1, 4 * int(kh))
        t = ii * h
        sa = (1 - g1 * t) * np.sqrt(t) * np.sqrt(1 + kh * t / al)
        sb = 2 * sg * math.sqrt(u0 / al) * (1 - g1 * t + g1 * h / 2) * (1 - sg * g3 * (t - h / 2))
        s0 = 1 / (4 * K * math.sqrt(al * kh))
        jj = K - ii
        err_sc = max(err_sc, np.abs(a[jj - 1] * Om * s0 - sa).max(), np.abs(-b[jj] * Om * s0 - sb).max())
        tt = np.linspace(1.05, 3.5, 40)
        sa0 = (1 - g1 * tt) * np.sqrt(tt) * np.sqrt(1 + kh * tt / al)
        sb0 = 2 * sg * math.sqrt(u0 / al) * (1 - g1 * tt) * (1 - sg * g3 * tt)
        D0 = 4 * sa0 ** 2 - sb0 ** 2
        err_D = max(err_D, np.abs(D0 - 4 * u0 / al * (1 - g1 * tt) ** 2 * (tt - 1)).max())
        yy = K - kh * tt
        err_conv = max(err_conv, np.abs(Om * s0 / np.sqrt(D0) * yy * np.sqrt(1 - yy / Jt) - 1).max())
check(err_disc < 1e-11 and sgn_ok and worst_eps <= 1.0, 'lem:tbe-disc: Omega^2 (4 a_i a_{i-1} - b_i^2) = 64 u0 y^2 (p - khat) - 64 y^2 p(p+alpha) eps_i - 16 Pi_i, 0 <= eps_i <= 1/(2p^2) (all i, all channels): relative error %.1e, max 2 p^2 eps = %.3f' % (err_disc, worst_eps))
check(err_sc < 1e-11 and err_D < 1e-11 and err_conv < 1e-11, 'regime II (khat >= 1): a_i = 4K sqrt(alpha khat) a_s(i/khat), b_i = 4K sqrt(alpha khat) b_s(i/khat, 1/khat) (error %.1e); D_0 = (4 u0/alpha)(1 - khat t/K)^2 (t - 1) (%.1e); Omega s_0 D_0^(-1/2) = 1/(y sqrt(1 - y/Jt)), y = K - khat t, so Omega s_0 khat D_0^(-1/2) dt = dy/(y sqrt(1 - y/Jt)) (relative %.1e)' % (err_sc, err_D, err_conv))
fake = 0.0
for c in CH[:20]:
    K, Om = c['K'], c['Om']
    i = np.arange(2, K)
    j = K - i
    lh = Om ** 2 * (4 * c['a'][j] * c['a'][j - 1] - c['b'][j] ** 2)
    fake = max(fake, np.abs(lh - 64 * c['u0'] * (j + 0.5) ** 2 * (i - 0.5 - 1.1 * c['kh'])).max() / np.abs(lh).max())
check(fake > 1e-3, 'control: the turning point khat -> 1.1 khat in the main term of lem:tbe-disc is rejected (relative error up to %.1e, against 1e-11)' % fake)

# ---------------------------------------------------------------- [B]
print('[B] lem:tbe-stretch: the block between 3 khat and the regular side')
mx_ie, mx_d, mx_rel, th_lo, th_hi, r_lo, r_hi, mx_vr, reg_rho, st_rho = 0.0, 0.0, 0.0, 9.0, 0.0, 9.0, 0.0, 0.0, 0.0, 0.0
fam = {}
for c in CH:
    K, Jt, kh, Jp, a, b = c['K'], c['Jt'], c['kh'], c['Jp'], c['a'], c['b']
    nu0, im = int(math.ceil(3 * max(kh, K0))), K - Jp
    if nu0 >= im - 5:
        continue
    ii = np.arange(nu0, im + 1)
    j = K - ii
    y = j + 0.5
    disc = 4 * a[j] * a[j - 1] - b[j] ** 2
    rho = disc - y ** 2 * (1 - y / Jt)
    jr = np.arange(1, Jp + 1)
    reg_rho = max(reg_rho, np.abs(4 * a[jr] * a[jr - 1] - b[jr] ** 2 - (jr + .5) ** 2 * (1 - (jr + .5) / Jt)).max())
    st_rho = max(st_rho, np.abs(rho).max())
    mx_rel = max(mx_rel, (np.abs(rho / (y ** 2 * (1 - y / Jt))) * (ii - 0.5) ** 2).max())
    for x in (0.0, 3.0):
        th = np.arccos((x - b[j]) / (2 * np.sqrt(a[j] * a[j - 1])))
        r = np.sqrt(a[j] / a[j - 1])
        e = np.abs(np.diff(th)) + np.abs(np.diff(r))
        dd = np.abs(th[2:] - 2 * th[1:-1] + th[:-2]) + np.abs(np.diff(r))[1:]
        mx_ie = max(mx_ie, (ii[1:] * e).max())
        mx_d = max(mx_d, (ii[2:] ** 2 * dd).max())
        th_lo, th_hi, r_lo, r_hi = min(th_lo, th.min()), max(th_hi, th.max()), min(r_lo, r.min()), max(r_hi, r.max())
        if x == 0.0 and c['d'] == 2 and abs(c['kh'] - 1) < 1e-6 and c['sg'] == 1 and abs(c['al'] / c['EF'] - 0.3) < 0.02:
            fam[c['nmax']] = (K, (e * K).max())          # the regular-side bound e_j <= C (j^-2 + 1/K) would make e K bounded
    f = solve_f(c, 0.0)
    N_top, _ = flux(c, f, Jp, 0.0)
    N_bot, _ = flux(c, f, K - nu0, 0.0)
    mx_vr = max(mx_vr, abs(N_bot / N_top - 1) * nu0)
    mass = np.sum(f[Jp + 1:K - nu0 + 1] ** 2) / N_top
    pred = Ifun(Jp + 0.5, Jt) - Ifun(K - nu0 + 0.5, Jt)
    c['stretch_err'] = abs(mass - pred) * math.sqrt(c['EF'] * nu0)
check(th_lo > 0.6 and th_hi < math.pi - 0.6 and 0.98 < r_lo and r_hi < 1.02, 'lem:tbe-stretch (S1): theta_i in [%.2f, %.2f] subset [0.6, pi - 0.6] and r_i in [%.3f, %.3f] for nu <= i <= K - J\', |x| <= 3, nu = ceil(3 max(khat, 10))' % (th_lo, th_hi, r_lo, r_hi))
check(mx_ie < 1.5 and mx_d < 3, 'lem:tbe-stretch (S2): e_i = |theta_i - theta_{i-1}| + |r_i - r_{i-1}| <= %.2f / i and d_i + |dr_i| <= %.2f / i^2' % (mx_ie, mx_d))
check(mx_rel < 1 and st_rho > 3 * reg_rho, 'discriminant: |4a_i a_{i-1} - b_i^2 - y^2 (1 - y/Jt)| / (y^2 (1 - y/Jt)) <= %.2f p^-2 on the stretch; the additive error is <= %.1f on the regular side j <= J\' but up to %.1f on the stretch (so lem:tbe-reg(a) does not extend)' % (mx_rel, reg_rho, st_rho))
ks = sorted(fam)
check(len(ks) >= 2 and fam[ks[-1]][1] > 1.5 * fam[ks[0]][1], 'control: the regular-side form e_j <= C (j^-2 + 1/K) fails on the stretch: max e_j K grows with K (d = 2, khat = 1: K = %s, e K = %s), as 1/i not 1/K' % ([fam[k][0] for k in ks], ['%.1f' % fam[k][1] for k in ks]))
sv = max(c['stretch_err'] for c in CH if 'stretch_err' in c)
check(mx_vr < 3 and sv < 4, 'flux N_nu = N_J\' (1 + O(1/nu)): nu |N_nu/N_J\' - 1| <= %.2f; stretch mass = N_J\' [I(J\'+1/2) - I(K-nu+1/2) + O((E_F nu)^(-1/2))]: error x sqrt(E_F nu) <= %.2f' % (mx_vr, sv))

# ---------------------------------------------------------------- [C]
print('[C] lem:tbe-turn at the hard end: lambda_D, regime II mass, regime III compactness')
rows = []
for c in CH:
    K, Jp, q, Jt = c['K'], c['Jp'], c['q'], c['Jt']
    for x in (0.0, 1.0, -1.0, 3.0):
        f = solve_f(c, x)
        N, ct = flux(c, f, Jp, x)
        if abs(ct) > 0.98:
            continue
        lam = np.sum(f[Jp + 1:K] ** 2) / N
        rows.append((K, abs(lam - math.log((1 + q) / (1 - q))), lam, abs(x), c['kh'], c['EF']))
R_ = np.array(rows)
e13 = (R_[:, 1] * R_[:, 0] ** (1 / 3)).max()
check(e13 < 2.0 and R_[R_[:, 0] >= 400, 1].max() < 0.5 * R_[R_[:, 0] < 120, 1].max(), 'lambda_D(x) = log((1+q)/(1-q)) + O(K^(-1/3)), |x| <= 3, khat in [0, 30]: max error x K^(1/3) = %.3f; max error %.4f for K < 120, %.4f for K >= 400 (%d values)' % (e13, R_[R_[:, 0] < 120, 1].max(), R_[R_[:, 0] >= 400, 1].max(), len(R_)))
check(R_[:, 2].min() > 0.3, 'control (Dirichlet end, lambda_* = 0): lambda_D >= %.2f over the class' % R_[:, 2].min())
e2, c2a, c2b, mass3, cmp3 = [], [], [], {}, {}
for c in CH:
    K, Jt, kh, a, b, EF = c['K'], c['Jt'], c['kh'], c['a'], c['b'], c['EF']
    f = solve_f(c, 0.0)
    if kh >= K0:                                                    # regime II: sites i < m = ceil(3 khat), Lemma turnmass up to t = 3
        m = int(math.ceil(3 * kh))
        N, _ = flux(c, f, K - m, 0.0)
        mass = np.sum(f[K - m + 1:K] ** 2) / N
        e2.append(abs(mass - Ifun(K - m + 0.5, Jt)) * math.sqrt(EF))
        c2a.append(mass * math.sqrt(EF))                            # control: no turning end, I = 0
        c2b.append(abs(mass - Ifun(K - m + 0.5, K - 1.2 * kh)) * math.sqrt(EF))   # control: turning point at khat -> 1.2 khat
    else:                                                           # regime III: i <= n_0 = 3 K_0
        n0 = 3 * K0
        N, _ = flux(c, f, K - n0, 0.0)
        Psi = np.array([math.sqrt(c['a'][K - i]) * np.hypot(f[K - i + 1], f[K - i]) for i in range(1, n0 + 1)])
        key = (round(kh, 1), c['sg'])
        cmp3.setdefault(key, []).append(max((Psi / math.sqrt(N)).max(), (math.sqrt(N) / Psi).max()))
        mass3.setdefault(key, []).append(np.sum(f[K - n0 + 1:K] ** 2) / N * math.sqrt(EF))
check(len(e2) >= 8 and max(e2) < 1.0, 'regime II (khat >= 10; %d channels): mass of the sites i < 3 khat / flux = I(K - 3 khat) + O(khat^(1/6) E_F^(-1/2)): max error x sqrt(E_F) = %.2f' % (len(e2), max(e2)))
check(min(c2a) > 10 * max(e2) / math.sqrt(1) * 0.1 and np.mean(c2b) > 2 * np.mean(e2), 'controls: no turning end (I = 0) gives mass x sqrt(E_F) >= %.1f; turning point khat -> 1.2 khat: mean error x sqrt(E_F) %.2f against %.2f' % (min(c2a), np.mean(c2b), np.mean(e2)))
spread = max(max(v) / min(v) for v in cmp3.values())
check(max(max(v) for v in mass3.values()) < 80 and spread < 3, 'regime III (khat < 10): the unit-flux vectors |Psi_i| (i <= 30) are comparable to sqrt(flux) with a constant depending only on khat (max over the class %.0f; for each (khat, sign of u0 - alpha) the values over nmax, d agree within a factor %.2f); mass of the sites i < 30 / flux <= %.1f E_F^(-1/2)' % (max(max(v) for v in cmp3.values()), spread, max(max(v) for v in mass3.values())))

# ---------------------------------------------------------------- [D], [E]
print('[D]/[E] (CAL), (CH), envelope and corner kernel on the hard end')
rD, env, tail, off_e, dg_e, nrm_e = [], 0.0, 0.0, 0.0, 0.0, 0.0
for c in CH:
    K, Jp, Jt, mu, et, Wt, al, u0, EF = c['K'], c['Jp'], c['Jt'], c['mu'], c['et'], c['Wt'], c['al'], c['u0'], c['EF']
    A = c['A']
    C = corr(K, al, u0)[::-1, ::-1] * np.outer((-1.0) ** np.arange(K), (-1.0) ** np.arange(K))
    x, V = np.linalg.eigh(A)
    lam = np.clip(np.einsum('ij,ij->j', V, C @ V), 0, 1)
    x2, V2 = np.linalg.eigh(A / 1.1)
    lam2 = np.clip(np.einsum('ij,ij->j', V2, C @ V2), 0, 1)
    m, m2 = np.abs(x) <= 1.5, np.abs(x2) <= 1.5
    xs = np.sort(x[np.abs(x) <= 2.5])
    tc = np.trace(C) + 0.5
    LF, q = c['LF'], c['q']

    def off(L_):
        v = Gphase(xs, L_) / np.pi + tc
        return np.abs(v - np.round(v)).max()
    ok = (lam > 1e-300) & (lam < 1 - 1e-16)
    S = float(-(lam[ok] * np.log(lam[ok])).sum() - ((1 - lam[ok]) * np.log1p(-lam[ok])).sum())
    rD.append((Jt, np.abs(lam[m] - nu(2 * np.pi * x[m])).max(), np.abs(lam2[m2] - nu(2 * np.pi * x2[m2])).max(), np.abs(np.diff(Gphase(xs, LF)) / np.pi - 1).max(), off(LF), off(1.25 * LF),
               off(LF * (1 - q) / (1 + q)), np.abs(A @ C - C @ A).max(), abs(S - (np.log(LF) / 6 + E1)), abs(S - (np.log(1.25 * LF) / 6 + E1))))
    a, b = c['a'], c['b']
    nonbulk = (mu - 2 * (np.arange(K) + 0.5)) < et + 0.5 * Wt
    n1 = 6
    for r in np.where(np.abs(x) <= 1.5)[0]:
        u = V[:, r]
        Psi = np.sqrt(a[:Jp + 1]) * np.sqrt(u[1:Jp + 2] ** 2 + u[:Jp + 1] ** 2)
        env = max(env, Psi[n1:Jp + 1].max() / Psi[n1:Jp + 1].min())
        tail = max(tail, np.sum(u[Jp + 1:] ** 2) / Psi[n1] ** 2, np.sum(u[nonbulk] ** 2) / Psi[n1] ** 2)
    N1 = int(K ** 0.5)
    jj = np.arange(N1 + 1)
    Dm = jj[:, None] - jj[None, :]
    with np.errstate(all='ignore'):
        Parc = np.where(Dm == 0, 1 - c['phi2'] / np.pi, -np.sin(c['phi2'] * Dm) / (np.pi * Dm))
    Er = C[:N1 + 1, :N1 + 1] - Parc
    off_e = max(off_e, np.abs(Er - np.diag(np.diag(Er))).max() * K / N1)
    dg_e = max(dg_e, np.abs(np.diag(Er)).max() / (N1 / K))
    nrm_e = max(nrm_e, np.linalg.norm(Er, 2) / ((N1 + 1) * N1 / K))
R_ = np.array(rD)
Jk = R_[:, 0]
B_ = Jk >= 60
print('   Jt max|lambda - nu|: %.3f; Jt max spacing err: %.2f; Jt max offset err: %.2f; max |[A,C]| = %.1e' % ((Jk * R_[:, 1]).max(), (Jk * R_[:, 3]).max(), (Jk * R_[:, 4]).max(), R_[:, 7].max()))
check(R_[:, 7].max() < 1e-9, 'exact commutant [Ahat, C~] = 0 (prop:tb-comm(iv)) on the hard end, max %.1e' % R_[:, 7].max())
check((Jk * R_[:, 1]).max() < 0.5, '(CAL)(ii): Jt max_{|x_r| <= 1.5} |lambda_r - nu(2 pi x_r)| = %.3f <= 0.5 over %d channels (khat from 0 to 30)' % ((Jk * R_[:, 1]).max(), len(R_)))
check(R_[B_, 1].mean() * 10 < R_[B_, 2].mean(), 'control Omega -> 1.1 Omega (Jt >= 60): mean calibration error %.4f against %.5f' % (R_[B_, 2].mean(), R_[B_, 1].mean()))
check((Jk * R_[:, 3]).max() < 3 and (Jk * R_[:, 4]).max() < 8, '(CAL)(i): Jt max|(G(x_{r+1}) - G(x_r))/pi - 1| = %.2f, Jt max dist(G(x_r)/pi + Tr C + 1/2, Z) = %.2f (|x_r| <= 2.5)' % ((Jk * R_[:, 3]).max(), (Jk * R_[:, 4]).max()))
check(R_[B_, 4].mean() * 4 < R_[B_, 5].mean() and R_[B_, 4].mean() * 4 < R_[B_, 6].mean(), 'controls (Jt >= 60): mean offset error %.3f; LF -> 1.25 LF: %.3f; turning mass dropped, LF -> LF (1-q)/(1+q): %.3f' % (R_[B_, 4].mean(), R_[B_, 5].mean(), R_[B_, 6].mean()))
check(R_[:, 8].max() < 0.04 and R_[B_, 9].mean() > 3 * R_[B_, 8].mean(), '(CH): max |S_l - (log LF_l/6 + E_1)| = %.4f over the hard end (mean %.4f); control LF -> 1.25 LF: mean %.4f' % (R_[:, 8].max(), R_[:, 8].mean(), R_[B_, 9].mean()))
check(env < 12 and tail < 12, '(E\'), (M\'), tail: max|Psi_n|/min|Psi_n| on [n_1, J\'] <= %.2f; sum_{j>J\'} u_j^2/|Psi_{n_1}|^2 and the mass on non-bulk levels <= %.2f (|x| <= 1.5)' % (env, tail))
check(off_e < 1.5 and dg_e < 2 and nrm_e < 1, 'lem:tbe-kernel: off-diagonal |C~_{jj\'} - P_arc| K/N_1 <= %.2f; diagonal |C_nn - (1 - 2 phi/pi)| <= %.2f N_1/K; ||block - P_arc||/(N_1^2/K) <= %.2f (N_1 = sqrt K)' % (off_e, dg_e, nrm_e))

print('RESULT=' + ('PASS' if not FAIL else 'FAIL (%d)' % len(FAIL)))
sys.exit(1 if FAIL else 0)
