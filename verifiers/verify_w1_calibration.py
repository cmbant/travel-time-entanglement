#!/usr/bin/env python3
"""Verifier for notes/calibration.tex: calibration |<u,Cu> - nu(2 pi x)| <= C L^{-1}[(1+|x|)^{5/2} + (1+|x|)^2 log L + (log L)^{3/2}]
(thm:calone; the corner comparison thm:sharpcorner it uses, and the near-corner piece, are checked in verify_w1_corner_comparison.py) on two-Dirichlet-end chains with (S_2), and the exponents of notes/far_weight_higher.tex that it feeds (exact rational).
Chains: the paper's Definition def:tt (a_n = A(n/L) links n,n+1, b_n = B(n/L), N = L, a_0 := a_1, a_N := a_{N-1}, mu_F mid-gap, cut n0 = cut*L, J = n0-1,
fictitious link a^A_J = (g_0+g_1) a_0/Omega_T).  'gen': A = 1+0.3 sin(2s+0.4)+0.2 s, B = 0.3 cos(s+0.7), mu = 0.2, cut 1/2; 'gen2': A = 1.2+0.4 cos 3s+0.1 s^2,
B = 0.2 sin 2s-0.1, mu = 0.1, cut 0.4; 'kink': gen with an interior kink in A (S_1 only).  Corner coordinate j = n0-n; MP = Meixner-Pollaczek block of angle phi.
  [1] exact identities: eq:calid; Ahat formulas (R1) = the block of gH+Hg; eq:calUps; Cauchy-chord identity and inversion t(-tau) = Lambda^2/t(tau) (lem:c1map).
  [2] lem:calinputs up to J (numerical evidence): L|Delta dtheta|, |Delta^2 dtheta|/(L^-2+(1+|x|)i^-2 L^-1) flat; negative control: an interior kink breaks |Delta^2 a-hat| <= C omega_i.
  [3] lem:calphase up to J (eq:calphase) and lem:c1angles (slope matching, rho ratio); negative: without the MP subtraction j L|theta^A_j(0)-theta_n| grows like L.
  [4] lem:calprufer up to J: L max|d alpha - vartheta|, L max|R~u/R~v-1|, L max sqrt(k)|u_k-u^W_k|/a flat in L.
  [5] lem:c1phase: conformal phase law and Sturm locking L|Psi_k - l pi - x log(t_k/Lambda) - eps_k| flat, L|Psi_J - l pi| bounded; image phase
      sin(alpha_m+Psi_k) = -sin(B'+x log t^-_k - eps_k) + O(1/L), negative control: the opposite sign is off by O(1).
  [6] assembly: eq:calassy to rounding; far part F = T_2+T_3+T_4: L||F||/a, L||T_4||/a flat in L (L = 200..1600).
  [7] thm:calone: L max over |x_r|<=2.5 of the calibration error flat in L (L = 200..1600) and below the bound with C = 1.
  [8] exponents, exact rational arithmetic: optimum over c in (0,1/2) of min(1-7c/2, 2kc, phase, 1-c) for the sharp phase 1-2c (proved on this class:
      sharp_phase.tex, thm:sharpS2; the exponents of far_weight_higher.tex, cor:exponents: 4k/(4k+7), k = 4 resting on rem:k4) and, as a comparison only, the paper's
      phase 1/3-4c (superseded on this class); Renyi thresholds n > 1/b.
Exits nonzero on failure.  Runs in under 60 s.
"""
import sys
from fractions import Fraction as Fr
import numpy as np
from scipy.special import loggamma

FAIL = []


def check(ok, msg):
    print(('PASS ' if ok else 'FAIL ') + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def tiny(x, floor=1e-12):
    # rounding-level residuals are printed as a bound, so the log does not depend on BLAS/thread rounding
    return '< %.0e' % floor if abs(x) < floor else '%.1e' % abs(x)


def flat(v, tol=1.6): return max(v) / min(v) < tol


def bdd(v, B, g=1.5): return max(v) < B and v[-1] <= g * v[0]     # bounded, and not growing with L


PROF = {'gen': (lambda s: 1 + 0.3 * np.sin(2 * s + 0.4) + 0.2 * s, lambda s: 0.3 * np.cos(s + 0.7), 0.2, 0.5),
        'gen2': (lambda s: 1.2 + 0.4 * np.cos(3 * s) + 0.1 * s ** 2, lambda s: 0.2 * np.sin(2 * s) - 0.1, 0.1, 0.4),
        'kink': (lambda s: 1 + 0.3 * np.sin(2 * s + 0.4) + 0.2 * s + 0.6 * np.abs(s - 0.45), lambda s: 0.3 * np.cos(s + 0.7), 0.2, 0.5)}
_C = {}


def build(L, prof='gen'):
    if (L, prof) in _C: return _C[(L, prof)]
    Af, Bf, mu, cut = PROF[prof]; n = np.arange(1, L + 1, dtype=float); a, b = Af(n / L), Bf(n / L)
    Y = np.diag(b) + np.diag(a[:L - 1], 1) + np.diag(a[:L - 1], -1); ev, V = np.linalg.eigh(Y)
    nF = int(np.sum(ev <= mu)); muF = 0.5 * (ev[nF - 1] + ev[nF]); P = V[:, :nF] @ V[:, :nF].T; n0 = int(round(cut * L))
    af = np.concatenate([[a[0]], a[:L - 1], [a[L - 2]]]); abar = np.sqrt(af[1:] * af[:-1]); th = np.arccos(-(b - muF) / (2 * abar))
    w = 1 / (2 * abar * np.sin(th)); wf = np.concatenate([[w[0]], w, [w[-1]]]); vp = 0.5 * (wf[:-1] + wf[1:])
    S = np.concatenate([[0.0], np.cumsum(vp)]); T = S[-1]; tau = S / T; c = wf / T; g = np.cos(np.pi * tau) - 0.5 * (np.cos(np.pi * tau[n0]) + np.cos(np.pi * tau[n0 + 1]))
    phi = th[n0 - 1]; OmT = 2 * np.sin(phi) * (g[n0 - 1] + g[n0]) * af[n0 - 1]; J = n0 - 1; ns = n0 - np.arange(J + 1)
    aA = (g[ns - 1] + g[ns]) * af[ns - 1] / OmT; bA = 2 * g[ns] * (b[ns - 1] - muF) / OmT
    tc = 0.5 * (tau[n0] + tau[n0 + 1]); dc = tau[n0 + 1] - tau[n0]; Lam = 2 * np.sin(np.pi * tc) / (np.pi * dc)
    thn = np.concatenate([[th[0]], th]); alW = np.concatenate([[np.nan], np.pi / 2 - np.cumsum(th) + 0.5 * (th - th[0])])
    Cc = P[:n0, :n0][::-1, ::-1]
    d = dict(L=L, n0=n0, J=J, a=a, b=b, af=af, th=th, thn=thn, tau=tau, c=c, g=g, phi=phi, OmT=OmT, aA=aA, bA=bA, tc=tc, Lam=Lam, alW=alW, Cc=Cc, Y=Y, muF=muF)
    _C[(L, prof)] = d
    return d


def tf(tau, d): return d['Lam'] * np.sin(np.pi * (d['tc'] - tau) / 2) / np.sin(np.pi * (d['tc'] + tau) / 2)
def tp(tau, d): return d['Lam'] * np.pi * np.sin(np.pi * d['tc']) / (2 * np.sin(np.pi * (d['tc'] + tau) / 2) ** 2)
def aMP(j, phi): return (j + 1.0) / (2 * np.sin(phi))
def bMP(j, phi): return -(j + 0.5) / np.tan(phi)


def prufer(a_f, b_f, u, x, ks):
    aj, am, bj = a_f(ks), a_f(ks - 1), b_f(ks); th = np.arccos((x - bj) / (2 * np.sqrt(aj * am))); r = np.sqrt(aj / am)
    P0, P1 = np.sqrt(aj) * u[ks + 1], np.sqrt(aj) * u[ks]; Z0, Z1 = P1 / r, P0 / np.sin(th) - P1 / r / np.tan(th)
    R = np.hypot(Z0, Z1); return th, np.unwrap(np.arctan2(Z1, Z0)), R, R * np.sqrt(r * np.sin(th))


def solve(a_f, b_f, x, K, u0):
    v = np.zeros(K + 2); v[0] = u0
    for j in range(K + 1): v[j + 1] = ((x - b_f(j)) * v[j] - (a_f(j - 1) * v[j - 1] if j > 0 else 0.0)) / a_f(j)
    return v


def evec(L, xt, prof='gen', C1=4):
    d = build(L, prof); J, phi, n0 = d['J'], d['phi'], d['n0']; aA, bA = d['aA'], d['bA']
    xs, U = np.linalg.eigh(np.diag(bA) + np.diag(aA[:J], 1) + np.diag(aA[:J], -1)); r = np.argmin(abs(xs - xt)); x = xs[r]
    u = U[:, r] * np.sign(U[0, r]); u = np.concatenate([u, [0.0]]); n1 = int(np.ceil(C1 * (1 + abs(x)))); N0 = 2 * n1; K = 2 * N0; ks = np.arange(n1, J + 1)
    v = solve(lambda j: aMP(j, phi), lambda j: bMP(j, phi), x, J + 2, u[0])
    thA, alA, RA, RtA = prufer(lambda j: aA[j], lambda j: bA[j], u, x, ks); thM, alM, RM, RtM = prufer(lambda j: aMP(j, phi), lambda j: bMP(j, phi), v, x, ks)
    da = alA - alM; da -= 2 * np.pi * np.round(da[0] / (2 * np.pi)); dth = thA - thM; cs = np.cumsum(dth); vt = -(cs - cs[0]) + 0.5 * (dth - dth[0]); beta = alM + vt
    dthA = -1 / (2 * np.sqrt(aA[ks] * aA[ks - 1]) * np.sin(thA)); Uamp = RtM * np.sqrt(-2 * dthA); uW = Uamp * np.cos(beta)
    fa = np.hypot(u[n1 + 1], u[n1]) * np.sqrt(aA[n1]); m = ks + 0.5
    eps = alM + m * phi - x * np.log(m) - (np.pi / 4 + x * np.log(2 * np.sin(phi)) - loggamma(0.5 + 1j * x).imag); eps = (eps + np.pi) % (2 * np.pi) - np.pi
    return dict(d=d, x=x, u=u, v=v, n1=n1, N0=N0, K=K, ks=ks, da=da, vt=vt, beta=beta, uW=uW, fa=fa, eps=eps, RtA=RtA, RtM=RtM, alM=alM, Uamp=Uamp)


print('[1] exact identities')
rng = np.random.default_rng(1); g = rng.uniform(0.5, 2, 12)
D2 = g[:-2] - 2 * g[1:-1] + g[2:]; Db = 0.5 * (g[:-2] - g[2:])
check(np.max(np.abs((g[:-2] + g[1:-1]) * (g[1:-1] + g[2:]) / (4 * g[1:-1] ** 2) - ((1 + D2 / (4 * g[1:-1])) ** 2 - (Db / (2 * g[1:-1])) ** 2))) < 1e-14, 'identity eq:calid for random g (1e-14)')
d = build(400); n0, J, tau = d['n0'], d['J'], d['tau']; gg = d['g'][1:401]; H = d['Y'] - d['muF'] * np.eye(400)
Ah = ((np.diag(gg) @ H + H @ np.diag(gg))[:n0, :n0] / d['OmT'])[::-1, ::-1]
check(np.max(np.abs(Ah - (np.diag(d['bA']) + np.diag(d['aA'][:J], 1) + np.diag(d['aA'][:J], -1)))) < 1e-11, 'Ahat = block of (gH+Hg)/Omega_T equals the formulas (R1) of lem:ttdecouple (1e-11)')
j = np.arange(1, 80); n = n0 - j; cosA = -d['bA'][j] / (2 * np.sqrt(d['aA'][j] * d['aA'][j - 1])); Ups = 2 * d['g'][n] / np.sqrt((d['g'][n - 1] + d['g'][n]) * (d['g'][n] + d['g'][n + 1]))
check(np.max(np.abs(cosA - np.cos(d['thn'][n]) * Ups)) < 1e-10, 'cos theta^A_j(0) = cos theta_n(mu_F) Upsilon_j (eq:calUps)')
t1, t2 = rng.uniform(-d['tc'], d['tc'], 200), rng.uniform(-d['tc'], d['tc'], 200)
chord = 1 / (2 * np.sin(np.pi * (t2 - t1) / 2)); cauchy = np.sqrt(tp(t1, d) * tp(t2, d)) / (np.pi * (tf(t1, d) - tf(t2, d)))
check(np.max(np.abs(chord / cauchy - 1)) < 1e-9, 'Cauchy-chord identity 1/(2 sin(pi(sigma-tau)/2)) = sqrt(t\'(tau)t\'(sigma))/(pi(t(tau)-t(sigma))) (lem:c1map(a), 1e-9)')
check(np.max(np.abs(tf(-t1, d) * tf(t1, d) / d['Lam'] ** 2 - 1)) < 1e-12 and np.max(np.abs(tp(-t1, d) * tf(t1, d) ** 2 / (d['Lam'] ** 2 * tp(t1, d)) - 1)) < 1e-12, 'inversion t(-tau) = Lambda^2/t(tau), t\'(-tau) = Lambda^2 t\'(tau)/t(tau)^2 (lem:c1map(b), 1e-12)')

print('[2] lem:calinputs up to J (numerical evidence)')
R = {}
for prof in ('gen', 'kink'):
    for L in (200, 400, 800):
        d = build(L, prof); J, phi, aA, bA = d['J'], d['phi'], d['aA'], d['bA']; row = []
        for x in (0.0, 1.7):
            n1 = int(np.ceil(4 * (1 + x))); i = np.arange(n1, J + 1)
            dth = (np.arccos((x - bA[i]) / (2 * np.sqrt(aA[i] * aA[i - 1]))) - np.arccos((x - bMP(i, phi)) / (2 * np.sqrt(aMP(i, phi) * aMP(i - 1, phi)))))
            i2 = i[1:-1]; ok = i2 < J - 3; D2 = np.abs(np.diff(dth, 2))
            row.append((L * np.abs(np.diff(dth))[:-1].max(), (D2 / (L ** -2 + (1 + x) / (i2 ** 2 * L)))[ok].max()))
        ah = aA / (np.arange(J + 1) + 1.0); ii = np.arange(1, J - 3); A2 = np.abs(ah[2:J - 2] - 2 * ah[1:J - 3] + ah[:J - 4]) / (L ** -2 + (ii + 1.0) ** -3 / L)
        R[(prof, L)] = (max(r[0] for r in row), max(r[1] for r in row), A2.max())
    print('   %s: (L max|Ddth|, max|D2dth|/bd, max|D2 a-hat|/omega) L=200,400,800:' % prof, [tuple(round(float(t), 3) for t in R[(prof, L)]) for L in (200, 400, 800)])
for q, nm in enumerate(('L|Delta dtheta| <= C', '|Delta^2 dtheta| <= C(L^-2+(1+|x|)i^-2 L^-1)', '|Delta^2 a-hat| <= C omega_i')):
    v = [R[('gen', L)][q] for L in (200, 400, 800)]
    check(bdd(v, 3.0, 1.3), nm + ' (i<=J-4) bounded and not growing in L on the S_2 chain (max %.3f)' % max(v))
vk = [R[('kink', L)][2] for L in (200, 400, 800)]
check(vk[2] > 2.5 * vk[0], 'negative control: with an interior kink (S_1 only) |Delta^2 a-hat|/omega_i grows (%.2f -> %.2f)' % (vk[0], vk[2]))

print('[3] lem:calphase up to J, lem:c1angles')
v1, v2, v3, v4, v5, v6 = [], [], [], [], [], []
for L in (400, 800, 1600):
    d = build(L); J, phi, aA, bA, n0, thn, tau = d['J'], d['phi'], d['aA'], d['bA'], d['n0'], d['thn'], d['tau']; i = np.arange(6, J + 1); nn = n0 - i; m = i + 0.5
    tA = np.arccos(-bA[i] / (2 * np.sqrt(aA[i] * aA[i - 1]))); tM = np.arccos(-bMP(i, phi) / (2 * np.sqrt(aMP(i, phi) * aMP(i - 1, phi))))
    v1.append((np.abs(tA - thn[nn] + 1 / np.tan(thn[nn]) / (8 * m ** 2)) / (1 / (m * L) + m ** -4.0)).max()); v2.append((i * L * np.abs((tA - thn[nn]) - (tM - phi))).max()); v3.append((i * L * np.abs(tA - thn[nn])).max())
    sA = 1 / (2 * np.sqrt(aA[i] * aA[i - 1]) * np.sin(tA)); sM = 1 / (2 * np.sqrt(aMP(i, phi) * aMP(i - 1, phi)) * np.sin(tM))
    v4.append((np.abs((sA - np.log(tf(tau[nn], d) / tf(tau[nn + 1], d))) - (sM - np.log((i + .5) / (i - .5)))) / (1 / (i * L) + 1 / L ** 2)).max())
    e = evec(L, 1.7); ks = e['ks']; nk = n0 - ks; x = e['x']; c = d['c']
    dA = lambda xx: np.arccos((xx - bA[ks]) / (2 * np.sqrt(aA[ks] * aA[ks - 1])))
    dthA = -1 / (2 * np.sqrt(aA[ks] * aA[ks - 1]) * np.sin(dA(x))); dthM = -1 / (2 * np.sqrt(aMP(ks, phi) * aMP(ks - 1, phi)) * np.sin(np.arccos((x - bMP(ks, phi)) / (2 * np.sqrt(aMP(ks, phi) * aMP(ks - 1, phi))))))
    v5.append(L * np.abs(np.sqrt(-dthA * tf(tau[nk], d) / (c[nk] * tp(tau[nk], d))) / np.sqrt(-dthM * (ks + .5)) - 1).max() / (1 + abs(x)))
print('   remainder/(1/(mL)+m^-4), jL|(thA-th_n)-(thMP-phi)|, slope-matching/(1/(jL)+L^-2), L|rhoA/rhoMP-1|/(1+|x|); negative jL|thA-th_n|:', np.round(v1, 3).tolist(), np.round(v2, 4).tolist(), np.round(v4, 3).tolist(), np.round(v5, 3).tolist(), np.round(v3, 1).tolist())
check(max(v1) < 0.1 and flat(v1, 1.5), 'first display of eq:calphase to J: remainder O(1/(mL)+m^-4), flat (max %.4f)' % max(v1))
check(max(v2) < 0.15 and flat(v2, 1.5), 'second display of eq:calphase to J: the 1/(8m^2) terms cancel to O(1/(jL)), flat (max %.4f)' % max(v2))
check(max(v4) < 2 and flat(v4, 1.5), 'slope matching (lem:c1angles(a)) to J: remainder O(1/(kL)+L^-2), flat (max %.3f)' % max(v4))
check(max(v5) < 0.5 and flat(v5, 1.6), 'rho^A/rho^MP - 1 = O((1+|x|)/L) (lem:c1angles(b)), flat (max %.3f)' % max(v5))
check(v3[2] > 3 * v3[0], 'negative control: without the MP subtraction j L|theta^A_j(0)-theta_n| grows like L')

print('[4] lem:calprufer up to J (numerical evidence)')
for prof, xt in (('gen', 0.4), ('gen', 1.7), ('gen2', 1.7)):
    r1, r2, r3 = [], [], []
    for L in (200, 400, 800, 1600):
        e = evec(L, xt, prof); ks = e['ks']; u = e['u']
        r1.append(L * np.abs(e['da'] - e['vt']).max()); r2.append(L * np.abs(e['RtA'] / e['RtM'] - 1).max()); r3.append(L * (np.sqrt(ks) * np.abs(u[ks] - e['uW'])).max() / e['fa'])
    print('   %s x=%.1f: L max|d alpha-vartheta|, L max|R~u/R~v-1|, L max sqrt(k)|u-u^W|/a =' % (prof, xt), np.round(r1, 3).tolist(), np.round(r2, 3).tolist(), np.round(r3, 3).tolist())
    check(bdd(r1, 60) and bdd(r2, 1.0) and bdd(r3, 120), '%s x=%.1f: Lemma calprufer(ii),(iii) O(1/L) up to J, not growing in L (max %.2f, %.3f, %.2f)' % (prof, xt, max(r1), max(r2), max(r3)))

print('[5] lem:c1phase: conformal phase law, Sturm locking, image phase')
for prof, xt in (('gen', 0.4), ('gen', 1.7), ('gen2', 3.0)):
    q1, q2, q3, q4, q5 = [], [], [], [], []
    for L in (200, 400, 800, 1600):
        e = evec(L, xt, prof); d = e['d']; x, ks, K, J, n0, phi = e['x'], e['ks'], e['K'], d['J'], d['n0'], d['phi']; nk = n0 - ks; Lam = d['Lam']
        tk = tf(d['tau'][nk], d); Psi = d['alW'][nk] + e['beta']; q = Psi - x * np.log(tk / Lam) - e['eps']; ell = np.round(q[-1] / np.pi); sel = ks >= K
        q1.append(L * np.abs(q[sel] - ell * np.pi).max() / ((1 + abs(x)) ** 2 * np.log(L))); q2.append(L * abs(q[-1] - ell * np.pi)); q3.append(L * abs(Psi[-1] - ell * np.pi))
        cinf = np.pi / 4 + x * np.log(2 * np.sin(phi)) - loggamma(0.5 + 1j * x).imag; j = 2; mj = n0 - j; Bp = -(j + 0.5) * phi + cinf
        pred = -np.sin(Bp + x * np.log(Lam ** 2 / tk) - e['eps']); act = np.sin(d['alW'][mj] + Psi)
        q4.append(L * np.abs(act - pred)[sel].max()); q5.append(np.abs(act + pred)[sel].max())
    print('   %s x=%.1f: L max|q-l pi|/((1+x)^2 log L), L|q_J-l pi|, L|Psi_J-l pi|, L|sin(a_m+Psi)-pred|, opposite-sign O(1) error:' % (prof, xt), np.round(q1, 3).tolist(), np.round(q2, 2).tolist(), np.round(q3, 2).tolist(), np.round(q4, 2).tolist(), np.round(q5, 2).tolist())
    B = 6 * (1 + xt) ** 2
    check(bdd(q1, 1.0) and bdd(q2, B) and bdd(q3, B) and bdd(q4, B), '%s x=%.1f: conformal law and Sturm locking to O(1/L) up to J, image phase sin(a_m+Psi) = -sin(B\'+x log t^- - eps) + O(1/L), not growing in L (L|q_J-l pi| <= %.1f)' % (prof, xt, max(q2)))
    check(min(q5) > 0.3, '%s x=%.1f: negative control: the opposite image-phase sign is off by O(1) (min %.2f)' % (prof, xt, min(q5)))

print('[6] assembly: eq:calassy and the far part F = T_2 + T_3 + T_4')
Fn, T4n, T2n, T3n, T1n, Qn, Sn, ID = {}, {}, {}, {}, {}, {}, {}, 0.0
for xt in (0.4, 1.7):
    for L in (200, 400, 800, 1600):
        e = evec(L, xt); d = e['d']; x, ks, K, N0, J, n0, phi, u, v = e['x'], e['ks'], e['K'], e['N0'], d['J'], d['n0'], d['phi'], e['u'], e['v']
        Cc, c, tau, alW = d['Cc'], d['c'], d['tau'], d['alW']; nu = 1 / (1 + np.exp(2 * np.pi * x)); lam = u[:J + 1] @ Cc @ u[:J + 1]; qv = Cc @ u[:J + 1] - lam * u[:J + 1]
        selK = ks > K; k = ks[selK]; nn = n0 - k; uWk = e['uW'][selK]; q = np.arange(K + 1); F = []; T1v = []; T2 = []; T3 = []; T4 = []; resid = 0
        for jj in range(N0 + 1):
            Parc = lambda qq: np.where(qq == jj, 1 - phi / np.pi, -np.sin((qq - jj) * phi) / (np.pi * np.where(qq == jj, 1, qq - jj)))
            mj = n0 - jj; Fj = Cc[jj, k] @ u[k] - nu * v[jj] + Parc(q) @ v[q]; t1 = Cc[jj, q] @ u[q] - Parc(q) @ v[q] - nu * (u[jj] - v[jj])
            resid = max(resid, abs((lam - nu) * u[jj] + qv[jj] - t1 - Fj))
            Kc = 0.5 * np.sqrt(c[mj] * c[nn]) * (-np.sin(alW[nn] - alW[mj]) / np.sin(np.pi * (tau[mj] - tau[nn]) / 2) + np.sin(alW[nn] + alW[mj]) / np.sin(np.pi * (tau[mj] + tau[nn]) / 2))
            t2 = (Cc[jj, k] - Kc) @ u[k]; t3 = Kc @ (u[k] - uWk); F.append(Fj); T1v.append(t1); T2.append(t2); T3.append(t3); T4.append(Fj - t2 - t3)
        nr = lambda z: np.linalg.norm(z) * L / e['fa']; ID = max(ID, resid / e['fa']); Fn[(xt, L)], T4n[(xt, L)], T2n[(xt, L)], T3n[(xt, L)] = nr(F), nr(T4), nr(T2), nr(T3); T1n[(xt, L)], Qn[(xt, L)], Sn[(xt, L)] = nr(T1v), nr(qv[:N0 + 1]), nr(np.array(T1v) + np.array(F))
for xt in (0.4, 1.7):
    print('   x~%.1f L=200..1600: L||F||/a =' % xt, [round(float(Fn[(xt, L)]), 3) for L in (200, 400, 800, 1600)], ' L||T4||/a =', [round(float(T4n[(xt, L)]), 3) for L in (200, 400, 800, 1600)],
          ' L||T3||/a =', [round(float(T3n[(xt, L)]), 3) for L in (200, 400, 800, 1600)], ' L||T2||/a =', [round(float(T2n[(xt, L)]), 4) for L in (200, 400, 800, 1600)])
    print('   L||T1||/a =', [round(float(T1n[(xt, L)]), 3) for L in (200, 400, 800, 1600)], ' L||T1+F||/a =', [round(float(Sn[(xt, L)]), 3) for L in (200, 400, 800, 1600)], ' L||q||/a =', [round(float(Qn[(xt, L)]), 4) for L in (200, 400, 800, 1600)])
    check(all(Sn[(xt, L)] < 0.1 * T1n[(xt, L)] for L in (200, 400, 800, 1600)), 'x~%.1f: the near-corner piece T_1 and the far part F cancel (L||T_1+F||/a < 0.1 L||T_1||/a): their sum is (lam-nu)chi u + chi q' % xt)
    check(flat([T4n[(xt, L)] for L in (200, 400, 800, 1600)], 1.5) and max(T4n[(xt, L)] for L in (200, 400, 800, 1600)) < 12 and max(T2n[(xt, L)] for L in (200, 400, 800, 1600)) < 0.05,
          'x~%.1f: L||T4||/a flat in L (max %.2f), L||T2||/a < 0.05; the far part is O(1/L), not O(L^-1/2)' % (xt, max(T4n[(xt, L)] for L in (200, 400, 800, 1600))))
check(ID < 1e-12, 'identity eq:calassy: (lam-nu) chi u + chi q = T_1 + F to rounding (%s), arc identity (R5) used' % tiny(ID))

print('[7] thm:calone: calibration error over all eigenvalues |x| <= 2.5')
bound = lambda x, L: ((1 + abs(x)) ** 2.5 + (1 + abs(x)) ** 2 * np.log(L) + np.log(L) ** 1.5) / L
for prof in ('gen', 'gen2'):
    cal, rat = [], []
    for L in (200, 400, 800, 1600):
        d = build(L, prof); J = d['J']; xs, U = np.linalg.eigh(np.diag(d['bA']) + np.diag(d['aA'][:J], 1) + np.diag(d['aA'][:J], -1))
        lam = np.einsum('ir,ij,jr->r', U, d['Cc'], U); m = np.abs(xs) <= 2.5; err = np.abs(lam[m] - 1 / (1 + np.exp(2 * np.pi * xs[m]))); cal.append(L * err.max()); rat.append((err / bound(xs[m], L)).max())
    print('   %s: L*max err =' % prof, np.round(cal, 4).tolist(), ' max err/bound (C=1) =', ['%.1e' % t for t in rat])
    check(max(rat) < 1e-2 and flat(cal, 1.3), '%s: L*max calibration error flat in L = 200..1600 (~%.3f): the rate L^-1 is attained; error <= 1e-2 of the bound with C = 1' % (prof, cal[-1]))

print('[8] exponents (exact rational arithmetic): sup over c in (0,1/2) of min(1-7c/2, 2kc, phase, 1-c)')


def optimum(lines, cmax=Fr(1, 2)):
    cands = {cmax} | {(a1 - a2) / (b2 - b1) for (a1, b1) in lines for (a2, b2) in lines if b1 != b2}
    best = None
    for c in cands:
        if 0 < c < cmax:
            val = min(a + b * c for a, b in lines)
            if best is None or val > best[0]: best = (val, c)
    return best


PAPER, SHARP = (Fr(1, 3), Fr(-4)), (Fr(1), Fr(-2))
lines = lambda k, ph: [(Fr(1), Fr(-7, 2)), (Fr(0), Fr(2 * k)), ph, (Fr(1), Fr(-1))]
for k, wp, ws in ((1, (Fr(1, 9), Fr(1, 18)), (Fr(4, 11), Fr(2, 11))), (2, (Fr(1, 6), Fr(1, 24)), (Fr(8, 15), Fr(2, 15))),
                  (3, (Fr(1, 5), Fr(1, 30)), (Fr(12, 19), Fr(2, 19))), (4, (Fr(2, 9), Fr(1, 36)), (Fr(16, 23), Fr(2, 23)))):
    bp, cp = optimum(lines(k, PAPER)); bs, cs = optimum(lines(k, SHARP))
    check(bs == ws[0] and cs == ws[1] and bs == Fr(4 * k, 4 * k + 7) and cs == Fr(2, 4 * k + 7) < Fr(1, 2),
          'k=%d, sharp phase 1-2c (proved, thm:sharpS2): c*=%s < 1/2, b<%s = %.4f, Renyi n>%s%s' % (k, cs, bs, float(bs), 1 / bs, ' (rests on rem:k4, numerical)' if k == 4 else ''))
    check((bp, cp) == wp and bp == Fr(k, 3 * k + 6) and cp == Fr(1, 6 * k + 12) and bp < bs, 'k=%d, comparison, paper phase 1/3-4c (superseded on this class): c*=%s, b<%s = %.4f < %s' % (k, cp, bp, float(bp), bs))
check(all(Fr(1) - Fr(7, 2) * c > Fr(1, 3) - 4 * c for c in (Fr(i, 1000) for i in range(1, 500))), 'the calibration line 1-7c/2 never binds with the paper phase on (0,1/2) (comparison)')
check(all(min(a + bb * c for a, bb in lines(3, PAPER)) <= Fr(1, 5) for c in (Fr(i, 20000) for i in range(1, 10000))), 'k=3, paper phase (comparison): no c < 1/2 on a 1/20000 grid beats 1/5')
check(all(min(a + bb * c for a, bb in lines(3, SHARP)) <= Fr(12, 19) for c in (Fr(i, 20000) for i in range(1, 10000))), 'k=3, sharp phase: no c < 1/2 on a 1/20000 grid beats 12/19')

print('RESULT: ' + ('ALL PASS' if not FAIL else 'FAIL (%d): %s' % (len(FAIL), '; '.join(FAIL))))
sys.exit(1 if FAIL else 0)
