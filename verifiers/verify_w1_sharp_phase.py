#!/usr/bin/env python3
"""Verifier for notes/sharp_phase.tex, Section sec:sharpS2: the sharp Sturm phase of the travel-time block on chains with two Dirichlet
ends, no layers, (S_2), mu_F mid-gap (lem:gammacut, lem:slope2, prop:DeltaTT, thm:sharpS2, cor:spacing2; the corner comparison thm:sharpcorner it uses is
checked in verify_w1_corner_comparison.py), and the exact-rational exponents of far_weight_higher.tex (cor:exponents).  Floating-point checks are numerical evidence (tagged); the closed form of L(gamma_cut - 1) and the exponents are exact.
Chains: a_n = A(n/L) links n,n+1, b_n = B(n/L), N = L, a_0 := a_1, a_N := a_{N-1}, mu_F mid-gap, cut n0 = floor(cut L), corner coordinate j = n0 - n, J = n0 - 1,
fictitious link a^A_J = (g_0+g_1) a_0/Omega_T; Omega_T = 2 sin(phi) (g_{n0-1}+g_{n0}) a_{n0-1}, gamma_cut = Omega_T T/(2 pi sin pi tau_c).
  'P1': A = 1+0.3 sin^2(2 pi t), B = 0.3 cos t, mu = 0.2 (cuts 0.5, 0.35, 0.2);  'P2': A = 1+0.4t+0.1 sin 3t, B = 0.5t-0.2+0.1t^2, mu = 0.1 (cuts 0.5, 0.3).
  [0] lem:S2hyp (numerical evidence): ratios of (C2), pointwise and summed (V), (D) to their bounds up to the Dirichlet end J, flat in L (x = 0, 3).
  [1] gamma_cut: exact formula (cos pi tau_{n0-1} - cos pi tau_{n0+1}) from the built block; closed form
      lim L(gamma_cut-1) = -A'(t0)/(2A(t0)) - (pi/2) cot(pi tau_c) (L delta_c), t0 = n0/L, error O(1/L); negative control: A'/(2A) alone is off by O(1).
  [2] lem:slope2: |r_k|/(1/(k^2 L)+1/L^2) bounded, L sum r_k bounded (without the gamma term L sum e_k drifts); negative control: an interior-kink profile
      ((S_1) only), kink sqrt(L) sites from the cut, breaks the bound (its ratio grows with L, the smooth one does not).
  [3] prop:DeltaTT: L (Delta_TT - (gamma_cut-1) log L) bounded and converging; negative control: L Delta_TT itself drifts like log L at cut 0.2.
  [4] thm:sharpS2(c) and cor:spacing2: phase residual at the eigenvalues in |x| <= M against x log LF - argGamma(1/2+ix), scaled by L/((1+M)^2 log L), not growing in L
      (200..3200), for M = 1, 2, 4 and up to M = 2 L^0.4 (the window 2X_L, c_* = 0.4 < 1/2); gaps x_{r+1}-x_r times log L and the count over |x| <= 2 L^0.4.
  [4b] the curvature Q_L of eq:IQ: L Q_L grows like log L (so |Q_L| <= C log L/L is the sharp form).
  [5] exponents, exact rationals: b_k = 4k/(4k+7), c_* = 2/(4k+7) < 1/2, phase slack 3/(4k+7); the phase line is non-binding iff the power p of (1+M) is < 7/2.
Exits nonzero on failure.  Runs in well under 120 s.
"""
import sys
import warnings
from fractions import Fraction as Fr
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.special import loggamma

warnings.filterwarnings('ignore', category=RuntimeWarning)
FAIL = []


def check(ok, msg):
    print(('PASS ' if ok else 'FAIL ') + msg, flush=True)
    if not ok:
        FAIL.append(msg)


# name: (A, A', B, mu); 'K1' (set by kinked(L)) is P1 with a kink, see kinked().
def kinked(L):   # P1 plus an interior kink in A at distance sqrt(L) sites from the cut n0 = L/2: A' jumps by 0.5 ((S_1) holds, (S_2) fails)
    tk = 0.5 - L ** -0.5
    return (lambda t: 1.0 + 0.3 * np.sin(2 * np.pi * t) ** 2 + 0.5 * np.maximum(t - tk, 0.0), None, lambda t: 0.3 * np.cos(t), 0.2)


PROF = {
    'P1': (lambda t: 1.0 + 0.3 * np.sin(2 * np.pi * t) ** 2, lambda t: 0.6 * np.pi * np.sin(4 * np.pi * t), lambda t: 0.3 * np.cos(t), 0.2),
    'P2': (lambda t: 1.0 + 0.4 * t + 0.1 * np.sin(3 * t), lambda t: 0.4 + 0.3 * np.cos(3 * t), lambda t: 0.5 * t - 0.2 + 0.1 * t * t, 0.1),
}
CASES = [('P1', 0.5), ('P1', 0.35), ('P1', 0.2), ('P2', 0.5), ('P2', 0.3)]
LS = (200, 400, 800, 1600)


def build(L, cut, prof):
    A, _, Bf, MU = PROF[prof]
    n = np.arange(1, L + 1, dtype=float); a, b = A(n / L), Bf(n / L)
    n0 = int(np.floor(cut * L))
    ev = eigh_tridiagonal(b, a[:-1], eigvals_only=True)
    nF = int(np.sum(ev <= MU)); muF = 0.5 * (ev[nF - 1] + ev[nF])
    al = np.concatenate(([a[0]], a[:-1])); ar = np.concatenate((a[:-1], [a[L - 2]]))
    ab = np.sqrt(al * ar); th = np.arccos((muF - b) / (2 * ab)); w = 1 / (2 * ab * np.sin(th))
    we = np.concatenate(([w[0]], w, [w[-1]])); vp = 0.5 * (we[:-1] + we[1:])          # varpi_1..varpi_{N+1}
    Tt = vp.sum(); tau = np.concatenate(([0.], np.cumsum(vp))) / Tt                     # tau_0..tau_{N+1}
    Gp = np.cos(np.pi * tau); g = Gp - 0.5 * (Gp[n0] + Gp[n0 + 1])
    phi = th[n0 - 1]; Om = 2 * np.sin(phi) * (g[n0 - 1] + g[n0]) * a[n0 - 2]
    J = n0 - 1; nj = n0 - np.arange(J + 1)
    bA = 2 * g[nj] * (b[nj - 1] - muF) / Om
    aA = (g[nj[:-1] - 1] + g[nj[:-1]]) * a[nj[:-1] - 2] / Om
    aext = np.append(aA, (g[0] + g[1]) * a[0] / Om)
    tc = 0.5 * (tau[n0] + tau[n0 + 1]); dc = tau[n0 + 1] - tau[n0]
    gam = Om * Tt / (2 * np.pi * np.sin(np.pi * tc))
    gam_exact = np.sin(phi) * a[n0 - 2] * Tt * (np.cos(np.pi * tau[n0 - 1]) - np.cos(np.pi * tau[n0 + 1])) / (np.pi * np.sin(np.pi * tc))
    return dict(L=L, J=J, n0=n0, aext=aext, aA=aA, bA=bA, phi=phi, tc=tc, dc=dc, gam=gam, gam_exact=gam_exact, tau=tau, c=w / Tt, t0=n0 / L, prof=prof)


def angles(aext, bA, x=0.0):                       # j = 1..J
    D = 2 * np.sqrt(aext[1:] * aext[:-1]); th = np.arccos((x - bA[1:]) / D)
    return th, -1 / (D * np.sin(th))


def mp_coeffs(phi, J):
    j = np.arange(J + 1.); return (j + 1) / (2 * np.sin(phi)), -(j + .5) / np.tan(phi)


def LFof(B): return 4 * np.sin(B['phi']) * np.sin(np.pi * B['tc']) / (np.pi * B['dc'])


def IL(B, ns):                                      # eq:IQ at x = 0 (j_0 = 1: uniformly elliptic here)
    J, phi = B['J'], B['phi']; j0 = 1
    _, u1 = angles(B['aext'], B['bA']); aM, bM = mp_coeffs(phi, J); _, v1 = angles(aM, bM)
    return (np.log(2 * np.sin(phi) * (ns + .5)) - .5 * v1[ns - 1] + np.sum(-u1[j0 - 1:ns] + v1[j0 - 1:ns]) + np.sum(-u1[ns:J - 1]) + 1.5 * (-u1[J - 1]))


def rk_data(B):                                     # r_k of lem:slope2 and e_k
    J, phi, n0, tau, tc, dc = B['J'], B['phi'], B['n0'], B['tau'], B['tc'], B['dc']
    A_ = np.pi * np.sin(np.pi * tc); Lam = 2 * np.sin(np.pi * tc) / (np.pi * dc)
    k = np.arange(1, J + 1); n = n0 - k
    s = tc - tau[n]; tt = lambda t: Lam * np.sin(np.pi * (tc - t) / 2) / np.sin(np.pi * (tc + t) / 2)
    ell = np.log(tt(tau[n]) / tt(tau[n + 1]))
    _, u1 = angles(B['aext'], B['bA']); aM, bM = mp_coeffs(phi, J); _, v1 = angles(aM, bM)
    mk = k + .5; lam = np.log(mk / (mk - 1))
    h = A_ / (np.cos(np.pi * (tc - s)) - np.cos(np.pi * tc)); cn = B['c'][n - 1]
    vs = mk / np.sqrt(k * (k + 1.)); Sk = vs * np.sin(phi) / np.sqrt(1 - (np.cos(phi) * vs) ** 2)
    e = (-u1 - ell) - (-v1 - lam)                          # e_k = [f_k - l_k] - [f^MP_k - lam_k], f = -d theta
    r = e - (B['gam'] - 1) * cn * h * Sk
    return k, e, r


print('[0] lem:S2hyp: hypotheses (C2), (D), (E), (V) of prop:sharp on the travel-time block up to J (n_1 = 4(1+|x|); numerical evidence)')
for prof, cut in (('P1', 0.5), ('P2', 0.5)):
    for L in (400, 1600, 3200):
        B = build(L, cut, prof); J, phi = B['J'], B['phi']; aM, bM = mp_coeffs(phi, J); jj = np.arange(J + 1); ns = int(np.sqrt(L))
        C2 = np.max((abs(B['aext'][:ns + 2] - aM[:ns + 2]) + abs(B['bA'][:ns + 2] - bM[:ns + 2])) / ((jj[:ns + 2] + 1) ** 2 / L)); out = []; rat = [C2]
        for x in (0., 3.):
            n1 = int(4 * (1 + x)); th, _ = angles(B['aext'], B['bA'], x); thM, _ = angles(aM, bM, x)       # index j-1
            r = np.sqrt(B['aext'][1:] / B['aext'][:-1]); eta = 1 - r[:-1] / r[1:]; rM = np.sqrt(aM[1:] / aM[:-1]); etaM = 1 - rM[:-1] / rM[1:]
            js = np.arange(1, J + 1); je = np.arange(2, J + 1)
            d2 = np.zeros(J + 2); d2[2:J] = abs(th[2:] - 2 * th[1:-1] + th[:-2]); de = np.zeros(J + 2); de[3:J + 1] = abs(np.diff(eta))  # Delta^2 theta_j (j <= J-1), Delta eta_j (j <= J)
            tail = np.cumsum((d2 + de)[::-1])[::-1]; ms = np.arange(n1, J)
            Vsum = np.max(tail[ms + 1] / ((1 + x) / ms ** 2 + 1 / L)); e = np.abs(th[1:] - th[:-1]) + np.abs(eta)
            Vpt = np.max(e[je >= n1] / ((1 + x) / je[je >= n1] ** 2 + 1 / L)); dth = th - thM; m = js[1:] > n1
            D1 = L * np.max(abs(np.diff(dth))[m]); Deta = L * np.max(abs(eta - etaM)[je > n1]); minsin = np.min(np.sin(th[js >= n1]))
            rat += [Vpt, Vsum, D1, Deta]; out.append('x=%g: min sin %.3f (V)pt %.2f (V)sum %.2f (D) %.2f %.2f' % (x, minsin, Vpt, Vsum, D1, Deta))
        print('   %s cut %.2f L=%4d (C2) %.3f | %s' % (prof, cut, L, C2, ' | '.join(out)))
        check(max(rat) < 2 and minsin > 0.9, '%s cut %.2f L=%d: (C2), (V) pointwise and summed, (D) ratios <= %.2f (all bounded by 1-2), ellipticity min sin theta_j = %.3f' % (prof, cut, L, max(rat), minsin))

print('[1] gamma_cut: exact formula and the closed form of L(gamma_cut - 1)')
rows = {}
for prof, cut in CASES:
    A, dA, _, _ = PROF[prof]; vals = []
    for L in LS + (3200,):
        B = build(L, cut, prof)
        cf = -dA(B['t0']) / (2 * A(B['t0'])) - 0.5 * np.pi / np.tan(np.pi * B['tc']) * L * B['dc']
        neg = -dA(B['t0']) / (2 * A(B['t0']))
        vals.append((L, float(L * (B['gam'] - 1)), float(cf), float(neg), float(abs(B['gam'] - B['gam_exact']))))
    rows[(prof, cut)] = vals
    print('   %s cut %.2f: L(gam-1) = %s | closed form = %s | A\'/(2A) alone = %.3f' % (prof, cut, [round(v[1], 4) for v in vals], [round(v[2], 4) for v in vals], vals[-1][3]))
    errs = [abs(v[1] - v[2]) for v in vals]
    check(max(v[4] for v in vals) < 1e-12 and errs[-1] < 0.01 and errs[-1] < 0.6 * errs[0] + 1e-3 and abs(vals[-1][1] - vals[-2][1]) < 0.01,
          '%s cut %.2f: gamma_cut = sin(phi) a_{n0-1} T (cos pi tau_{n0-1} - cos pi tau_{n0+1})/(pi sin pi tau_c) to rounding; |L(gam-1) - closed form| = %.4f at L = 3200 (decreasing, O(1/L)); L(gam-1) = %.4f converged' % (prof, cut, errs[-1], vals[-1][1]))
check(abs(rows[('P1', 0.2)][-1][1] - rows[('P1', 0.2)][-1][3]) > 1.0 and abs(rows[('P1', 0.2)][-1][1] + 2.30) < 0.01,
      'negative control: -A\'/(2A) alone (dropping the cot term) misses L(gam-1) = -2.30 at P1 cut 0.2 by > 1; the cut-0.5 data (symmetric about the cut) give L(gam-1) -> 0 (%.4f)' % rows[('P1', 0.5)][-1][1])
check(abs(rows[('P1', 0.5)][-1][1]) < 1e-3, 'P1 cut 0.5: A\'(t0) = 0 and tau_c = 1/2, so the closed form is 0 and L(gamma_cut - 1) = %.1e at L = 3200 (data symmetric about the cut: 1 + O(L^-2))' % rows[('P1', 0.5)][-1][1])
check(all(abs(rows[k][-1][1]) < 2.5 for k in rows), 'L(gamma_cut - 1) bounded (lem:gammacut, |gamma_cut - 1| <= C/L): max |.| = %.3f' % max(abs(rows[k][-1][1]) for k in rows))

print('[2] lem:slope2: r_k = [f_k-l_k]-[f^MP_k-lam_k]-(gamma_cut-1) c_n h(s_k) S_k')
r0 = 6
for prof, cut in CASES:
    rat, Ls, Le = [], [], []
    for L in (400, 800, 1600, 3200):
        B = build(L, cut, prof); k, e, r = rk_data(B); J = B['J']; sel = (k >= r0) & (k <= J - 4)
        rat.append(np.max(np.abs(r[sel]) / (1 / (k[sel] ** 2 * L) + 1 / L ** 2))); Ls.append(L * np.sum(r[k >= r0])); Le.append(L * np.sum(e[k >= r0]))
    print('   %s cut %.2f: max|r_k|/(1/(k^2L)+1/L^2) = %s  L sum r_k = %s  L sum e_k = %s' % (prof, cut, np.round(rat, 2).tolist(), np.round(Ls, 3).tolist(), np.round(Le, 3).tolist()))
    check(max(rat) < 15 and abs(rat[-1] - rat[-2]) < 0.2 * rat[-1] + 0.05 and max(abs(np.array(Ls))) < 3 and abs(Ls[-1] - Ls[-2]) < 0.15,
          '%s cut %.2f: |r_k| <= C(1/(k^2 L)+1/L^2) with C ~ %.1f flat in L = 400..3200; L sum r_k = %.3f bounded and converging (|sum r_k| <= C/L)' % (prof, cut, max(rat), Ls[-1]))
B = build(1600, 0.2, 'P1'); k, e, r = rk_data(B); B2 = build(400, 0.2, 'P1'); k2, e2, r2 = rk_data(B2)
check(abs(1600 * np.sum(e[k >= r0]) - 400 * np.sum(e2[k2 >= r0])) > 2.5, 'negative control (P1 cut 0.2): without the gamma_cut term L sum e_k drifts by %.1f from L = 400 to 1600 (like log L)' % (1600 * np.sum(e[k >= r0]) - 400 * np.sum(e2[k2 >= r0])))
sm, kk = [], []
for L in (400, 1600, 6400):
    for prof, store in (('P1', sm), ('K1', kk)):
        if prof == 'K1': PROF['K1'] = kinked(L)
        B = build(L, 0.5, prof); k, e, r = rk_data(B); sel = (k >= r0) & (k <= B['J'] - 4)
        store.append(np.max(np.abs(r[sel]) / (1 / (k[sel] ** 2 * L) + 1 / L ** 2)))
print('   max|r_k|/(1/(k^2L)+1/L^2), cut 1/2, L = 400, 1600, 6400: smooth P1 %s ; kinked K1 %s' % (np.round(sm, 2).tolist(), np.round(kk, 2).tolist()))
check(max(sm) < 6 and kk[-1] > 2 * kk[0] and kk[-1] > 2.5 * max(sm), 'negative control: the (S_1)-only chain with a kink sqrt(L) sites from the cut breaks the bound (ratio %.1f -> %.1f, growing; smooth: <= %.1f): the B_k cancellation needs |Delta^2 p| <= C L^-3' % (kk[0], kk[-1], max(sm)))

print('[3] prop:DeltaTT: Delta_TT = I_L - log LF = (gamma_cut - 1) log L + O(1/L + n_*^-2)')
D_flat, D_raw = {}, {}
for prof, cut in CASES:
    f, g_ = [], []
    for L in LS + (3200,):
        B = build(L, cut, prof); D = IL(B, max(B['J'] // 4, 2)) - np.log(LFof(B)); g1 = B['gam'] - 1
        f.append(L * (D - g1 * np.log(L))); g_.append(L * D)
    D_flat[(prof, cut)], D_raw[(prof, cut)] = f, g_
    print('   %s cut %.2f: L(Delta_TT - (gam-1)log L) = %s | L Delta_TT = %s' % (prof, cut, np.round(f, 3).tolist(), np.round(g_, 3).tolist()))
    check(max(abs(np.array(f))) < 0.6 and abs(f[-1] - f[-2]) < 0.1, '%s cut %.2f: L(Delta_TT - (gamma_cut-1) log L) bounded (|.| <= %.2f) and converging' % (prof, cut, max(abs(np.array(f)))))
g = D_raw[('P1', 0.2)]
check(abs(g[-1] - g[0]) > 6 and abs(g[-1] / np.log(3200) - g[0] / np.log(200)) < 0.4,
      'negative control (P1 cut 0.2): L Delta_TT = %.1f -> %.1f for L = 200 -> 3200 drifts like L(gam-1) log L (L Delta_TT/log L = %.2f -> %.2f); the slope log LF alone is not O(1/L)-accurate' % (g[0], g[-1], g[0] / np.log(200), g[-1] / np.log(3200)))

print('[4] thm:sharpS2(c), cor:spacing2: L * max_{|x_r| <= M} |Theta(x_r) - Theta(0) - x_r log LF + argGamma(1/2 + i x_r) + argGamma(1/2)| / ((1+M)^2 log L) at the eigenvalues, M up to 2 L^0.4')
argG = lambda x: np.imag(loggamma(0.5 + 1j * np.asarray(x)))
for prof, cut in CASES:
    keys = ('1', '2', '4', '.5L^.4', 'L^.4', '2L^.4'); out = {k: [] for k in keys}; spac = []
    for L in LS + (3200,):
        B = build(L, cut, prof); ev = eigh_tridiagonal(B['bA'], B['aA'], eigvals_only=True); lf = np.log(LFof(B)); Mmax = 2 * L ** 0.4
        sel = np.abs(ev) <= Mmax; x = ev[sel]; i0 = int(np.argmin(np.abs(x))); idx = np.arange(len(x))
        res = (x * lf - argG(x)) - (x[i0] * lf - argG(x[i0])) - np.pi * (idx - idx[i0])
        for k, M in zip(keys, (1, 2, 4, .5 * L ** .4, L ** .4, Mmax)): m = np.abs(x) <= M; out[k].append(L * np.max(np.abs(res[m])) / ((1 + M) ** 2 * np.log(L)))
        gp = np.diff(x) * np.log(L); spac.append((gp.min(), gp.max(), len(x) / (Mmax * np.log(L))))
    print('   %s cut %.2f: ' % (prof, cut) + '  '.join('M=%s: %s' % (k, np.round(v, 3).tolist()) for k, v in out.items()))
    print('      gap*log L in [%.2f, %.2f] and count/(X log L) = %.3f (|x| <= 2L^0.4) at L = 3200' % (spac[-1][0], spac[-1][1], spac[-1][2]))
    check(max(max(v) for v in out.values()) < 1.0 and all(v[-1] < 1.6 * max(v[:-1]) + 0.02 for v in out.values()),
          '%s cut %.2f: residual / ((1+M)^2 log L / L) <= %.2f for M = 1, 2, 4, 0.5 L^.4, L^.4, 2 L^.4, not growing in L = 200..3200' % (prof, cut, max(max(v) for v in out.values())))
    check(min(s_[0] for s_ in spac) > 1.0 and max(s_[1] for s_ in spac) < 8 and max(s_[2] for s_ in spac) < 1.0,
          '%s cut %.2f: gaps in [%.2f, %.2f]/log L and count <= %.2f X log L on |x| <= 2 L^0.4 (cor:spacing2), L = 200..3200' % (prof, cut, min(s_[0] for s_ in spac), max(s_[1] for s_ in spac), max(s_[2] for s_ in spac)))

print('[4b] curvature Q_L of eq:IQ (x = 0, n_* = sqrt L): L Q_L against log L')
def QL(B, ns):
    J, phi = B['J'], B['phi']; u2 = lambda ae, be: (lambda th, d1: -(d1 ** 2) / np.tan(th))(*angles(ae, be))
    q = u2(B['aext'], B['bA']); aM, bM = mp_coeffs(phi, J); v = u2(aM, bM)
    return -1 / np.tan(phi) / (ns + .5) - .5 * v[ns - 1] + np.sum(-q[:ns] + v[:ns]) - np.sum(q[ns:J - 1]) + 1.5 * (-q[J - 1])
for prof, cut in (('P2', 0.5), ('P2', 0.3)):
    qs = [L * QL(build(L, cut, prof), int(np.sqrt(L))) for L in (200, 800, 3200)]
    print('   %s cut %.2f: L Q_L (L = 200, 800, 3200) = %s' % (prof, cut, np.round(qs, 3).tolist()))
    check(qs[0] < qs[1] < qs[2] and qs[2] < 2 * np.log(3200), '%s cut %.2f: L Q_L grows (%.2f -> %.2f) and stays below 2 log L (|Q_L| <= C log L/L is the sharp form of prop:sharp(ii))' % (prof, cut, qs[0], qs[2]))

print('[5] exponents (exact rational arithmetic): b < min(1-7c/2, 2kc, 1-2c, 1-c), 0 < c < 1/2')
for k in (1, 2, 3, 4):
    c = Fr(2, 4 * k + 7); ln = [1 - Fr(7, 2) * c, 2 * k * c, 1 - 2 * c, 1 - c]; b = min(ln)
    grid = [Fr(i, 24000) for i in range(1, 12000)]
    sup = max(min(1 - Fr(7, 2) * t, 2 * k * t, 1 - 2 * t, 1 - t) for t in grid)
    check(b == Fr(4 * k, 4 * k + 7) and c < Fr(1, 2) and sup <= b and ln[0] == ln[1] == b and 1 - 2 * c - b == Fr(3, 4 * k + 7) > 0 and 1 - c > b,
          'k=%d: c*=%s < 1/2, b<%s = %.4f, Renyi n>%s, phase slack 1-2c-b = %s, no c on a 1/24000 grid beats it' % (k, c, b, float(b), 1 / b, 1 - 2 * c - b))
check(Fr(4, 11) == Fr(4 * 1, 4 * 1 + 7) and 1 / Fr(4, 11) == Fr(11, 4) and Fr(8, 15) == Fr(4 * 2, 15) and 1 / Fr(8, 15) == Fr(15, 8) and Fr(12, 19) == Fr(4 * 3, 19) and 1 / Fr(12, 19) == Fr(19, 12),
      'k=1: 4/11 (n > 11/4); k=2: 8/15 (n > 15/8); k=3: 12/19 (n > 19/12); k=4: 16/23 (n > 23/16)')
ok = True
for k in (1, 2, 3, 4, 5, 8):
    for p in (Fr(2), Fr(3), Fr(7, 2), Fr(4), Fr(6)):
        c = Fr(2, 4 * k + 7); bk = Fr(4 * k, 4 * k + 7); slack = (1 - p * c) - bk
        ok &= (slack > 0) == (p < Fr(7, 2)) and (slack == 0) == (p == Fr(7, 2))
check(ok, 'the phase line 1 - p c_* (error L^-1 (1+M)^p, M = 2 L^c_*) is non-binding at the optimum iff p < 7/2, for every k (slack (7-2p)/(4k+7)); the proof gives p = 2')

print('RESULT: ' + ('ALL PASS' if not FAIL else 'FAIL (%d): %s' % (len(FAIL), '; '.join(FAIL))))
sys.exit(1 if FAIL else 0)
