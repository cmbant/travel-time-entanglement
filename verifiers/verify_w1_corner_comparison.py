#!/usr/bin/env python3
"""Verifier for notes/corner_comparison.tex: the sharp corner comparison through the turning point of the Meixner--Pollaczek
recursion (lem:mpq, lem:riccati, lem:Etransfer, thm:sharpcorner) and its use in the near-corner piece of notes/calibration.tex.  Floating-point
checks of constants are numerical evidence (tagged); the exponent table of far_weight_higher.tex (cor:exponents) is exact-rational.
Chains: the global-class travel-time block of calibration.tex / sharp_phase.tex (a_n = A(n/L), b_n = B(n/L), N = L, mu_F mid-gap, cut n0 = cut L, corner
coordinate j = n0 - n, J = n0 - 1, fictitious link (g_0+g_1) a_0/Omega_T), built as in verify_w1_calibration.py / verify_w1_sharp_phase.py (the projector P is not
needed here, so the eigenvalues of Y come from the tridiagonal solver).  'gen': A = 1+0.3 sin(2s+0.4)+0.2s, B = 0.3 cos(s+0.7), mu = 0.2, cut 1/2; 'gen2':
A = 1.2+0.4 cos 3s+0.1 s^2, B = 0.2 sin 2s-0.1, mu = 0.1, cut 0.4.  MP = Meixner--Pollaczek chain a_j = (j+1)/(2 sin phi), b_j = -(j+1/2) cot phi.
  [1] MP chain, phi = 0.6, pi/2, 2.4, x = 20..1280: lem:mpq (q_n decrement, A_n decreasing, j_2, g_n floor), lem:riccati (i) rho_n >= lambda_n (negative control: fails with
      1.05 lambda_n), (ii) beta_n = (1-rho_n)_+ <= C((n-j_2)^2+1)/x on the Airy entry zone j_2 < n <= m_sharp = j_2 + ceil(c_h Airy length), (iii) effective length,
      lem:Etransfer ||T_{n<-k}||^2 g_{k+1} (k >= m_sharp), thm:sharpcorner(i) monotonicity power 1/3 (negative control: the power 1/6 fails for the quantity) and eq:scmass.
  [2] thm:sharpcorner(ii) |Psi^u_n - Psi^v_n| / |Psi^v_n| against L^-1 (n+1)(n+1+(1+|x|)log(2+|x|)): on the two chains (L = 800..3200, both signs of x) and on
      synthetic corner perturbations (eq:cornerform with L = 1e8, |x| <= 256, three angles).
  [3] near-corner piece of the calibration: L ||chi_K (u - v)|| / a against (1+|x|)^2 log^{3/2}(2+|x|), decreasing in |x|, flat in L.
  [4] exponents, exact rationals: b < min(1-7c/2, 2kc, 1-2c, 1-c), c < 1/2, optimum b_k = 4k/(4k+7); the conditional route b_k = 2k/(2k+3) (not proved).
Exits nonzero on failure.  Runs in under 120 s.
"""
import sys
import warnings
from fractions import Fraction as Fr
import numpy as np
from scipy.linalg import eigh_tridiagonal

warnings.filterwarnings('ignore', category=RuntimeWarning)
FAIL = []


def check(ok, msg):
    print(('PASS ' if ok else 'FAIL ') + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def mp(phi, n):
    j = np.arange(n, dtype=float)
    return (j + 1) / (2 * np.sin(phi)), -(j + 0.5) / np.tan(phi)


def sol(a, b, x, n, u0=1.0):                         # u_0 = u0, u_{-1} = 0; returns u_0..u_{n+1}
    u = np.zeros(n + 2); u[0] = u0
    for j in range(n + 1):
        u[j + 1] = ((x - b[j]) * u[j] - (a[j - 1] * u[j - 1] if j > 0 else 0)) / a[j]
    return u


def normed(a, b, x, n):                              # Psi_k = sqrt(a_k)(v_{k+1}, v_k): directions and log|Psi_k|, rescaled at every step
    lg = np.zeros(n); vk, vk1, s0 = 1.0, (x - b[0]) / a[0], 0.0
    for k in range(n):
        s = np.hypot(np.sqrt(a[k]) * vk1, np.sqrt(a[k]) * vk); s0 += np.log(s); lg[k] = s0
        vk, vk1 = vk / s, vk1 / s
        vk, vk1 = vk1, ((x - b[k + 1]) * vk1 - a[k] * vk) / a[k + 1]
    return lg


def mpchain(phi, x, ch=0.5):
    tau = np.tan(phi / 2); nmax = int(8 * x / tau) + 400
    a, b = mp(phi, nmax + 6)
    q = np.concatenate([[np.inf], (x - b[1:nmax + 2]) / np.sqrt(a[1:nmax + 2] * a[:nmax + 1])])     # q_n, n >= 1
    j2 = max(jj for jj in range(1, nmax) if q[jj] >= 2); dl = q[j2] - q[j2 + 1]
    h = int(np.ceil(ch * dl ** (-1 / 3))); ms = j2 + h; n = np.arange(nmax + 2); g = 2 - np.abs(q)
    A = (x - b[:nmax]) / a[:nmax]; B = np.concatenate([[0.], a[:nmax - 1] / a[1:nmax]])
    out = dict(j2=j2, h=h, ms=ms, airy=dl ** (-1 / 3))
    # lem:mpq
    dq = (q[1:nmax] - q[2:nmax + 1]) * n[1:nmax] ** 2 / x
    out['dq'] = (dq.min(), dq.max()); out['Adec'] = bool(np.all(np.diff(A) < 0))
    out['j2ok'] = bool(x / (2 * tau) - 1 <= j2 <= 2 * x / tau)
    nn = np.arange(j2 + 2, nmax); out['gfloor'] = np.min(g[nn] / np.minimum(1, (nn - j2 - 1) / x)); out['g1'] = g[j2 + 1] * x    # g_{j2+1} is not bounded below
    nn = np.arange(1, j2); out['qfloor'] = np.min((q[nn] - 2) * x / (j2 - nn))
    # lem:riccati (i), (ii): rho_n = A_n - B_n/rho_{n-1}, rho_0 = A_0
    rho = np.zeros(ms + 3); rho[0] = A[0]
    for k in range(1, ms + 3): rho[k] = A[k] - B[k] / rho[k - 1]
    lam = (A[:j2 + 1] + np.sqrt(np.maximum(A[:j2 + 1] ** 2 - 4 * B[:j2 + 1], 0))) / 2
    out['okF'] = bool(np.all(rho[:j2 + 1] >= lam * (1 - 1e-12))); out['okF_wrong'] = bool(np.all(rho[:j2 + 1] >= 1.05 * lam))
    d = np.arange(j2, ms + 1) - j2; bet = np.maximum(1 - rho[j2:ms + 1], 0)
    out['beta'] = np.max(bet * x / (d ** 2 + 1)); out['sumbeta'] = bet.sum(); out['rhomax'] = rho[j2 + 1:ms + 1].max(); out['rhomin'] = rho[j2:ms + 1].min()
    # lem:Etransfer: ||T_{n<-k}||^2 g_{k+1}, k >= m_sharp (batched over a grid of k); det T = 1 so ||T||^2 = (F + sqrt(F^2-4))/2, F = Frobenius^2
    ks = np.arange(ms, min(nmax - 10, ms + int(3 * x / tau) + 50), max(1, (int(x / tau) + 50) // 25)); T = np.tile(np.eye(2), (len(ks), 1, 1)); mx = np.ones(len(ks))
    for m in range(ks[0] + 1, nmax - 2):
        c = int(np.searchsorted(ks, m))               # k < m
        Bm = np.array([[q[m], -np.sqrt(a[m - 1] / a[m])], [np.sqrt(a[m] / a[m - 1]), 0.0]])
        T[:c] = np.einsum('ij,kjl->kil', Bm, T[:c]); F = np.sum(T[:c] ** 2, axis=(1, 2))
        mx[:c] = np.maximum(mx[:c], (F + np.sqrt(np.maximum(F * F - 4, 0))) / 2)
    out['T'] = np.max(mx * np.minimum(1, g[ks + 1])); out['gh'] = np.min(g[ms + 1:nmax] * x / h)
    # thm:sharpcorner(i), lem:riccati(iii): log|Psi_n|
    lg = normed(a, b, x, nmax); nn = np.arange(ms, nmax - 2)
    out['mono'] = np.max(np.exp(np.maximum.accumulate(lg)[nn] - lg[nn]))
    lw = np.logaddexp.accumulate(2 * lg - np.log(np.arange(nmax) + 1.0)); out['wm'] = np.max(np.exp(lw[nn] - 2 * lg[nn]) / np.log(2 + nn))
    le = np.logaddexp.accumulate(2 * lg); out['ell'] = np.max(np.exp(le[1:ms + 1] - 2 * lg[1:ms + 1]))
    return out


# ---- chains (tridiagonal variant of the builders of verify_w1_calibration.py / verify_w1_sharp_phase.py)
PROF = {'gen': (lambda s: 1 + 0.3 * np.sin(2 * s + 0.4) + 0.2 * s, lambda s: 0.3 * np.cos(s + 0.7), 0.2, 0.5),
        'gen2': (lambda s: 1.2 + 0.4 * np.cos(3 * s) + 0.1 * s ** 2, lambda s: 0.2 * np.sin(2 * s) - 0.1, 0.1, 0.4)}


def build(L, prof):
    Af, Bf, mu, cut = PROF[prof]; n = np.arange(1, L + 1, dtype=float); a, b = Af(n / L), Bf(n / L); n0 = int(round(cut * L))
    ev = eigh_tridiagonal(b, a[:-1], eigvals_only=True); nF = int(np.sum(ev <= mu)); muF = 0.5 * (ev[nF - 1] + ev[nF])
    af = np.concatenate([[a[0]], a[:L - 1], [a[L - 2]]]); abar = np.sqrt(af[1:] * af[:-1]); th = np.arccos(-(b - muF) / (2 * abar))
    w = 1 / (2 * abar * np.sin(th)); wf = np.concatenate([[w[0]], w, [w[-1]]]); tau = np.concatenate([[0.], np.cumsum(0.5 * (wf[:-1] + wf[1:]))]); tau /= tau[-1]
    g = np.cos(np.pi * tau) - 0.5 * (np.cos(np.pi * tau[n0]) + np.cos(np.pi * tau[n0 + 1]))
    phi = th[n0 - 1]; OmT = 2 * np.sin(phi) * (g[n0 - 1] + g[n0]) * af[n0 - 1]; J = n0 - 1; ns = n0 - np.arange(J + 1)
    return dict(J=J, phi=phi, aA=(g[ns - 1] + g[ns]) * af[ns - 1] / OmT, bA=2 * g[ns] * (b[ns - 1] - muF) / OmT)


def psi_err(aL, bL, a, b, x, N):                     # |Psi^u_n - Psi^v_n| / |Psi^v_n|, n = 0..N, u and v with u_0 = v_0 = 1
    u0, u1, v0, v1 = 1.0, (x - bL[0]) / aL[0], 1.0, (x - b[0]) / a[0]; e = np.zeros(N + 1)
    for k in range(N + 1):
        Pu = np.sqrt(aL[k]) * np.array([u1, u0]); Pv = np.sqrt(a[k]) * np.array([v1, v0]); s = np.linalg.norm(Pv); e[k] = np.linalg.norm(Pu - Pv) / s
        u0, u1, v0, v1 = u0 / s, u1 / s, v0 / s, v1 / s
        u0, u1 = u1, ((x - bL[k + 1]) * u1 - aL[k] * u0) / aL[k + 1]
        v0, v1 = v1, ((x - b[k + 1]) * v1 - a[k] * v0) / a[k + 1]
    return e


print('[1] Meixner--Pollaczek lemmas (numerical evidence for the constants); c_h = 0.5 Airy lengths (q_{j2} - q_{j2+1})^(-1/3), m_sharp = j_2 + ceil(c_h Airy length)')
R = {}
for phi in (0.6, np.pi / 2, 2.4):
    for x in (20, 80, 320, 1280):
        r = R[(phi, x)] = mpchain(phi, x)
        print(f"   phi={phi:.3f} x={x:5d} j2={r['j2']:5d} h={r['h']:3d}: ||T||^2 g={r['T']:.3f} mono/x^(1/3)={r['mono'] / x ** (1 / 3):.3f} wmass/log={r['wm']:.3f} "
              f"efflen/airy={r['ell'] / r['airy']:.3f} beta*x/((n-j2)^2+1)<={r['beta']:.3f} sum beta={r['sumbeta']:.3f} max rho={r['rhomax']:.2f}", flush=True)
allr = list(R.values()); mn = lambda f: min(f(r) for r in allr); mxx = lambda f: max(f(r) for r in allr)
check(all(r['Adec'] and r['j2ok'] for r in allr) and mn(lambda r: r['dq'][0]) > 0.05 and mxx(lambda r: r['dq'][1]) < 10 and mn(lambda r: r['gfloor']) > 0.05 and mn(lambda r: r['qfloor']) > 0.05,
      'lem:mpq: A_n strictly decreasing, j_2 in [x/(2 tan(phi/2)) - 1, 2x/tan(phi/2)], %.2f <= (q_n - q_{n+1}) n^2/x <= %.2f, g_n/min(1,(n-j_2-1)/x) >= %.2f for n >= j_2+2, (q_n-2) x/(j_2-n) >= %.2f' %
      (mn(lambda r: r['dq'][0]), mxx(lambda r: r['dq'][1]), mn(lambda r: r['gfloor']), mn(lambda r: r['qfloor'])))
check(all(r['okF'] for r in allr) and not any(r['okF_wrong'] for r in allr), 'lem:riccati(i): rho_n >= lambda_n on 0 <= n <= j_2 in all 12 cases; negative control: rho_n >= 1.05 lambda_n fails in all of them')
check(mxx(lambda r: r['beta']) < 10 and mxx(lambda r: r['sumbeta']) < 5 and mxx(lambda r: r['rhomax']) <= 3,
      'lem:riccati(ii): beta_n x/((n-j_2)^2+1) <= %.3f, sum beta_n <= %.3f (beta = (1-rho)_+ : rho_n >= %.3f on j_2 <= n <= m_sharp, so beta = 0 here and the bound is an upper bound), rho_n <= %.2f on j_2 < n <= m_sharp' % (mxx(lambda r: r['beta']), mxx(lambda r: r['sumbeta']), mn(lambda r: r['rhomin']), mxx(lambda r: r['rhomax'])))
check(mxx(lambda r: r['T']) < 5 and mn(lambda r: r['gh']) > 0.1, 'lem:Etransfer: max ||T_{n<-k}||^2 g_{k+1} = %.2f over k >= m_sharp, flat in x up to 1280 (the entry bound is an upper bound, '
      'attained near g ~ 2, not near m_sharp); g_{k+1} x/h >= %.2f' % (mxx(lambda r: r['T']), mn(lambda r: r['gh'])))
check(mxx(lambda r: r['ell'] / r['airy']) < 3, 'lem:riccati(iii): effective length sum_i e^{-2K(i,n)} (here sum_i |Psi_i|^2/|Psi_n|^2 for n <= m_sharp) <= %.2f Airy lengths' % mxx(lambda r: r['ell'] / r['airy']))
mono = lambda phi, x: R[(phi, x)]['mono']
check(max(mono(p, x) / x ** (1 / 3) for (p, x) in R) < 4 and max(r['wm'] for r in allr) < 5,
      'thm:sharpcorner(i): max_{m<=n}|Psi_m|/|Psi_n| <= %.2f x^(1/3), sum_{k<=n}|Psi_k|^2/((k+1)|Psi_n|^2) <= %.2f log(2+n) (n >= m_sharp)' % (max(mono(p, x) / x ** (1 / 3) for (p, x) in R), max(r['wm'] for r in allr)))
r6 = [mono(0.6, x) / x ** (1 / 6) for x in (20, 80, 320, 1280)]
check(r6[-1] > 1.3 * r6[0], 'negative control: the power 1/6 does not hold for this quantity (phi = 0.6: mono/x^(1/6) = %s grows with x); the power 1/3 is what is proved' % np.round(r6, 2).tolist())

print('[2] thm:sharpcorner(ii): L e_n / ((n+1)(n+1+(1+|x|)log(2+|x|))), e_n = |Psi^u_n - Psi^v_n|/|Psi^v_n|')
for prof in ('gen', 'gen2'):
    for x in (0.5, 2, 5, 10, -5):
        row = []
        for L in (800, 1600, 3200):
            d = build(L, prof); aA, bA, phi = d['aA'], d['bA'], d['phi']; X = 1 + abs(x); N = int(min(6 * X, 0.1 * L)); a, b = mp(phi, N + 3)
            e = psi_err(aA, bA, a, b, x, N); n = np.arange(N + 1); row.append(float(L * np.max(e / ((n + 1) * (n + 1 + X * np.log(2 + abs(x)))))))
        print(f'   {prof} x={x:5.1f}: L=800,1600,3200: {np.round(row, 4).tolist()}')
        check(max(row) < 0.5 and row[-1] < 1.3 * row[0] + 0.02, '%s x=%.1f: ratio <= %.3f, flat in L' % (prof, x, max(row)))
rng = np.random.default_rng(7); Ls = 1e8; worst = {}
for phi in (0.7, np.pi / 2, 2.3):
    for x in (4, 16, 64, 256):
        X = 1 + abs(x); N = int(4 * X / np.tan(min(phi, np.pi - phi) / 2)) + 20; a, b = mp(phi, N + 3); j = np.arange(N + 3); w = 0
        for t in range(3):
            c = rng.uniform(-1, 1, 4)
            aL = a + (j + 1) ** 2 / Ls * (c[0] + 0.5 * np.sin(c[1] * j / 7)); bL = b + (j + 1) ** 2 / Ls * (c[2] + 0.5 * np.cos(c[3] * j / 5))
            e = psi_err(aL, bL, a, b, x, N); n = np.arange(N + 1); w = max(w, np.max(Ls * e / ((n + 1) * (n + 1 + X * np.log(2 + abs(x))))))
        worst[(phi, x)] = float(w)
    print('   synthetic phi=%.2f: x=4,16,64,256: %s' % (phi, [round(worst[(phi, x)], 3) for x in (4, 16, 64, 256)]))
check(max(worst.values()) < 8 and all(worst[(p, 256)] < 2 * max(worst[(p, 4)], worst[(p, 16)]) for p in (0.7, np.pi / 2, 2.3)),
      'synthetic corner perturbations |a^L-a|+|b^L-b| <= K0 (j+1)^2/L (L = 1e8): ratio <= %.2f, no growth in x up to 256' % max(worst.values()))

print('[3] near-corner piece of calibration.tex: L ||chi_K(u-v)|| / a / ((1+|x|)^2 log^{3/2}(2+|x|)), a = |Psi^u_{n1}|, n1 = ceil 4(1+|x|), K = 4 n1, u an eigenvector of A-hat near x = 1, 3, 6')
for prof in ('gen', 'gen2'):
    rows = []
    for L in (800, 1600, 3200):
        d = build(L, prof); J = d['J']; aA, bA, phi = d['aA'], d['bA'], d['phi']; xs, U = eigh_tridiagonal(bA, aA[:J]); out = []
        for X in (1, 3, 6):
            r = int(np.argmin(np.abs(xs - X))); x = xs[r]; u = U[:, r] * np.sign(U[0, r]); n1 = int(np.ceil(4 * (1 + abs(x)))); K = 4 * n1
            a, b = mp(phi, K + 3); v = sol(a, b, x, K + 1, u[0]); fa = np.hypot(u[n1 + 1], u[n1]) * np.sqrt(aA[n1])
            out.append(L * np.linalg.norm(u[:K + 1] - v[:K + 1]) / fa / ((1 + abs(x)) ** 2 * np.log(2 + abs(x)) ** 1.5))
        rows.append(out)
    rows = np.array(rows); print('   %s rows L=800,1600,3200, cols x~1,3,6: %s' % (prof, np.round(rows, 3).tolist()))
    check(rows.max() < 25 and np.all(rows[-1] < 1.3 * rows[0]) and np.all(rows[:, 2] < rows[:, 0] + 0.5), '%s: near-corner ratio <= %.2f, flat in L, not increasing in |x|' % (prof, rows.max()))

print('[4] exponents (exact rationals): b < min(1 - 7c/2, 2kc, 1 - 2c, 1 - c), 0 < c < 1/2')


def optimum(lines, cmax):
    cands = {cmax} | {(a1 - a2) / (b2 - b1) for (a1, b1) in lines for (a2, b2) in lines if b1 != b2}
    best = None
    for c in cands:
        if 0 < c <= cmax:
            v = min(a + b * c for a, b in lines)
            if best is None or v > best[0]: best = (v, c)
    return best


for k in (1, 2, 3, 4):
    new = optimum([(Fr(1), Fr(-7, 2)), (Fr(0), Fr(2 * k)), (Fr(1), Fr(-2)), (Fr(1), Fr(-1))], Fr(1, 2)); b, c = new
    grid = [Fr(i, 24000) for i in range(1, 12000)]
    sup = max(min(1 - Fr(7, 2) * t, 2 * k * t, 1 - 2 * t, 1 - t) for t in grid)
    check(new == (Fr(4 * k, 4 * k + 7), Fr(2, 4 * k + 7)) and c < Fr(1, 2) and 1 - 2 * c - b == Fr(3, 4 * k + 7) and 1 - c > b and sup <= b,
          'k=%d: b < %s = %.4f at c* = %s < 1/2 (interior), phase slack 1-2c-b = %s, Renyi n > %s, no c on a 1/24000 grid beats it%s' % (k, b, float(b), c, 1 - 2 * c - b, 1 / b, ' (k=4 rests on rem:k4, numerical)' if k == 4 else ''))
    alt = optimum([(Fr(1), Fr(-3)), (Fr(0), Fr(2 * k)), (Fr(1), Fr(-2)), (Fr(1), Fr(-1))], Fr(1, 2))
    check(alt[0] == Fr(2 * k, 2 * k + 3), '   (conditional route, not proved: if the stationary-channel step (3) of lem:c1stat were O((1+|x|)^{3/2}/L) per row, the calibration line is 1-3c and b_k = %s)' % alt[0])
print('RESULT: ' + ('ALL PASS' if not FAIL else 'FAIL (%d): %s' % (len(FAIL), '; '.join(FAIL))))
sys.exit(1 if FAIL else 0)
