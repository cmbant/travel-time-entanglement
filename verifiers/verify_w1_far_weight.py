#!/usr/bin/env python3
"""Verifier for notes/far_weight_higher.tex (higher far weights ||B A^k||, k=2,3; exponents of the constants).

Chains: the paper's Definition def:tt with two Dirichlet ends (chain.py convention): a_n = A(n/L) links n,n+1, b_n = B(n/L), N = L,
Fermi level mu = 0.2 (mu_F = midgap), cut n0 = L/2.  'generic': A = 1+0.3 sin(2x+0.4)+0.2x, B = 0.3 cos(x+0.7) (A'(0), B'(0) != 0, S_2 holds);
'flat0': A = 1+0.3 sin^2(2 pi x), B = 0.3 cos x (A'(0) = B'(0) = 0).
  [1] exact-symbolic: formal words of D_{k,i} (k<=6): sum m_r = k-i, #(m_r = 0) >= i, D32, D31, D33 coefficients; word expansion = matrix recurrence.
  [2] exact normal ordering P T^k = sum F_i(H) D_{k,i}, T = gH+Hg, on random Jacobi matrices (k<=4), bandwidth; the report's D32/D31 and the 1/2-normalisation fail.
  [3] difference counting near the Dirichlet node (numerical evidence): even extension of g, rows <= 8 of ad^m(g) on 'generic': L^2, L^2, L^3 flat for m = 1, 2, 3, bulk L^m flat;
      ad^4 is not O(L^-4) on 'generic' and is on 'flat0'.
  [4] Theorem B (numerical evidence): ||B A^k||, ||B A^k||_HS^2/log L flat for k = 2, 3 on 'generic', L = 100..800; k = 4 grows on 'generic', flat on 'flat0';
      negative controls: an interior kink (S_1 only) keeps k = 2 flat and breaks k = 3.
  [5] Corollary C: Tr C'(1-C') = ||B Pi'||_HS^2 + ||Pi' C Pi||_HS^2, ||B Pi'||_HS^2 <= X^{-2k} ||B A^k||_HS^2, Bessel inequality (exact, also on random matrices).
  [6] Lemma D2 (Pythagorean identity) to 1e-12.
  [7] Lemma D1: I(LF) = int h ({G/pi} - 1/2) ds = -sin(2 theta0)/(2 pi^2 LF)(1+O(LF^-2)), slope -1 (numerical evidence).
  [8] calibration error L * max|<u,Cu> - nu(2 pi x)| ~ 0.01 on |x| <= 2.5 (numerical evidence; the rate L^-1 is proved in calibration.tex, thm:calone, see verify_w1_calibration.py).
  [9] exact-rational exponent optimisation with the paper's calibration: 3/17, 4/21 (k=1 gives the paper's 1/9); the exponents with the calibration L^-1 of
      calibration.tex and the sharp phase (proved on that class: sharp_phase.tex, thm:sharpS2; 4/11, 8/15, 12/19, 16/23 for k = 1..4, k = 4 resting on rem:k4) are
      checked in verify_w1_calibration.py [8], verify_w1_sharp_phase.py [5] and verify_w1_corner_comparison.py [4].
Exits nonzero on failure.  Runs in about 30 s.
"""
import sys
from fractions import Fraction as Fr
import numpy as np
import scipy.linalg as sl
from scipy.special import loggamma
from scipy.optimize import brentq

FAIL = []


def check(ok, msg):
    print(('PASS ' if ok else 'FAIL ') + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def tiny(x, floor=1e-12):
    # rounding-level residuals are printed as a bound, so the log does not depend on BLAS/thread rounding
    return '< %.0e' % floor if abs(x) < floor else '%.1e' % abs(x)


def build(L, Af, Bf, mu=0.2, cut=0.5, spectral=True):
    n = np.arange(1, L + 1, dtype=float)
    a, b = Af(n / L), Bf(n / L)
    Y = np.diag(b) + np.diag(a[:L - 1], 1) + np.diag(a[:L - 1], -1)
    d = dict(L=L, a=a)
    if spectral:
        ev, V = np.linalg.eigh(Y)
        nF = int(np.sum(ev <= mu)); muF = 0.5 * (ev[nF - 1] + ev[nF])
        d['P'] = V[:, :nF] @ V[:, :nF].T
    else:
        ev, V = np.linalg.eigh(Y); nF = int(np.sum(ev <= mu)); muF = 0.5 * (ev[nF - 1] + ev[nF])
    H = Y - muF * np.eye(L)
    n0 = int(round(cut * L))
    anm1 = np.concatenate([[a[0]], a[:L - 1]]); an = a.copy(); an[-1] = a[-2]
    abar = np.sqrt(an * anm1); th = np.arccos(-(b - muF) / (2 * abar)); w = 1 / (2 * abar * np.sin(th))
    wf = np.concatenate([[w[0]], w, [w[-1]]]); tau = np.concatenate([[0], np.cumsum(0.5 * (wf[:-1] + wf[1:]))]); tau /= tau[-1]
    G = np.cos(np.pi * tau); gf = G - 0.5 * (G[n0] + G[n0 + 1])          # gf[0..N+1]
    g = gf[1:L + 1]
    OmT = 2 * np.sin(th[n0 - 1]) * (gf[n0 - 1] + gf[n0]) * anm1[n0 - 1]
    T = np.diag(g) @ H + H @ np.diag(g)
    d.update(H=H, g=g, gf=gf, n0=n0, OmT=OmT, T=T, Ah=T[:n0, :n0] / OmT)
    return d


GEN = (lambda x: 1 + 0.3 * np.sin(2 * x + 0.4) + 0.2 * x, lambda x: 0.3 * np.cos(x + 0.7))
FLAT0 = (lambda x: 1 + 0.3 * np.sin(2 * np.pi * x) ** 2, lambda x: 0.3 * np.cos(x))
KINK = (lambda x: 1 + 0.5 * np.abs(x - 0.3), lambda x: 0.3 * np.cos(x))


def ad(H, X):
    return H @ X - X @ H


def formal_words(K):
    D = {(0, 0): {(): 1}}
    for k in range(K):
        for i in range(k + 2):
            new = {}
            def add(w, c): new[w] = new.get(w, 0) + c
            for w, c in D.get((k, i - 1), {}).items(): add(w + (0,), 2 * c)
            for w, c in D.get((k, i), {}).items():
                for r in range(len(w)): add(w[:r] + (w[r] + 1,) + w[r + 1:] + (0,), -2 * c)
                add(w + (1,), -c)
            D[(k + 1, i)] = {w: c for w, c in new.items() if c}
    return D


print('[1] formal words (exact)')
D = formal_words(6)
ok = all(all(sum(w) == k - i and len(w) == k and sum(1 for m in w if m == 0) >= i for w in D[(k, i)]) for k in range(7) for i in range(k + 1))
check(ok, 'every monomial of D_{k,i} (k<=6) has k factors, sum m_r = k-i, at least i undifferentiated g')
check(D[(3, 3)] == {(0, 0, 0): 8}, 'D33 = 8 g^3')
check(D[(2, 2)] == {(0, 0): 4} and D[(2, 1)] == {(1, 0): -6, (0, 1): -2} and D[(2, 0)] == {(2, 0): 2, (1, 1): 1}, 'k=2 forms')
check(D[(3, 2)] == {(1, 0, 0): -20, (0, 1, 0): -12, (0, 0, 1): -4}, 'D32 = -20 ad(g)g^2 - 12 g ad(g) g - 4 g^2 ad(g)')
check(D[(3, 1)] == {(2, 0, 0): 16, (0, 2, 0): 4, (1, 1, 0): 18, (1, 0, 1): 6, (0, 1, 1): 2},
      'D31 = 16 ad2 g g + 4 g ad2 g + 18 ad ad g + 6 ad g ad + 2 g ad ad')

print('[2] exact normal ordering on random Jacobi matrices (T = gH+Hg)')
rng = np.random.default_rng(1)
N = 14
a_ = rng.uniform(0.8, 1.5, N - 1); b_ = rng.normal(size=N)
H = np.diag(b_) + np.diag(a_, 1) + np.diag(a_, -1)
ev, V = np.linalg.eigh(H); occ = ev <= 0
F = lambda i: V @ np.diag(ev ** i * occ) @ V.T
g = np.diag(rng.normal(size=N)); I = np.eye(N)
T = g @ H + H @ g
Dm = {(0, 0): I}
Dk = lambda k, i: Dm.get((k, i), np.zeros((N, N)))
adg = [g]
for m in range(5): adg.append(ad(H, adg[-1]))
for k in range(4):
    for i in range(k + 2): Dm[(k + 1, i)] = 2 * Dk(k, i - 1) @ g - 2 * ad(H, Dk(k, i)) @ g - Dk(k, i) @ adg[1]
for k in range(1, 5):
    lhs = F(0) @ np.linalg.matrix_power(T, k); rhs = sum(F(i) @ Dm[(k, i)] for i in range(k + 1))
    rel = np.abs(lhs - rhs).max() / np.abs(lhs).max()
    bw = max(max((abs(p - q) for p in range(N) for q in range(N) if abs(Dm[(k, i)][p, q]) > 1e-9 * np.abs(Dm[(k, i)]).max()), default=0) - (k - i) for i in range(k + 1))
    check(rel < 1e-11 and bw <= 0, 'k=%d: P T^k = sum F_i D_ki (relative error %s), bandwidth <= k-i' % (k, tiny(rel)))
mono = lambda w: np.linalg.multi_dot([adg[m] for m in w]) if len(w) > 1 else adg[w[0]]
err = max(np.abs(sum(c * mono(w) for w, c in D[(k, i)].items()) - Dm[(k, i)]).max() / max(1, np.abs(Dm[(k, i)]).max())
          for k in range(1, 5) for i in range(k))
check(err < 1e-11, 'word expansion of D_{k,i} (i<k, k<=4) equals the matrix recurrence (%s)' % tiny(err))
bad32 = -24 * adg[1] @ g @ g - 16 * g @ adg[1] @ g - 4 * g @ g @ adg[1]
bad31 = 16 * adg[2] @ g @ g + 8 * g @ adg[2] @ g + 18 * adg[1] @ adg[1] @ g + 12 * adg[1] @ g @ adg[1] + 2 * g @ adg[1] @ adg[1]
check(np.abs(bad32 - Dm[(3, 2)]).max() > 1 and np.abs(bad31 - Dm[(3, 1)]).max() > 1, 'negative: the report\'s D32 (-24,-16,-4) and D31 (8,12) forms fail')
Th = 0.5 * (H @ g + g @ H)
check(np.abs(F(0) @ Th @ Th - sum(F(i) @ Dm[(2, i)] for i in range(3))).max() > 1e-2
      and np.abs(F(0) @ Th @ Th - 0.25 * sum(F(i) @ Dm[(2, i)] for i in range(3))).max() < 1e-11,
      'negative: with the report\'s T = (Hg+gH)/2 the identity holds only with the extra factor 2^-k')

print('[3] difference counting near the node and in the bulk (numerical evidence)')
LS = [200, 400, 800, 1600]
rows = {'gen': [], 'flat0': []}
for name, ch in (('gen', GEN), ('flat0', FLAT0)):
    for L in LS:
        d = build(L, *ch, spectral=False); H_, g_ = d['H'], np.diag(d['g'])
        A = [ad(H_, g_)]
        for m in range(3): A.append(ad(H_, A[-1]))
        near = [L ** e * np.abs(X[:8, :12]).max() for e, X in zip((2, 2, 3, 4), A)]
        mid = slice(20, L // 2)
        bulk = [L ** (m + 1) * np.abs(A[m][mid, mid]).max() for m in range(3)]
        ge = d['gf'][np.abs(np.arange(-6, 7))]
        dg = [L ** e * np.abs(np.diff(ge, s)).max() for s, e in zip((1, 2, 3), (2, 2, 3))]
        bg = [L ** s * np.abs(np.diff(d['gf'][20:L // 2], s)).max() for s in (1, 2, 3)]
        rows[name].append((near, bulk, dg, bg))
        if name == 'gen': print('   gen L=%4d near-end L^2|ad1| L^2|ad2| L^3|ad3| L^4|ad4| = %s ; node dg L^2,L^2,L^3 = %s' % (L, np.round(near, 1), np.round(dg, 2)))
rat = lambda name, j, q: np.array([r[j][q] for r in rows[name]])
flat = lambda v, lo=0.8, hi=1.35: lo <= v[-1] / v[0] <= hi
check(all(flat(rat('gen', 0, q)) for q in range(3)), 'generic (A\'(0),B\'(0) != 0): near-end entries of ad^m(g), m=1,2,3 are O(L^-2), O(L^-2), O(L^-3)')
check(all(flat(rat('gen', 1, q)) for q in range(3)) and all(flat(rat('gen', 3, q)) for q in range(3)), 'bulk: ad^m(g) = O(L^-m) and Delta^s g = O(L^-s), s,m <= 3')
check(all(flat(rat('gen', 2, q)) for q in range(3)), 'even extension of g across the node: Delta g, Delta^2 g = O(L^-2), Delta^3 g = O(L^-3)')
check(rat('gen', 0, 3)[-1] / rat('gen', 0, 3)[0] > 4, 'negative: near-end ad^4(g) on generic is not O(L^-4) (L^4 max grows like L)')
check(flat(rat('flat0', 0, 3)), 'A\'(0)=B\'(0)=0: near-end ad^4(g) = O(L^-4)')

print('[4] Theorem B (numerical evidence): ||B A^k||, ||B A^k||_HS^2 / log L')


def weights(ch, L, K=4):
    d = build(L, *ch); n0 = d['n0']; M = d['P'][n0:, :n0].copy(); out = []
    for k in range(1, K + 1):
        M = M @ d['Ah']; out.append((np.linalg.norm(M, 2), np.sum(M ** 2) / np.log(L)))
    return out


Ls = [100, 200, 400, 800]
res = {nm: [weights(ch, L) for L in Ls] for nm, ch in (('gen', GEN), ('flat0', FLAT0), ('kink', KINK))}
for nm in res:
    for L, w in zip(Ls, res[nm]): print('   %-5s L=%3d ' % (nm, L) + ' '.join('k=%d op %.3f hs %.2e;' % (k + 1, *w[k]) for k in range(4)))
r = lambda nm, k, q: res[nm][-1][k - 1][q] / res[nm][0][k - 1][q]
check(all(r('gen', k, 0) < 1.3 and r('gen', k, 1) < 1.3 for k in (2, 3)), 'generic S_2 chain: ||B A^k|| and ||B A^k||_HS^2/log L flat for k=2,3 (L=100..800, ratio < 1.3)')
check(r('gen', 4, 0) > 2.0 and r('gen', 4, 1) > 2.0, 'generic chain: ||B A^4|| grows (x%.2f from L=100 to 800, ~ L^0.5)' % r('gen', 4, 0))
check(r('flat0', 4, 0) < 1.3 and r('flat0', 4, 1) < 1.3, 'A\'(0)=B\'(0)=0 chain: k=4 flat')
check(r('kink', 2, 0) < 1.3 and r('kink', 2, 1) < 1.3 and r('kink', 3, 0) > 1.4, 'interior kink (S_1 only): k=2 flat, k=3 grows (S_2 needed)')

print('[5] Corollary C and the Bessel inequality')
for L in (200, 800):
    d = build(L, *GEN); n0 = d['n0']; C = d['P'][:n0, :n0]; Bt = d['P'][n0:, :n0]
    x, U = np.linalg.eigh(d['Ah']); i3 = np.searchsorted(x, 3.0); X = 0.5 * (x[i3 - 1] + x[i3]); inW = np.abs(x) <= X
    Pip = U[:, ~inW] @ U[:, ~inW].T; Pi = U[:, inW] @ U[:, inW].T
    eps = np.linalg.norm(d['Ah'] @ C - C @ d['Ah'], 2); Cb = U.T @ C @ U
    lhs = np.trace(Pip @ C @ Pip @ (np.eye(n0) - Pip @ C @ Pip)); hs1 = np.sum((Bt @ Pip) ** 2); hs2 = np.sum((Pip @ C @ Pi) ** 2)
    check(abs(lhs - hs1 - hs2) < 1e-12, 'L=%d: Tr C\'(1-C\') = ||B Pi\'||_HS^2 + ||Pi\' C Pi||_HS^2 (%s)' % (L, tiny(lhs - hs1 - hs2)))
    M = Bt.copy(); okk = True
    for k in (1, 2, 3):
        M = M @ d['Ah']; okk &= hs1 <= X ** (-2 * k) * np.sum(M ** 2) * (1 + 1e-9)
    check(okk, 'L=%d: ||B Pi\'||_HS^2 <= X^-2k ||B A^k||_HS^2, k=1,2,3 (X=%.2f)' % (L, X))
    rb = max((abs(x[s]) - X) ** 2 * np.sum(Cb[s, inW] ** 2) for s in np.where(~inW)[0]) / eps ** 2
    check(rb <= 1 + 1e-9 and hs2 <= eps ** 2 * np.log(L) ** 2, 'L=%d: Bessel sum_r|C_sr|^2 (|x_s|-X)^2 <= eps^2 (ratio %.1e); ||Pi\' C Pi||_HS^2 = %.1e <= eps^2 log^2 L' % (L, rb, hs2))
Ar = rng.normal(size=(60, 60)); Ar = Ar + Ar.T; Cr = rng.normal(size=(60, 60)); Cr = Cr + Cr.T
xr, Ur = np.linalg.eigh(Ar); Cbr = Ur.T @ Cr @ Ur; er = np.linalg.norm(Ar @ Cr - Cr @ Ar, 2); wr = np.abs(xr) <= 3
rr = max((abs(xr[s]) - 3) ** 2 * np.sum(Cbr[s, wr] ** 2) for s in np.where(~wr)[0]) / er ** 2
check(0.01 < rr <= 1 + 1e-12, 'Bessel inequality on random symmetric matrices (non-vacuous, ratio %.2f)' % rr)

print('[6] Lemma D2 (Pythagorean identity)')
for L in (200, 800):
    d = build(L, *GEN); n0 = d['n0']; C = d['P'][:n0, :n0]; x, U = np.linalg.eigh(d['Ah']); Cb = U.T @ C @ U
    i3 = np.searchsorted(x, 3.0); X = 0.5 * (x[i3 - 1] + x[i3]); W = np.abs(x) <= X; lam = np.diag(Cb)[W]
    Cp = Cb[np.ix_(~W, ~W)]; CPi = Cb[np.ix_(W, W)]; off = Cb[np.ix_(~W, W)]
    lhs = np.trace(C - C @ C)
    rhs = np.sum(lam * (1 - lam)) + np.trace(Cp - Cp @ Cp) - np.sum((CPi - np.diag(np.diag(CPi))) ** 2) - 2 * np.sum(off ** 2)
    check(abs(lhs - rhs) < 1e-12 * max(1, abs(lhs)), 'L=%d: Tr C(1-C) = sum lam(1-lam) + Tr C\'(1-C\') - ||PiCPi-D||^2 - 2||Pi\'CPi||^2 (%s)' % (L, tiny(lhs - rhs)))

print('[7] Lemma D1: contour-strip rate (numerical evidence)')
xg, wg = np.polynomial.legendre.leggauss(24)


def Ilat(th0, LF, S=9.0):
    G = lambda s: th0 + s * np.log(LF) - np.imag(loggamma(0.5 + 1j * s))
    h = lambda s: 1 / (4 * np.cosh(np.pi * s) ** 2)
    pts = [-S] + [brentq(lambda s: G(s) - np.pi * m, -S, S) for m in range(int(np.floor(G(-S) / np.pi)) + 1, int(np.ceil(G(S) / np.pi))) if G(-S) < np.pi * m < G(S)] + [S]
    tot = 0.0
    for lo, hi in zip(pts[:-1], pts[1:]):
        s = 0.5 * (hi - lo) * xg + 0.5 * (hi + lo); m = np.floor(G(0.5 * (hi + lo)) / np.pi)
        tot += 0.5 * (hi - lo) * np.sum(wg * h(s) * (G(s) / np.pi - m - 0.5))
    return tot


vals = {th: [Ilat(th, LF) for LF in (10, 30, 100, 300, 1000, 3000)] for th in (0.3, 1.1, 2.0)}
LFs = np.array([10, 30, 100, 300, 1000, 3000.])
rat7 = np.array([[v * LF * 2 * np.pi ** 2 / np.sin(2 * th) for v, LF in zip(vals[th], LFs)] for th in vals])
print('   I*LF*2pi^2/sin(2 theta0) =', np.round(rat7, 5).tolist())
check(np.abs(rat7 + 1).max() < 0.02 and np.abs(rat7[:, 2:] + 1).max() < 2e-4, 'I = -sin(2 theta0)/(2 pi^2 LF) (1+O(LF^-2)), theta0 = 0.3, 1.1, 2.0, LF = 10..3000')
sl7 = np.polyfit(np.log(LFs[1:]), np.log(np.abs(vals[0.3][1:])), 1)[0]
check(abs(sl7 + 1) < 0.01, 'log-log slope of |I| against LF is %.4f: the strip rate is (LF)^-1 (y0 -> 1/2), not (LF)^-1/4' % sl7)

print('[8] calibration error (numerical evidence)')
nu = lambda e: 1 / (1 + np.exp(e))
cal = []
for L in (200, 400, 800, 1600):
    d = build(L, *GEN); n0 = d['n0']; C = d['P'][:n0, :n0]; x, U = np.linalg.eigh(d['Ah'])
    lam = np.einsum('ir,ij,jr->r', U, C, U); m = np.abs(x) <= 2.5
    cal.append(L * np.abs(lam[m] - nu(2 * np.pi * x[m])).max())
print('   L * max calibration error, |x|<=2.5, L=200..1600:', np.round(cal, 4).tolist())
check(max(cal) < 0.02 and min(cal) > 0.005, 'calibration error ~ 0.01/L (flat in L*err)')

print('[9] exponents (exact rational arithmetic)')


def optimum(fs):
    best = None
    pts = {(a1 - a2) / (b2 - b1) for (a1, b1) in fs for (a2, b2) in fs if b1 != b2}
    for c in pts:
        if c > 0:
            v = min(a + b * c for a, b in fs)
            if best is None or v > best[0]: best = (v, c)
    return best


def paper_cal(k, mV=Fr(1, 4)): return [(mV, Fr(-5, 2)), (Fr(0), Fr(2 * k)), (Fr(1, 3), Fr(-4)), (Fr(1, 4), Fr(0)), (Fr(1) - 0, Fr(-1))]


for k, want_b, want_c in ((1, Fr(1, 9), Fr(1, 18)), (2, Fr(2, 13), Fr(1, 26)), (3, Fr(3, 17), Fr(1, 34)), (4, Fr(4, 21), Fr(1, 42))):
    b, c = optimum(paper_cal(k))
    check(b == want_b and c == want_c and b == Fr(k, 4 * k + 5) and c < min(Fr(1, 8), Fr(1, 12)),
          'paper calibration, k=%d: c*=%s, b<%s = %.4f, Renyi threshold n>%s' % (k, c, b, float(b), 1 / b))
grid = [Fr(i, 20000) for i in range(1, 4000)]
check(all(min(a + bb * c for a, bb in paper_cal(3)) <= Fr(3, 17) for c in grid), 'k=3: no c* on a 1/20000 grid beats 3/17')

print('RESULT: ' + ('ALL PASS' if not FAIL else 'FAIL (%d): %s' % (len(FAIL), '; '.join(FAIL))))
sys.exit(1 if FAIL else 0)
