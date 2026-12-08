#!/usr/bin/env python3
"""Checks for notes/chord_variance.tex (Theorem thm:cv): for two Dirichlet ends, (S_2), no turning point, mu_F mid-gap, every K-cut configuration,
Tr C_A(1-C_A) = sum_i (ell_i + 1 + gamma_E)/(2 pi^2) + O(log L / L), directly from the chord kernel; ring analogue, K even.  Exact identities are
tested with mpmath, the rest is floating point = numerical evidence for rates (the theorem is proved in the note; the checks guard the signs, the
constants and the decomposition).

Open chain: Y on {1..N}, a_n = A(n/N), b_n = B(n/N), Dirichlet ends, P = 1(Y <= mu_F), mu_F mid-gap; profiles A, B of verify_w1_chord_kernel.py.
Cuts n_i = int(f_i N); K^2 = N + O1 + O2 + X of the note (N = non-oscillating, O1/O2 = oscillating, X = cross term).
  [1] Lemma cv-cell (mpmath): the cell integral = log(...) = xy + e_2(x,y); sum_{d>=2} d e_2(1/d,1/d) = log 2 - gamma_E.
  [2] The decomposition K^2 = N + O1 + O2 + X to 1e-12 pointwise over all pairs, K = 3, both orientations, including the sign of X (+ for m<n).
  [3] Lemma cv-red: N (sum K^2 - sum P^2) is small, N = 200..1600.
  [4] Lemma cv-N: N [2 pi^2 sum N - (sum(ell_i - log sin phi_i) + K(1+gamma_E-log 2))] bounded and converging, K = 1..4.
  [5] Lemma cv-O: N [2 pi^2 sum O1 - sum log(2 sin phi_i)] bounded; N 2 pi^2 sum (O2 + X) bounded by a slowly growing oscillation (class N).
  [6] Theorem thm:cv: N * remainder bounded, K = 1..4, 8 configurations, profiles A and B, N = 200..3200.
  [7] Ring (closed filling, mid-gap), K = 2, 4, 6, with cuts at the origin link: N * remainder small.
  [8] Negative controls: constant without gamma_E - log 2; no image term; single-cut scales without chord factors (K >= 2); wrong image sign.
Exits nonzero if a check fails; the last line is RESULT.
"""
import sys
import time
import numpy as np
import mpmath as mp
from scipy.linalg import eigh_tridiagonal

T0 = time.time()
EG = float(mp.euler)
FAIL = []


def report(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAIL.append(msg)


PROFILES = {
    'A': (lambda x: 1 + 0.3 * np.sin(2 * x + 0.4) + 0.2 * x, lambda x: 0.3 * np.cos(x + 0.7), 0.2),
    'B': (lambda x: 1.5 + 0.5 * np.cos(5 * x), lambda x: 0.6 * np.sin(3 * x) - 0.2, -0.3),
}
CONFS = [([0.3], 1), ([0.5], -1), ([0.62], 1), ([0.25, 0.6], 1), ([0.3, 0.7], -1), ([0.2, 0.45, 0.75], 1),
         ([0.15, 0.4, 0.6, 0.85], -1), ([0.2, 0.4, 0.6, 0.8], 1)]


# ------------------------------------------------------------------ open chain
def chain(N, prof):
    """Travel-time data at the mid-gap Fermi level: tau_n, c_n, Phi_n (0..N+1), vartheta_r (1..N+1), and P."""
    A, B, mu0 = PROFILES[prof]
    n = np.arange(1, N + 1.)
    a, b = A(n / N), B(n / N)
    a[N - 1] = a[N - 2]                                    # a_N := a_{N-1}
    E, V = eigh_tridiagonal(b, a[:N - 1])
    k = int(np.sum(E < mu0))
    mu = 0.5 * (E[k - 1] + E[k])
    P = V[:, :k] @ V[:, :k].T
    aa = np.concatenate([[a[0]], a])
    ab = np.sqrt(aa[1:] * aa[:-1])
    th = np.arccos((mu - b) / (2 * ab))
    th = np.concatenate([[th[0]], th, [th[-1]]])
    abx = np.concatenate([[ab[0]], ab, [ab[-1]]])
    w = 1 / (2 * abx * np.sin(th))
    Phi = np.concatenate([[0], np.cumsum(0.5 * (th[:-1] + th[1:]))])
    S = np.concatenate([[0], np.cumsum(0.5 * (w[:-1] + w[1:]))])
    vth = np.zeros(N + 2)
    vth[1:] = 0.5 * (th[:-1] + th[1:])
    return dict(N=N, P=P, tau=S / S[-1], c=w / S[-1], al=np.pi / 2 - Phi, vth=vth)


def split(D, ns, s1):
    """Index arrays (1-based sites) of A and A^c: A lies to the left of the first cut iff s1 = +1."""
    N = D['N']
    idx = np.zeros(N + 1, bool)
    bd = [0] + list(ns) + [N]
    for k in range(len(ns) + 1):
        if (s1 == 1) == (k % 2 == 0):
            idx[bd[k] + 1:bd[k + 1] + 1] = True
    return np.where(idx[1:])[0] + 1, np.where(~idx[1:])[0] + 1


def pieces(D, Ai, Bi, image_sign=1.0, drop_image=False):
    """Pointwise K^2 and its parts N, O1, O2, X over A x A^c (sign of X by the order of m, n)."""
    tau, c, al = D['tau'], D['c'], D['al']
    m, n = Ai[:, None], Bi[None, :]
    cc = c[m] * c[n]
    Dm = np.sin(np.pi * np.abs(tau[m] - tau[n]) / 2)
    Dp = np.sin(np.pi * (tau[m] + tau[n]) / 2)
    hi, lo = np.maximum(m, n), np.minimum(m, n)
    Kk = 0.5 * np.sqrt(cc) * (-np.sin(al[lo] - al[hi]) / Dm + image_sign * np.sin(al[lo] + al[hi]) / Dp)
    Nn = cc / 8 * (1 / Dm ** 2 + (0 if drop_image else 1 / Dp ** 2))
    O1 = -cc / 8 * np.cos(2 * (al[n] - al[m])) / Dm ** 2
    O2 = -cc / 8 * np.cos(2 * (al[n] + al[m])) / Dp ** 2
    X = np.where(m < n, 1.0, -1.0) * cc / 4 * (np.cos(2 * al[m]) - np.cos(2 * al[n])) / (Dm * Dp)
    return Kk ** 2, Nn, O1, O2, X


def scales(D, ns, s1, chords=True):
    """ell_i of eq:mkscaleI (chords=False: the single-cut scales without the factors to the other charges), and phi_i."""
    tau, c, vth = D['tau'], D['c'], D['vth']
    s = [s1 * (-1) ** i for i in range(len(ns))]
    t = [0.5 * (tau[n] + tau[n + 1]) for n in ns]
    ell, phis = [], []
    for i, ni in enumerate(ns):
        phi, ch = vth[ni + 1], 0.5 * (c[ni] + c[ni + 1])
        lf = 4 / (np.pi * ch) * np.sin(phi) * np.sin(np.pi * t[i])
        for j in range(len(ns)):
            if j != i and chords:
                lf *= (np.sin(np.pi * (t[i] + t[j]) / 2) / abs(np.sin(np.pi * (t[i] - t[j]) / 2))) ** (s[i] * s[j])
        ell.append(np.log(lf))
        phis.append(phi)
    return np.array(ell), np.array(phis)


def analyse(D, ns, s1):
    N, P = D['N'], D['P']
    K = len(ns)
    Ai, Bi = split(D, ns, s1)
    var = (P[np.ix_(Ai - 1, Bi - 1)] ** 2).sum()
    K2, Nn, O1, O2, X = pieces(D, Ai, Bi)
    ell, phis = scales(D, ns, s1)
    two = 2 * np.pi ** 2
    pred = (ell.sum() + K * (1 + EG)) / two
    predN = ell.sum() - np.log(np.sin(phis)).sum() + K * (1 + EG - np.log(2))
    predO = np.log(2 * np.sin(phis)).sum()
    return dict(tot=N * (var - pred), red=N * (K2.sum() - var), nn=N * (two * Nn.sum() - predN),
                o1=N * (two * O1.sum() - predO), ox=N * two * (O2 + X).sum(), K=K, var=var, ell=ell, Nsum=two * Nn.sum(),
                predN=predN)


# ------------------------------------------------------------------ [1]
def check1():
    mp.mp.dps = 30
    worst = mp.mpf(0)
    for (a, b, a2, b2) in [(0, 1, 2, 3), (0, 1, 1.5, 2.5), (0, 0.8, 5, 5.9), (0.1, 0.3, 0.9, 1.4)]:
        a, b, a2, b2 = map(mp.mpf, (a, b, a2, b2))
        num = mp.quad(lambda t, u: 1 / (u - t) ** 2, [a, b], [a2, b2])
        lg = mp.log((a2 - a) * (b2 - b) / ((a2 - b) * (b2 - a)))
        D = (a2 + b2) / 2 - (a + b) / 2
        x, y = (b - a) / D, (b2 - a2) / D
        ser = x * y + mp.nsum(lambda k: ((((x + y) / 2) ** (2 * k)) - (((y - x) / 2) ** (2 * k))) / k, [2, mp.inf])
        worst = max(worst, abs(num - lg), abs(lg - ser))
    report(worst < 1e-20, "[1] cell identity: quadrature = log form = x y + e_2(x,y), max error %.1e" % worst)
    e2 = lambda d: -1 / mp.mpf(d) ** 2 - mp.log(1 - 1 / mp.mpf(d) ** 2)
    s = mp.nsum(lambda d: d * e2(d), [2, mp.inf])
    D_ = 4000
    part = sum(1 / mp.mpf(d) + d * mp.log(1 - 1 / mp.mpf(d) ** 2) for d in range(2, D_ + 1))
    tele = mp.harmonic(D_) - 1 - mp.log(2) - mp.log(D_) + D_ * mp.log(1 + mp.mpf(1) / D_)
    report(abs(s - (mp.log(2) - mp.euler)) < 1e-20 and abs(part - tele) < 1e-20,
           "[1] sum_{d>=2} d e_2(1/d,1/d) = %s = log 2 - gamma_E (error %.1e); partial sums = telescoped closed form" % (mp.nstr(s, 15), abs(s - (mp.log(2) - mp.euler))))


# ------------------------------------------------------------------ [2]
def check2():
    D = chain(400, 'A')
    for ns, s1 in [([int(0.2 * 400), int(0.45 * 400), int(0.75 * 400)], 1), ([int(0.3 * 400), int(0.7 * 400)], -1)]:
        Ai, Bi = split(D, ns, s1)
        K2, Nn, O1, O2, X = pieces(D, Ai, Bi)
        err = np.abs(K2 - Nn - O1 - O2 - X).max()
        wrong = np.abs(K2 - Nn - O1 - O2 + X).max()
        m, n = Ai[:, None], Bi[None, :]
        both = bool((m < n).any() and (m > n).any())
        report(err < 1e-12 and wrong > 1e-8 and both,
               "[2] K^2 = N+O1+O2+X, cuts %s, s1=%+d: max pointwise error %.1e (A has pairs m<n and m>n); opposite sign of X: %.1e" % (ns, s1, err, wrong))


# ------------------------------------------------------------------ [3]--[6]
def check_open(sizes):
    res = {}
    for prof in 'AB':
        for N in sizes:
            D = chain(N, prof)
            for ci, (f, s1) in enumerate(CONFS):
                res[(prof, N, ci)] = analyse(D, [int(x * N) for x in f], s1)
            print("   profile %s N=%4d done (%.0f s)" % (prof, N, time.time() - T0), flush=True)
    return res


def check_rates(res, sizes):
    ci_all = range(len(CONFS))
    for prof in 'AB':
        for key, name in (('red', 'sum K^2 - sum P^2'), ('nn', '2pi^2 sum N - constant'), ('o1', '2pi^2 sum O1 - sum log(2 sin phi)'),
                          ('tot', 'variance remainder')):
            mx = [max(abs(res[(prof, N, ci)][key]) for ci in ci_all) for N in sizes]
            print("   profile %s, N*|%s|, max over 8 configs, N=%s: %s" % (prof, name, list(sizes), " ".join("%.3f" % v for v in mx)))
    big = sizes[-1]
    r3 = [max(abs(res[(p, N, ci)]['red']) for p in 'AB' for ci in ci_all) for N in sizes]
    report(max(r3) < 0.05, "[3] Lemma cv-red: N|sum K^2 - sum P^2| <= %.4f (< 0.05) over both profiles, 8 configs, N=%s" % (max(r3), list(sizes)))
    r4 = max(abs(res[(p, N, ci)]['nn']) for p in 'AB' for N in sizes for ci in ci_all)
    conv = max(abs(res[(p, big, ci)]['nn'] - res[(p, sizes[-2], ci)]['nn']) for p in 'AB' for ci in ci_all)
    report(r4 < 12 and conv < 0.1, "[4] Lemma cv-N: N|2pi^2 sum N - const| <= %.2f (< 12), and converges: |value(N=%d) - value(N=%d)| <= %.3f" % (r4, big, sizes[-2], conv))
    r5 = max(abs(res[(p, N, ci)]['o1']) for p in 'AB' for N in sizes for ci in ci_all)
    report(r5 < 0.5, "[5] Lemma cv-O: N|2pi^2 sum O1 - sum log(2 sin phi)| <= %.3f (< 0.5)" % r5)
    for K in (1, 2, 3, 4):
        sel = [ci for ci, (f, s) in enumerate(CONFS) if len(f) == K]
        mxK = [max(abs(res[(p, N, ci)]['tot']) for p in 'AB' for ci in sel) for N in sizes]
        print("   K=%d: max N|rem| over profiles A, B and %d configs, N=%s: %s" % (K, len(sel), list(sizes), " ".join("%.2f" % v for v in mxK)))
    r6 = max(abs(res[(p, N, ci)]['tot']) for p in 'AB' for N in sizes for ci in ci_all)
    report(r6 < 10, "[6] Theorem thm:cv: N|Tr C_A(1-C_A) - sum_i(ell_i+1+gamma_E)/2pi^2| <= %.2f (< 10) for K=1..4, profiles A, B, N=%s" % (r6, list(sizes)))
    return r6


def check_ox(sizes):
    rows = []
    for N in sizes:
        D = chain(N, 'A')
        v = []
        for dn in range(-20, 21, 4):
            ns = [int(0.3 * N) + dn]
            Ai, Bi = split(D, ns, 1)
            _, _, _, O2, X = pieces(D, Ai, Bi)
            v.append(N * 2 * np.pi ** 2 * (O2 + X).sum())
        rows.append((N, np.sqrt(np.mean(np.square(v))), np.abs(v).max()))
    print("   N 2pi^2 sum(O2+X), profile A, K=1, 11 cut shifts: " + "; ".join("N=%d rms %.1f max %.1f" % r for r in rows))
    report(max(r[2] for r in rows) < 60, "[5] N 2pi^2 sum(O2+X) bounded by %.1f (< 60) over 11 cut shifts, N=%s (oscillating in the cut position; class N)" % (max(r[2] for r in rows), list(sizes)))


# ------------------------------------------------------------------ [7] ring
RPROF = {
    'A': (lambda x: 1 + 0.2 * np.cos(2 * np.pi * x), lambda x: 0.3 * np.sin(2 * np.pi * x), 0.2),
    'B': (lambda x: 1.2 + 0.3 * np.cos(4 * np.pi * x + 0.4), lambda x: 0.25 * np.cos(2 * np.pi * x + 1) + 0.1 * np.sin(6 * np.pi * x), -0.3),
}


def ring_setup(N, prof):
    A, B, mu0 = RPROF[prof]
    s = np.arange(N) / N
    a, b = A(s + 0.5 / N), B(s)
    Y = np.diag(b) + np.diag(a[:-1], 1) + np.diag(a[:-1], -1)
    Y[0, -1] = Y[-1, 0] = a[-1]
    E, V = np.linalg.eigh(Y)
    k0 = int(np.sum(E <= mu0))
    k = min((k for k in range(k0 - 3, k0 + 4) if (N - k) % 2 == 1), key=lambda k: abs(k - k0))     # closed filling: N - n_F odd
    mu = 0.5 * (E[k - 1] + E[k])
    ab = np.sqrt(a * np.roll(a, 1))
    th = np.arccos((mu - b) / (2 * ab))
    w = 1 / (2 * ab * np.sin(th))
    vp = 0.5 * (np.roll(w, 1) + w)
    S = vp.sum()
    return dict(P=V[:, :k] @ V[:, :k].T, th=th, vp=vp, S=S, tau=np.cumsum(vp) / S, Xi=np.cumsum(th) - 0.5 * th, c=w / S)


def ring_run(R, ns):
    """ns: cut links (n, n+1 mod N), increasing; A = arcs (n_0,n_1], (n_2,n_3], ...; pairs use the line arc between the two sites."""
    N = len(R['c'])
    K = len(ns)
    s = [-(-1) ** i for i in range(K)]
    A = np.concatenate([np.arange(ns[m] + 1, ns[m + 1] + 1) for m in range(0, K, 2)])
    mask = np.zeros(N, bool)
    mask[A] = True
    B = np.where(~mask)[0]
    var = (R['P'][np.ix_(A, B)] ** 2).sum()
    tau, c, Xi = R['tau'], R['c'], R['Xi']
    x, y = A[:, None], B[None, :]
    cc = c[x] * c[y]
    dt, dX = tau[x] - tau[y], Xi[x] - Xi[y]
    K2 = cc * np.sin(dX) ** 2 / np.sin(np.pi * dt) ** 2
    ell, phis = [], []
    tc = [0.5 * (tau[n] + tau[(n + 1) % N] + (n == N - 1)) for n in ns]
    for i, n in enumerate(ns):
        phi, ch = 0.5 * (R['th'][n] + R['th'][(n + 1) % N]), R['vp'][(n + 1) % N] / R['S']
        lf = 2 / (np.pi * ch) * np.sin(phi)
        for j in range(K):
            if j != i:
                lf *= abs(np.sin(np.pi * (tc[i] - tc[j]))) ** (-s[i] * s[j])
        ell.append(np.log(lf))
        phis.append(phi)
    ell = np.array(ell)
    pred = (ell.sum() + K * (1 + EG)) / (2 * np.pi ** 2)
    return N * (var - pred), N * (K2.sum() - var), var - pred


def check_ring():
    cfgs = [lambda N: [int(.2 * N), int(.55 * N)], lambda N: [int(.1 * N), int(.3 * N), int(.5 * N), int(.8 * N)],
            lambda N: [int(x * N) for x in (.05, .2, .4, .7, .8, .95)], lambda N: [0, int(.25 * N), int(.3 * N), int(.55 * N)],
            lambda N: [int(.25 * N), int(.3 * N), int(.55 * N), N - 1], lambda N: [int(.4 * N), N - 1]]   # last two: cut on the origin link (N-1, 0)
    worst, worst_red, rows = 0.0, 0.0, []
    for prof in 'AB':
        for N in (200, 400, 800, 1600):
            R = ring_setup(N, prof)
            for cf in cfgs:
                ns = cf(N)
                tot, red, raw = ring_run(R, ns)
                worst, worst_red = max(worst, abs(tot)), max(worst_red, abs(red))
                rows.append((prof, N, len(ns), tot, raw))
        print("   ring profile %s done (%.0f s)" % (prof, time.time() - T0), flush=True)
    for K in (2, 4, 6):
        for prof in 'AB':
            v = [max(abs(r[3]) for r in rows if r[0] == prof and r[1] == N and r[2] == K) for N in (200, 400, 800, 1600)]
            print("   ring profile %s, K=%d: max N|rem| at N=200..1600: %s" % (prof, K, " ".join("%.4f" % x for x in v)))
    w2 = max(r[1] * abs(r[3]) for r in rows)
    report(worst < 0.05 and worst_red < 0.05 and w2 < 20, "[7] ring, K=2,4,6 (cuts incl. link (0,1) and the origin link (N-1,0)): N|rem| <= %.4f, N|sum K_arc^2 - sum P^2| <= %.4f (both < 0.05), N^2|rem| <= %.1f (< 20: numerically O(N^-2))" % (worst, worst_red, w2))
    return rows


# ------------------------------------------------------------------ [8]
def pair_error(D, sign):
    """max over all pairs m > n of L (m-n) |P - K| with the image term of K taken with the given sign."""
    N, tau, c, al = D['N'], D['tau'], D['c'], D['al']
    i, j = np.tril_indices(N, -1)
    i, j = i + 1, j + 1
    K = 0.5 * np.sqrt(c[i] * c[j]) * (-np.sin(al[j] - al[i]) / np.sin(np.pi * (tau[i] - tau[j]) / 2)
                                      + sign * np.sin(al[j] + al[i]) / np.sin(np.pi * (tau[i] + tau[j]) / 2))
    return np.max(N * (i - j) * np.abs(D['P'][i - 1, j - 1] - K))


def check_controls(res):
    N = 1600
    D = chain(N, 'A')
    two = 2 * np.pi ** 2
    out = []
    for f, s1 in [([0.25, 0.6], 1), ([0.2, 0.45, 0.75], 1)]:
        ns = [int(x * N) for x in f]
        K = len(ns)
        Ai, Bi = split(D, ns, s1)
        base = analyse(D, ns, s1)
        a = abs(N * (base['Nsum'] - (base['predN'] - K * (EG - np.log(2)))))            # (a) constant without gamma_E - log 2
        Nn0 = pieces(D, Ai, Bi, drop_image=True)[1]
        b = abs(N * (two * Nn0.sum() - base['predN']))                                    # (b) no image term in N
        ell1, phis = scales(D, ns, s1, chords=False)
        c = abs(N * (base['var'] - (ell1.sum() + K * (1 + EG)) / two))                    # (c) single-cut scales, no chord factors
        d = abs(N * (base['var'] - (base['ell'].sum() + K * (1 + EG) - np.log(2 * np.sin(phis)).sum()) / two))   # (d) O1 dropped
        out.append((a, b, c, d))
        print("   controls N=%d, K=%d: constant without gamma_E-log2: %.1f | no image term in N: %.1f | no chord factors: %.1f | O1 dropped: %.1f" % ((N, K) + out[-1]))
    mn = np.min(np.array(out), axis=0)
    report(mn.min() > 50, "[8] negative controls fail by a factor ~N: N*error >= %.0f, %.0f, %.0f, %.0f (against N*|rem| <= 10)" % tuple(mn))
    D4 = chain(400, 'A')
    good, bad = pair_error(D4, +1), pair_error(D4, -1)
    report(good < 1.5 and bad > 50, "[8] kernel with the wrong image sign fails at pair level: max L d|P-K| = %.2f (correct) vs %.1f (sign -), N=400" % (good, bad))


if __name__ == "__main__":
    sizes = (200, 400, 800, 1600, 3200)
    check1()
    check2()
    res = check_open(sizes)
    check_rates(res, sizes)
    check_ox((400, 800, 1600, 3200))
    rows = check_ring()
    check_controls(res)
    print("elapsed %.0f s" % (time.time() - T0))
    print("RESULT=" + ("PASS" if not FAIL else "FAIL (" + "; ".join(FAIL) + ")"))
    sys.exit(1 if FAIL else 0)
