#!/usr/bin/env python3
"""Checks for notes/turning_ends.tex: the far-field chord kernel and the separation of cuts for chains whose Fermi orbit ends at turning points.

Guarded statements (the theorems are proved in the note under the external input (C); the numbers below are exact identities or numerical evidence, class N):
  K_orb = the chord kernel of thm:chordK with the travel-time data of def:fkt-data: tau, c from the allowed orbit, alpha = beta_L - Phi, Maslov phase
  beta = +pi/4 (band-top turn), -pi/4 (band-bottom turn), pi/2 (Dirichlet), Phi built with the SITE-CENTRED hopping sqrt(a_{n-1} a_n).
Chains (exact diagonalisation, mu_F mid-gap): harmonic trap (two band-bottom turns), asymmetric non-quadratic trap, half trap (Dirichlet + turn), Krawtchouk (p=.3, filling .4).
  [1] lem:fkt-img: thermal image sum  F_b(u) = i/(2 sin(pi u/2)) + (i pi/b) sum_m (-1)^m / sinh(pi^2 (2m-u)/b)  (Poisson identity, tolerance 1e-12).
  [2] mid-gap condition (lem:fkt-eig(i)): N*gamma constant in N with the Maslov phases, growing like N without them.
  [3] thm:kt (notes/kernel_turning.tex): N^2 max|P - K_orb| flat on the far bulk pairs (delta = 0.1, kappa = 0.2), four chains; Krawtchouk also in the D-conjugated form (rem:fkt-kraw):
      the T48 kernel K_mod (PR 226 branch) with alpha' = pi/2 - Theta + omega/2 + pi n satisfies (-1)^(n+n') K_mod = chord kernel (identity, tolerance 1e-12).
  [4] Maslov negative control: beta = pi/2 at the turning ends fails, N^2 max|P-K| growing like N (traps, Krawtchouk).
  [5] prop:fkt-cov: N |Cov - (1/2pi^2) log(sin(pi(t1+t2)/2)/sin(pi(t2-t1)/2))| bounded, four chains.
  [6] thm:fkt-cgh: gluing residuals |D_L(g_1) + 2<g_1>||Z||^2| and for S_1 decay (trap, half trap); ||Z||_1 bounded.
  [7] negative control: without the term -2<h>||Z||_2^2 the residuals are > 20x larger.
  [8] eigenvectors |k| <= 3: N*(shape error) and N*(amplitude - 1) bounded in N (numerics for hypothesis (M), rem:fkt-M).
  [9] all bulk pairs: N|m-n||P - K_orb| bounded (thm:kt at all separations, numerical evidence).
  [10] convention control: Krawtchouk with the link-centred hopping in theta fails, N^2 max|P-K| growing like N.
(Far pairs in [2]-[4], [10] are subsampled every N//400 sites; [5]-[7] use cuts at orbit fractions .3, .62 shifted by 0..3 sites (0..1 for the chains that only enter [5]), X = prefix, Y = suffix.)
"""
import time
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq
from scipy.interpolate import CubicSpline

T0 = time.time()
ok_all = True
TOL = 1e-12  # one tolerance for exact identities: cancellation-limited, double precision


fm = lambda v, f: ', '.join(format(x, f) for x in v)


def check(msg, cond):
    global ok_all
    ok_all &= bool(cond)
    print(("PASS " if cond else "FAIL ") + msg, flush=True)


# ---------------------------------------------------------------- chains and orbit data
class Chain:
    """sites 1..N; a_n = A((n+1/2)/N) on links, b_n = B(n/N); Abar = site-centred hopping profile, Abar(n/N) = sqrt(a_{n-1}a_n)."""
    def __init__(self, N, A, B, sitefun=None, Abar=None):
        self.N, self.B, self.Abar = N, B, (A if Abar is None else Abar)
        n = np.arange(1, N + 1)
        self.a, self.b = sitefun(N) if sitefun else (A((np.arange(1, N) + .5) / N), B(n / N))
        self.E, self.V = eigh_tridiagonal(self.b, self.a)

    def fill(self, nF):
        self.nF, self.mu = nF, .5 * (self.E[nF - 1] + self.E[nF])
        self.P = self.V[:, :nF] @ self.V[:, :nF].T
        return self.mu

    def fill_below(self, mu0):
        return self.fill(int(np.searchsorted(self.E, mu0)))


def turning_points(A, B, mu, lo, hi, n=20001):
    D = lambda t: 4 * A(t) ** 2 - (mu - B(t)) ** 2
    t = np.linspace(lo, hi, n); d = D(t)
    return [brentq(D, t[i], t[i + 1], xtol=1e-15) for i in range(n - 1) if d[i] * d[i + 1] < 0]


class Orbit:
    """tau (travel fraction), c, alpha = beta_L - Phi on [tl,tr]; ends 'D' or 'T'; maslov=False puts beta = pi/2 at turning ends."""
    def __init__(self, ch, mu, tl, tr, el, er, maslov=True, M=100001):
        A, B, N = ch.Abar, ch.B, ch.N
        self.N, self.tl, self.tr = N, tl, tr
        th = lambda t: np.arccos(np.clip((mu - B(t)) / (2 * A(t)), -1, 1))
        self.D = lambda t: 4 * A(t) ** 2 - (mu - B(t)) ** 2
        ph = np.linspace(0, np.pi, M); t = tl + (tr - tl) * (1 - np.cos(ph)) / 2
        dt = (tr - tl) / 2 * np.sin(ph)
        with np.errstate(divide='ignore', invalid='ignore'):
            fw = dt / np.sqrt(np.abs(self.D(t)))
        if el == 'T': fw[0] = 3 * fw[1] - 3 * fw[2] + fw[3]
        if er == 'T': fw[-1] = 3 * fw[-2] - 3 * fw[-3] + fw[-4]
        h = ph[1] - ph[0]
        cum = lambda f: np.concatenate([[0], np.cumsum((f[1:] + f[:-1]) / 2 * h)])
        cw, cth = cum(fw), cum(th(t) * dt)
        self.S, self.Ph, self.T, self.Phitot = CubicSpline(ph, N * cw), CubicSpline(ph, N * cth), N * cw[-1], N * cth[-1]
        thL = float(np.round(th(np.array([tl]))[0] / np.pi) * np.pi) if el == 'T' else 0.
        thR = float(np.round(th(np.array([tr]))[0] / np.pi) * np.pi) if er == 'T' else 0.
        beta = lambda e, tt: np.pi / 2 if e == 'D' else ((np.pi / 4 if tt == 0 else -np.pi / 4) if maslov else np.pi / 2)
        self.bL, self.bR = beta(el, thL), beta(er, thR)
        self.off = thL * N * tl                       # Phi(x) = N int theta + theta_t N t_-  (lattice staggering)
        self.Phieff = self.Phitot + thL * N * tl - thR * N * tr
        self.el, self.er = el, er

    def data(self, s):
        t = s / self.N
        ph = np.arccos(np.clip(1 - 2 * (t - self.tl) / (self.tr - self.tl), -1, 1))
        return self.S(ph) / self.T, 1 / np.sqrt(self.D(t)) / self.T, self.bL - self.Ph(ph) - self.off

    def gamma(self):
        """distance of Phi_eff(mu_F) from beta_L + beta_R + pi/2 mod pi"""
        x = (self.Phieff - self.bL - self.bR - np.pi / 2) / np.pi
        return np.pi * (x - np.round(x))

    def bulk(self, delta):
        n = np.arange(1, self.N + 1); t = n / self.N
        return n[(t >= self.tl + (delta if self.el == 'T' else 0)) & (t <= self.tr - (delta if self.er == 'T' else 0))]


def kernel(tau, c, al, i, j):
    tn, tm, an, am = tau[i], tau[j], al[i], al[j]
    return .5 * np.sqrt(c[i] * c[j]) * (-np.sin(an - am) / np.sin(np.pi * (tm - tn) / 2) + np.sin(an + am) / np.sin(np.pi * (tm + tn) / 2))


def far_err(ch, orb, delta=.1, kappa=.2):
    s = orb.bulk(delta)[::max(1, ch.N // 400)]
    tau, c, al = orb.data(s.astype(float)); I, J = np.triu_indices(len(s), 1)
    k = (s[J] - s[I]) >= kappa * ch.N; I, J = I[k], J[k]
    return np.abs(ch.P[s[I] - 1, s[J] - 1] - kernel(tau, c, al, I, J)).max()


def trap(N):
    A = lambda t: np.ones_like(np.asarray(t, float)); B = lambda t: 4 * (2 * t - 1) ** 2
    ch = Chain(N, A, B); mu = ch.fill_below(0.); tl, tr = turning_points(A, B, mu, 0, 1); return ch, mu, (tl, tr, 'T', 'T')


def nonquad(N):
    A = lambda t: 1 + .25 * np.sin(2 * np.pi * t); B = lambda t: 3 * (2 * t - 1) ** 2 + .8 * (2 * t - 1) ** 3
    ch = Chain(N, A, B); mu = ch.fill_below(-.5); r = turning_points(A, B, mu, 0, 1); return ch, mu, (r[0], r[-1], 'T', 'T')


def halftrap(N):
    A = lambda t: 1 + .2 * t; B = lambda t: 4 * t ** 2
    ch = Chain(N, A, B); mu = ch.fill_below(.2); r = turning_points(A, B, mu, 0, 1); return ch, mu, (0., r[-1], 'D', 'T')


def krawtchouk(N, p=.3, fill=.4):
    q = 1 - p; Ns = N + 1; n = np.arange(0, N + 1); nn = lambda t: t * Ns - 1
    b = (p * (N - n) + q * n) / N; a = np.sqrt(p * q * (n[:-1] + 1) * (N - n[:-1])) / N
    B = lambda t: (p * (N - nn(t)) + q * nn(t)) / N
    def Abar(t):
        m = nn(np.asarray(t, float)); return np.sqrt(p * q) * (np.clip(m * (N - m + 1) * (m + 1) * (N - m), 0, None)) ** .25 / N
    ch = Chain(Ns, None, B, sitefun=lambda _: (a, b), Abar=Abar); mu = ch.fill(int(round(fill * Ns)))
    r = turning_points(Abar, B, mu, 1. / Ns, 1.); return ch, mu, (r[0], r[-1], 'T', 'T')


MODELS = {'trap': trap, 'nonquad': nonquad, 'halftrap': halftrap, 'krawtchouk': krawtchouk}


def build(name, N, maslov=True):
    ch, mu, (tl, tr, el, er) = MODELS[name](N)
    return ch, Orbit(ch, mu, tl, tr, el, er, maslov=maslov)


NS = [200, 400, 800, 1600]
# ---------------------------------------------------------------- [1] thermal image sum
worst = 0.
for b in [.5, .2, .1, .05]:
    kp = np.arange(-20000, 20000) + .5
    r = np.sign(kp) * np.exp(-b * np.abs(kp)) / (1 + np.exp(-b * np.abs(kp)))
    for u in [.3, .7, 1.2]:
        F = np.sum(r * np.exp(1j * np.pi * kp * u))
        with np.errstate(over='ignore'):
            Eb = (1j * np.pi / b) * sum((-1) ** m / np.sinh(np.pi ** 2 * (2 * m - u) / b) for m in range(-30, 31))
        worst = max(worst, abs(F - 1j / (2 * np.sin(np.pi * u / 2)) - Eb))
check(f"[1] lem fkt-img: Poisson identity for b = .5..0.05, u = .3,.7,1.2: max residual {worst:.1e} < {TOL:.0e}", worst < TOL)

# ---------------------------------------------------------------- [2]-[4] mid-gap, far-field kernel, Maslov control
res = {}
for name in MODELS:
    g, g0, e, e0 = [], [], [], []
    for N in NS:
        ch, orb = build(name, N); _, orb0 = build(name, N, maslov=False)
        g.append(N * orb.gamma()); g0.append(N * orb0.gamma()); e.append(N * N * far_err(ch, orb)); e0.append(N * N * far_err(ch, orb0))
    res[name] = (g, g0, e, e0)
    print(f"   {name:10s} N={NS}: N*gamma {np.round(g, 3)} (no Maslov {np.round(g0, 1)});  N^2 max|P-K| {np.round(e, 2)} (beta=pi/2: {np.round(e0, 1)})", flush=True)
for name in ('trap', 'nonquad', 'halftrap'):
    g, g0, e, e0 = res[name]
    check(f"[2] {name}: N*gamma constant to 1% ({g[0]:.3f}, {g[-1]:.3f}), |N*gamma| < 1; without Maslov |N*gamma| grows x{abs(g0[-1] / g0[0]):.1f} over x4 in N",
          abs(g[-1] - g[0]) < .01 * max(1, abs(g[0])) and abs(g[-1]) < 1 and abs(g0[-1]) > 3.5 * abs(g0[0]))
for name in MODELS:
    g, g0, e, e0 = res[name]
    check(f"[3] {name}: N^2 max|P - K_orb| = {fm(e, '.2f')} flat (max/min < 1.5, last < 10)", max(e) / min(e) < 1.5 and e[-1] < 10)
for name in ('trap', 'nonquad', 'krawtchouk'):
    e0 = res[name][3]
    check(f"[4] {name}: beta = pi/2 control, N^2 max|P-K| = {fm(e0, '.0f')} grows like N (ratio {e0[-1] / e0[0]:.1f} > 3.5) and is > 20x the true error",
          e0[-1] / e0[0] > 3.5 and e0[-1] > 20 * res[name][2][-1])
g, g0, e, e0 = res['krawtchouk']
check(f"[2] krawtchouk: N*gamma = {fm(g, '.2f')} (bounded; beta_L + beta_R = 0 either way, so [2] does not discriminate here, [3]-[4] do)", abs(g[-1]) < 10 and abs(g[-1] - g[0]) < .5)

# Krawtchouk, D-conjugated form: T48 kernel K_mod (PR 226 branch) with alpha' = pi/2 - Theta + omega/2 + pi n; (-1)^(n+n') K_mod = chord kernel
rng = np.random.default_rng(1); mx = 0.
for _ in range(1000):
    Np, W, m = 1000., .8, .5
    wx, wy = rng.uniform(.1, 3., 2); Tx, Ty = rng.uniform(0, 7, 2); nx, ny = rng.integers(0, 40, 2)
    x, y = m + W / 2 * np.cos(wx), m + W / 2 * np.cos(wy)
    B_ = lambda w: 1 / np.sqrt(2 * np.sin(w)); a1 = lambda T, w: B_(w) * np.cos(T); a2 = lambda T, w: B_(w) * np.cos(T - w)
    Kmod = (2 / np.pi) * (a1(Tx, wx) * a2(Ty, wy) - a2(Tx, wx) * a1(Ty, wy)) / (Np * (x - y))
    cc = lambda w: 2 / (np.pi * Np * W * np.sin(w)); tau = lambda w: 1 - w / np.pi; al = lambda T, w, n: np.pi / 2 - T + w / 2 + np.pi * n
    (Tn, wn, nn_), (Tm, wm, nm_) = ((Tx, wx, nx), (Ty, wy, ny)) if tau(wx) < tau(wy) else ((Ty, wy, ny), (Tx, wx, nx))
    an, am, tn, tm = al(Tn, wn, nn_), al(Tm, wm, nm_), tau(wn), tau(wm)
    Kc = .5 * np.sqrt(cc(wn) * cc(wm)) * (-np.sin(an - am) / np.sin(np.pi * (tm - tn) / 2) + np.sin(an + am) / np.sin(np.pi * (tm + tn) / 2))
    scale = (2 / np.pi) * (abs(a1(Tx, wx) * a2(Ty, wy)) + abs(a2(Tx, wx) * a1(Ty, wy))) / (Np * abs(x - y))  # size of the unsummed terms
    mx = max(mx, abs((-1.) ** (nx + ny) * Kmod - Kc) / scale)
check(f"[3] rem fkt-kraw: (-1)^(n+n') K_mod = chord kernel with alpha' = pi/2 - Theta + omega/2 + pi n, 1000 random cases: max difference relative to the unsummed terms {mx:.1e} < {TOL:.0e}", mx < TOL)

# ---------------------------------------------------------------- [5] covariance, [6] gluing, [7] controls
link_tau = lambda orb, n: .5 * np.sum(orb.data(np.array([n, n + 1], float))[0])
g1 = lambda t: np.log(1 + (np.exp(1j) - 1) * t) - 1j * t
H1 = lambda t: -t * np.log(np.clip(t, 1e-300, 1)) - (1 - t) * np.log1p(-np.clip(t, 0, 1 - 1e-16))
trf = lambda C, f: np.sum(f(np.clip(np.linalg.eigvalsh(C), 0, 1)))
rms = lambda v: np.sqrt(np.mean(np.square(np.abs(v))))
NG = [300, 600, 1200, 2400]
out = {}
for name in MODELS:
    for N in NG:
        ch, orb = build(name, N); P = ch.P; Ns = ch.N; tl, tr = orb.tl, orb.tr
        cov, rg, rs, ng, ns, z1 = [], [], [], [], [], 0
        for sft in range(4 if name in ('trap', 'halftrap') else 2):
            n1 = int(round(Ns * (tl + .30 * (tr - tl)))) + sft; n2 = int(round(Ns * (tl + .62 * (tr - tl)))) + sft
            X = np.arange(1, n1 + 1); Y = np.arange(n2 + 1, Ns + 1); Z = P[np.ix_(X - 1, Y - 1)]; z2 = np.sum(Z ** 2)
            t1, t2 = link_tau(orb, n1), link_tau(orb, n2)
            cov.append(z2 - np.log(np.sin(np.pi * (t1 + t2) / 2) / np.sin(np.pi * (t2 - t1) / 2)) / (2 * np.pi ** 2))
            if name in ('trap', 'halftrap'):
                XY = np.concatenate([X, Y]); sub = lambda S: P[np.ix_(S - 1, S - 1)]
                Dg = trf(sub(XY), g1) - trf(sub(X), g1) - trf(sub(Y), g1); DS = trf(sub(XY), H1) - trf(sub(X), H1) - trf(sub(Y), H1)
                rg.append(abs(Dg - z2)); rs.append(DS + 2 * np.pi ** 2 / 3 * z2); ng.append(abs(Dg)); ns.append(DS)
                if sft == 0: z1 = np.linalg.svd(Z, compute_uv=False).sum()
        out[name, N] = (N * np.max(np.abs(cov)), rms(rg) if rg else None, rms(rs) if rs else None, rms(ng) if ng else None, rms(ns) if ns else None, z1)
        o = out[name, N]
        print(f"   {name:10s} N={N:5d}: N*max|Cov-form| {o[0]:.3f}" + (f"  rms res g1 {o[1]:.1e} S1 {o[2]:.1e}  control g1 {o[3]:.1e} S1 {o[4]:.1e}  ||Z||_1 {o[5]:.3f}" if o[1] else ""), flush=True)
for name in MODELS:
    v = [out[name, N][0] for N in NG]
    check(f"[5] {name}: N|Cov - formula| = {fm(v, '.3f')} bounded (< 0.5; the formula is the far-field covariance of prop fkt-cov)", max(v) < .5)
for name in ('trap', 'halftrap'):
    for k, lab in ((1, 'g_1'), (2, 'S_1')):
        v = [out[name, N][k] for N in NG]
        check(f"[6] {name}, {lab}: gluing residual {fm(v, '.1e')} decays (ratio {v[-1] / v[0]:.2f} < 0.6), last < 1e-3", v[-1] / v[0] < .6 and v[-1] < 1e-3)
        c = out[name, NG[-1]][k + 2]
        check(f"[7] {name}, {lab}: control without -2<h>||Z||^2: {c:.1e} > 20x the residual {out[name, NG[-1]][k]:.1e}", c > 20 * out[name, NG[-1]][k])
    z = [out[name, N][5] for N in NG]
    check(f"[6] {name}: ||Z||_1 = {fm(z, '.3f')} bounded (< 1)", max(z) < 1)

# ---------------------------------------------------------------- [8] eigenvectors ((M) numerics), [9] near-diagonal kernel, [10] convention control
print("   [8] eigenvectors k=-3..3 on the 0.1-bulk: N*max shape error | N*(amplitude - 1)", flush=True)
for name in ('trap', 'halftrap', 'krawtchouk'):
    sh_all, am_all = [], []
    for N in NS:
        ch, orb = build(name, N); s = orb.bulk(.1); tau, c, al = orb.data(s.astype(float)); sh, am = [], []
        for k in range(-3, 4):
            phi = ch.V[s - 1, ch.nF - 1 - k]; app = np.sqrt(2 * c) * np.cos(al - np.pi * (k + .5) * tau); sg = np.sign(phi @ app)
            sh.append(N * np.abs(sg * phi / np.sqrt(2 * c) - np.cos(al - np.pi * (k + .5) * tau)).max()); am.append(N * ((sg * phi) @ app / (app @ app) - 1))
        sh_all.append(max(sh)); am_all.append(max(map(abs, am)))
    check(f"[8] {name}: N*max shape error {fm(sh_all, '.1f')} and max_k N|amp - 1| {fm(am_all, '.2f')} bounded in N (< 25, < 3): (M) holds numerically with room", max(sh_all) < 25 and max(am_all) < 3)
for name, bound in (('trap', 1.5), ('halftrap', 3), ('krawtchouk', 8)):
    row = []
    for N in NS:
        ch, orb = build(name, N); s = orb.bulk(.1); tau, c, al = orb.data(s.astype(float)); I, J = np.triu_indices(len(s), 1)
        row.append((N * (s[J] - s[I]) * np.abs(ch.P[s[I] - 1, s[J] - 1] - kernel(tau, c, al, I, J))).max())
    check(f"[9] {name}: all bulk pairs, max N|m-n||P - K_orb| = {fm(row, '.2f')} bounded (< {bound}); near-diagonal kernel: numerical evidence only", max(row) < bound)
row = []
for N in NS:     # Krawtchouk with the link-centred hopping a_n at site n in theta (wrong convention)
    ch, mu, (tl, tr, el, er) = krawtchouk(N); Ns = N + 1; nn = lambda t: t * Ns - 1; p, q = .3, .7
    ch.Abar = lambda t: np.sqrt(p * q * np.clip((nn(np.asarray(t, float)) + 1) * (N - nn(np.asarray(t, float))), 0, None)) / N
    r = turning_points(ch.Abar, ch.B, mu, 1. / Ns, 1.); row.append(N * N * far_err(ch, Orbit(ch, mu, r[0], r[-1], 'T', 'T')))
check(f"[10] Krawtchouk with link-centred hopping in theta: N^2 max|P-K| = {fm(row, '.0f')} grows like N (ratio {row[-1] / row[0]:.1f} > 3.5): the site-centred convention is needed", row[-1] / row[0] > 3.5)
print(f"runtime {time.time() - T0:.0f} s")
print("RESULT=" + ("PASS" if ok_all else "FAIL"))
raise SystemExit(0 if ok_all else 1)
