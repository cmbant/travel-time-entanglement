#!/usr/bin/env python3
"""Checks for the K-cut master theorem, note notes/master_cuts.tex (home for now).  Every line prints PASS/FAIL; the last line is RESULT=PASS/FAIL.

Exact algebra / identities (exact or quadrature-exact; tolerances stated):
  1. Lemma mkdecomp: Id_A = sum s_i Id_{A_i} + c_A and the variance identity, K = 2,3,4, both orientations (to 1e-11).
  2. Lemma mkschur: chi_{X u Y} = chi_X chi_Y det[1-g^2 (1+gC_X)^-1 Z (1+gC_Y)^-1 Z*] = ... det(1-R_X R_Y); chi_{X^c}(t) = e^{i t n_F} chi_X(-t);
     theta^2 coefficient of log det.   3. Lemma mkint: both double integrals against quadrature.
  4. Lemma mkalg and the instances of Remark mkinstances: K=1 (paper's LF), ring K=2 (thm:ring's LF_i), ring K=4 (rem:ringK), bulk interval,
     the doubled-circle definition (eq:mkscale) against the explicit formula (eq:mkscaleI), the ell_Sigma bookkeeping.
Numerical evidence (open chain a = 1+0.3 sin(2x+0.4)+0.2x, b = 0.3 cos(x+0.7), x = n/N, n_F = 0.42 N, two Dirichlet ends, no turning point):
  5. Proposition mkcov: N*(Cov_ij - formula) flat in N = 400..1600.   6. Theorem mkvar: Var_A - prediction decays, K = 2,3,4; NEGATIVE control: no cross terms.
  7. Remark mknum: S_1 and Re log chi(1) vs the master prediction (CG_h numerics), the trap a=1, b=3(2x-1)^2 (turning ends, FK_t), the Fredholm form (CG_h)
     for a bulk interval at theta = 1,2,3.   Numerical evidence is not a proof of the hypotheses it supports.
"""
import time
import numpy as np
import mpmath as mp
from scipy.integrate import dblquad, quad

T0 = time.time()
GE = float(mp.euler)
ok = True

def check(msg, cond):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + msg, flush=True)

def tiny(x, floor=1e-12):
    # rounding-level residuals are printed as a bound, so the log does not depend on BLAS/thread rounding
    return '< %.0e' % floor if abs(x) < floor else '%.1e' % abs(x)

# ------------------------------------------------------------------ chains and travel-time data
AF = lambda x: 1 + 0.3 * np.sin(2 * x + 0.4) + 0.2 * x
BF = lambda x: 0.3 * np.cos(x + 0.7)

def chain(N, afun, bfun, nF=None, mu_level=None):
    a = afun(np.arange(1, N) / N)
    b = bfun(np.arange(1, N + 1) / N)
    E, V = np.linalg.eigh(np.diag(b) + np.diag(a, 1) + np.diag(a, -1))
    nF = nF if nF is not None else int(np.searchsorted(E, mu_level))
    mu = 0.5 * (E[nF - 1] + E[nF])
    return a, b, V[:, :nF] @ V[:, :nF].T, nF, mu

def travel_time(a, b, mu):
    """Definition def:tt for two Dirichlet ends, no turning point: theta_n, varpi_r (r=1..N+1), T, tau_0..tau_{N+1}."""
    ae = np.concatenate([[a[0]], a, [a[-1]]])
    abar = np.sqrt(ae[:-1] * ae[1:])
    th = np.arccos((mu - b) / (2 * abar))
    w = 1 / (2 * abar * np.sin(th))
    we = np.concatenate([[w[0]], w, [w[-1]]])
    vp = 0.5 * (we[:-1] + we[1:])
    T = vp.sum()
    return dict(th=th, vp=vp, T=T, tau=np.concatenate([[0.0], np.cumsum(vp)]) / T)

def cut_dirichlet(tt, n):
    """Cut on the link (n,n+1): phi = theta_n, varpi = varpi_{n+1}, tau = (tau_n+tau_{n+1})/2."""
    return dict(phi=tt['th'][n - 1], tau=0.5 * (tt['tau'][n] + tt['tau'][n + 1]), vp=tt['vp'][n], T=tt['T'])

def cut_continuum(N, Af, Bf, mu, n, tm, tp):
    """Trap: continuum travel time of the allowed orbit [tm,tp] (turning ends)."""
    f = lambda t: 1 / np.sqrt(max(4 * Af(t) ** 2 - (mu - Bf(t)) ** 2, 1e-300))
    mid = 0.5 * (tm + tp)
    T = N * (quad(f, tm, mid, limit=400)[0] + quad(f, mid, tp, limit=400)[0])
    xc = (n + 0.5) / N
    return dict(phi=np.arccos((mu - Bf(xc)) / (2 * Af(xc))), tau=N * quad(f, tm, xc, limit=400)[0] / T, vp=f(xc), T=T)

# ------------------------------------------------------------------ scales (Definition mkscale)
def ell_circle(cuts, s):
    """eq:mkscale on the doubled circle R/2Z: charges s_j at tau_j and -s_j at -tau_j; chord D = (2T/pi)|sin(pi(u-u')/2)|."""
    T, out = cuts[0]['T'], []
    for i, ci in enumerate(cuts):
        lg = np.log(2 * np.sin(ci['phi']) / ci['vp'])
        for j, cj in enumerate(cuts):
            for (u, q) in (([(cj['tau'], s[j])] if j != i else []) + [(-cj['tau'], -s[j])]):
                lg -= s[i] * q * np.log(2 * T / np.pi * abs(np.sin(np.pi * (ci['tau'] - u) / 2)))
        out.append(lg)
    return np.array(out)
def ell_explicit(cuts, s):
    """eq:mkscaleI."""
    out = []
    for i, ci in enumerate(cuts):
        v = 4 * ci['T'] / (np.pi * ci['vp']) * np.sin(ci['phi']) * np.sin(np.pi * ci['tau'])
        for j, cj in enumerate(cuts):
            if j != i:
                v *= (np.sin(np.pi * (ci['tau'] + cj['tau']) / 2) / abs(np.sin(np.pi * (ci['tau'] - cj['tau']) / 2))) ** (s[i] * s[j])
        out.append(np.log(v))
    return np.array(out)
def ell_ring(cuts, s):
    """eq:mkscaleII; cuts carry tau in R/Z, S (travel time around the ring), vp, phi."""
    return np.array([np.log(2 * c['T'] / (np.pi * c['vp']) * np.sin(c['phi'])
                            * np.prod([abs(np.sin(np.pi * (c['tau'] - d['tau']))) ** (-s[i] * s[j]) for j, d in enumerate(cuts) if j != i]))
                     for i, c in enumerate(cuts)])

Vpred = lambda ells: (ells.sum() + len(ells) * (1 + GE)) / (2 * np.pi ** 2)
ell1 = lambda cuts: np.array([np.log(4 * c['T'] / (np.pi * c['vp']) * np.sin(c['phi']) * np.sin(np.pi * c['tau'])) for c in cuts])   # single-cut scales
covf = lambda ci, cj: np.log(np.sin(np.pi * (ci['tau'] + cj['tau']) / 2) / np.sin(np.pi * (cj['tau'] - ci['tau']) / 2)) / (2 * np.pi ** 2)
def E1_const():
    H1 = lambda t: -t * mp.log(t) - (1 - t) * mp.log(1 - t)
    return float(-2 * mp.quad(lambda s: H1(1 / (1 + mp.exp(2 * mp.pi * s))) * mp.re(mp.digamma(0.5 + 1j * s)), [0, 1, 5, 15]) / mp.pi)

E1 = E1_const()
barnes = lambda b: float(mp.log(mp.barnesg(1 + b) * mp.barnesg(1 - b)))

# ------------------------------------------------------------------ subsystems
def segments(N, ns, s1):
    """Indicator of A: union of segments with boundary links ns (n_i, n_i+1); s1 = +1 iff site 1 is in A; returns idx, signs s_i."""
    idx, bounds = np.zeros(N, bool), [0] + list(ns) + [N]
    for k in range(len(ns) + 1):
        if (s1 == 1) == (k % 2 == 0):
            idx[bounds[k]:bounds[k + 1]] = True
    return idx, [s1 * (-1) ** i for i in range(len(ns))]
def obs(P, idx):
    lam = np.clip(np.linalg.eigvalsh(P[np.ix_(idx, idx)]), 0, 1)
    with np.errstate(divide='ignore', invalid='ignore'):
        S1 = np.nansum(-np.where(lam > 0, lam * np.log(lam), 0) - np.where(lam < 1, (1 - lam) * np.log(1 - lam), 0))
    return dict(V=(lam * (1 - lam)).sum(), S1=S1, ReF1=np.log(np.abs(1 + (np.exp(1j) - 1) * lam)).sum(), lam=lam)

cov = lambda P, ns, i, j: (P[:ns[i], ns[j]:] ** 2).sum()
logchi = lambda C, th: np.sum(np.log(1 + (np.exp(1j * th) - 1) * np.linalg.eigvalsh(C)))
# ================================================================== 1. Lemma mkdecomp
a, b, P, nF, mu = chain(400, AF, BF, nF=168)
worst_id, worst_N, worst_ind = 0, 0, 0
for ns in ([90, 230], [60, 170, 300], [50, 140, 220, 330]):
    for s1 in (+1, -1):
        idx, s = segments(400, ns, s1)
        K = len(ns)
        c_A = 1 if idx[-1] else 0
        ind = sum(si * (np.arange(400) < n) for si, n in zip(s, ns)) + c_A
        worst_ind = max(worst_ind, np.abs(ind - idx).max())
        C = P[np.ix_(idx, idx)]
        V = np.trace(C @ (np.eye(len(C)) - C))
        rhs = sum((P[:n, n:] ** 2).sum() for n in ns) + 2 * sum(s[i] * s[j] * cov(P, ns, i, j) for i in range(K) for j in range(i + 1, K))
        worst_id = max(worst_id, abs(V - rhs))
        worst_N = max(worst_N, abs(np.trace(C) - (sum(si * np.trace(P[:n, :n]) for si, n in zip(s, ns)) + c_A * nF)))
check(f"1 Lemma mkdecomp, K=2,3,4 both orientations: Id_A = sum s_i Id_Ai + c_A exactly ({worst_ind:.0e}); Tr C_A = sum s_i Tr C_Ai + c_A n_F ({tiny(worst_N)}); "
      f"variance identity (mkvarid) ({tiny(worst_id)})", worst_ind == 0 and worst_N < 1e-11 and worst_id < 1e-11)
# ================================================================== 2. Lemma mkschur
N = 300
a, b, P, nF, mu = chain(N, AF, BF, nF=126)
X, Y = np.arange(0, 70), np.arange(150, 220)
XY = np.concatenate([X, Y])
CX, CY, Z = P[np.ix_(X, X)], P[np.ix_(Y, Y)], P[np.ix_(X, Y)]
errs, errR, errc = [], [], []
w, U = np.linalg.eigh(P)
U = U[:, w > 0.5]                                   # basis of Ran P
def Dfun(th):          # the Fredholm factor of eq:mkschur
    g = np.exp(1j * th) - 1
    inv = lambda C: np.linalg.inv(np.eye(len(C)) + g * C)
    return np.linalg.det(np.eye(len(X)) - g ** 2 * inv(CX) @ Z @ inv(CY) @ Z.T)

chi = lambda S, t: np.prod(1 + (np.exp(1j * t) - 1) * np.linalg.eigvalsh(P[np.ix_(S, S)]))
for th in (0.3, 1.0, 2.0, 3.0, -2.5):
    g, D = np.exp(1j * th) - 1, Dfun(th)
    errs.append(abs(chi(XY, th) - chi(X, th) * chi(Y, th) * D) / abs(chi(XY, th)))
    GX, GY = U.T @ np.diag(np.isin(np.arange(N), X) * 1.0) @ U, U.T @ np.diag(np.isin(np.arange(N), Y) * 1.0) @ U
    R = lambda G: g * G @ np.linalg.inv(np.eye(nF) + g * G)
    errR.append(abs(np.linalg.det(np.eye(nF) - R(GX) @ R(GY)) - D))
    Xc = np.setdiff1d(np.arange(N), X)
    errc.append(abs(chi(Xc, th) - np.exp(1j * th * nF) * chi(X, -th)) / abs(chi(Xc, th)))
Z2 = (Z ** 2).sum()
sm = []
for th in (2e-2, 1e-2, 5e-3):
    sm.append(abs(np.log(Dfun(th)) - th ** 2 * Z2) / th ** 3)
check(f"2 Lemma mkschur: factorisation rel. error {tiny(max(errs))}; det(1-R_X R_Y) form {tiny(max(errR))}; chi_Xc(t) = e^(i t nF) chi_X(-t) (G_X + G_Xc = 1 on Ran P) {tiny(max(errc))}; "
      f"|log det - t^2 ||Z||^2|/t^3 = {sm[0]:.1e},{sm[1]:.1e},{sm[2]:.1e} (bounded; ||Z||^2 = {Z2:.3f})",
      max(errs) < 1e-11 and max(errR) < 1e-11 and max(errc) < 1e-11 and max(sm) < 3 * Z2 * (1 + Z2) and sm[2] < 1.2 * sm[0])
# ================================================================== 3. Lemma mkint
A_, B_ = 0.31, 0.67
v1 = dblquad(lambda t, tp: 0.125 * (1 / np.sin(np.pi * (t - tp) / 2) ** 2 + 1 / np.sin(np.pi * (t + tp) / 2) ** 2), 0, A_, lambda x: B_, lambda x: 1)[0]
f1 = np.log(np.sin(np.pi * (A_ + B_) / 2) / np.sin(np.pi * (B_ - A_) / 2)) / (2 * np.pi ** 2)
a0, b0, a1, b1 = 0.1, 0.3, 0.5, 0.8
v2 = dblquad(lambda t, tp: 1 / (2 * np.sin(np.pi * (tp - t)) ** 2), a0, b0, lambda x: a1, lambda x: b1)[0]
f2 = np.log(np.sin(np.pi * (a1 - a0)) * np.sin(np.pi * (b1 - b0)) / (np.sin(np.pi * (a1 - b0)) * np.sin(np.pi * (b1 - a0)))) / (2 * np.pi ** 2)
check(f"3 Lemma mkint: orbit integral {v1:.12f} vs {f1:.12f}; ring integral {v2:.12f} vs {f2:.12f}", abs(v1 - f1) < 1e-8 and abs(v2 - f2) < 1e-8)
# ================================================================== 4. Lemma mkalg, instances
rng = np.random.default_rng(7)
dev1 = dev2 = dev3 = 0.0
for K in (1, 2, 3, 4):
    for s1 in (+1, -1):
        for _ in range(5):
            taus = np.sort(rng.uniform(0.05, 0.95, K))
            Tc = rng.uniform(300, 900)
            cuts = [dict(phi=rng.uniform(0.3, 2.8), tau=t, vp=rng.uniform(0.8, 1.3), T=Tc) for t in taus]
            s = [s1 * (-1) ** i for i in range(K)]
            e1, e2 = ell_circle(cuts, s), ell_explicit(cuts, s)
            dev1 = max(dev1, np.abs(e1 - e2).max())
            l1 = ell1(cuts)
            cross = 2 * sum(s[i] * s[j] * np.log(np.sin(np.pi * (taus[i] + taus[j]) / 2) / np.sin(np.pi * (taus[j] - taus[i]) / 2)) for i in range(K) for j in range(i + 1, K))
            dev2 = max(dev2, abs(e1.sum() - sum(l1) - cross))
            if K == 1:   # paper's F = 4 sin(phi) sin(pi tau_c)/(pi L delta_c), delta_c = varpi/T
                dev3 = max(dev3, abs(e1[0] - np.log(4 * np.sin(cuts[0]['phi']) * np.sin(np.pi * taus[0]) / (np.pi * cuts[0]['vp'] / cuts[0]['T']))))
            if K == 2 and s1 == -1:   # bulk interval formula of Remark mkinstances(d)
                t1, t2 = taus
                for i, c in enumerate(cuts):
                    bulk = np.log(4 * c['T'] / (np.pi * c['vp']) * np.sin(c['phi']) * np.sin(np.pi * c['tau']) * np.sin(np.pi * (t2 - t1) / 2) / np.sin(np.pi * (t1 + t2) / 2))
                    dev3 = max(dev3, abs(e1[i] - bulk))
check(f"4a doubled-circle definition (eq:mkscale) = explicit formula (eq:mkscaleI) ({tiny(dev1)}); Lemma mkalg ell_Sigma bookkeeping, open chain ({tiny(dev2)}); "
      f"K=1 = paper's LF (thm:ttphase) and K=2, s=(-,+) = bulk-interval formula (rem:mkinstances(d)) ({tiny(dev3)})", max(dev1, dev2, dev3) < 1e-10)
devr = devr4 = devalg = 0.0
for _ in range(10):
    S = rng.uniform(300, 900)
    tt_ = np.sort(rng.uniform(0, 1, 4))
    mk = lambda t: dict(phi=rng.uniform(0.3, 2.8), tau=t, vp=rng.uniform(0.8, 1.3), T=S)
    c2 = [mk(t) for t in tt_[:2]]
    r2 = ell_ring(c2, [-1, 1])
    ringF = [np.log(2 / np.pi * np.sin(c['phi']) * np.sin(np.pi * (tt_[1] - tt_[0])) * S / c['vp']) for c in c2]   # eq:ringF
    devr = max(devr, np.abs(r2 - ringF).max())
    c4 = [mk(t) for t in tt_]
    r4 = ell_ring(c4, [-1, 1, -1, 1])
    conj = [np.log(np.sin(c['phi']) * S / (np.pi * c['vp']) * np.prod([abs(2 * np.sin(np.pi * (tt_[i] - tt_[j]))) ** ((-1) ** (i + j + 1)) for j in range(4) if j != i]))
            for i, c in enumerate(c4)]            # rem:ringK (0-based i+j+1 has the parity of 1-based i+j+1)
    devr4 = max(devr4, np.abs(r4 - np.array(conj)).max())
    # Lemma mkalg ring: two A-arcs [t0,t1], [t2,t3], pieces = arcs with their two-cut scales (eq:ringF)
    ell2 = lambda ca, cb, d: [np.log(2 / np.pi * np.sin(c['phi']) * np.sin(np.pi * d) * S / c['vp']) for c in (ca, cb)]
    arcs = ell2(c4[0], c4[1], tt_[1] - tt_[0]) + ell2(c4[2], c4[3], tt_[3] - tt_[2])
    t0_, t1_, t2_, t3_ = tt_
    cr = np.log(np.sin(np.pi * (t2_ - t0_)) * np.sin(np.pi * (t3_ - t1_)) / (np.sin(np.pi * (t2_ - t1_)) * np.sin(np.pi * (t3_ - t0_))))
    devalg = max(devalg, abs(r4.sum() - (sum(arcs) - 2 * cr)))
check(f"4b ring: K=2 = thm:ring's LF_i (eq:ringF) ({tiny(devr)}); K=4 = rem:ringK four-corner scale ({tiny(devr4)}); Lemma mkalg ring form ({tiny(devalg)})", max(devr, devr4, devalg) < 1e-10)
# ================================================================== 5-6. open chain: Cov (Proposition mkcov), Var (Theorem mkvar)
CONF = [((0.2, 0.55), -1), ((0.15, 0.4, 0.75), +1), ((0.2, 0.45, 0.6, 0.85), -1)]
Ns = (400, 800, 1600, 3200)
rows, cvt = {}, {}
for N in Ns:
    a, b, P, nF, mu = chain(N, AF, BF, nF=int(round(0.42 * N)))
    tt = travel_time(a, b, mu)
    for fr, s1 in CONF:
        res, ctl, cv = [], [], 0
        for d in range(0, 16, 3):
            ns = [int(round(f * N)) + (d * (k + 1)) % 7 for k, f in enumerate(fr)]
            cuts = [cut_dirichlet(tt, n) for n in ns]
            idx, s = segments(N, ns, s1)
            V = obs(P, idx)['V']
            res.append(V - Vpred(ell_circle(cuts, s)))
            ctl.append(V - Vpred(ell1(cuts)))
            cv = max([cv] + [abs(cov(P, ns, i, j) - covf(cuts[i], cuts[j])) for i in range(len(ns)) for j in range(i + 1, len(ns))])
        rows[(N, fr)], cvt[(N, fr)] = (np.sqrt(np.mean(np.square(res))), np.abs(ctl).mean()), cv
cmax = {N: max(v for k, v in cvt.items() if k[0] == N) for N in Ns}
print("   max_{pairs,shifts} N*|Cov_ij - formula|: " + ", ".join(f"N={N}: {N * cmax[N]:.3f}" for N in Ns))
check("5 Proposition mkcov [numerical evidence for the O(1/L) rate]: N*|Cov_ij - (1/2pi^2) log(sin(pi(t_i+t_j)/2)/sin(pi(t_j-t_i)/2))| bounded, flat in N = 400..3200 "
      f"(max {max(N * cmax[N] for N in Ns):.2f}, ratio last/first {cmax[3200] * 3200 / (cmax[400] * 400):.2f})",
      max(N * cmax[N] for N in Ns) < 5 and cmax[3200] * 3200 < 2 * cmax[400] * 400)
for fr, s1 in CONF:
    r = [rows[(N, fr)] for N in Ns]
    print(f"   K={len(fr)} s_1={s1:+d}, cuts at {fr} N: rms(Var_A - master) = " + ", ".join(f"{x[0]:.1e}" for x in r) + f" (N=400..3200); N*rms at 3200 = {3200 * r[-1][0]:.2f}; no-cross control |off| = {r[-1][1]:.3f}")
    check(f"6 Theorem mkvar K={len(fr)} [numerical evidence for the O(1/L) rate]: Var_A - master prediction decays (rms {r[0][0]:.1e} -> {r[-1][0]:.1e}, N*rms at 3200 <= 4), "
          f"NEGATIVE control without cross terms off by {r[-1][1]:.3f} > 0.05", r[-1][0] < r[0][0] / 3 and 3200 * r[-1][0] < 4 and r[-1][1] > 0.05)
# ================================================================== 7. numerical evidence: S1, Re log chi(1), trap, Fredholm form
N, b2 = 3200, (1 / (2 * np.pi)) ** 2
Fpred = lambda ells: -b2 * ells.sum() + len(ells) * barnes(1 / (2 * np.pi))     # Re log chi(1): -b^2 ell_Sigma + K log G(1+b)G(1-b)
Spred = lambda ells: ells.sum() / 6 + len(ells) * E1
def evidence(tag, P, cutfun, confs, tol, note):
    for fr, s1 in confs:
        ns = [int(round(f * N)) for f in fr]
        cuts = [cutfun(n) for n in ns]
        idx, s = segments(N, ns, s1)
        o, e, e1, K = obs(P, idx), ell_circle(cuts, s), ell1(cuts), len(ns)
        cvm = max([abs(cov(P, ns, i, j) - covf(cuts[i], cuts[j])) for i in range(K) for j in range(i + 1, K)])
        r = [abs(o['V'] - Vpred(e)), abs(o['S1'] - Spred(e)), abs(o['ReF1'] - Fpred(e))]
        c = [abs(o['V'] - Vpred(e1)), abs(o['S1'] - Spred(e1)), abs(o['ReF1'] - Fpred(e1))]
        print(f"   K={K}: Var = {o['V']:.6f} master {Vpred(e):.6f} (single cuts {Vpred(e1):.6f}); S1 = {o['S1']:.6f} master {Spred(e):.6f} (single cuts {Spred(e1):.6f}); "
              f"Re log chi(1) = {o['ReF1']:.6f} master {Fpred(e):.6f} (single cuts {Fpred(e1):.6f}); max|Cov - formula| = {cvm:.1e}")
        check(f"7{tag} K={K} [numerical evidence, {note}]: residuals of Var, S1, Re log chi(1) = {r[0]:.1e}, {r[1]:.1e}, {r[2]:.1e} < {tol:g}; max|Cov-formula| = {cvm:.1e} < 2e-4; "
              f"NEGATIVE control (single cuts only) off by {c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f}, each > 0.02 and > 10x the residual",
              max(r) < tol and cvm < 2e-4 and all(ci > 0.02 and ci > 10 * ri for ci, ri in zip(c, r)))

a, b, P, nF, mu = chain(N, AF, BF, nF=int(round(0.42 * N)))
tt = travel_time(a, b, mu)
print(f"   [evidence] open chain N={N}, n_F={nF}, mu_F={mu:.5f}")
evidence("a open chain", P, lambda n: cut_dirichlet(tt, n), [((0.23, 0.61), -1), ((0.18, 0.47, 0.74), +1), ((0.15, 0.36, 0.58, 0.83), -1)], 5e-3, "(CG_h) numerics")
V0 = 3.0                                                  # trap, FK_t evidence
a, b, Pt, nFt, mut = chain(N, lambda x: np.ones_like(x), lambda x: V0 * (2 * x - 1) ** 2, mu_level=-0.5)
sq = np.sqrt((mut + 2) / V0)
tm, tp = 0.5 - sq / 2, 0.5 + sq / 2
print(f"   [evidence] trap a=1, b=3(2x-1)^2, N={N}, n_F={nFt}, mu_F={mut:.5f}, allowed orbit [{tm:.3f},{tp:.3f}]")
evidence("b trap", Pt, lambda n: cut_continuum(N, lambda t: 1.0, lambda t: V0 * (2 * t - 1) ** 2, mut, n, tm, tp),
         [((0.33, 0.58), -1), ((0.30, 0.47, 0.66), +1), ((0.28, 0.42, 0.56, 0.71), -1)], 1e-2, "(FK_t) and (CG_h) numerics")

# Fredholm form (CG_h), bulk interval X = {1..n1}, Y = {n2+1..N}: residual of log chi_{XuY} - log chi_X - log chi_Y - t^2 ||Z||^2
res_tab = {}
for Nn in Ns:
    Pn = chain(Nn, AF, BF, nF=int(round(0.42 * Nn)))[2]
    for (f1, f2) in ((0.2, 0.55), (0.3, 0.7), (0.25, 0.8)):
        n1, n2 = int(f1 * Nn), int(f2 * Nn)
        Xs, Ys = np.arange(0, n1), np.arange(n2, Nn)
        XYs = np.concatenate([Xs, Ys])
        Z2 = (Pn[:n1, n2:] ** 2).sum()
        for th in (1.0, 2.0, 3.0):
            d = logchi(Pn[np.ix_(XYs, XYs)], th) - logchi(Pn[np.ix_(Xs, Xs)], th) - logchi(Pn[np.ix_(Ys, Ys)], th)
            res_tab.setdefault((Nn, th), []).append((abs(d - th ** 2 * Z2), abs(d)))
for th in (1.0, 2.0, 3.0):
    print(f"   Fredholm form, theta={th:g}: max over 3 bulk intervals of |log det[...] - theta^2 ||Z||^2| = " + ", ".join(f"N={Nn}: {max(x[0] for x in res_tab[(Nn, th)]):.1e}" for Nn in Ns))
r1 = [max(x[0] for x in res_tab[(Nn, 1.0)]) for Nn in Ns]
nog = max(x[1] for x in res_tab[(3200, 1.0)])
check(f"7c Fredholm form (CG_h) [numerical evidence]: theta=1 residual <= {max(r1):.1e} at every N = 400..3200 (< 1e-3, oscillating); NEGATIVE control: |log det| = {nog:.3f} without "
      "the theta^2 ||Z||^2 term, > 40x the residual", max(r1) < 1e-3 and nog > 40 * max(r1))

print(f"runtime {time.time() - T0:.0f} s")
print("RESULT=" + ("PASS" if ok else "FAIL"))
