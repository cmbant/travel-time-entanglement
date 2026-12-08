#!/usr/bin/env python3
"""Finite checks of the ring (two-cut) theorem, note notes/ring_two_cuts.tex (written as a subsection "Rings: two cuts" of the paper's Appendix C).

Numerical evidence for the stated asymptotics (the proofs are in the paper); every check prints PASS/FAIL and the script ends in RESULT=PASS/FAIL.
Ring Z/N, a_n on the link (n,n+1), b_n; H = Y - mu_F, P = Id(H <= 0), travel time tau_n at mu_F, two-node profile g = cos 2pi(tau - phi) - c0.
  1. Doublets (Lemma ringlevels): splitting of the shells counted from the top; N^2 * splitting: round-off for analytic rings, bounded and
     attained for a kink ring.  Parity: N - n_F odd <=> E_{n_F}, E_{n_F+1} in different doublets.
  2. Closed shell (Proposition ringcomm): N^2 ||[T,P]|| bounded.        3. NEGATIVE: open shell, ||[T,P]|| ~ omega/2 (Proposition ringopen).
  4. Rigidity (Proposition ringrigid): ||[T_G,P]|| / ((d-1) omega/2) -> 1 for G = cos 2 pi d tau, closed shell.
  5. Node equations: correct phi gives [T,W] = 0; NEGATIVE: the opposite sign of phi does not.
  6. Equal corner scales (Lemma ringdecouple).    7. Calibration <u_r, C u_r> = nu(2 pi x_r) (Theorem ringcal), with the wrong-orientation control.
  8. Variance sum rule (Theorem ring (iii)); NEGATIVE: the one-corner prediction fails.   9. Logit mesh/offset (Theorem ring (i),(ii)).
"""
import numpy as np
from scipy.optimize import brentq
from scipy.special import loggamma

EG = 0.5772156649015329
ok = True


def check(msg, cond):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + msg)


def tiny(x, floor=1e-12, fmt='%.1e'):
    # rounding-level quantities are printed as a bound, so the log does not depend on BLAS/thread rounding
    return '< %.0e' % floor if abs(x) < floor else fmt % abs(x)


def nu(e):
    return 1 / (1 + np.exp(e))


def make_ring(kind, N):
    t = np.arange(N) / N
    th = 2 * np.pi * t
    if kind == "smooth":      # trigonometric a, b: analytic
        a = 1 + 0.25 * np.cos(th + 0.4) + 0.10 * np.sin(2 * th)
        b = 0.4 * np.sin(th + 1.0) + 0.15 * np.cos(3 * th)
        mu = 0.05
    elif kind == "kink":      # a = 1 + 0.4 |sin(pi t)|: one kink, total variation V ~ 1/N
        a = 1 + 0.4 * np.abs(np.sin(np.pi * t))
        b = 0.3 * np.sin(th + 0.7)
        mu = 0.05
    else:                     # "two": the ring of the sum-rule checks
        a = 1 + 0.2 * np.cos(2 * np.pi * (t + 0.5 / N))
        b = 0.3 * np.sin(th)
        mu = 0.2
    return a, b, mu


def Ymat(a, b):
    N = len(a)
    Y = np.diag(b.astype(float))
    i = np.arange(N)
    Y[i, (i + 1) % N] += a
    Y[(i + 1) % N, i] += a
    return Y


def setup(kind, N, closed=True, shift=0):
    """eigen-decomposition, a filling n_F near mu that is closed (N - n_F odd) or open, mu_F and the travel-time data at mu_F."""
    a, b, mu = make_ring(kind, N)
    E, V = np.linalg.eigh(Ymat(a, b))
    nF = int(np.sum(E <= mu)) + shift
    if (N - nF) % 2 != (1 if closed else 0):
        nF += 1
    muF = 0.5 * (E[nF - 1] + E[nF])
    ab = np.sqrt(a * np.roll(a, 1))
    thn = np.arccos((muF - b) / (2 * ab))
    w = 1 / (2 * ab * np.sin(thn))
    varpi = 0.5 * (np.roll(w, 1) + w)          # weight of the link (n-1, n)
    S = varpi.sum()
    tau = np.cumsum(varpi) / S                 # tau_n = sum_{r<=n} varpi_r / S  (n = 0..N-1; tau_{N-1} + varpi_0/S = 1)
    return dict(a=a, b=b, mu=mu, E=E, V=V, nF=nF, muF=muF, th=thn, w=w, varpi=varpi, S=S, tau=tau, N=N,
                H=Ymat(a, b) - muF * np.eye(N), P=V[:, :nF] @ V[:, :nF].T, omega=2 * np.pi / S)


def profile(R, n1, n2, sign=+1):
    """phi, c0 of (ringphi); sign=-1 is the opposite sign (negative control).  Links e_i = (n_i, n_i+1)."""
    tau, varpi, S = R["tau"], R["varpi"], R["S"]
    tm = [0.5 * (tau[n] + tau[n + 1]) for n in (n1, n2)]
    dl = [varpi[n + 1] / S for n in (n1, n2)]
    k = [np.cos(np.pi * d) for d in dl]
    taub, dtau = 0.5 * (tm[0] + tm[1]), tm[1] - tm[0]
    xi = np.arctan(sign * (k[0] - k[1]) / (k[0] + k[1]) / np.tan(np.pi * dtau))
    phi = taub + xi / (2 * np.pi)
    c0 = k[0] * np.cos(2 * np.pi * (tm[0] - phi))
    g = np.cos(2 * np.pi * (tau - phi)) - c0
    return g, phi, c0, dtau, tm, dl


def Tmat(g, H):
    return g[:, None] * H + H * g[None, :]


def comm_norm(T, P):
    return np.linalg.norm(T @ P - P @ T, 2)


# ---------------------------------------------------------------- 1. doublets
print("== 1. doublets: splitting of the shells counted from the top (one simple level, then pairs)")
split = {}
for kind in ("smooth", "kink"):
    for N in (100, 200, 400, 800):
        R = setup(kind, N)
        E = R["E"]
        win = np.abs(E - R["mu"]) <= 0.3
        m = np.arange(0, (N - 3) // 2)
        lo, hi = N - 3 - 2 * m, N - 2 - 2 * m
        sel = win[lo] & win[hi]
        sp = (E[hi] - E[lo])[sel]
        gap = (E[lo[:-1]] - E[hi[1:]])[sel[:-1] & sel[1:]]       # distance between consecutive doublets
        split[(kind, N)] = sp.max() * N ** 2
        print(f"{kind} N={N}: {sel.sum()} shells in the window, max splitting * N^2 {'' if sp.max() * N ** 2 < 1e-9 else '= '}{tiny(sp.max() * N ** 2, 1e-9, '%.3e')}, min shell gap * N = {gap.min()*N:.3f}")
        check(f"1 {kind} N={N}: shells are separated: min gap * N >= 1 while splitting * N <= 0.1", gap.min() * N >= 1 and sp.max() * N <= 0.1)
check(f"1 smooth N=100: analytic ring, splitting * N^2 = {split[('smooth', 100)]:.1e} < 1e-4 (exponentially small)", split[("smooth", 100)] < 1e-4)
for N in (200, 400, 800):
    check(f"1 smooth N={N}: analytic ring, splitting * N^2 < 1e-6 (round-off level)", split[("smooth", N)] < 1e-6)
ks = [split[("kink", N)] for N in (100, 200, 400, 800)]
check(f"1 kink ring: splitting * N^2 in [2, 4] for every N (attains the O(L^-2 + L^-1 V) order): {ks[0]:.3f} .. {ks[-1]:.3f}",
      all(2 < s < 4 for s in ks) and max(ks) / min(ks) < 1.05)
for N in (100, 101, 200, 201):
    R = setup("smooth", N, closed=True)
    E, nF = R["E"], R["nF"]
    k_above = N - nF - 1                                         # levels above E_{n_F+1}, counted from the top
    pair_id = lambda idx: (N - 1 - idx + 1) // 2                  # top level -> 0, then (1,2) -> 1, (3,4) -> 2, ...
    check(f"1 N={N}: closed filling (N-n_F odd) puts E_nF, E_nF+1 in different doublets", pair_id(nF - 1) != pair_id(nF) and (N - nF) % 2 == 1)
    R = setup("smooth", N, closed=False)
    nF = R["nF"]
    check(f"1 N={N}: open filling (N-n_F even) puts them in one doublet", pair_id(nF - 1) == pair_id(nF) and (N - nF) % 2 == 0)

# ---------------------------------------------------------------- 2/3/4/5. commutators, rigidity, node equations
n1f, n2f = 0.20, 0.55
res = {}
print("== 2. closed shells: N^2 ||[T,P]||;  3. open shells: ||[T,P]||/omega;  4. rigidity;  5. node equations")
for kind in ("smooth", "kink"):
    for N in (100, 200, 400, 800):
        n1, n2 = int(round(n1f * N)), int(round(n2f * N))
        Rc, Ro = setup(kind, N, True), setup(kind, N, False)
        gc = profile(Rc, n1, n2)
        go = profile(Ro, n1, n2)
        cc = comm_norm(Tmat(gc[0], Rc["H"]), Rc["P"])
        co = comm_norm(Tmat(go[0], Ro["H"]), Ro["P"])
        res[(kind, N)] = (N ** 2 * cc, co / Ro["omega"], N ** 2 * co)
        print(f"{kind} N={N}: closed N^2||[T,P]|| = {N**2*cc:.3f}   open ||[T,P]||/omega = {co/Ro['omega']:.4f}, N^2||[T,P]|| = {N**2*co:.1f}")
for kind in ("smooth", "kink"):
    cl = [res[(kind, N)][0] for N in (100, 200, 400, 800)]
    check(f"2 {kind}: closed-shell N^2 ||[T,P]|| bounded ({min(cl):.2f}..{max(cl):.2f} < 6) and not decaying (> 1)", max(cl) < 6 and min(cl) > 1)
    check(f"2 {kind}: closed-shell N^2 ||[T,P]|| converges (last two within 3%)", abs(cl[-1] / cl[-2] - 1) < 0.03)
    op = [res[(kind, N)][1] for N in (100, 200, 400, 800)]
    check(f"3 {kind} (negative regression): open shell ||[T,P]||/omega in [0.48, 0.52]: {op[0]:.4f} .. {op[-1]:.4f}", all(0.48 < r < 0.52 for r in op))
    gro = (res[(kind, 800)][2] / 800) / (res[(kind, 100)][2] / 100)
    check(f"3 {kind} (negative regression): open-shell N^2 ||[T,P]|| / N is flat in N (ratio N=800 to N=100: {gro:.3f}), i.e. it grows like N; the closed one does not",
          abs(gro - 1) < 0.03)
for N in (200, 400):
    for dd in (2, 3):
        n1, n2 = int(round(n1f * N)), int(round(n2f * N))
        for closed in (True, False):
            R = setup("smooth", N, closed)
            G = np.cos(2 * np.pi * dd * R["tau"])
            r = comm_norm(Tmat(G, R["H"]), R["P"]) / (0.5 * (dd - 1) * R["omega"])
            tgt = 1.0 if closed else dd / (dd - 1)
            check(f"4 N={N} d={dd} {'closed' if closed else 'open'}: ||[T_G,P]||/((d-1) omega/2) = {r:.4f} -> {tgt:.3f}", abs(r / tgt - 1) < 0.03)
for N in (200, 400, 800):
    n1, n2 = int(round(n1f * N)), int(round(n2f * N))
    R = setup("smooth", N, True)
    W = np.zeros(N); W[n1 + 1:n2 + 1] = 1
    out = {}
    for sgn in (+1, -1):
        g, phi, c0, dtau, tm, dl = profile(R, n1, n2, sgn)
        node = max(abs(g[n1] + g[n1 + 1]), abs(g[n2] + g[n2 + 1]))
        T = Tmat(g, R["H"])
        cw = np.max(np.abs((T * W[None, :]) - (W[:, None] * T)))   # ||[T,W]|| entrywise max
        out[sgn] = (node, cw)
    check(f"5 N={N}: correct sign: node error {tiny(out[1][0], 1e-13)}, [T,W] {tiny(out[1][1], 1e-13)}", out[1][0] < 1e-13 and out[1][1] < 1e-13)
    check(f"5 N={N} (negative regression): opposite sign of phi: node error {out[-1][0]:.1e}, [T,W] = {out[-1][1]:.1e} >= 1e-8 and >1e5 times larger",
          out[-1][1] > 1e-8 and out[-1][1] > 1e5 * out[1][1] and out[-1][0] > 1e-8)

# ---------------------------------------------------------------- 6-9. two cuts: scales, calibration, variance, logits
print("== 6-9. ring 'two' (cuts at 0.20 N and 0.55 N, closed shell): corner scales, calibration, variance, logit lattice")
rows = []
for N in (200, 400, 800, 1600):
    R = setup("two", N, True)
    n1, n2 = int(round(n1f * N)), int(round(n2f * N))
    g, phi, c0, dtau, tm, dl = profile(R, n1, n2)
    a, th, S = R["a"], R["th"], R["S"]
    OmT = 4 * np.pi * np.sin(np.pi * dtau) / S
    Om1 = 2 * np.sin(th[n1 + 1]) * (g[n1 + 1] + g[n1 + 2]) * a[n1 + 1]
    Om2 = 2 * np.sin(th[n2]) * (g[n2 - 1] + g[n2]) * a[n2 - 1]
    A = np.arange(n1 + 1, n2 + 1)
    C = R["P"][np.ix_(A, A)]
    T = Tmat(g, R["H"])
    t, U = np.linalg.eigh(T[np.ix_(A, A)] / OmT)
    lam = np.einsum("ir,ij,jr->r", U, C, U)
    e = 2 * np.pi * t
    sel = np.abs(e) <= 6
    cal = np.max(np.abs(lam[sel] - nu(e[sel])))
    cal_wrong = np.max(np.abs(lam[sel] - nu(-e[sel])))
    # LF_i = (2/pi) sin(phi_i) sin(pi dtau) S / varpi_{n_i+1},  phi_1 = theta_{n_1+1}, phi_2 = theta_{n_2}
    LF = [(2 / np.pi) * np.sin(th[ph]) * np.sin(np.pi * dtau) * S / R["varpi"][n + 1] for ph, n in ((n1 + 1, n1), (n2, n2))]
    ell = np.log(LF)
    lamC = np.clip(np.linalg.eigvalsh(C), 1e-300, 1 - 1e-16)
    var = np.sum(lamC * (1 - lamC))
    pred = np.sum((ell + 1 + EG) / (2 * np.pi ** 2))
    pred1 = (ell[0] + 1 + EG) / (2 * np.pi ** 2)
    # logit lattice: N_2(e_{q+1}) = q + 1/2 - N_eff
    Neff = lamC.sum()
    ed = np.log((1 - lamC[::-1]) / lamC[::-1])
    q = np.arange(len(ed))
    sl = np.abs(ed) <= 6
    Nmod = lambda e_, ls, K: (e_ / (2 * np.pi) * ls - K * np.imag(loggamma(0.5 + 1j * e_ / (2 * np.pi)))) / np.pi
    off2 = np.max(np.abs(Nmod(ed[sl], ell.sum(), 2) - (q[sel := sl] + 0.5 - Neff)))
    off1 = np.max(np.abs(Nmod(ed[sl], ell.mean(), 1) - (q[sl] + 0.5 - Neff)))
    from scipy.special import digamma
    from scipy.integrate import quad
    dens = quad(lambda x: (ell.sum() - 2 * np.real(digamma(0.5 + 1j * x / (2 * np.pi)))) / (2 * np.pi ** 2), -6, 6)[0]
    rows.append(dict(N=N, Om=(Om1, Om2, OmT), cal=cal, calw=cal_wrong, var=var - pred, var1=var - pred1, off2=off2, off1=off1, cnt=sl.sum(), dens=dens, LF=LF))
    r = rows[-1]
    print(f"N={N}: LF = {LF[0]:.2f}, {LF[1]:.2f}; N*(Om1, Om2, OmT) = {N*Om1:.4f}, {N*Om2:.4f}, {N*OmT:.4f}; calibration max|lam - nu(2 pi x)| = {cal:.2e} (wrong orientation {cal_wrong:.2f}); "
          f"Var - sum_i Var_1(l_i) = {r['var']:+.2e}, one-corner {r['var1']:+.3f}; offset residual K=2 {off2:.1e}, K=1 {off1:.2f}; #logits |e|<=6: {r['cnt']} vs integral {dens:.2f}")
for r in rows:
    N = r["N"]
    check(f"6 N={N}: equal corner scales: |Om_i/Om_T - 1| N = {max(abs(r['Om'][0]/r['Om'][2]-1), abs(r['Om'][1]/r['Om'][2]-1))*N:.2f} < 5 and N^2 |Om_1 - Om_2| = {N**2*abs(r['Om'][0]-r['Om'][1]):.2f} < 5",
          max(abs(r["Om"][0] / r["Om"][2] - 1), abs(r["Om"][1] / r["Om"][2] - 1)) * N < 5 and N ** 2 * abs(r["Om"][0] - r["Om"][1]) < 5)
    check(f"7 N={N}: calibration max|lam - nu(2 pi x)| ({r['cal']:.1e}) < 0.25 / N and the opposite orientation is far ({r['calw']:.2f} > 0.2)", r["cal"] < 0.25 / N and r["calw"] > 0.2)
    check(f"8 N={N}: variance residual {r['var']:+.1e}: |res| N < 0.02; one-corner prediction misses by {abs(r['var1']):.3f} > 0.05 (negative regression)",
          abs(r["var"]) * N < 0.02 and abs(r["var1"]) > 0.05)
    check(f"9 N={N}: logit offset N_2(e_{{q+1}}) = q + 1/2 - N_eff to {r['off2']:.1e} (< 0.1/N); the one-corner phase misses by {r['off1']:.2f} > 0.5; #logits - integral rho = {r['cnt']-r['dens']:+.2f} (|.| < 1.5)",
          r["off2"] < 0.1 / N and r["off1"] > 0.5 and abs(r["cnt"] - r["dens"]) < 1.5)
cl = [r["cal"] for r in rows]
check(f"7 calibration error decreases with N: {cl[0]:.1e} -> {cl[-1]:.1e}", cl[-1] < 0.3 * cl[0])
vr = [abs(r["var"]) for r in rows]
check(f"8 variance residual decreases like 1/N: {vr[0]:.1e} -> {vr[-1]:.1e}", vr[-1] < 0.2 * vr[0])

# ---------------------------------------------------------------- 10. Fermi-surface division, 11. one-step expansion
print("== 10. division Q = ad_H^2 g - omega^2 c = {H,B1} + R (Lemma ringdiv), generic phi, c0, mu_F;  11. one-step expansion (Lemma ringone)")
roll = lambda x, k: np.roll(x, -k)
bn, sR = {}, {}
for kind in ("smooth", "kink"):
    for N in (100, 200, 400, 800):
        a, b, mu = make_ring(kind, N)
        muF = mu + 0.0123
        ab = np.sqrt(a * np.roll(a, 1))
        w = 1 / (2 * ab * np.sin(np.arccos((muF - b) / (2 * ab))))
        vp = 0.5 * (np.roll(w, 1) + w)
        S = vp.sum()
        tau = np.cumsum(vp) / S
        G = np.cos(2 * np.pi * (tau - 0.137))
        g = G - 0.3
        H = Ymat(a, b) - muF * np.eye(N)
        Gd = np.diag(g)
        Q = H @ (H @ Gd) - 2 * (H * g[None, :]) @ H + Gd @ (H @ H) - (2 * np.pi / S) ** 2 * np.diag(G)
        Bn = b - muF
        p = roll(g, 1) - g
        d2 = roll(p, 1) - p
        kap = 0.25 * (np.roll(d2, 1) + d2)
        r = -p * (roll(Bn, 1) - Bn) - kap * (Bn + roll(Bn, 1))
        B1 = np.diag(0.25 * (np.roll(r, 1) + r))
        i = np.arange(N)
        B1[i, (i + 1) % N] += a * kap
        B1[(i + 1) % N, i] += a * kap
        R = Q - (H @ B1 + B1 @ H)
        V = np.sum(np.abs(roll(a, 1) - 2 * a + np.roll(a, 1))) + np.sum(np.abs(roll(b, 1) - 2 * b + np.roll(b, 1)))
        bn[(kind, N)] = (np.linalg.norm(B1, 2) * N ** 2, np.abs(R).max() * N ** 3, np.abs(R).sum() / (N ** -2 + V / N))
        print(f"{kind} N={N}: ||B1|| N^2 = {bn[(kind, N)][0]:.2f}, max|R| N^3 = {bn[(kind, N)][1]:.2f}, sum|R| / (L^-2 + L^-1 V) = {bn[(kind, N)][2]:.2f}")
for kind in ("smooth", "kink"):
    v = [bn[(kind, N)] for N in (100, 200, 400, 800)]
    check(f"10 {kind}: ||B1|| N^2 bounded ({min(x[0] for x in v):.1f}..{max(x[0] for x in v):.1f} < 100) and sum|R| <= 6 (L^-2 + L^-1 V) ({max(x[2] for x in v):.2f})",
          max(x[0] for x in v) < 100 and max(x[2] for x in v) < 6)
check("10 smooth: max|R| N^3 decays (R = O(L^-4) for analytic rings)", bn[("smooth", 800)][1] < 0.2 * bn[("smooth", 100)][1])
check("10 kink (negative control: the kink is visible in R, not in B1): max|R| N^3 grows while sum|R| / (L^-2 + L^-1 V) stays bounded", bn[("kink", 800)][1] > 5 * bn[("kink", 100)][1])
rng = np.random.default_rng(1)
err = []
for _ in range(200):
    t0, dl, ep = rng.uniform(0.5, 2.6), 1e-3 * rng.uniform(-1, 1), 1e-3 * rng.uniform(-1, 1)
    Mm = lambda t: np.array([[np.cos(t), np.sin(t)], [1, 0]])
    K = np.linalg.inv(Mm(t0 + dl)) @ np.diag([1, 1 + ep]) @ Mm(t0)
    p1 = 0.5 * (K[0, 0] + K[1, 1]) - 1 + 0.5j * (K[1, 0] - K[0, 1])
    q1 = 0.5 * (K[0, 0] - K[1, 1]) + 0.5j * (K[1, 0] + K[0, 1])
    lam = np.exp(2j * (t0 + dl))
    p0 = -1j * dl / (lam - 1) + ep * lam / (lam - 1)
    q0 = (1j * dl + ep) * lam / (lam - 1)
    detK = np.linalg.det(K) - (1 + ep) * np.sin(t0) / np.sin(t0 + dl)
    err.append((abs(p1 - p0) / (dl ** 2 + ep ** 2), abs(q1 - q0) / (dl ** 2 + ep ** 2), abs(p1.imag - dl / 2) / (dl ** 2 + abs(ep) + 1e-300), abs(detK)))
err = np.array(err)
check(f"11 one-step map: p = -i delta/(lam-1) + (rho-1) lam/(lam-1), q = (i delta + rho - 1) lam/(lam-1) to O(delta^2 + (rho-1)^2) (max ratio {err[:,0].max():.1f}, {err[:,1].max():.1f}); "
      f"Im p = delta/2 + O(delta^2 + |rho-1|) ({err[:,2].max():.1f}); det K = rho sin(th)/sin(th+delta) ({tiny(err[:,3].max(), 1e-14)})",
      err[:, :3].max() < 60 and err[:, 3].max() < 1e-13)

print("RESULT=" + ("PASS" if ok else "FAIL"))
