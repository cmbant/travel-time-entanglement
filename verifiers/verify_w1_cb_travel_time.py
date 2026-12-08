#!/usr/bin/env python3
"""Travel-time commutant and CB_c for smooth chains without turning points (W1 paper, Section cbglobal).

Numerical evidence for the analytic steps of Theorem thm:cbglobal (a research note); every
check names the label it serves.  The proofs are analytic; this script checks their inputs and
conclusion on explicit chains in double precision.
On the homogeneous chain the link-centred T is the exact commutant of the finite open chain.

Chains (all with no turning point at the Fermi level, (S_2) and (F_g) of def:globalclass):
  H : a = 1, b = 0, mu = 0.3, cut at N/2                               (homogeneous)
  A : a = 1 + 0.3 sin^2(2 pi s), b = 0.3 cos s, mu = 0.2, cut at N/2   (smooth even far end)
  B : a = 1 + 0.4 s + 0.2 sin 3s, b = 0.5 s^2 - 0.2 cos 2s, mu = 0.15, cut at 0.37 N  (kinked far end)
with s = n/L, N = L sites.  T = {g(X), Y - mu_F}, g_n = cos(pi tau_n) - c_cut, tau the link-centred
travel-time fraction (def:tt).  Ahat = W T W / Omega (corner normalised to MP).

Negative regression (prop:cbtrap): on the satellite chain of prop:cbtrap (free chain plus two weak
satellite bonds, which violates a_n >= c_0 and (N+)) the commutator is not small and the central
logit lattice has a gap below 1/(2 a_L): CB_c fails, as the proposition says it must.
"""
import os as _os_pin
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os_pin.environ[_v] = "1"  # BLAS thread count changes rounding-level output
def _fl(x, floor=1e-12):
    """Rounding-level residuals print as a bound, not as noise."""
    return f"<{floor:.0e}" if abs(x) < floor else f"{x:.1e}"
import numpy as np
from scipy.special import digamma

ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (" : " + info if info else ""))


def chain(L, kind):
    n = np.arange(1, L + 1)
    s = n / L
    if kind == "H":
        a, b, mu, n0 = np.ones(L), np.zeros(L), 0.3, L // 2
    elif kind == "A":
        a, b, mu, n0 = 1 + 0.3 * np.sin(2 * np.pi * s) ** 2, 0.3 * np.cos(s), 0.2, L // 2
    elif kind == "B":
        a, b, mu, n0 = 1 + 0.4 * s + 0.2 * np.sin(3 * s), 0.5 * s ** 2 - 0.2 * np.cos(2 * s), 0.15, int(0.37 * L)
    return a[:-1], b, mu, n0          # a[i] is the link (i+1, i+2)


def travel_time(a, b, muF, n0, centre="link"):
    """link-centred travel-time fraction tau_n (n = 1..N) and g, def:tt (centre="site": the rejected variant)."""
    N = len(b)
    ab = np.empty(N)
    ab[0], ab[-1] = a[0], a[-1]
    ab[1:-1] = np.sqrt(a[1:] * a[:-1])
    cth = (muF - b) / (2 * ab)
    th = np.arccos(cth)
    w = 1 / (2 * ab * np.sin(th))
    if centre == "link":
        wl = np.concatenate([[w[0]], w, [w[-1]]])
        varpi = 0.5 * (wl[1:] + wl[:-1])             # N+1 links, link r joins sites r-1, r
        tau = np.cumsum(varpi)[:-1] / varpi.sum()    # tau_0 = 0, tau_{N+1} = 1
    else:
        tau = (np.concatenate([[0.0], np.cumsum(w)[:-1]]) + w / 2) / w.sum()
    g = np.cos(np.pi * tau)
    g = g - 0.5 * (g[n0 - 1] + g[n0])
    return th, w, tau, g, np.max(np.abs(cth))


def setup(a, b, mu, n0, centre="link"):
    N = len(b)
    Y = np.diag(b) + np.diag(a, 1) + np.diag(a, -1)
    E, V = np.linalg.eigh(Y)
    kF = int(np.sum(E <= mu))
    muF = 0.5 * (E[kF - 1] + E[kF])
    th, w, tau, g, cmax = travel_time(a, b, muF, n0, centre)
    H = Y - muF * np.eye(N)
    T = g[:, None] * H + H * g[None, :]
    P = V[:, :kF] @ V[:, :kF].T
    A = T[:n0, :n0]
    phi = th[n0 - 1]
    Om = 2 * np.sin(phi) * A[n0 - 1, n0 - 2]
    return dict(Y=Y, E=E, V=V, kF=kF, muF=muF, th=th, w=w, tau=tau, g=g, T=T, P=P, A=A, Om=Om,
                phi=phi, N=N, n0=n0, H=H, cmax=cmax)


def logit(lam):
    return np.log((1 - lam) / lam)


Ls = [400, 800, 1600]
data = {k: {L: setup(*chain(L, k)) for L in Ls} for k in "HAB"}

print("== def:globalclass: no turning point at the Fermi level")
for k in "HAB":
    cm = max(data[k][L]["cmax"] for L in Ls)
    check(f"(F_g) chain {k}", cm < 0.95, f"max |mu_F - b_n|/(2 abar_n) = {cm:.3f}")

print("== lem:ttdecouple: exact block decoupling")
for k in "HAB":
    d = data[k][1600]
    n0 = d["n0"]
    cut = abs(d["T"][n0 - 1, n0])
    offd = np.diag(d["A"], 1)
    check(f"[T,W]=0, chain {k}", cut < 1e-14 and offd.min() > 0, f"|T_(n0,n0+1)| = {cut:.1e}, min A link = {offd.min():.2e}")

print("== prop:ttcomm: ||[T,P]|| <= C L^(-6/5)")
c = [np.linalg.norm(data["H"][L]["T"] @ data["H"][L]["P"] - data["H"][L]["P"] @ data["H"][L]["T"], 2) for L in Ls]
check("homogeneous chain: T is an exact commutant (tau_n = n/(N+1))", max(c) < 1e-12,
      "||[T,P]|| = " + ", ".join(_fl(x) for x in c))
for k in "AB":
    c = [np.linalg.norm(data[k][L]["T"] @ data[k][L]["P"] - data[k][L]["P"] @ data[k][L]["T"], 2) for L in Ls]
    slope = np.polyfit(np.log(Ls), np.log(c), 1)[0]
    check(f"commutator rate, chain {k}", slope < -1.2 and c[-1] * Ls[-1] ** 1.2 < c[0] * Ls[0] ** 1.2,
          "||[T,P]|| = " + ", ".join(f"{x:.2e}" for x in c) + f"; fitted exponent {slope:.2f}")

print("== lem:ttwkb: near-Fermi matrix elements of g are the shift model up to O(L^(2kappa-1))")
for k in "AB":
    devs = []
    for L in Ls:
        d = data[k][L]
        V = d["V"] * np.where(d["V"][0, :] < 0, -1.0, 1.0)
        M = int(np.ceil(3 * L ** 0.2))
        idx = np.arange(d["kF"] - M, d["kF"] + M)
        G = V[:, idx].T @ (d["g"][:, None] * V[:, idx])
        n0 = d["n0"]
        cc = 0.5 * (np.cos(np.pi * d["tau"][n0 - 1]) + np.cos(np.pi * d["tau"][n0]))
        m = len(idx)
        model = 0.5 * (np.eye(m, k=1) + np.eye(m, k=-1)) - cc * np.eye(m)
        devs.append(np.abs(G - model).max())
    check(f"g_lk - shift model, chain {k}", all(devs[i] * Ls[i] ** 0.6 < 1.0 for i in range(3)) and devs[-1] < devs[0],
          "max dev = " + ", ".join(f"{x:.2e}" for x in devs) + " (|k-k_F| <= 3 L^(1/5))")

print("== lem:ttblock: corner estimate (H) of the normalised block")
for k in "AB":
    r = []
    for L in Ls:
        d = data[k][L]
        Ah = d["A"] / d["Om"]
        n0, phi = d["n0"], d["phi"]
        j = np.arange(0, 21)
        aL = np.array([Ah[n0 - 1 - jj, n0 - 2 - jj] for jj in j])
        bL = np.array([Ah[n0 - 1 - jj, n0 - 1 - jj] for jj in j])
        err = np.abs(aL - (j + 1) / (2 * np.sin(phi))) + np.abs(bL + (j + 0.5) / np.tan(phi))
        r.append(np.max(err / ((j + 1) ** 2 / L)))
    check(f"(H) constant, chain {k}", max(r) < 2.0, "max_j<=20 err/((j+1)^2/L) = " + ", ".join(f"{x:.3f}" for x in r))

print("== lem:kd: kernel decay |F_i(H)(n,m)| <= C_i (1+|n-m|)^-(i+1)")
for k in "AB":
    consts = []
    for L in Ls:
        d = data[k][L]
        N, E, V, muF = d["N"], d["E"], d["V"], d["muF"]
        dd = np.abs(np.subtract.outer(np.arange(N), np.arange(N))) + 1.0
        row = []
        for i in range(4):
            F = (V * (np.minimum(E - muF, 0.0) ** i * (E <= muF))) @ V.T
            row.append(np.max(np.abs(F) * dd ** (i + 1)))
        consts.append(row)
    consts = np.array(consts)
    check(f"KD constants bounded in L, chain {k}", np.all(consts[-1] < 1.05 * consts[0] + 1e-9),
          "C_0..C_3 at L=1600: " + ", ".join(f"{x:.2f}" for x in consts[-1]))

print("== lem:ttkc: corner kernel comparison ||chi_N (C - P_arc) chi_N||")
for k in "AB":
    errs = []
    for L in Ls:
        d = data[k][L]
        n0, phi, P = d["n0"], d["phi"], d["P"]
        Nb = 10
        idx = n0 - 1 - np.arange(Nb + 1)
        Cb = P[np.ix_(idx, idx)]
        jj = np.arange(Nb + 1)
        D = np.subtract.outer(jj, jj).astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            Parc = np.where(D == 0, 1 - phi / np.pi, -np.sin(phi * D) / (np.pi * D))
        errs.append(np.linalg.norm(Cb - Parc, 2))
    check(f"kernel comparison N=10, chain {k}", errs[-1] < errs[0] and errs[-1] < 0.05,
          "err = " + ", ".join(f"{x:.2e}" for x in errs))

print("== prop:ttfar: far bound S_p = ||(1-W) P W Ahat^p||")
S = {}
for k in "AB":
    S[k] = []
    for L in Ls:
        d = data[k][L]
        n0 = d["n0"]
        Ah = d["A"] / d["Om"]
        Bt = d["P"][n0:, :n0]
        S[k].append([np.linalg.norm(Bt @ np.linalg.matrix_power(Ah, p), 2) for p in (1, 2, 3, 4)])
    S[k] = np.array(S[k])
    check(f"S_1..S_3 bounded in L, chain {k}", np.all(S[k][-1, :3] < 1.2 * S[k][0, :3]),
          "S_p at L=400: " + ", ".join(f"{x:.3f}" for x in S[k][0]) + "; at L=1600: " + ", ".join(f"{x:.3f}" for x in S[k][-1]))
check("S_4 bounded for the even-smooth far end (chain A)", S["A"][-1, 3] < 1.2 * S["A"][0, 3])
check("S_4 grows ~ L^(1/2) for the kinked far end (chain B): p <= 3 is the general range",
      S["B"][-1, 3] > 1.6 * S["B"][0, 3], f"{S['B'][0,3]:.3f} -> {S['B'][-1,3]:.3f}")

print("== def:tt remark: the site-centred variant (tau odd about n=1/2, not about the node)")
for k in "AB":
    r, s3 = [], []
    for L in (400, 1600):
        ds = setup(*chain(L, k), centre="site")
        cs = np.linalg.norm(ds["T"] @ ds["P"] - ds["P"] @ ds["T"], 2)
        cl = np.linalg.norm(data[k][L]["T"] @ data[k][L]["P"] - data[k][L]["P"] @ data[k][L]["T"], 2)
        r.append(cs / cl)
        n0 = ds["n0"]
        s3.append(np.linalg.norm(ds["P"][n0:, :n0] @ np.linalg.matrix_power(ds["A"] / ds["Om"], 3), 2))
    check(f"site-centred: commutator 10-30 times larger and S_3 growing, chain {k}",
          min(r) > 8 and max(r) < 40 and s3[1] > 1.6 * s3[0],
          "ratio " + ", ".join(f"{x:.1f}" for x in r) + "; S_3 " + ", ".join(f"{x:.3f}" for x in s3))

print("== thm:ttphase, thm:ttcal, thm:cbglobal: logits of C = 2 pi x_r, spacing law")
for k in "HAB":
    for L in Ls:
        d = data[k][L]
        n0, phi, P = d["n0"], d["phi"], d["P"]
        Ah = d["A"] / d["Om"]
        x, U = np.linalg.eigh(Ah)
        C = P[:n0, :n0]
        lam = np.linalg.eigvalsh(C)
        lam = lam[(lam > 1e-14) & (lam < 1 - 1e-14)]
        e = np.sort(logit(lam))
        K = 6.0
        ew = e[np.abs(e) < K]
        xw = np.sort(2 * np.pi * x[np.abs(2 * np.pi * x) < K])
        same = len(ew) == len(xw)
        diff = np.max(np.abs(ew - xw)) if same else np.inf
        win = np.abs(2 * np.pi * x) < K
        ray = np.einsum("ir,ij,jr->r", U[:, win], C, U[:, win])
        cal = np.max(np.abs(ray - 1 / (1 + np.exp(2 * np.pi * x[win]))))
        tau = d["tau"]
        tc = 0.5 * (tau[n0 - 1] + tau[n0])
        dl = tau[n0] - tau[n0 - 1]
        F = 4 / np.pi * np.sin(phi) * np.sin(np.pi * tc) / (L * dl)
        xs = np.sort(x[np.abs(x) < 1.5])
        mid = 0.5 * (xs[1:] + xs[:-1])
        pred = np.pi / (np.log(L * F) - np.real(digamma(0.5 + 1j * mid)))
        sp = np.max(np.abs(np.diff(xs) / pred - 1))
        tol = 2e-2 if k == "B" else 1e-3
        check(f"chain {k} L={L}", same and diff < tol and cal < 1e-3 and sp < 2e-2,
              f"#logits(|e|<6)={len(ew)}={len(xw)}; max|e-2pi x|={diff:.1e}; calib {cal:.1e}; spacing vs phase law {sp:.1e}")

print("== negative regression prop:cbtrap: weak satellite bonds (a_n >= c_0 and (N+) fail)")
for L in (400, 800):
    eps = 1e-3
    a = np.concatenate([[eps], np.ones(L - 1), [eps]])
    b = np.zeros(L + 2)
    d = setup(a, b, 0.0, L // 2 + 1)
    n0 = d["n0"]
    comm = np.linalg.norm(d["T"] @ d["P"] - d["P"] @ d["T"], 2)
    lam = np.linalg.eigvalsh(d["P"][:n0, :n0])
    lam = lam[(lam > 1e-14) & (lam < 1 - 1e-14)]
    e = np.sort(logit(lam))
    e = e[np.abs(e) < 6]
    aL = np.log(L) / (2 * np.pi ** 2)
    gmin = np.min(np.diff(e)) * aL
    gap = d["E"][d["kF"]] - d["E"][d["kF"] - 1]
    check(f"satellite chain L={L}: commutator not small, eigenvalue 1/2, logit gap < 1/(2 a_L)",
          comm > 1e-3 and np.min(np.abs(lam - 0.5)) < 1e-6 and gmin < 0.5,
          f"||[T,P]|| = {comm:.1e}; Fermi gap {gap:.1e}; min logit gap = {gmin:.2f}/a_L")

print("RESULT=" + ("PASS" if ok else "FAIL"))
