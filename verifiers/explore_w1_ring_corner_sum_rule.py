#!/usr/bin/env python3
"""Numerical evidence (not a proof): sum-of-corners rule for the ring with two cuts.

Ring Z/N (a = 1+0.2cos 2pi x, b = 0.3 sin 2pi x, mu = 0.2, closed shell), A = arc between cuts at 0.20 and 0.55.
Predictions (K = 2 corners, l_i = log(L F_i), l = sum l_i, f(xi) = 1/(1+exp(-pi xi))):
  Var  = sum_i (l_i + 1 + gE)/(2 pi^2)
  S_n  = (1+1/n)/12 * l + K E_n,    E_n = -(1/2pi) int H_n(f) Re psi(1/2 + i xi/2) dxi
  log chi(th) = i th N_eff - b^2 l + K log[G(1+b)G(1-b)],  b = th/2pi
  offset: Nmod_K(e_{q+1}) = q + 1/2 - N_eff,  Nmod_K(e) = [ (e/2pi) l - K argGamma(1/2 + i e/2pi) ]/pi
"""
import sys
import numpy as np
import mpmath as mp
from scipy.optimize import brentq
from scipy.special import loggamma

EG = float(mp.euler)
mp.mp.dps = 20


def ring_C(N, mu=0.2, x1=0.20, x2=0.55):
    s = np.arange(N) / N
    a = 1 + 0.2 * np.cos(2 * np.pi * (s + 0.5 / N))
    b = 0.3 * np.sin(2 * np.pi * s)
    Y = np.diag(b) + np.diag(a[:-1], 1) + np.diag(a[:-1], -1)
    Y[0, -1] = Y[-1, 0] = a[-1]
    E, V = np.linalg.eigh(Y)
    kF = int(np.sum(E <= mu))
    muF = 0.5 * (E[kF - 1] + E[kF])
    ab = np.sqrt(a * np.roll(a, 1))
    th = np.arccos((muF - b) / (2 * ab))
    w = 1 / (2 * ab * np.sin(th))
    varpi = 0.5 * (np.roll(w, 1) + w)
    S = varpi.sum()
    tau = np.cumsum(varpi) / S
    n1, n2 = int(round(x1 * N)), int(round(x2 * N))
    dtau = tau[n2] - tau[n1]
    LF = [(2 / np.pi) * np.sin(th[n]) * np.sin(np.pi * dtau) * S / varpi[n + 1] for n in (n1, n2)]
    A = np.arange(n1 + 1, n2 + 1)
    P = V[:, :kF] @ V[:, :kF].T
    C = P[np.ix_(A, A)]
    return np.linalg.eigvalsh(C), np.array(LF)


# ---- single-corner constants (independent quadrature) ----
def f_(xi):
    return 1 / (1 + mp.exp(-mp.pi * xi))


def H_n(t, n):
    if t <= 0 or t >= 1:
        return mp.mpf(0)
    if n == 1:
        return -t * mp.log(t) - (1 - t) * mp.log(1 - t)
    return mp.log(t ** n + (1 - t) ** n) / (1 - n)


def E_n_quad(n):
    g = lambda xi: H_n(f_(xi), n) * mp.re(mp.digamma(mp.mpf(1) / 2 + 1j * xi / 2))
    return -mp.quad(g, [-120, -10, 0, 10, 120]) / (2 * mp.pi)


def E_n_barnes(n):
    tot = mp.mpf(0)
    for k in range(n):
        m = -(n - 1) / mp.mpf(2) + k
        tot += mp.log(mp.barnesg(1 + m / n) * mp.barnesg(1 - m / n))
    return tot / (1 - n)


def logBG(theta):
    b = mp.mpf(theta) / (2 * mp.pi)
    return mp.log(mp.barnesg(1 + b) * mp.barnesg(1 - b))


def B_quad(theta):
    th = mp.mpf(theta)
    g = lambda xi: mp.log(1 + (mp.e ** (1j * th) - 1) * f_(xi)) - 1j * th * f_(xi)
    h = lambda xi: g(xi) * mp.re(mp.digamma(mp.mpf(1) / 2 + 1j * xi / 2))
    return -mp.quad(h, [-120, -10, 0, 10, 120]) / (2 * mp.pi)


def argGamma(z):
    return np.imag(loggamma(z))


def Nmod(e, ell_sum, K):
    return (e / (2 * np.pi) * ell_sum - K * argGamma(0.5 + 1j * e / (2 * np.pi))) / np.pi


if __name__ == "__main__":
    Ns = [int(x) for x in sys.argv[1:]] or [200, 300, 400, 600, 800, 1200, 1600]
    print("== self-tests of the single-corner constants (quadrature vs Barnes closed form)")
    E = {n: float(E_n_quad(n)) for n in (1, 2, 3)}
    print(f"E_1 (quad) = {E[1]:.10f}")
    for n in (2, 3):
        print(f"E_{n}: quad {E[n]:.10f}   Barnes {float(E_n_barnes(n)):.10f}")
    thetas = [0.5, 1.0, 2.0, 3.0]
    for th in thetas:
        print(f"B({th}): quad {complex(B_quad(th)).real:.10f}   log G(1+b)G(1-b) {float(logBG(th)):.10f}")
    BG = {th: float(logBG(th)) for th in thetas}
    K = 2
    rows = []
    for N in Ns:
        lam, LF = ring_C(N)
        lam = np.clip(lam, 1e-300, 1 - 1e-16)
        ells = np.log(LF)
        l = ells.sum()
        Neff = lam.sum()
        r = {"N": N, "LF": LF, "Neff": Neff}
        r["var"] = np.sum(lam * (1 - lam)) - np.sum((ells + 1 + EG) / (2 * np.pi ** 2))
        for n in (2, 3):
            Sn = np.sum(np.log(lam ** n + (1 - lam) ** n)) / (1 - n)
            r[f"S{n}"] = Sn - ((1 + 1 / n) / 12 * l + K * E[n])
            # first-pole oscillation (K corners): 2/(1-n) [Gamma(1/2+1/2n)/Gamma(1/2-1/2n)]^K (prod LF_i)^(-1/n) cos(2 pi N_eff)
            Rr = float(mp.gamma(mp.mpf(1) / 2 + mp.mpf(1) / (2 * n)) / mp.gamma(mp.mpf(1) / 2 - mp.mpf(1) / (2 * n)))
            osc = 2 / (1 - n) * Rr ** K * np.prod(LF) ** (-1 / n) * np.cos(2 * np.pi * Neff)
            r[f"S{n}osc"] = osc
            r[f"S{n}res2"] = r[f"S{n}"] - osc
        S1 = -np.sum(lam * np.log(lam) + (1 - lam) * np.log1p(-lam))
        r["S1"] = S1 - (l / 6 + K * E[1])
        r["S1_one_corner"] = S1 - (ells[0] / 6 + E[1])
        for th in thetas:
            logchi = np.sum(np.log(1 + (np.exp(1j * th) - 1) * lam))
            b = th / (2 * np.pi)
            pred = 1j * th * Neff - b * b * l + K * BG[th]
            r[f"F{th}"] = abs(logchi - pred)
            # Fisher-Hartwig sum over representations m (numerical evidence, beyond the theorem): chi ~ sum_m term(theta + 2 pi m)
            tot = 0
            for m in range(-3, 4):
                bm = b + m
                tot += np.exp(1j * (th + 2 * np.pi * m) * Neff - bm * bm * l) * float(mp.re(mp.barnesg(1 + bm) * mp.barnesg(1 - bm))) ** K
            r[f"FH{th}"] = abs(np.exp(logchi) / tot - 1)
        # offset / counting test: q+1/2-Neff vs Nmod_K(e_{q+1}) for |e|<=6
        lam_desc = lam[::-1]
        e = np.log((1 - lam_desc) / lam_desc)
        q = np.arange(len(lam_desc))
        sel = np.abs(e) <= 6
        tgt = q[sel] + 0.5 - Neff
        r["off_K2"] = np.max(np.abs(Nmod(e[sel], l, 2) - tgt))
        r["off_K1"] = np.max(np.abs(Nmod(e[sel], ells.mean(), 1) - tgt))   # wrong (single-corner) phase for contrast
        r["nlev"] = int(sel.sum())
        rows.append(r)
        print(f"N={N} done", file=sys.stderr)
    print("\n== sum rule residuals (numerics minus K=2 sum-of-corners prediction)")
    print("  N      LF_1      LF_2     Var-res    S1-res     S2-res     S3-res   |dlogchi| th=0.5,1,2,3                 offset(K=2) offset(K=1) #lev")
    for r in rows:
        print(f"{r['N']:5d} {r['LF'][0]:9.3f} {r['LF'][1]:9.3f} {r['var']:+.3e} {r['S1']:+.3e} {r['S2']:+.3e} {r['S3']:+.3e}  "
              + " ".join(f"{r[f'F{t}']:.2e}" for t in thetas) + f"   {r['off_K2']:.2e}    {r['off_K1']:.2e}   {r['nlev']}")
    print("\n== FCS: |chi/chi_pred - 1| of the theorem's m=0 term, and of the full Fisher-Hartwig sum over m=-3..3 (numerical evidence)")
    for th in thetas:
        print(f"  theta={th}: m=0 only: " + " ".join(f"{abs(np.expm1(0)) if False else r[f'F{th}']:.1e}" for r in rows))
        print(f"           FH sum  : " + " ".join(f"{r[f'FH{th}']:.1e}" for r in rows))
        print(f"           predicted decay exponent of the m=-1 term: L^-{2*(1-2*th/(2*np.pi)):.2f}; slope of FH-sum residual: " + f"{np.log(rows[-1][f'FH{th}']/rows[0][f'FH{th}'])/np.log(rows[-1]['N']/rows[0]['N']):+.2f}")
    print("\n== Renyi first-pole oscillation (numerical evidence): residual, predicted oscillation, residual after subtracting it")
    for n in (2, 3):
        for r in rows:
            print(f"  n={n} N={r['N']:5d}  res {r[f'S{n}']:+.3e}  osc {r[f'S{n}osc']:+.3e}  res-osc {r[f'S{n}res2']:+.3e}   ratio |res-osc|/|res| {abs(r[f'S{n}res2']/r[f'S{n}']):.3f}")
    print("\n== One common shift of l = sum_i l_i explains the 1/N residuals: delta_l := Var-res * 2 pi^2; the other residuals minus (dObs/dl) delta_l")
    print("  N     N*delta_l   S1-res-d/6   S2res2-d/8   S3res2-d*(1+1/3)/12   |dlogchi|-pred(th=0.5)  (th=1)  (th=2)")
    for r in rows:
        d = r["var"] * 2 * np.pi ** 2
        out = []
        for th in thetas[:3]:
            b = th / (2 * np.pi)
            out.append(r[f"F{th}"])  # magnitude only; direction: -b^2 * d shifts real part
        print(f"{r['N']:5d} {r['N']*d:9.4f} {r['S1']-d/6:+.3e}  {r['S2res2']-d/8:+.3e}  {r['S3res2']-d*(4/3)/12:+.3e}   "
              + " ".join(f"{abs(o - (th/(2*np.pi))**2*d):.2e}" for o, th in zip(out, thetas[:3])))
    print("\n  one-corner-only S1 residual (should NOT vanish):", " ".join(f"{r['S1_one_corner']:+.3f}" for r in rows))
    print("\n== local slopes d log|res| / d log N between consecutive N (negative = decay)")
    keys = ["var", "S1", "S2", "S3"] + [f"F{t}" for t in thetas] + ["off_K2"]
    for k in keys:
        sl = []
        for r0, r1 in zip(rows[:-1], rows[1:]):
            sl.append(np.log(abs(r1[k]) / abs(r0[k])) / np.log(r1["N"] / r0["N"]))
        print(f"  {k:8s}", " ".join(f"{s:+.2f}" for s in sl), "  mean", f"{np.mean(sl):+.2f}")
