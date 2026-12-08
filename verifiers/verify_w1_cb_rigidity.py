#!/usr/bin/env python3
"""Rigidity of the travel-time profile (W1 paper, prop:rigid in a research note).

For a Lipschitz profile G on [0,1], g^G_n = G(tau_n) and T_G = g^G H + H g^G, the proof shows that the cross entry
X_{kF+d, kF} of (1-P) T_G P equals (d-1) omega * (1/2) Ghat_d (1 + o(1)), with Ghat_d = 2 int_0^1 G cos(pi d tau), so that
||[T_G,P]|| >= (1/2)(d-1) omega |Ghat_d| - o(1/L), and that G = alpha + beta cos(pi tau) gives [T_G,P] = beta [T,P].

  A. [numerical evidence] the cross entry X_{kF+d,kF} / ((d-1) omega Ghat_d / 2) -> 1 for d = 2, 3, 4 on two global-class chains and three
     profiles (linear ramp, cos(pi tau) + 0.2 cos(3 pi tau), cos(2 pi tau)).
  B. [numerical evidence] L ||[T_G,P]|| stays bounded below by the bound of prop:rigid (minus 10%) for those profiles, while for G = cos(pi tau)
     L ||[T,P]|| decays like 1/L (negative regression for the lower bound: it must not fire on the cos profile).
  C. [exact identity, checked to rounding] G = alpha + beta cos(pi tau) gives [T_G,P] = beta [T,P].
"""
import time

import numpy as np

ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (" : " + info if info else ""))


def chain(L, kind):
    s = np.arange(1, L + 1) / L
    if kind == "S":
        a, b = 1 + 0.3 * np.sin(2 * np.pi * s) ** 2, 0.3 * np.cos(s)
    else:  # "G": nonzero end slopes
        a, b = 1 + 0.2 * s + 0.1 * np.sin(3 * s), 0.4 * np.cos(2 * s) + 0.1 * s
    return a[:-1], b, 0.2


def setup(L, kind):
    a, b, mu = chain(L, kind)
    N = len(b)
    Y = np.diag(b) + np.diag(a, 1) + np.diag(a, -1)
    E, V = np.linalg.eigh(Y)
    V = V * np.sign(V[0, :])          # gauge phi_k(1) > 0 of lem:ttwkb
    kF = int(np.sum(E <= mu))
    muF = 0.5 * (E[kF - 1] + E[kF])
    ab = np.empty(N)
    ab[0], ab[-1] = a[0], a[-1]
    ab[1:-1] = np.sqrt(a[1:] * a[:-1])
    th = np.arccos((muF - b) / (2 * ab))
    w = 1 / (2 * ab * np.sin(th))
    wl = np.concatenate([[w[0]], w, [w[-1]]])
    varpi = 0.5 * (wl[1:] + wl[:-1])
    S = varpi.sum()
    tau = np.cumsum(varpi)[:-1] / S
    return dict(E=E - muF, V=V, kF=kF, tau=tau, om=np.pi / S)


def cross(d, gvals):
    """X = (1-P) T_G P in the eigenbasis (rows above, columns below the Fermi level); ||[T_G,P]|| = ||X||."""
    E, V, kF = d["E"], d["V"], d["kF"]
    gm = V.T @ (gvals[:, None] * V)
    X = (E[kF:, None] + E[None, :kF]) * gm[kF:, :kF]
    return X


def ghat(G, dd, n=20000):
    t = (np.arange(n) + 0.5) / n
    return 2 * np.mean(G(t) * np.cos(np.pi * dd * t))


PROFILES = {
    "ramp tau": lambda t: t,
    "cos(pi tau)+0.2cos(3pi tau)": lambda t: np.cos(np.pi * t) + 0.2 * np.cos(3 * np.pi * t),
    "cos(2pi tau)": lambda t: np.cos(2 * np.pi * t),
}
Ls = (200, 400, 800, 1600)
t0 = time.time()
cache = {(L, k): setup(L, k) for L in Ls for k in ("S", "G")}

print("== A. cross entries X_{kF+d,kF} against (d-1) omega Ghat_d / 2")
for kind in ("S", "G"):
    for name, G in PROFILES.items():
        rows = []
        for L in Ls:
            d = cache[(L, kind)]
            X = cross(d, G(d["tau"]))
            r = []
            for dd in (2, 3, 4):
                pred = 0.5 * (dd - 1) * d["om"] * ghat(G, dd)
                if abs(ghat(G, dd)) > 1e-6:
                    r.append(X[dd - 1, d["kF"] - 1] / pred)
            rows.append(r)
        err = [max(abs(x - 1) for x in r) for r in rows]
        check(f"chain {kind}, G = {name}: ratio = 1 + O(1/L) (|ratio - 1| <= 1e-3 for L >= 200)", max(err) <= 1e-3,
              "max |ratio-1| = " + ", ".join(f"{e:.2e}" for e in err))

print("== B. L ||[T_G,P]|| bounded below; the cos profile is not")
for kind in ("S", "G"):
    for name, G in PROFILES.items():
        vals, bnds = [], []
        for L in Ls:
            d = cache[(L, kind)]
            vals.append(L * np.linalg.norm(cross(d, G(d["tau"])), 2))
            bnds.append(L * 0.5 * d["om"] * max((dd - 1) * abs(ghat(G, dd)) for dd in range(2, 9)))
        check(f"chain {kind}, G = {name}: L||[T_G,P]|| >= 0.9 x bound of prop:rigid", all(v >= 0.9 * b for v, b in zip(vals, bnds)),
              "L||[T_G,P]|| = " + ", ".join(f"{v:.3f}" for v in vals) + "; bound = " + ", ".join(f"{b:.3f}" for b in bnds))
    vals = []
    for L in Ls:
        d = cache[(L, kind)]
        vals.append(L * np.linalg.norm(cross(d, np.cos(np.pi * d["tau"])), 2))
    check(f"chain {kind}, G = cos(pi tau): L||[T,P]|| decays like 1/L (L^2||[T,P]|| <= 1)", all(v * L <= 1 for v, L in zip(vals, Ls)) and vals[-1] < vals[0] / 4,
          "L||[T,P]|| = " + ", ".join(f"{v:.2e}" for v in vals))

print("== C. alpha + beta cos(pi tau) gives beta [T,P]")
for kind in ("S", "G"):
    d = cache[(800, kind)]
    c = np.cos(np.pi * d["tau"])
    X1 = cross(d, c)
    X2 = cross(d, 0.7 - 1.3 * c)
    rel = np.linalg.norm(X2 + 1.3 * X1, 2) / np.linalg.norm(X1, 2)
    check(f"chain {kind}, L=800: [T_G,P] = -1.3 [T,P] for G = 0.7 - 1.3 cos(pi tau)", rel < 1e-6, f"relative error {rel:.1e}")

print(f"runtime {time.time() - t0:.1f} s")
print("ALL PASS" if ok else "SOME CHECKS FAILED")
