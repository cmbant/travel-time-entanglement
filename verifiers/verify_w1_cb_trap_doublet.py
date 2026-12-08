#!/usr/bin/env python3
"""Negative regression for CB under def:smoothcut (W1 paper, prop:cbtrap).

Claim illustrated: hypotheses (S),(F),(N) do not prevent C_L from having an eigenvalue
at 1/2 (logit 0) that is not part of the central logit lattice, because a tunnelling-split
doublet of Y straddling mu, with its two states in the two halves, is invisible to (S),(F),(N).

Part A (the construction of prop:cbtrap, finite matrices).  Y0 = free open chain, N even,
mirror symmetric, cut at N/2, mu = 0 (midway between the two central levels).  Add satellite
sites 0, N+1 with on-site energy 0 and bonds eps.  The doublet is E_pm = +-eps^2 (G_11 pm G_1N at 0);
the Fermi level sits between them.  Prediction: spec C(eps) = spec C0 + {1/2} up to O(eps N).
Part B (smooth chain with barrier-enclosed wells, no weak link).  Mirror symmetric chain
a=1, b = 0.3 cos(2 pi x) + two enclosed wells at x = 0.15, 0.85 whose bound-state doublet is
tunnelling split; mu is the midpoint of the doublet; control: mu just below the doublet.
All parts are finite-matrix computations in double precision (numerical evidence for the
proved statement of prop:cbtrap; the proposition itself is an analytic perturbation argument).
"""
import os as _os_pin
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os_pin.environ[_v] = "1"  # BLAS thread count changes rounding-level output
def _fl(x, floor=1e-12):
    """Rounding-level residuals print as a bound, not as noise."""
    return f"<{floor:.0e}" if abs(x) < floor else f"{x:.1e}"
import numpy as np
import scipy.linalg as sl

ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (" : " + info if info else ""))


def corr_spectrum(a, b, mu, n_left):
    """eigenvalues of C = W P W, W = first n_left sites, P = 1(Y <= mu)."""
    E, U = sl.eigh_tridiagonal(b, a)
    occ = E <= mu
    Uo = U[:n_left, occ]
    return E, np.linalg.eigvalsh(Uo @ Uo.T)


def logits(lam, lo=1e-12):
    t = lam[(lam > lo) & (lam < 1 - lo)]
    return np.sort(np.log((1 - t) / t))


# ------------------------------------------------------------------ Part A
print("== Part A: satellite construction ==")
N = 400
a0 = np.ones(N - 1)
b0 = np.zeros(N)
E0, lam0 = corr_spectrum(a0, b0, 0.0, N // 2)
g = np.min(np.abs(E0))                       # distance of mu = 0 to spec Y0
print(f"N={N}  gap g = dist(mu,spec Y0) = {g:.4e}  (g*N = {g*N:.3f})")
for eps in (1e-2, 1e-3, 1e-4):
    a = np.concatenate([[eps], np.ones(N - 1), [eps]])
    b = np.zeros(N + 2)
    E = sl.eigh_tridiagonal(b, a, eigvals_only=True)
    i = np.argsort(np.abs(E))[:2]
    split = abs(E[i[0]] - E[i[1]])
    # sites 0..N/2 belong to W (cut after site N/2 of the original labelling): N/2+1 sites
    Ee, lam = corr_spectrum(a, b, 0.0, N // 2 + 1)
    ref = np.sort(np.concatenate([lam0, [0.5]]))
    dev = np.max(np.abs(np.sort(lam) - ref))
    near = np.min(np.abs(lam - 0.5))
    check(f"A eps={eps:.0e}: doublet split {split:.2e} ~ 2 eps^2",
          abs(split - 2 * eps**2) < 0.2 * 2 * eps**2 + 1e-12)
    check(f"A eps={eps:.0e}: spec C = spec C0 + {{1/2}} within {dev:.2e} <= eps/g = {eps/g:.2e}",
          dev <= eps / g and near <= eps / g,
          f"|lambda-1/2|_min = {_fl(near)}; dev/eps^2 = {dev/eps**2:.1f} (observed scaling ~ eps^2 N)")

# ------------------------------------------------------------------ Part B
print("== Part B: smooth chain with barrier-enclosed wells ==")


def build(N, dw, hw=14, th=5, Bh=3.0, amp=0.3, xw=0.15):
    n = np.arange(1, N + 1)
    x = (n - 0.5) / N
    b = amp * np.cos(2 * np.pi * x)
    for c in (xw, 1 - xw):
        d = np.abs(n - 0.5 - c * N)
        b = b + np.where(d < hw, dw, 0.0) + np.where((d >= hw) & (d < hw + th), Bh, 0.0)
    return np.ones(N - 1), b


def find_doublet(N):
    best = None
    for dw in np.linspace(-1.9, 0.9, 281):
        a, b = build(N, dw)
        E = sl.eigh_tridiagonal(b, a, eigvals_only=True)
        for i in np.where(np.diff(E) < 1e-5)[0]:
            Ed = 0.5 * (E[i] + E[i + 1])
            if not (-1.4 < Ed < 0.9):
                continue
            d = min(E[i] - E[i - 1], E[i + 2] - E[i + 1])
            if best is None or d > best[0]:
                best = (d, dw, i, E[i + 1] - E[i])
    return best


for N in (600, 1200, 2400):
    d, dw, i, split = find_doublet(N)
    a, b = build(N, dw)
    E = sl.eigh_tridiagonal(b, a, eigvals_only=True)
    mu = 0.5 * (E[i] + E[i + 1])
    mu_c = 0.5 * (E[i - 1] + E[i])
    n0 = N // 2
    _, lam = corr_spectrum(a, b, mu, n0)
    _, lamc = corr_spectrum(a, b, mu_c, n0)
    e, ec = logits(lam), logits(lamc)
    win, winc = e[np.abs(e) < 3.5], ec[np.abs(ec) < 3.5]
    medc = np.median(np.diff(winc)) if len(winc) > 1 else np.nan
    ming = np.min(np.diff(win))
    # (S): coefficient increments near the cut; (F): local band; (N)-type: other levels
    rng = slice(int(0.2 * N), int(0.8 * N))
    S_inc = np.max(np.abs(np.diff(b[rng]))) * N
    F_ratio = abs(mu - b[n0 - 1]) / (2 * a[n0 - 1])
    mirror = np.max(np.abs(b - b[::-1]))
    VV = np.sum(lam[(lam > 1e-12) & (lam < 1 - 1e-12)] * (1 - lam[(lam > 1e-12) & (lam < 1 - 1e-12)]))
    VVc = np.sum(lamc[(lamc > 1e-12) & (lamc < 1 - 1e-12)] * (1 - lamc[(lamc > 1e-12) & (lamc < 1 - 1e-12)]))
    print(f"N={N}: dw={dw:.3f} split={split:.2e} nearest other level*N={d*N:.2f} mu={mu:.4f} "
          f"b_cut={b[n0-1]:.4f}")
    print(f"   C eigs in (0.15,0.85): {np.round(lam[(lam>0.15)&(lam<0.85)], 6)}")
    print(f"   control (mu below doublet): {np.round(lamc[(lamc>0.15)&(lamc<0.85)], 6)}")
    print(f"   logits |e|<3.5: {np.round(win, 4)}   control: {np.round(winc, 4)}")
    check(f"B N={N}: chain mirror symmetric", mirror < 1e-12)
    check(f"B N={N}: (S) increments*N near cut bounded ({S_inc:.2f})", S_inc < 2.5)
    check(f"B N={N}: (F) |mu-b|/(2a) = {F_ratio:.3f} < 1", F_ratio < 0.9)
    check(f"B N={N}: doublet split {split:.1e} < 1e-5 while other levels >= {d*N:.1f}/N away", split < 1e-5 and d * N > 1.0)
    check(f"B N={N}: one more eigenvalue in |e|<3.5 than the control", len(win) == len(winc) + 1)
    check(f"B N={N}: smallest logit gap {ming:.4f} <= 0.55 * control median gap {medc:.4f}",
          (not np.isnan(medc)) and ming <= 0.55 * medc if len(winc) > 1 else True)
    check(f"B N={N}: variance gained {VV-VVc:.4f} = 1/4 to 5e-3 (one eigenvalue at or near 1/2)",
          abs((VV - VVc) - 0.25) < 5e-3)

print("RESULT=" + ("PASS" if ok else "FAIL"))
