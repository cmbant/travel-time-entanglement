#!/usr/bin/env python3
"""Resonant tunnelling doublets (W1 paper, a research note: thm:res-doublet, prop:res-twolevel).

Finite-chain illustration (numerical evidence) of the proved statements; double precision, exact diagonalisation.

Part A, smooth double well a = 1, b_n = 50 (s^2 - 1/4)^2 + delta s, s = (2n - 1 - L)/L, L = 140, split link m = L/2 (so Y_L, Y_R are
the two orbit chains), the doublet near E = 0.657, Fermi level mu = midpoint of the doublet, A = the left half (one barrier cut).
Sweep of the detuning delta through resonance in units of the tunnelling element tau.  Checks:
  the exact two-level identity of prop:res-twolevel(b), h(E_-)(alpha_L, beta_R) = E_-(alpha_L, beta_R), and its normalisation defect;
  E_- is the lower eigenvalue of h(E_-) (c); the splitting against sqrt(Delta^2 + 4 tau^2) (d);
  the single non-trivial eigenvalue of C_A against the two-level prediction (eq:res-twolevel) computed from Y_L, Y_R alone at the bare
  level, and against ||1_A psi_-||^2 (thm:res-doublet(v)); the variance and entropy shifts;
  mirror symmetry at delta = 0: Delta = 0 and lambda_* = 1/2 (e);
  negative control: the bare formula (kappa = 1, no self-energies) misses lambda_*.
Part B, three orbits: two narrow wells O_1, O_2 (a resonant pair, tuned by a bump of height delta on O_2) and a wide well O_3 carrying a
cut, behind a high barrier; L = 200.  Checks: (iv)-(v) spectrum of C_A for A = O_1-side + a cut on O_3 equals that of the orbit chain
C^(3) plus lambda_*; traces of t(1-t), H_1, H_2, FCS at theta = 2; (iii) a doublet on one side adds nothing; (vi) a cut on the resonant
orbit O_1 gives the mixture of the two fillings and differs from both.
"""
import os as _os_pin
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os_pin.environ[_v] = "1"  # BLAS thread count changes rounding-level output
import numpy as np
import scipy.linalg as sl
from scipy.optimize import brentq

ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (" : " + info if info else ""))


def fl(x, floor):
    """Rounding-level residuals print as a bound."""
    return f"<{floor:.0e}" if abs(x) < floor else f"{x:.1e}"


def eig(a, b):
    return sl.eigh_tridiagonal(b, a)


def fermi(a, b, mu):
    E, V = eig(a, b)
    Vo = V[:, E <= mu]
    return Vo @ Vo.T


def cspec(P, A):
    return np.linalg.eigvalsh(P[np.ix_(A, A)])


def hmat(a, b, m, E, Ec):
    """h(E) of eq:res-h for the split link (m, m+1) (sites 1..m | m+1..N); levels of Y_L, Y_R nearest Ec."""
    EL, VL = eig(a[:m - 1], b[:m])
    ER, VR = eig(a[m:], b[m:])
    p, q = np.argmin(abs(EL - Ec)), np.argmin(abs(ER - Ec))
    u, v, am = VL[-1, p], VR[0, q], a[m - 1]
    rL = np.sum(np.delete(VL[-1] ** 2, p) / (np.delete(EL, p) - E))
    rR = np.sum(np.delete(VR[0] ** 2, q) / (np.delete(ER, q) - E))
    kap = 1.0 / (1.0 - am ** 2 * rL * rR)
    h = np.array([[EL[p] - kap * am ** 2 * u ** 2 * rR, kap * am * u * v],
                  [kap * am * u * v, ER[q] - kap * am ** 2 * v ** 2 * rL]])
    return h, dict(phL=VL[:, p], phR=VR[:, q], EL=EL[p], ER=ER[q], u=u, v=v, kap=kap, am=am)


def wlow(Del, tau):
    """first-component weight of the lower eigenvector, eq:res-twolevel"""
    return 0.5 * (1 - Del / np.hypot(Del, 2 * tau))


def Hn(l, n):
    l = l[(l > 1e-15) & (l < 1 - 1e-15)]
    if n == 1:
        return -np.sum(l * np.log(l) + (1 - l) * np.log(1 - l))
    return np.sum(np.log(l ** n + (1 - l) ** n)) / (1 - n)


FUN = {"var": lambda l: np.sum(l * (1 - l)), "S1": lambda l: Hn(l, 1), "S2": lambda l: Hn(l, 2),
       "fcs": lambda l: np.sum(np.log(np.abs(1 - l + l * np.exp(2j))))}


def padded_dev(l1, l2):
    """max deviation of the ordered eigenvalues after padding with 0 and 1 (split at a point far from both spectra)"""
    u = np.concatenate([l1, l2])
    grid = np.linspace(0.3, 0.7, 81)
    s = grid[np.argmax([np.min(abs(u - x)) for x in grid])]
    dev = 0.0
    for lo in (True, False):
        x = np.sort(l1[l1 < s])[::-1] if lo else np.sort(l1[l1 >= s])
        y = np.sort(l2[l2 < s])[::-1] if lo else np.sort(l2[l2 >= s])
        k = max(len(x), len(y))
        pad = 0.0 if lo else 1.0
        x = np.concatenate([x, np.full(k - len(x), pad)])
        y = np.concatenate([y, np.full(k - len(y), pad)])
        dev = max(dev, np.max(abs(x - y)) if k else 0.0)
    return dev


# ------------------------------------------------------------------ Part A
print("== Part A: smooth double well, sweep of the detuning ==")
LA = 140
mA = LA // 2


def dwell(delta):
    n = np.arange(1, LA + 1)
    s = (2 * n - 1 - LA) / LA
    return np.ones(LA - 1), 50.0 * (s ** 2 - 0.25) ** 2 + delta * s


a, b = dwell(0.0)
E0 = sl.eigh_tridiagonal(b, a, eigvals_only=True)
Ec = E0[np.argmin(abs(E0 - 0.6))]
h0, d0 = hmat(a, b, mA, Ec, Ec)
tau0 = abs(h0[0, 1])
bare = lambda dl: (lambda h_d: h_d[1]["EL"] - h_d[1]["ER"])(hmat(*dwell(dl), mA, Ec, Ec))
slope = (bare(1e-6) - bare(-1e-6)) / 2e-6
gaps = np.sort(abs(E0 - Ec))
print(f"L={LA}: doublet at {Ec:.5f}; tau = {tau0:.3e}, kappa = {d0['kap']:.4f}, u = {abs(d0['u']):.3e}; "
      f"next level at distance {gaps[2]:.3f}; dDelta/ddelta = {slope:.4f}")
check("A delta=0: mirror symmetry gives Delta = 0 (prop e)", abs(h0[0, 0] - h0[1, 1]) < 1e-6 * tau0,
      f"|Delta|/tau = {fl(abs(h0[0, 0] - h0[1, 1]) / tau0, 1e-6)}")
lams = []
for sw in (-10, -3, -1, 0, 1, 3, 10):
    a, b = dwell(sw * tau0 / abs(slope))
    E, V = eig(a, b)
    k = np.sort(np.argsort(abs(E - Ec))[:2])
    Em, Ep = E[k]
    psi = V[:, k[0]]
    # two-level identity at E_-
    he, de = hmat(a, b, mA, Em, Ec)
    al, be = de["phL"] @ psi[:mA], de["phR"] @ psi[mA:]
    tau = abs(he[0, 1])
    res = np.linalg.norm(he @ [al, be] - Em * np.array([al, be])) / tau
    lowres = abs(np.linalg.eigvalsh(he)[0] - Em) / tau
    defect = 1 - al ** 2 - be ** 2
    Del = he[0, 0] - he[1, 1]
    split_rel = abs((Ep - Em) / np.hypot(Del, 2 * he[0, 1]) - 1)
    # prediction from the two halves only, at the bare level E_L
    EL_bare = hmat(a, b, mA, Ec, Ec)[1]["EL"]
    hp, dp = hmat(a, b, mA, EL_bare, Ec)
    wp = wlow(hp[0, 0] - hp[1, 1], hp[0, 1])
    wbare = wlow(dp["EL"] - dp["ER"], dp["am"] * dp["u"] * dp["v"])
    # correlation matrix of the left half, mu in the doublet gap
    mu = 0.5 * (Em + Ep)
    lC = cspec(fermi(a, b, mu), np.arange(mA))
    nt = lC[(lC > 1e-6) & (lC < 1 - 1e-6)]
    lam = nt[0] if len(nt) == 1 else np.nan
    lams.append(lam)
    shifts = {k_: f(lC) - f(np.array([wp])) for k_, f in FUN.items()}
    print(f"s={sw:+3d} (delta = s tau/slope): split = {Ep - Em:.3e}, lambda_* = {lam:.6f}, two-level prediction = {wp:.6f}, "
          f"bare formula = {wbare:.4f}")
    check(f"A s={sw:+d}: exact identity h(E_-)(a_L,b_R) = E_-(a_L,b_R), |E_- - lambda_low(h(E_-))|",
          res < 1e-6 and lowres < 1e-6, f"residual/tau = {fl(res, 1e-6)}, {fl(lowres, 1e-6)}")
    check(f"A s={sw:+d}: normalisation defect 1 - a_L^2 - b_R^2 = {defect:.1e} in [0, 1e-5]", -1e-12 < defect < 1e-5)
    check(f"A s={sw:+d}: E_+ - E_- = sqrt(Delta^2 + 4 tau^2) (rel. {fl(split_rel, 1e-6)})", split_rel < 1e-4)
    check(f"A s={sw:+d}: exactly one eigenvalue of C_A in (1e-6, 1-1e-6), equal to the prediction and to ||1_A psi_-||^2",
          len(nt) == 1 and abs(lam - wp) < 2e-6 and abs(lam - np.sum(psi[:mA] ** 2)) < 1e-6,
          f"|lambda_* - pred| = {fl(abs(lam - wp), 1e-8)}")
    check(f"A s={sw:+d}: Tr f(C_A) = f(lambda_pred) for f = t(1-t), H_1, H_2, FCS(2)",
          max(abs(x) for x in shifts.values()) < 2e-5, " ".join(f"{k_}:{fl(x, 1e-7)}" for k_, x in shifts.items()))
    if sw == 0:
        check("A s=0: lambda_* = 1/2 (mirror symmetric pair)", abs(lam - 0.5) < 1e-9, f"|lambda_* - 1/2| = {fl(abs(lam - 0.5), 1e-9)}")
    if abs(sw) == 1:
        check(f"A s={sw:+d}: control, the bare formula (kappa = 1, no self-energies) misses lambda_* by > 0.03",
              abs(wbare - lam) > 0.03, f"miss = {abs(wbare - lam):.3f}")
check("A sweep: lambda_* runs monotonically from < 0.02 to > 0.98 across |s| <= 10",
      np.all(np.diff(lams) > 0) and lams[0] < 0.02 and lams[-1] > 0.98 or
      np.all(np.diff(lams) < 0) and lams[-1] < 0.02 and lams[0] > 0.98)

# ------------------------------------------------------------------ Part B
print("== Part B: resonant pair O_1, O_2 and a third orbit O_3 carrying a cut ==")
LB = 200
nB = np.arange(1, LB + 1)
tB = (nB - 0.5) / LB


def three(delta):
    g = lambda c, w: np.exp(-((tB - c) / w) ** 2)
    b = 3.0 * (1 - g(0.10, 0.05) - g(0.30, 0.05)) + 4.0 * g(0.45, 0.06) - 3.0 * g(0.75, 0.16) + delta * g(0.30, 0.05)
    return np.ones(LB - 1), b


a, b = three(0.0)
m1 = int(np.argmax(np.where((tB > 0.15) & (tB < 0.25), b, -9))) + 1
m2 = int(np.argmax(np.where((tB > 0.35) & (tB < 0.55), b, -9))) + 1
blocks = lambda a, b: [eig(a[:m1 - 1], b[:m1]), eig(a[m1:m2 - 1], b[m1:m2]), eig(a[m2:], b[m2:])]
E1 = blocks(a, b)[0][0]
e1 = E1[np.argmin(abs(E1 - 0.21))]


def bareB(delta):
    O = blocks(*three(delta))
    return O[1][0][np.argmin(abs(O[1][0] - e1))] - O[0][0][np.argmin(abs(O[0][0] - e1))]


d0 = brentq(bareB, -0.15, 0.0, xtol=1e-15)
a, b = three(d0)
O = blocks(a, b)
hB, dB = hmat(a, b, m1, e1, e1)
tauB = abs(hB[0, 1])
slB = (bareB(d0 + 1e-7) - bareB(d0 - 1e-7)) / 2e-7
D = 4 - (e1 - b) ** 2
edges = tB[np.where(np.diff((D > 0).astype(int)))[0]]
n0 = int(0.70 * LB)                  # cut on O_3
n1 = int(0.10 * LB)                  # cut on O_1
others = min(np.sort(abs(O[0][0] - e1))[1], np.sort(abs(O[1][0] - e1))[1], np.min(abs(O[2][0] - e1)))
print(f"L={LB}: orbits (t) {np.round(edges, 3)}; resonance at delta0 = {d0:.5f}, level {e1:.5f}; tau = {tauB:.3e}, "
      f"kappa = {dB['kap']:.4f}; barrier margins {b[m1 - 1] - e1 - 2:.3f}, {b[m2 - 1] - e1 - 2:.3f}")
check("B setting: three orbits, cuts n0/L on O_3 and n1/L on O_1 at distance >= 0.04 from their ends; other orbit-chain levels >= 0.02 away",
      len(edges) == 6 and edges[4] + 0.04 < n0 / LB < edges[5] - 0.04 and edges[0] + 0.04 < n1 / LB < edges[1] - 0.04
      and others > 0.02, f"distance of the other levels = {others:.3f}")
A = np.zeros(LB, bool)
A[:m1] = True
A[n0:] = True
A3 = np.arange(n0, LB) - m2
spectrum_tolerance = 1e-5
trace_tolerances = {"var": 5e-6, "S1": 5e-5, "S2": 5e-6, "fcs": 5e-6}
for sw in (-5, -1, 0, 1, 5):
    a, b = three(d0 + sw * tauB / abs(slB))
    E, V = eig(a, b)
    k = np.sort(np.argsort(abs(E - e1))[:2])
    Em, Ep = E[k]
    psi = V[:, k[0]]
    hp, _ = hmat(a, b, m1, e1, e1)
    wp = wlow(hp[0, 0] - hp[1, 1], hp[0, 1])
    for name, mu in (("straddle", 0.5 * (Em + Ep)), ("both filled", Ep + (Ep - Em)), ("both empty", Em - (Ep - Em))):
        lC = cspec(fermi(a, b, mu), A)
        l3 = cspec(fermi(a[m2:], b[m2:], mu), A3)
        ref = np.concatenate([l3, [wp]]) if name == "straddle" else l3
        dev = padded_dev(lC, ref)
        diffs = {k_: f(lC) - f(ref) for k_, f in FUN.items()}
        trace_bounds = " ".join(f"|{key}|:{fl(abs(error), trace_tolerances[key])}" for key, error in diffs.items())
        msg = f"padded deviation {fl(dev, spectrum_tolerance)}; {trace_bounds}"
        if name == "straddle":
            msg += f"; shifts var {FUN['var'](lC) - FUN['var'](l3):.6f} vs {wp * (1 - wp):.6f}, S1 {FUN['S1'](lC) - FUN['S1'](l3):.6f}"
        check(f"B s={sw:+d} {name}: spec C_A = spec C^(3)_A3" + (" + {lambda_pred}" if name == "straddle" else " (no extra level)"),
              dev < spectrum_tolerance and all(abs(diffs[key]) < limit for key, limit in trace_tolerances.items()), msg)
    # (vi): a cut on the resonant orbit O_1
    E1_, V1_ = blocks(a, b)[0]
    p = np.argmin(abs(E1_ - e1))
    ph = V1_[:, p]
    Pe = V1_[:, :p] @ V1_[:, :p].T
    al2 = (ph @ psi[:m1]) ** 2
    Bi = np.arange(n1)
    lB = cspec(fermi(a, b, 0.5 * (Em + Ep)), Bi)
    mix = np.linalg.eigvalsh((Pe + al2 * np.outer(ph, ph))[np.ix_(Bi, Bi)])
    emp = np.linalg.eigvalsh(Pe[np.ix_(Bi, Bi)])
    fil = np.linalg.eigvalsh((Pe + np.outer(ph, ph))[np.ix_(Bi, Bi)])
    dmix, demp, dfil = padded_dev(lB, mix), padded_dev(lB, emp), padded_dev(lB, fil)
    cond = dmix < 1e-5 and (abs(sw) == 5 or min(demp, dfil) > 0.01)
    check(f"B s={sw:+d} cut on O_1: spec C_A = spec of the mixture (alpha^2 = {al2:.4f})" + ("" if abs(sw) == 5 else ", differs from both fillings"),
          cond, f"deviation {fl(dmix, 1e-8)}; from empty {demp:.3f}, from filled {dfil:.3f}")

print("RESULT=" + ("PASS" if ok else "FAIL"))
raise SystemExit(not ok)
