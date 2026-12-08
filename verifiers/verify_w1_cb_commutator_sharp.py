#!/usr/bin/env python3
"""Sharp commutator bound ||[T,P]|| <= C L^-2 for the travel-time operator (W1 paper, prop:ttcomm, lem:fsdiv, lem:schur).

The proof (a research note) writes  Q := ad_H^2(g) - omega^2 cos(pi tau) = {H, B_1} + R  with B_1 tridiagonal of norm O(L^-2) and
R = O(L^-3) except on O(1) sites (the two ends and the kinks) where its entries are O(L^-2); then, for l above and k below the Fermi
level,  X_lk = (y_l - x_k) g_lk = M_b B_lk + M_a R_lk  with Schur multipliers M_b, M_a of norm O(1) and O(L).  Every check below names
the statement it serves.

  A. [numerical evidence in 50-digit arithmetic, for an algebraic identity proved by hand in lem:fsdiv] for locally linear coefficient data (plus
     lambda^2 perturbations, which is what (S_2) allows) the diagonal defect R_nn has vanishing Taylor coefficients of order 0, 1, 2 in the
     scale lambda = 1/L, and the off-diagonal defects are O(lambda^3); negative regressions: the explicit omega^2 term with omega -> 1.1 omega, and
     the weights w taken at a Fermi level shifted by 0.05, each leave an order-2 defect.
  B. [numerical evidence] ||[T,P]|| L^2 stays bounded (fitted exponent -2) on smooth chains, a chain with a kink (J = one site), and noise
     L^-2; with noise L^-3/2 the bound C (L^-2 + nu_*) of prop:ttcomm holds.
  C. [numerical evidence] the decomposition itself on the finite matrices: ||B_1|| L^2 bounded, |R| L^3 bounded away from the ends and
     the kink, |R| L^2 bounded on them; R_nn agrees with the Fermi-surface symbol q_n up to O(L^-3).
  D. [numerical evidence] the identity X = M_b o B_1 + M_a o R on the cross block (exact to rounding), the spacing facts used for the
     multipliers (E_{k_F+1}-E_{k_F} = omega (1+O(L^-1)); nonadjacent cross pairs have x + y >= 1.9 omega; x + y >= c/L), and the sizes
     of the two multiplier pieces.
  E. [numerical evidence] the constants of lem:schur: Fourier mass of sech^2, the integral bound for m(x,y), the L^1 norm of the
     Fourier transform of the smooth cut-off of the multiplier s^2/(s^2-omega^2).
"""
import os as _os_pin
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os_pin.environ[_v] = "1"  # BLAS thread count changes rounding-level output
import random
import time

import mpmath as mp
import numpy as np

ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (" : " + info if info else ""))


t_start = time.time()

# ----------------------------------------------------------------------------------------------------------------------------
# A. local identity
# ----------------------------------------------------------------------------------------------------------------------------
mp.mp.dps = 50


def local_data(lam, seed, om_c_factor=1.0, mu_shift=0.0, pert=True):
    rnd = random.Random(seed)
    A0 = mp.mpf(rnd.uniform(0.8, 1.3)); al = mp.mpf(rnd.uniform(-1, 1))
    B0 = mp.mpf(rnd.uniform(-0.5, 0.5)); be = mp.mpf(rnd.uniform(-1, 1))
    vt = mp.mpf(rnd.uniform(0, 6.2)); omh = mp.mpf(rnd.uniform(0.5, 2))
    a = {j: A0 + lam * al * j + (lam ** 2 * mp.mpf(rnd.uniform(-1, 1)) if pert else 0) for j in range(-5, 5)}
    B = {j: B0 + lam * be * j + (lam ** 2 * mp.mpf(rnd.uniform(-1, 1)) if pert else 0) for j in range(-5, 5)}
    ab = {j: mp.sqrt(a[j] * a[j - 1]) for j in range(-4, 5)}
    w = {j: 1 / mp.sqrt(4 * a[j] * a[j - 1] - (B[j] - mu_shift) ** 2) for j in range(-4, 5)}
    varpi = {j: (w[j - 1] + w[j]) / 2 for j in range(-3, 5)}
    om = lam * omh
    u = {0: vt}
    for j in range(1, 4):
        u[j] = u[j - 1] + om * varpi[j]
    for j in range(-1, -4, -1):
        u[j] = u[j + 1] - om * varpi[j + 1]
    g = {j: mp.cos(u[j]) for j in u}
    p = {j: g[j + 1] - g[j] for j in range(-3, 3)}
    D2 = {j: g[j + 2] - 2 * g[j + 1] + g[j] for j in range(-3, 2)}
    kap = {j: (D2[j - 1] + D2[j]) / 4 for j in range(-2, 2)}
    gam = {j: a[j] * kap[j] for j in kap}
    dB = {j: B[j + 1] - B[j] for j in range(-3, 4)}
    r = {j: -p[j] * dB[j] - kap[j] * (B[j] + B[j + 1]) for j in range(-2, 2)}
    bet = {j: (r[j - 1] + r[j]) / 4 for j in range(-1, 2)}
    Q0 = -2 * (a[0] ** 2 * p[0] - a[-1] ** 2 * p[-1]) - (om * om_c_factor) ** 2 * mp.cos(u[0])
    R0 = Q0 - 2 * B[0] * bet[0] - 2 * a[0] * gam[0] - 2 * a[-1] * gam[-1]
    Q01 = -a[0] * p[0] * dB[0]
    Q02 = a[0] * a[1] * D2[0]
    R01 = Q01 - (a[0] * (bet[0] + bet[1]) + gam[0] * (B[0] + B[1]))
    R02 = Q02 - (a[0] * gam[1] + a[1] * gam[0])
    return R0, R01, R02, Q0


print("== A. lem:fsdiv, local identity (50-digit arithmetic; lambda = 1/L)")
worst = 0.0
for seed in (1, 2, 3, 4, 5, 6):
    rows = []
    for lam in (mp.mpf(10) ** -2, mp.mpf(10) ** -3, mp.mpf(10) ** -4):
        R0, R01, R02, Q0 = local_data(lam, seed)
        rows.append((float(abs(R0) / lam ** 3), float(abs(R01) / lam ** 3), float(abs(R02) / lam ** 3), float(abs(Q0) / lam ** 2)))
    worst = max(worst, max(max(r[:3]) for r in rows))
    check(f"seed {seed}: |R_nn|, |R_n,n+1|, |R_n,n+2| = O(lambda^3) while Q_nn is order lambda^2", max(rows[-1][:3]) < 5 and rows[-1][3] > 1e-3,
          "|R|/lam^3 = " + ", ".join(f"{max(r[:3]):.3f}" for r in rows) + "; |Q_nn|/lam^2 = " + ", ".join(f"{r[3]:.3f}" for r in rows))

def taylor_R(seed, **kw):
    """Taylor coefficients (orders 0..3) of lambda -> R_nn at lambda = 0, 50-digit differentiation."""
    f = lambda lam: local_data(lam, seed, **kw)[0]
    return [mp.taylor(f, 0, 3)[k] for k in range(4)]


for seed in (11, 12, 13):
    cs = taylor_R(seed)
    check(f"Taylor coefficients of R_nn (seed {seed}): orders 0, 1, 2 vanish (< 1e-25), order 3 does not", all(abs(c) < 1e-25 for c in cs[:3]) and abs(cs[3]) > 1e-4,
          "coefficients lam^0..lam^3 = " + ", ".join(f"{float(c):+.3e}" for c in cs))
for seed in (11, 12):
    cn = taylor_R(seed, om_c_factor=mp.mpf("1.1"))
    check(f"negative regression (seed {seed}): the explicit term omega^2 cos(pi tau) with omega -> 1.1 omega leaves an order-2 defect", abs(cn[2]) > 1e-3 and abs(cn[0]) < 1e-25 and abs(cn[1]) < 1e-25,
          f"lam^2 coefficient = {float(cn[2]):+.3e}")
    cm = taylor_R(seed, mu_shift=mp.mpf("0.05"))
    check(f"negative regression (seed {seed}): weights w computed at a Fermi level shifted by 0.05 (the Fermi-surface relation w^-2 = 4 a a - B^2 broken by an order-one amount) leave an order-2 defect", abs(cm[2]) > 1e-3,
          f"lam^2 coefficient = {float(cm[2]):+.3e}")

# ----------------------------------------------------------------------------------------------------------------------------
# chains and finite matrices
# ----------------------------------------------------------------------------------------------------------------------------


def chain(L, kind):
    n = np.arange(1, L + 1)
    s = n / L
    nJ = None
    if kind == "S":        # smooth, symmetric ends
        a, b = 1 + 0.3 * np.sin(2 * np.pi * s) ** 2, 0.3 * np.cos(s)
    elif kind == "G":      # generic: nonzero slopes at both ends
        a, b = 1 + 0.2 * s + 0.1 * np.sin(3 * s), 0.4 * np.cos(2 * s) + 0.1 * s
    elif kind == "K":      # kink at s = 0.3 (one exceptional site)
        a, b = 1 + 0.3 * np.abs(s - 0.3), 0.3 * np.cos(s) + 0.2 * np.abs(s - 0.3)
        nJ = int(round(0.3 * L))
    elif kind in ("N2", "N15"):   # smooth chain S plus independent noise of size L^-2 (S_2 holds) or L^-3/2
        a, b = 1 + 0.3 * np.sin(2 * np.pi * s) ** 2, 0.3 * np.cos(s)
        rng = np.random.default_rng(3)
        eps = L ** -2.0 if kind == "N2" else L ** -1.5
        a, b = a + eps * rng.uniform(-1, 1, L), b + eps * rng.uniform(-1, 1, L)
    mu = 0.2
    return a[:-1], b, mu, L // 2, nJ


def setup(L, kind):
    a, b, mu, n0, nJ = chain(L, kind)
    N = len(b)
    Y = np.diag(b) + np.diag(a, 1) + np.diag(a, -1)
    E, V = np.linalg.eigh(Y)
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
    c = np.cos(np.pi * tau)
    ccut = 0.5 * (c[n0 - 1] + c[n0])
    g = c - ccut
    H = Y - muF * np.eye(N)
    T = g[:, None] * H + H * g[None, :]
    P = V[:, :kF] @ V[:, :kF].T
    nu = max(np.abs(np.diff(a, 2)).max(), np.abs(np.diff(b, 2)).max())
    return dict(a=a, b=b, N=N, n0=n0, nJ=nJ, E=E, V=V, kF=kF, muF=muF, th=th, c=c, g=g, ccut=ccut, H=H, T=T, P=P, om=np.pi / S, nu=nu)


def division(d):
    """B_1 and R of lem:fsdiv with the definitions of the paper (1-based sites n = 1..N)."""
    N, a, H, g, c, om, th = d["N"], d["a"], d["H"], d["g"], d["c"], d["om"], d["th"]
    Bd = np.diag(H).copy()                                   # B_n
    gext = np.concatenate([[1.0 - d["ccut"]], g, [-1.0 - d["ccut"]]])   # g_0 .. g_{N+1}
    p = gext[1:] - gext[:-1]                                  # p[n] = g_{n+1} - g_n, n = 0..N
    D2 = gext[2:] - 2 * gext[1:-1] + gext[:-2]                # D2[n] = Delta^2 g_n, n = 0..N-1
    kap = np.zeros(N + 1)
    gam = np.zeros(N + 1)
    r = np.zeros(N + 1)
    for n in range(1, N):
        kap[n] = 0.25 * (D2[n - 1] + D2[n])
        gam[n] = a[n - 1] * kap[n]
        dB = Bd[n] - Bd[n - 1]
        r[n] = -p[n] * dB - kap[n] * (Bd[n - 1] + Bd[n])
    bet = np.zeros(N + 1)
    for n in range(2, N):
        bet[n] = 0.25 * (r[n - 1] + r[n])
    bet[1] = 0.5 * r[1]
    bet[N] = 0.5 * r[N - 1]
    B1 = np.diag(bet[1:]) + np.diag(gam[1:N], 1) + np.diag(gam[1:N], -1)
    G = np.diag(g)
    ad1 = H @ G - G @ H
    Q = H @ ad1 - ad1 @ H - om ** 2 * np.diag(c)
    R = Q - (H @ B1 + B1 @ H)
    return Q, B1, R


def defect_mask(d, rad=8):
    N = d["N"]
    D = np.zeros(N, bool)
    D[:rad] = True
    D[N - rad:] = True
    if d["nJ"] is not None:
        D[max(0, d["nJ"] - 1 - rad): d["nJ"] + rad] = True
    return D


Ls = (100, 200, 400, 800, 1600)
data = {}
print("== B. ||[T,P]||: sharp rate")
comm = {}
for kind in ("S", "G", "K", "N2", "N15"):
    comm[kind] = []
    for L in Ls:
        data[(kind, L)] = d = setup(L, kind)
        comm[kind].append(np.linalg.norm(d["T"] @ d["P"] - d["P"] @ d["T"], 2))
    c = np.array(comm[kind])
    slope = np.polyfit(np.log(Ls[1:]), np.log(c[1:]), 1)[0]
    if kind != "N15":
        check(f"chain {kind}: ||[T,P]|| L^2 <= 0.5 for all L (bounded) and fitted exponent in [-2.3, -1.8]",
              np.all(c * np.array(Ls) ** 2 < 0.5) and -2.3 < slope < -1.8,
              "||[T,P]|| L^2 = " + ", ".join(f"{x * L ** 2:.3f}" for x, L in zip(c, Ls)) + f"; exponent {slope:.2f}")
    else:
        nus = np.array([data[(kind, L)]["nu"] for L in Ls])
        check("chain N15 (noise L^-3/2, violates (S_2) everywhere): ||[T,P]|| <= L^-2 + nu_* with C = 1 (prop:ttcomm, J empty)",
              np.all(c <= np.array(Ls, float) ** -2 + nus), "||[T,P]|| = " + ", ".join(f"{x:.1e}" for x in c) + "; nu_* = " + ", ".join(f"{x:.1e}" for x in nus))

print("== C. lem:fsdiv on the finite matrices")
for kind in ("S", "G", "K", "N2"):
    rb, rg, rl, rq = [], [], [], []
    for L in Ls:
        d = data[(kind, L)]
        Q, B1, R = division(d)
        D = defect_mask(d)
        N = d["N"]
        pair = D[:, None] | D[None, :]
        rb.append(np.linalg.norm(B1, 2) * L ** 2)
        rg.append(np.abs(R[~pair]).max() * L ** 3)
        rl.append(np.abs(R[pair]).max() * L ** 2)
        cth, th = np.cos(d["th"]), d["th"]
        qn = np.array([Q[n, n] + cth[n] * (Q[n - 1, n] + Q[n, n + 1]) + 2 * np.cos(2 * th[n]) * Q[n - 1, n + 1] for n in range(1, N - 1)])
        dif = np.abs(np.diag(R)[1:-1] - qn)[~D[1:-1]]
        rq.append(dif.max() * L ** 3)
        d["Q"], d["B1"], d["R"] = Q, B1, R
    check(f"chain {kind}: ||B_1|| L^2 <= 25; |R| L^3 <= 60 away from the ends/kink; |R| L^2 <= 5 on them; |R_nn - q_n| L^3 <= 60",
          max(rb) <= 25 and max(rg[1:]) <= 60 and max(rl) <= 5 and max(rq[1:]) <= 60,
          "||B_1||L^2 = " + ", ".join(f"{x:.1f}" for x in rb) + "; |R|L^3 (good) = " + ", ".join(f"{x:.2f}" for x in rg) + "; |R|L^2 (near ends/kink) = " + ", ".join(f"{x:.3f}" for x in rl))
    if kind in ("S", "G"):
        check(f"chain {kind}: |R|L^3 on the good sites does not grow (R is in fact smaller than the proof needs)", rg[-1] <= 1.05 * rg[1])

print("== D. cross-block identity, spacing facts, multiplier pieces")


def cross(d):
    V, E, kF, muF, om = d["V"], d["E"] - d["muF"], d["kF"], d["muF"], d["om"]
    y, x = E[kF:], -E[:kF]
    s = y[:, None] + x[None, :]
    mask = np.ones_like(s, bool)
    mask[0, kF - 1] = False                    # the adjacent pair (k_F + 1, k_F)
    return y, x, s, mask


for kind in ("S", "G", "K", "N2"):
    out = []
    for L in Ls:
        d = data[(kind, L)]
        V, kF, om = d["V"], d["kF"], d["om"]
        y, x, s, mask = cross(d)
        Gm = V.T @ np.diag(d["g"]) @ V
        Xact = (y[:, None] - x[None, :]) * Gm[kF:, :kF]
        Qe, B1e, Re = (V.T @ d[k] @ V for k in ("Q", "B1", "R"))
        den = np.where(mask, s ** 2 - om ** 2, 1.0)
        Mb = np.where(mask, (y[:, None] - x[None, :]) ** 2 / den, 0.0)
        Ma = np.where(mask, (y[:, None] - x[None, :]) / den, 0.0)
        recon = Mb * B1e[kF:, :kF] + Ma * Re[kF:, :kF]
        D = defect_mask(d)
        pair = D[:, None] | D[None, :]
        R2 = np.where(pair, d["R"], 0.0)
        R1 = d["R"] - R2
        Re1, Re2 = V.T @ R1 @ V, V.T @ R2 @ V
        out.append(dict(L=L,
                        err=np.linalg.norm(Xact - recon, 2) / np.linalg.norm(Xact, 2),
                        adj=s[0, kF - 1] / om - 1, nonadj=s[mask].min() / om, smin=s.min() * L,
                        X=np.linalg.norm(Xact, 2) * L ** 2,
                        Pb=np.linalg.norm(Mb * B1e[kF:, :kF], 2) * L ** 2,
                        Pr1=np.linalg.norm(Ma * Re1[kF:, :kF], 2) * L ** 2,
                        Pr2=np.linalg.norm(Ma * Re2[kF:, :kF], 2) * L ** 2))
    check(f"chain {kind}: X_lk = M_b B_lk + M_a R_lk to rounding on the cross block (relative error <= 1e-6)", max(o["err"] for o in out) < 1e-6,
          "errors = " + ", ".join(f"{o['err']:.0e}" for o in out))
    check(f"chain {kind}: E_(kF+1) - E_kF = omega (1 + O(1/L)); nonadjacent cross pairs have x + y >= 1.9 omega; (x + y) L >= 0.5",
          all(abs(o["adj"]) < 3.0 / o["L"] for o in out) and min(o["nonadj"] for o in out) >= 1.9 and min(o["smin"] for o in out) >= 0.5,
          "s_adj/omega - 1 = " + ", ".join(f"{o['adj']:+.1e}" for o in out) + "; min nonadj/omega = " + ", ".join(f"{o['nonadj']:.3f}" for o in out)
          + "; s_min L = " + ", ".join(f"{o['smin']:.2f}" for o in out))
    check(f"chain {kind}: L^2 ||M_b o B_1|| <= 1, L^2 ||M_a o R_1|| <= 1 (R_1 = R away from the ends/kink), L^2 ||M_a o R_2|| <= 1 (the local part: Hilbert-type bound)",
          max(o["Pb"] for o in out) <= 1 and max(o["Pr1"] for o in out) <= 1 and max(o["Pr2"] for o in out) <= 1,
          "pieces (B, R_1, R_2) at L=1600: " + f"{out[-1]['Pb']:.3f}, {out[-1]['Pr1']:.3f}, {out[-1]['Pr2']:.3f}; ||X|| L^2 = {out[-1]['X']:.3f}")

print("== E. lem:schur constants")
from scipy.integrate import quad
t = np.linspace(-60, 60, 600001)
dt = t[1] - t[0]
shat = 2 * np.where(np.abs(t) < 1e-12, 1 / np.pi, t / np.sinh(np.pi * np.where(np.abs(t) < 1e-12, 1.0, t)))   # (1/2 pi) 4 pi t / sinh(pi t)
mass = shat.sum() * dt
u = np.array([0.0, 0.7, 2.0, 5.0])
rec = 1 - np.array([(shat * np.cos(t * uu)).sum() * dt for uu in u])
check("tanh^2(u/2) = 1 - int s(t) cos(tu) dt with s >= 0, int s = 1 (Schur norm <= 2)", abs(mass - 1) < 1e-6 and np.max(np.abs(rec - np.tanh(u / 2) ** 2)) < 1e-6,
      f"mass = {mass:.8f}; max error {np.max(np.abs(rec - np.tanh(u / 2) ** 2)):.1e}")
i1 = quad(lambda tt: np.exp(-tt / 2) / np.e, 0, np.inf)[0]
i2 = quad(lambda tt: (1 / np.e if tt <= 2 else tt / 2 * np.exp(-tt / 2)), 0, 2)[0] + quad(lambda tt: tt / 2 * np.exp(-tt / 2), 2, np.inf)[0]
check("lem:schur (ii): int e^-1 e^{-t eta/2} dt = 2/(e eta) and int sup_{x >= eta/2} t x e^{-tx} dt = 6/(e eta) (eta = 1)", abs(i1 - 2 / np.e) < 1e-9 and abs(i2 - 6 / np.e) < 1e-9, f"{i1:.6f}, {i2:.6f}")
r = np.linspace(-200, 800, 2 ** 21 + 1)
dr = r[1] - r[0]


def smooth(z):
    z = np.clip(z, 1e-12, 1 - 1e-12)
    out = 1 / (1 + np.exp(np.clip(1 / z - 1 / (1 - z), -700, 700)))
    return out


z = (r - 1.25) / 0.25
chi = np.where(z <= 0, 0.0, np.where(z >= 1, 1.0, smooth(z)))
phi = chi / np.where(np.abs(r * r - 1) < 1e-12, 1.0, r * r - 1)
ft = np.abs(np.fft.fftshift(np.fft.fft(np.fft.ifftshift(phi)))) * dr / (2 * np.pi)
dtt = 2 * np.pi / (len(r) * dr)
l1 = ft.sum() * dtt
check("lem:schur (iii): the cut-off phi = chi(r)/(r^2-1), chi = 0 on r <= 5/4, 1 on r >= 3/2, has an integrable Fourier transform", np.isfinite(l1) and l1 < 5, f"||phi^||_L1 = {l1:.3f}")

print(f"runtime {time.time() - t_start:.1f} s")
print("ALL PASS" if ok else "SOME FAILED")
raise SystemExit(0 if ok else 1)
