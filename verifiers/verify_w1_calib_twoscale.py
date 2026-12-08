#!/usr/bin/env python3
"""Two-scale calibration (W1 paper): numerical evidence for Lemma lem:ttkc (rectangular form), Proposition prop:calcore
(near/far split of the second term of eq:fourterms) and Theorem thm:ttcal (b_* = (4/9) m_V, m_V = min(1/4, kappa_V)).  NOT a proof.

Chains (global class, (S_2), (F_g); helpers copied from verify_w1_cb_polywindow.py):
  A : a = 1 + 0.3 sin^2(2 pi s), b = 0.3 cos s, mu = 0.2, cut at N/2                    (smooth)
  B : a = 1 + 0.4 s + 0.2 sin 3s, b = 0.5 s^2 - 0.2 cos 2s, mu = 0.15, cut at 0.37 N   (kinked far end)
Scales at c_* = 1/18: N0 = ceil(1.5 L^(1/18)), N1 = floor(L^(7/18)), L = 200..1600 (so rho_1 = 1/2 - 2 c_* = 7/18).  At these L the
scales are 3 and 7..17, so only bounded ratios (not fitted exponents of the asymptotic regime) are checked; the exponent arithmetic
is exact (Fractions).

  [1] lem:ttkc: ||chi_{M0}(C - P_arc) chi_M|| L / ([(M0+1)(M+1)]^(1/2) (M + log L)) <= 0.5 on a grid M0 <= M, and at (N0, N1);
      the rectangle norm is below the square norm at M = N1 (gain ~ (N0/N1)^(1/2)).
  [2] prop:calcore, second term: pointwise |Psi^u_n - Psi^v_n| / |Psi^v_n| <= 3 (n+1)(n+1+M)/L, growing roughly like n^2;
      near part (m <= 2 N0) and far part (m > 2 N0) of chi_{N0} (P_arc - nu) chi_{N1}(u - v), against the bounds
      near <= C (1+M)^(3/2) sqrt(log L) a [(N0/N1)^2 eps + N0/L],  far <= C a (eps + N1/L) (N0/N1)^(1/2).
  [3] thm:ttcal: calibration error max |<u,Cu> - nu(2 pi x)| over |x| <= L^(1/18) is below L^(-1/9) and decreases with L.
  [4] exponent arithmetic: with rho_1 = 7/18 and c_* = 1/18 the four terms of thm:ttcal and the far-spectrum and phase constraints tie
      at 1/9 = (4/9)(1/4); the old (square K, rho_1 = 2/5 - 2 c_*) rates are 4/45 and a=(1/5-3/2 c_*).
  [5] negative regressions: the unsplit second-term bound C(eps + N1/L) does not decay in L at this schedule (eps is O(1)), while the
      split one does; the square-kernel route at N1 = L^(7/18) misses the target L^(-(m_V - 3 c_*/2)); the wrong angle is detected.
"""
import numpy as np
from fractions import Fraction as Fr

ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (" : " + info if info else ""), flush=True)


def chain(L, kind):
    n = np.arange(1, L + 1)
    s = n / L
    if kind == "A":
        a, b, mu, n0 = 1 + 0.3 * np.sin(2 * np.pi * s) ** 2, 0.3 * np.cos(s), 0.2, L // 2
    else:
        a, b, mu, n0 = 1 + 0.4 * s + 0.2 * np.sin(3 * s), 0.5 * s ** 2 - 0.2 * np.cos(2 * s), 0.15, int(0.37 * L)
    return a[:-1], b, mu, n0


def setup(L, kind):
    """C = Id(H<=0) and the corner-normalised block A-hat, both reversed to the corner coordinate j = n0-1-index."""
    a, b, mu, n0 = chain(L, kind)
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
    tau = np.cumsum(varpi)[:-1] / varpi.sum()
    g = np.cos(np.pi * tau)
    g = g - 0.5 * (g[n0 - 1] + g[n0])
    H = Y - muF * np.eye(N)
    T = g[:, None] * H + H * g[None, :]
    P = V[:, :kF] @ V[:, :kF].T
    A = T[:n0, :n0]
    Om = 2 * np.sin(th[n0 - 1]) * A[n0 - 1, n0 - 2]
    x, U = np.linalg.eigh((A / Om)[::-1, ::-1])
    return dict(C=P[:n0, :n0][::-1, ::-1], Ah=(A / Om)[::-1, ::-1], phi=th[n0 - 1], n0=n0, x=x, U=U, L=L)


def arc(phi, m1, m2, shift=0.0):
    """P_arc(j,j') for j < m1, j' < m2, eq:arc with angle phi."""
    D = np.arange(m1)[:, None] - np.arange(m2)[None, :]
    with np.errstate(all="ignore"):
        return np.where(D == 0, 1 - phi / np.pi, -np.sin(phi * D) / (np.pi * D))


def mp_solution(phi, x, v0, n):
    """Meixner--Pollaczek regular solution v_0..v_{n+1} with v_0 given: a_j v_{j+1} + a_{j-1} v_{j-1} + b_j v_j = x v_j."""
    j = np.arange(n + 2)
    a, b = (j + 1) / (2 * np.sin(phi)), -(j + 0.5) / np.tan(phi)
    v = np.zeros(n + 2)
    v[0] = v0
    v[1] = (x - b[0]) * v[0] / a[0]
    for k in range(1, n + 1):
        v[k + 1] = ((x - b[k]) * v[k] - a[k - 1] * v[k - 1]) / a[k]
    return v, a


def nu(e):
    return 1 / (1 + np.exp(e))


def scales(L):
    return int(np.ceil(1.5 * L ** (1 / 18))), int(np.floor(L ** (7 / 18)))


Ls = (200, 400, 800, 1600)
D = {k: {L: setup(L, k) for L in Ls} for k in "AB"}

print("== [1] lem:ttkc rectangular form")
worst, sq_gain = 0.0, []
for k in "AB":
    for L in Ls:
        d = D[k][L]
        Cc, phi = d["C"], d["phi"]
        for M in sorted({2, 4, 8, int(L ** 0.4), int(L ** 0.5), L // 20}):
            for M0 in sorted({1, 2, M // 4 or 1, M // 2 or 1, M}):
                R = np.linalg.norm((Cc - arc(phi, Cc.shape[0], Cc.shape[0]))[:M0 + 1, :M + 1], 2)
                worst = max(worst, R * L / (np.sqrt((M0 + 1) * (M + 1)) * (M + np.log(L))))
check("rectangle norm <= 0.1 [(M0+1)(M+1)]^(1/2)(M + log L)/L on the grid M0 <= M, chains A, B, L = 200..1600", worst <= 0.1,
      f"max ratio = {worst:.3f}")
rat = {}
for k in "AB":
    for L in Ls:
        d = D[k][L]
        Cc, phi = d["C"], d["phi"]
        n0_, n1_ = scales(L)
        E = Cc - arc(phi, Cc.shape[0], Cc.shape[0])
        rect, sq = np.linalg.norm(E[:n0_ + 1, :n1_ + 1], 2), np.linalg.norm(E[:n1_ + 1, :n1_ + 1], 2)
        rat[(k, L)] = (rect, sq, rect * L / (np.sqrt((n0_ + 1) * (n1_ + 1)) * (n1_ + np.log(L))))
check("at (N0, N1): rectangle norm <= square norm and ratio to the rectangle bound <= 0.1",
      all(v[0] <= v[1] * 1.0001 and v[2] <= 0.1 for v in rat.values()),
      "; ".join(f"{k}{L}: rect {v[0]:.1e} sq {v[1]:.1e} ratio {v[2]:.2f}" for (k, L), v in rat.items() if L in (200, 1600)))

print("== [2] prop:calcore: pointwise comparison and the near/far split of the second term")
eps_rel, near_r, far_r, un_r = [], [], [], []
slope_data = []
for k in "AB":
    for L in Ls:
        d = D[k][L]
        Cc, phi, x, U, Ah = d["C"], d["phi"], d["x"], d["U"], d["Ah"]
        N0, N1 = scales(L)
        X = L ** (1 / 18)
        for r in np.where(np.abs(x) <= X)[0]:
            u = U[:, r] * np.sign(U[0, r] if U[0, r] != 0 else 1.0)
            M = abs(x[r])
            v, aM = mp_solution(phi, x[r], u[0], N1 + 40)
            aA = np.array([Ah[j, j + 1] for j in range(N1 + 41)])
            # unit-flux vectors Psi_n = sqrt(a_n) (u_{n+1}, u_n)
            Pu = np.sqrt(aA)[:N1 + 40, None] * np.stack([u[1:N1 + 41], u[:N1 + 40]], 1)
            Pv = np.sqrt(aM)[:N1 + 40, None] * np.stack([v[1:N1 + 41], v[:N1 + 40]], 1)
            n1 = int(np.ceil(2 * M / np.tan(phi / 2))) + 3
            n = np.arange(N1 + 1)
            rel = np.linalg.norm(Pu - Pv, axis=1)[:N1 + 1] / np.linalg.norm(Pv, axis=1)[:N1 + 1]
            en = (n + 1) * (n + 1 + M) / L
            sel = n >= 1
            eps_rel.append(np.max(rel[sel] / en[sel]))
            if L == 1600 and k == "A" and r == np.argmin(np.abs(x)):
                slope_data = (n, rel)
            a_n1 = np.linalg.norm(Pu[n1])
            # second term: chi_{N0} (P_arc - nu) chi_{N1} (u - v), split at 2 N0
            dv = u[:N1 + 1] - v[:N1 + 1]
            Pm = arc(phi, N0 + 1, N1 + 1) - nu(2 * np.pi * x[r]) * np.eye(N0 + 1, N1 + 1)
            wn = Pm[:, :min(2 * N0 + 1, N1 + 1)] @ dv[:min(2 * N0 + 1, N1 + 1)]
            wf = Pm[:, 2 * N0 + 1:] @ dv[2 * N0 + 1:] if 2 * N0 + 1 <= N1 else np.zeros(1)
            eps = (1 + M) ** 4 * (N1 + 1) * (N1 + 1 + M) / L
            bn = (1 + M) ** 1.5 * np.sqrt(np.log(L)) * a_n1 * ((N0 / N1) ** 2 * eps + N0 / L)
            bf = a_n1 * (eps + N1 / L) * (N0 / N1) ** 0.5
            bun = (1 + M) ** 1.5 * np.sqrt(np.log(L)) * a_n1 * (eps + N1 / L)
            near_r.append(np.linalg.norm(wn) / bn)
            far_r.append(np.linalg.norm(wf) / bf)
            un_r.append((L, bun / a_n1, bn / a_n1, np.linalg.norm(wn + wf) / a_n1))
check("|Psi^u_n - Psi^v_n|/|Psi^v_n| <= 3 (n+1)(n+1+M)/L for 1 <= n <= N1, all |x| <= L^(1/18)", max(eps_rel) <= 3.0,
      f"max ratio = {max(eps_rel):.2f}")
n, rel = slope_data
sl = np.polyfit(np.log(n[2:]), np.log(rel[2:]), 1)[0]
check("the relative error grows like a power n^s with 1 <= s <= 3 (error is quadratic in n, not flat)", 1.0 <= sl <= 3.0,
      f"chain A, L=1600, x nearest 0: fitted s = {sl:.2f}, rel(N1)/rel(2) = {rel[-1] / rel[2]:.1f}")
check("near part <= 1.0 * its bound", max(near_r) <= 1.0, f"max ratio = {max(near_r):.3f}")
check("far part <= 1.0 * its bound", max(far_r) <= 1.0, f"max ratio = {max(far_r):.3f}")
Lv = np.array([t[0] for t in un_r])
def mean_at(col, L):
    return np.mean([t[col] for t in un_r if t[0] == L])
print(f"   (second term / a, mean over modes) L=200: {mean_at(3, 200):.2e}  L=1600: {mean_at(3, 1600):.2e};"
      f" split bound/a: {mean_at(2, 200):.2e} -> {mean_at(2, 1600):.2e}; unsplit bound/a: {mean_at(1, 200):.2e} -> {mean_at(1, 1600):.2e}")
check("measured second term decreases with L", mean_at(3, 1600) < mean_at(3, 200), f"{mean_at(3, 200):.2e} -> {mean_at(3, 1600):.2e}")

print("== [3] thm:ttcal: calibration error on |x| <= L^(1/18)")
cal = {}
for k in "AB":
    for L in Ls:
        d = D[k][L]
        sel = np.abs(d["x"]) <= L ** (1 / 18)
        U = d["U"][:, sel]
        lam = np.einsum("ir,ij,jr->r", U, d["C"], U)
        cal[(k, L)] = (np.max(np.abs(lam - nu(2 * np.pi * d["x"][sel]))), int(sel.sum()))
check("max |<u,Cu> - nu(2 pi x)| <= L^(-1/9) and decreases with L (both chains)",
      all(v[0] <= L ** (-1 / 9) for (k, L), v in cal.items()) and all(cal[(k, 1600)][0] < cal[(k, 200)][0] for k in "AB"),
      "; ".join(f"{k}{L}: {v[0]:.1e} ({v[1]} modes)" for (k, L), v in cal.items()))

print("== [4] exponent arithmetic (exact)")
cs, mV = Fr(1, 18), Fr(1, 4)
rho = Fr(1, 2) - 2 * cs
terms = dict(tail=Fr(3, 2) * cs - Fr(1, 4),
             kernel=Fr(3, 2) * cs + (cs / 2 + rho / 2 + rho - 1),
             split_near=Fr(3, 2) * cs + 6 * cs - 1,
             q=Fr(3, 2) * cs - mV)
rates = {k: -v for k, v in terms.items()}
a_cal = min(rates.values())
b_all = dict(cal=mV - Fr(5, 2) * cs, far=2 * cs, phase=Fr(1, 3) - 4 * cs)
check("rho_1 = 7/18; calibration terms have rates tail 1/6, kernel 11/36 = 1/4 + c_*, near 7/12: min rate = m_V - 3 c_*/2 = 1/6",
      rho == Fr(7, 18) and rates["tail"] == Fr(1, 6) and rates["kernel"] >= Fr(1, 6) and rates["split_near"] >= Fr(1, 6) and a_cal == Fr(1, 6)
      and mV - Fr(3, 2) * cs == Fr(1, 6), f"rates {dict((k, str(v)) for k, v in rates.items())}")
check("at c_* = 1/18: m_V - 5/2 c_* = 2 c_* = 1/3 - 4 c_* = 1/9 = (4/9) m_V", all(v == Fr(1, 9) for v in b_all.values()) and Fr(4, 9) * mV == Fr(1, 9),
      str({k: str(v) for k, v in b_all.items()}))
check("for every kappa_V <= 1/4 the three bounds at c_* = (2/9) kappa_V are >= (4/9) kappa_V (phase 1/3 - 4 c_* ties only at 1/4)",
      all(Fr(1, 3) - 4 * Fr(2, 9) * kv >= Fr(4, 9) * kv and kv - Fr(2, 9) * kv >= Fr(4, 9) * kv for kv in [Fr(i, 400) for i in range(1, 101)]),
      "kappa_V = 1/400..1/4")
check("c_* < 1/8 makes the near-split term 15 c_*/2 - 1 <= 3 c_*/2 - 1/4 (needed since c_* may be taken up to 1/12)",
      all(Fr(15, 2) * c - 1 <= Fr(3, 2) * c - Fr(1, 4) for c in [Fr(i, 120) for i in range(1, 11)]) and Fr(15, 2) * Fr(1, 8) - 1 == Fr(3, 2) * Fr(1, 8) - Fr(1, 4))

print("== [5] negative regressions")
unsplit = [(L, (1 + L ** (1 / 18)) ** 4 * (scales(L)[1] + 1) ** 2 / L + scales(L)[1] / L) for L in Ls]
split = [(L, (scales(L)[0] / scales(L)[1]) ** 2 * (1 + L ** (1 / 18)) ** 4 * (scales(L)[1] + 1) ** 2 / L + scales(L)[0] / L) for L in Ls]
sl_un = np.polyfit(np.log(Ls), np.log([t[1] for t in unsplit]), 1)[0]
sl_sp = np.polyfit(np.log(Ls), np.log([t[1] for t in split]), 1)[0]
check("unsplit bound C(eps + N1/L) does not decay (fitted exponent > -0.15); the split bound decays faster", sl_un > -0.15 and sl_sp < sl_un - 0.2,
      f"fitted exponents at M = L^(1/18): unsplit {sl_un:.2f}, split {sl_sp:.2f} (asymptotically 0 and 6 c_* - 1 = -2/3, eps = O(1))")
sqexp = Fr(3, 2) * cs + 2 * rho - 1       # old square kernel N1^2/L at rho = 7/18, times (1+M)^(3/2)
check("square-kernel route at rho_1 = 7/18 gives rate 1 - 2 rho_1 - 3 c_*/2 = 5/36 < 1/6 = m_V - 3 c_*/2: the rectangle is needed",
      -sqexp == Fr(5, 36) and -sqexp < mV - Fr(3, 2) * cs, f"square rate {-sqexp}, target {mV - Fr(3, 2) * cs}")
d = D["A"][1600]
Cc = d["C"]
N0, N1 = scales(1600)
good = np.linalg.norm((Cc - arc(d["phi"], *Cc.shape))[:N0 + 1, :N1 + 1], 2)
bad = np.linalg.norm((Cc - arc(d["phi"] + 3 * 1600 ** -0.5, *Cc.shape))[:N0 + 1, :N1 + 1], 2)
check("wrong angle phi + 3 L^(-1/2) is detected by the rectangle norm (factor >= 10)", bad >= 10 * good, f"{good:.1e} vs {bad:.1e}")

print("RESULT=" + ("PASS" if ok else "FAIL"))
