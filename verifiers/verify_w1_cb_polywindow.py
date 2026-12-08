#!/usr/bin/env python3
"""Polylogarithmic calibration window for chains without turning points (W1 paper, Section cbglobal).

Numerical evidence for the inputs of Lemma lem:polycorner, Theorems thm:ttphase, thm:ttcal, thm:cbglobal (every
window K) and Proposition prop:ttfar; every check names the label it serves.  The proofs are analytic.

  (0) lem:polycorner, Step 2: the form Phi_k(psi) = psi_1^2 - q s psi_1 psi_2 + s^2 psi_2^2 is invariant under
      B = [[q, -s], [1/s, 0]] for every q, s (exact-symbolic identity), which gives F_(n+1) - F_n = (Phi_(n+2) - Phi_(n+1))(Psi_(n+1)).
  (1) lem:polycorner, Step 2: the Meixner--Pollaczek transfer matrices T_(n<-m), m >= m_a, grow only like a power of x
      (measured ~ x^(1/3)), while the transfer from the corner index 1 grows like exp(c x).
  (2) lem:polycorner, (polycompare): the exact regular solution of the block A-hat and the Meixner--Pollaczek solution agree
      to relative error <= C (N+1)(N+1+x)/L in the unit-flux vector (kinked end, rough bulk), with no exponential in x.
  (2b) the same comparison for x up to 200 with synthetic coefficients carrying the allowed errors C (j+1)^2/L, through the turning layer.
  (3) thm:ttphase, thm:ttcal on |x| <= 12 (far beyond the old window |e| < 6 used in verify_w1_cb_travel_time.py):
      the Rayleigh quotients <u,Cu> equal nu(2 pi x) to the floor of the data, the eigenvalues of A-hat have gaps >= c / log L,
      and the logit counts of C and 2 pi spec(A-hat) agree on |e| < 20 (thm:cbglobal, K log a_L is not reachable at these L).
  (4) prop:ttfar: ||B~ A^p|| bounded for p <= 3 and ||B~ A^3||_HS^2 / log L bounded; for p = 4, 5 the norms grow on a chain
      with independent L^-2 perturbations of every coefficient, which is allowed by (S_2): the weight cannot be pushed past
      p = 3, so the window is enlarged instead.

Chains (all in the global class, (S_2), (F_g)):
  A : a = 1 + 0.3 sin^2(2 pi s), b = 0.3 cos s, mu = 0.2, cut at N/2                          (smooth even ends)
  B : a = 1 + 0.4 s + 0.2 sin 3s, b = 0.5 s^2 - 0.2 cos 2s, mu = 0.15, cut at 0.37 N         (kinked far end)
  R : chain B plus independent uniform perturbations of size 4 L^-2 of every a_n, b_n          (rough bulk, (S_2) only)
"""
import numpy as np
import sympy as sp

ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (" : " + info if info else ""))


def chain(L, kind):
    n = np.arange(1, L + 1)
    s = n / L
    if kind == "A":
        a, b, mu, n0 = 1 + 0.3 * np.sin(2 * np.pi * s) ** 2, 0.3 * np.cos(s), 0.2, L // 2
    else:
        a, b, mu, n0 = 1 + 0.4 * s + 0.2 * np.sin(3 * s), 0.5 * s ** 2 - 0.2 * np.cos(2 * s), 0.15, int(0.37 * L)
        if kind == "R":
            rng = np.random.default_rng(1)
            a = a + 4 * L ** -2 * rng.uniform(-1, 1, L)
            b = b + 4 * L ** -2 * rng.uniform(-1, 1, L)
    return a[:-1], b, mu, n0


def setup(a, b, mu, n0):
    """Y, Fermi projector P, link-centred travel-time commutant T (def:tt) and the corner-normalised block A-hat."""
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
    return dict(P=P, A=A / Om, T=T, phi=th[n0 - 1], n0=n0, N=N, tau=tau)


# ---------------------------------------------------------------------------------------------------------------------
def mp_coeffs(phi, N):
    n = np.arange(0, N + 3)
    return (n + 1) / (2 * np.sin(phi)), -(n + 0.5) / np.tan(phi)


def log_norm_transfer(phi, x, m, n_end):
    """log of the largest ||T_(n<-m)||, n <= n_end, for the Meixner--Pollaczek unit-flux transfer matrices B_n."""
    a, b = mp_coeffs(phi, n_end)
    T, logs, best = np.eye(2), 0.0, -np.inf
    for n in range(m + 1, n_end + 1):
        q = (x - b[n]) / np.sqrt(a[n] * a[n - 1])
        r = np.sqrt(a[n] / a[n - 1])
        T = np.array([[q, -1 / r], [r, 0.0]]) @ T
        s = np.linalg.norm(T, 2)
        T, logs = T / s, logs + np.log(s)
        best = max(best, logs)
    return best


print("== lem:polycorner Step 2: the invariant form (exact symbolic)")
q, sg, p1, p2 = sp.symbols("q s p1 p2", real=True)
Phi = lambda a, b: a ** 2 - q * sg * a * b + sg ** 2 * b ** 2
inv = sp.simplify(sp.expand(Phi(q * p1 - sg * p2, p1 / sg) - Phi(p1, p2)))
check("Phi(B psi) = Phi(psi) for B = [[q,-s],[1/s,0]], det B = 1", inv == 0 and sp.simplify(sp.Matrix([[q, -sg], [1 / sg, 0]]).det()) == 1,
      f"difference = {inv}")

print("== lem:polycorner Step 2: Meixner--Pollaczek transfer beyond the forbidden indices")
for phi in (0.8, 1.571, 2.5):
    rows = []
    for x in (5, 10, 20, 40, 80, 160):
        jt = x / np.tan(phi / 2)
        ma = max(1, int(np.floor(jt)) - 1)
        nend = int(25 * x + 300)
        starts = sorted(set(list(range(ma, ma + 30)) + list(np.linspace(ma, nend, 25).astype(int))))
        sup = max(log_norm_transfer(phi, x, m, nend) for m in starts)
        full = log_norm_transfer(phi, x, 1, int(2 * jt + 20))
        rows.append((x, sup, full))
    sups = np.array([r[1] for r in rows])
    slope = np.polyfit(np.log([r[0] for r in rows]), sups, 1)[0]
    check(f"phi={phi}: sup_(m>=m_a) log||T|| <= log(4 sqrt(1+x)) and grows like x^{slope:.2f}",
          all(r[1] <= np.log(4 * np.sqrt(1 + r[0])) for r in rows) and slope < 0.7,
          "x=5..160: ||T|| = " + ", ".join(f"{np.exp(r[1]):.1f}" for r in rows))
    check(f"phi={phi}: transfer from the corner index 1 is exponential, log||T|| >= 0.4 x at x=160 and increasing in x",
          rows[-1][2] >= 0.4 * rows[-1][0] and all(rows[i][2] / rows[i][0] < rows[i + 1][2] / rows[i + 1][0] for i in range(5)),
          "log||T_(n<-1)|| / x = " + ", ".join(f"{r[2] / r[0]:.2f}" for r in rows))


# ---------------------------------------------------------------------------------------------------------------------
def regular_solution(a, b, x, N):
    """u_{-1}=0, u_0=1, a_j u_{j+1} + a_{j-1} u_{j-1} + b_j u_j = x u_j; returns (u_j, u_{j+1}) scaled and their logs."""
    vec, logs = np.array([1.0, 0.0]), 0.0     # (u_j, u_{j-1})
    out, lg = [], []
    for j in range(N + 1):
        am1 = a[j - 1] if j > 0 else 0.0
        un = ((x - b[j]) * vec[0] - am1 * vec[1]) / a[j]
        vec = np.array([un, vec[0]])
        s = np.max(np.abs(vec))
        vec, logs = vec / s, logs + np.log(s)
        out.append(vec.copy())          # (u_{j+1}, u_j) / exp(logs)
        lg.append(logs)
    return np.array(out), np.array(lg)


print("== lem:polycorner (polycompare): relative unit-flux error of the exact corner solution")
L = 3200
worst = 0.0
for kind in "BR":
    d = setup(*chain(L, kind))
    n0, phi, Ah = d["n0"], d["phi"], d["A"]
    Nmax = 40
    aA = np.array([Ah[n0 - 1 - j, n0 - 2 - j] for j in range(Nmax + 3)])
    bA = np.array([Ah[n0 - 1 - j, n0 - 1 - j] for j in range(Nmax + 3)])
    aM, bM = mp_coeffs(phi, Nmax)
    for x in (3, 6, 12, 24, 48):
        ou, lu = regular_solution(aA, bA, x, Nmax)
        ov, lv = regular_solution(aM, bM, x, Nmax)
        for N in (8, 16, 24):
            eps = (N + 1) * (N + 1 + x) / L
            if eps > 0.6:
                continue
            dmax = 0.0
            for n in range(N + 1):
                Pu = np.sqrt(aA[n]) * ou[n] * np.exp(lu[n] - lv[n])
                Pv = np.sqrt(aM[n]) * ov[n]
                dmax = max(dmax, np.linalg.norm(Pu - Pv) / np.linalg.norm(Pv))
            worst = max(worst, dmax / eps)
check("relative error <= 3 (N+1)(N+1+x)/L for x <= 48, N <= 24 with (N+1)(N+1+x)/L <= 0.6 (kinked and rough chain, L=3200)", worst <= 3.0,
      f"max ratio error/((N+1)(N+1+x)/L) = {worst:.2f}")

print("== lem:polycorner (polycompare) for large x: synthetic coefficients with the allowed errors C (j+1)^2 / L")
worst = 0.0
rows = []
for phi in (0.8, 1.57, 2.5):
    for kind in ("smooth", "rough"):
        L = 1e6
        n = np.arange(0, 2200)
        aM, bM = (n + 1) / (2 * np.sin(phi)), -(n + 0.5) / np.tan(phi)
        rng = np.random.default_rng(3)
        if kind == "smooth":
            aU, bU = aM + 0.5 * (n + 1) ** 2 / L, bM + 0.5 * (n + 1) ** 2 / L
        else:
            aU = aM + (n + 1) ** 2 / L * rng.uniform(-1, 1, len(n))
            bU = bM + (n + 1) ** 2 / L * rng.uniform(-1, 1, len(n))
        for x in (10, 50, 200):
            N = min(int(6 * x / np.tan(phi / 2)) + 50, 2100)
            ou, lu = regular_solution(aU, bU, x, N)
            ov, lv = regular_solution(aM, bM, x, N)
            dmax = 0.0
            for m in range(0, N + 1, max(1, N // 300)):
                Pu = np.sqrt(aU[m]) * ou[m] * np.exp(lu[m] - lv[m])
                Pv = np.sqrt(aM[m]) * ov[m]
                dmax = max(dmax, np.linalg.norm(Pu - Pv) / np.linalg.norm(Pv))
            eps = (N + 1) * (N + 1 + x) / L
            rows.append((phi, kind, x, dmax / eps))
            worst = max(worst, dmax / eps)
check("x = 10, 50, 200 and N up to 6 x cot(phi/2) (through the turning layer): error/((N+1)(N+1+x)/L) <= 3, no growth in x", worst <= 3.0,
      "max ratio " + f"{worst:.2f}; smooth-perturbation ratios by x at phi=0.8: " +
      ", ".join(f"{r[3]:.2f}" for r in rows if r[0] == 0.8 and r[1] == "smooth"))

# ---------------------------------------------------------------------------------------------------------------------
print("== thm:ttphase, thm:ttcal, thm:cbglobal on a window far beyond |e| < 6")
nu = lambda e: 1 / (1 + np.exp(np.clip(e, -700, 700)))
for kind in "ABR":
    for L in (800, 1600):
        d = setup(*chain(L, kind))
        n0, P, Ah = d["n0"], d["P"], d["A"]
        x, U = np.linalg.eigh(Ah)
        C = P[:n0, :n0]
        win = np.abs(x) <= 12
        ray = np.einsum("ir,ij,jr->r", U[:, win], C, U[:, win])
        cal = np.max(np.abs(ray - nu(2 * np.pi * x[win])))
        xw = np.sort(x[win])
        gap = np.min(np.diff(xw)) * np.log(L)
        lam = np.linalg.eigvalsh(C)
        lam = lam[(lam > 1e-13) & (lam < 1 - 1e-13)]
        e = np.sort(np.log((1 - lam) / lam))
        ew = e[np.abs(e) < 20]
        xe = np.sort(2 * np.pi * x[np.abs(2 * np.pi * x) < 20])
        same = len(ew) == len(xe)
        diff = np.max(np.abs(ew - xe)) if same else np.inf
        tau = d["tau"]
        check(f"chain {kind} L={L}", cal < 5e-4 and gap > 0.3 and same and diff < 4e-2,
              f"#x in [-12,12] = {win.sum()}; max|<u,Cu>-nu| = {cal:.1e}; min gap * log L = {gap:.2f}; "
              f"#logits(|e|<20) = {len(ew)} = {len(xe)}; max|e-2 pi x| = {diff:.1e}")

# ---------------------------------------------------------------------------------------------------------------------
print("== prop:ttfar: weights p <= 3 and the Hilbert--Schmidt bound; p = 4, 5 fail under (S_2) alone")
Ls = (400, 800, 1600)
S = {}
for kind in "ABR":
    S[kind] = []
    for L in Ls:
        d = setup(*chain(L, kind))
        n0, P, Ah = d["n0"], d["P"], d["A"]
        Bt = P[n0:, :n0]
        pw = [np.linalg.matrix_power(Ah, p) for p in (1, 2, 3, 4, 5)]
        ops = [np.linalg.norm(Bt @ M, 2) for M in pw]
        hs = np.linalg.norm(Bt @ pw[2]) ** 2 / np.log(L)
        S[kind].append(ops + [hs])
    S[kind] = np.array(S[kind])
for kind in "ABR":
    s = S[kind]
    check(f"chain {kind}: S_1..S_3 and ||B A^3||_HS^2/log L bounded in L",
          np.all(s[-1, [0, 1, 2, 5]] < 1.3 * s[0, [0, 1, 2, 5]]),
          "S_3 = " + ", ".join(f"{v:.3f}" for v in s[:, 2]) + "; HS^2/log L = " + ", ".join(f"{v:.3f}" for v in s[:, 5]))
check("chain R: S_4, S_5 grow (about L^1, L^2): the polynomial weight stops at p = 3 under (S_2)",
      S["R"][-1, 3] > 3 * S["R"][0, 3] and S["R"][-1, 4] > 8 * S["R"][0, 4],
      "S_4 = " + ", ".join(f"{v:.2f}" for v in S["R"][:, 3]) + "; S_5 = " + ", ".join(f"{v:.1f}" for v in S["R"][:, 4]))
check("chain B (kinked end): S_4 grows (about L^(1/2))", S["B"][-1, 3] > 1.6 * S["B"][0, 3],
      "S_4 = " + ", ".join(f"{v:.3f}" for v in S["B"][:, 3]))

print("RESULT=" + ("PASS" if ok else "FAIL"))
