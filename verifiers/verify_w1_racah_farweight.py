#!/usr/bin/env python3
"""Heun-weighted transition bound and the Racah far spectrum (W1 paper: prop:heunweight, thm:vt, thm:variance, thm:FM).

prop:heunweight is an exact finite statement; its proof (app:variance) is analytic.  This script checks, in floating point,
the identities and inequalities that proof uses, on the folded Racah chain of notes/racah_chain.tex (sites q = 0,2,..,L,
X = diag(q^2), Y Jacobi with Y_qq = (L(L+1)-q^2)/2, links y_o(q), first link sqrt2 y_o(0)), P = 1(Y <= R^2), W = 1(X <= Q^2),
mu_Q = Q^2+2Q+2, mu_R = R^2+2R+2, H = {X - mu_Q, Y - mu_R}, Btilde = (1-W) P W, A = Btilde, V = ||A||_HS^2 = Tr C(1-C).

  (1) [H,P] = [H,W] = 0 (recalled from P1), and the exact kernel identity of the proof:
        (1-W) P H W = rho o (1-W)[X,Y] P W + (2R+2) t_R (1+rho) o (1-W) S W,
      rho(q',q) = (q'^2 + q^2 - 2 mu_Q)/(q'^2 - q^2) in (-1,1), S = psi_{R+2} psi_R^T + psi_R psi_{R+2}^T, t_R = <psi_{R+2}, X psi_R>;
      negative regression: without the rank-two term the identity fails at relative size O(1).
  (2) the constants: kappa = max_link |(x_{n+1}-x_n) Y_{n,n+1}| <= (L+1)^3/2 and |t_R|(2R+2) <= (L+1)^3/4; and
        Tr[H^2 C(1-C)] = ||(1-W) P H W||_HS^2 <= (L+1)^6 (sqrt V + 1)^2      for EVERY even cut of L = 24, 40, 64;
      the general form (kappa(2 sqrt V + 1) + 2|t| delta)^2 is checked as well.
  (3) thm:vt: with Omega of eq:Xi and xi_j the eigenvalues of Xi = H/Omega on Ran W,
        sum_{|xi_j|>X} lambda_j(1-lambda_j) <= X^-2 (L+1)^6 Omega^-2 (sqrt V + 1)^2   (X = 1, 2, 4, L^(1/100)),
      on (alpha,beta) = (0.4,0.5), (0.3,0.6), (0.7,0.2), L = 200..1600.  INFO lines (numerical evidence, not used, no pass/fail):
      the second moment sum_j xi_j^2 lambda_j(1-lambda_j) grows roughly like log(LF)/(6 pi^2), so the O(log L) bound has the right order.
  (4) thm:FM via prop:FMjacobi on the dual chain: in the basis psi_r, X is the Jacobi matrix E Y E (E a diagonal sign), and the
      cross-ratio of its two Fermi intervals is <= (Q+5)/4.
  (5) Racah chain as a smooth critical cut (thm:lwsmooth(i)): Y/L^2 near the cut satisfies (S), (F) of def:smoothcut, and the levels of Y/L^2 stay at distance
      >= c/L from mu (so (N) holds); constants printed.
"""
import os as _os_pin
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os_pin.environ[_v] = "1"  # BLAS thread count changes rounding-level output
def _fl(x, floor=1e-12):
    """Rounding-level residuals print as a bound, not as noise."""
    return f"<{floor:.0e}" if abs(x) < floor else f"{x:.1e}"
import numpy as np

ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (" : " + info if info else ""))


def racah(L):
    qs = np.arange(0, L + 1, 2).astype(float)
    b = 0.5 * (L * (L + 1) - qs ** 2)
    a = 0.25 * np.sqrt((L - qs[:-1]) * (L - qs[:-1] - 1) * (L + qs[:-1] + 1) * (L + qs[:-1] + 2))
    a[0] *= np.sqrt(2.0)
    Y = np.diag(b) + np.diag(a, 1) + np.diag(a, -1)
    E, U = np.linalg.eigh(Y)                    # eigenvalues r^2, r = 0,2,..,L, in increasing order
    return qs, a, Y, E, U


def data(L, Q, R, qs, Y, U):
    n = len(qs)
    k, nW = R // 2 + 1, Q // 2 + 1
    P = U[:, :k] @ U[:, :k].T
    X = np.diag(qs ** 2)
    muQ, muR = Q * Q + 2 * Q + 2, R * R + 2 * R + 2
    g, Yp = X - muQ * np.eye(n), Y - muR * np.eye(n)
    H = g @ Yp + Yp @ g
    return P, X, H, muQ, muR, k, nW


def cut_quantities(L, Q, R, qs, a, Y, U):
    P, X, H, muQ, muR, k, nW = data(L, Q, R, qs, Y, U)
    C = P[:nW, :nW]
    V = max(np.trace(C - C @ C), 0.0)
    BH = (P @ H)[nW:, :nW]                      # (1-W) P H W
    return P, X, H, muQ, muR, k, nW, C, V, BH


def identity_parts(L, Q, R, qs, Y, U, P, X, muQ, k, nW):
    out, inn = qs[nW:] ** 2 - muQ, muQ - qs[:nW] ** 2
    rho = (out[:, None] - inn[None, :]) / (out[:, None] + inn[None, :])
    M = ((X @ Y - Y @ X) @ P)[nW:, :nW]
    pR, pR2 = U[:, k - 1], U[:, k]
    tR = pR2 @ X @ pR
    S = (np.outer(pR2, pR) + np.outer(pR, pR2))[nW:, :nW]
    return rho, M, tR, S


print("== (1) prop:heunweight proof: exact commutation and the kernel identity")
for L, al, be in ((40, 0.4, 0.5), (200, 0.4, 0.5), (200, 0.7, 0.2), (800, 0.3, 0.6), (1600, 0.4, 0.5)):
    Q, R = 2 * int(round(al * L / 2)), 2 * int(round(be * L / 2))
    qs, a, Y, E, U = racah(L)
    P, X, H, muQ, muR, k, nW, C, V, BH = cut_quantities(L, Q, R, qs, a, Y, U)
    W = np.diag((qs <= Q).astype(float))
    cP = np.abs(H @ P - P @ H).max() / np.abs(H).max()
    cW = np.abs(H @ W - W @ H).max() / np.abs(H).max()
    rho, M, tR, S = identity_parts(L, Q, R, qs, Y, U, P, X, muQ, k, nW)
    rhs = rho * M + (2 * R + 2) * tR * (1 + rho) * S
    err = np.abs(BH - rhs).max() / np.abs(BH).max()
    err0 = np.abs(BH - rho * M).max() / np.abs(BH).max()
    check(f"L={L} (Q,R)=({Q},{R}): [H,P]=[H,W]=0 and identity", max(cP, cW) < 1e-13 and err < 1e-10 and np.abs(rho).max() < 1,
          f"[H,P] {_fl(cP)}, [H,W] {_fl(cW)}, identity {_fl(err, 1e-11)}, max|rho| {np.abs(rho).max():.4f}")
    check(f"L={L}: negative regression, identity without the rank-two term fails", err0 > 1e-2, f"residual {err0:.3f}")

print("== (2) Tr[H^2 C(1-C)] <= (L+1)^6 (sqrt V + 1)^2 on every even cut")
for L in (24, 40, 64):
    qs, a, Y, E, U = racah(L)
    links = np.abs(np.diff(qs ** 2) * a)
    kappa = links.max()
    worst, worst_gen, worst_tr, ncut = 0.0, 0.0, 0.0, 0
    for Q in range(0, L, 2):
        for R in range(0, L, 2):
            P, X, H, muQ, muR, k, nW, C, V, BH = cut_quantities(L, Q, R, qs, a, Y, U)
            Hw = H[:nW, :nW]
            lhs_tr = np.trace(Hw @ (C - C @ C) @ Hw)
            lhs = (BH ** 2).sum()
            tR = abs(U[:, k] @ X @ U[:, k - 1])
            gen = (kappa * (2 * np.sqrt(V) + 1) + 2 * tR * (2 * R + 2)) ** 2
            worst = max(worst, lhs / ((L + 1) ** 6 * (np.sqrt(V) + 1) ** 2))
            worst_gen = max(worst_gen, lhs / gen)
            worst_tr = max(worst_tr, abs(lhs - lhs_tr) / (L + 1) ** 6)
            ncut += 1
    tmax = max(abs(U[:, R // 2 + 1] @ np.diag(qs ** 2) @ U[:, R // 2]) * (2 * R + 2) for R in range(0, L, 2)) / (L + 1) ** 3
    check(f"L={L}: kappa <= (L+1)^3/2, |t_R|(2R+2) <= (L+1)^3/4", kappa / (L + 1) ** 3 <= 0.5 and tmax <= 0.25,
          f"kappa/(L+1)^3 = {kappa / (L + 1) ** 3:.4f}, max |t_R|(2R+2)/(L+1)^3 = {tmax:.4f}")
    check(f"L={L}: {ncut} cuts, ||(1-W)PHW||_HS^2 = Tr[H^2 C(1-C)] and the two bounds", worst <= 1 and worst_gen <= 1 and worst_tr < 1e-9,
          f"max ratio to (L+1)^6(sqrtV+1)^2: {worst:.4f}; to general form: {worst_gen:.4f}; trace identity {_fl(worst_tr)}")

print("== (3) thm:vt: far weight sum_{|xi|>X} lambda(1-lambda) <= X^-2 (L+1)^6 Omega^-2 (sqrt V+1)^2")
logs = {}
for al, be in ((0.4, 0.5), (0.3, 0.6), (0.7, 0.2)):
    for L in (200, 400, 800, 1600):
        Q, R = 2 * int(round(al * L / 2)), 2 * int(round(be * L / 2))
        qs, a, Y, E, U = racah(L)
        P, X, H, muQ, muR, k, nW, C, V, BH = cut_quantities(L, Q, R, qs, a, Y, U)
        Om = 4 * np.sqrt(muQ * muR * (L * (L + 1) - muQ - muR))
        xi, u = np.linalg.eigh(H[:nW, :nW] / Om)
        lam = np.clip(np.einsum('ij,ij->j', u, C @ u), 0, 1)
        d = lam * (1 - lam)
        bnd = (L + 1) ** 6 / Om ** 2 * (np.sqrt(V) + 1) ** 2
        rows, good = [], True
        for Xc in (1.0, 2.0, 4.0, L ** 0.01):
            tail = d[np.abs(xi) > Xc].sum()
            good &= tail <= bnd / Xc ** 2
            rows.append(f"X={Xc:.2f}: {tail:.2e}")
        good &= np.all(xi ** 2 * d <= bnd + 1e-12)
        m2 = (xi ** 2 * d).sum()
        Fs = 4 * (Q / L) * (R / L) * (1 - (Q / L) ** 2 - (R / L) ** 2) ** 1.5 / ((1 - (Q / L) ** 2) * (1 - (R / L) ** 2))
        logs.setdefault((al, be), []).append((np.log(L * Fs), m2))
        check(f"({al},{be}) L={L}: tail bound (bound/X^2 with bound={bnd:.1f})", good, ", ".join(rows) + f"; sum xi^2 d = {m2:.4f}")
for key, vals in logs.items():
    x, y = np.array(vals).T
    slope = np.polyfit(x, y, 1)[0]
    print(f"INFO {key}: [numerical evidence only] fitted slope of sum xi^2 lambda(1-lambda) against log(LF): {slope:.4f}"
          f" (lattice-sum prediction 1/(6 pi^2) = {1 / (6 * np.pi ** 2):.4f}; four L values, offset fluctuations not removed)")

print("== (4) thm:FM via prop:FMjacobi on the dual chain")
for L in (24, 40, 200):
    qs, a, Y, E, U = racah(L)
    Xd = U.T @ np.diag(qs ** 2) @ U              # X in the basis psi_r
    off = np.abs(np.triu(Xd, 2)).max() / np.abs(Xd).max()
    gap = np.abs(np.abs(Xd) - np.abs(Y)).max() / np.abs(Y).max()
    worst = max(((Q + 2) ** 2 * (L ** 2 - Q ** 2) / ((4 * Q + 4) * L ** 2)) / ((Q + 5) / 4) for Q in range(0, L, 2))
    check(f"L={L}: X in psi basis is tridiagonal with |entries| = |Y|; cross-ratio <= (Q+5)/4", off < 1e-12 and gap < 1e-11 and worst <= 1,
          f"beyond-tridiagonal {off:.1e}, ||X_psi|-|Y|| {gap:.1e}, max gamma/((Q+5)/4) {worst:.3f}")

print("== (5) Racah chain as a smooth critical cut (thm:lwsmooth(i)): (S), (F), (N) for Y/L^2 near the cut")
for al, be in ((0.4, 0.5), (0.3, 0.6), (0.7, 0.2)):
    rows = []
    for L in (400, 1600, 6400):
        Q, R = 2 * int(round(al * L / 2)), 2 * int(round(be * L / 2))
        qs = np.arange(0, L + 1, 2).astype(float)
        kap = 0.25 * min(al, 1 - al)
        sel = np.abs(qs - Q) <= 2 * kap * L
        q = qs[sel][:-1]
        aa = 0.25 * np.sqrt((L - q) * (L - q - 1) * (L + q + 1) * (L + q + 2)) / L ** 2
        bb = 0.5 * (L * (L + 1) - q ** 2) / L ** 2
        dS = L * max(np.abs(np.diff(aa)).max(), np.abs(np.diff(bb)).max())
        n0 = int(np.where(q == Q)[0][0])
        Fm = 1 - abs((R * R + 2 * R + 2) / L ** 2 - bb[n0]) / (2 * aa[n0])
        r = np.arange(0, L + 1, 2)
        nN = L * np.abs(r ** 2 - (R * R + 2 * R + 2)).min() / L ** 2
        rows.append((aa.min(), dS, Fm, nN))
    good = all(x[0] > 0.05 and x[1] < 2 and x[2] > 0.05 and x[3] > 0.3 for x in rows)
    check(f"({al},{be}): min a_n, L*max|Delta|, (F) margin eta_0, L*dist(mu, spec)", good,
          "; ".join(f"{x[0]:.3f},{x[1]:.2f},{x[2]:.3f},{x[3]}" for x in rows) + " at L=400,1600,6400")

print("ALL PASS" if ok else "SOME CHECK FAILED")
raise SystemExit(0 if ok else 1)
