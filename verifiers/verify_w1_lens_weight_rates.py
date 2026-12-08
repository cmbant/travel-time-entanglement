#!/usr/bin/env python3
"""Checks for notes/separation_rates.tex (proof of paper thm:cgh(ii)): lem:sr-wriesz, lem:sr-tail(d) for complex z, and thm:cgh(ii) (rates for every admissible weight, lens-analytic ones included).

Claim classes. W1 and W2 are numerical evidence for proved statements (the constants of lem:sr-wriesz and the Toeplitz inverse of lem:sr-tail(d)); W3 checks to quadrature
accuracy the identities and elementary bounds used in the proof of thm:cgh(ii) (exact-symbolic facts evaluated numerically); W4 is numerical evidence only (a residual decays).
  W1  Weighted Riesz constant. For S a union of 1..6 random arcs and W = exp(pi beta H[1_S]) = prod_j |sin(pi(u-a_j)/2)/sin(pi(u-b_j)/2)|^beta, the norm of the Riesz projection P_+ on
      L^2(W^2), computed on the span of e_j, |j| <= N (a lower bound for the true norm), never exceeds 1/cos(pi beta); for one arc it approaches it as N grows.
  W2  Toeplitz inverse of lem:sr-tail(d). For complex z: (i) T(phi)^{-1} g = phi_+^{-1} P_+(phi_-^{-1} g) against the finite-section solve, phi = exp(lambda 1_S) = phi_- phi_+,
      phi_+ = exp(lambda sigma_+), sigma_+ = (1_S + i H[1_S])/2; (ii) |phi_+^{-1}| = e^{-alpha 1_S/2} W, |phi_-^{-1}| = e^{-alpha 1_S/2} W^{-1}; (iii) ||T(phi)^{-1}||_{2->2} = |z|/dist(z,[0,1])
      (T(phi) = 1 - A/z, A = P_+ 1_S P_+ self-adjoint with spectrum [0,1]) is <= max(1,e^{-alpha})/cos(pi beta), the constant of lem:sr-wriesz(i) and the factorisation; equality is attained.
  W3  Logit lens. On z = nu(2 pi (x +- i d0)): |beta(z)| = 1/2 - d0 exactly; |z(1-z)| <= e^{-2 pi|x|}; omega_z <= 5 e^{2 pi |x|}/sin(2 pi d0); |k_z(t)| <= 2 [t(1-t)]^w e^{2 pi w|x|}/sin(pi d0/2);
      and the Cauchy lens integral reproduces a weight analytic ONLY in a logit strip (poles at s = n +- i c for every integer n: not slit-analytic).
  W4  Residual R(h) = D(h) + 2<h>|Z|^2 of that weight on the Dirichlet chain (two separated intervals), L = 100 .. 1600: decays with L (fitted exponent < -0.2).
"""
import sys
import numpy as np
from scipy.integrate import quad

FAILS = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + ("  " + detail if detail else ""))
    if not ok:
        FAILS.append(name)


def conj_fn(u, arcs):
    """H[1_S] for S = union of arcs (a, b) of R/2Z: (1/pi) sum log|sin(pi(u-a)/2)/sin(pi(u-b)/2)|."""
    return sum(np.log(np.abs(np.sin(np.pi * (u - a) / 2) / np.sin(np.pi * (u - b) / 2))) for a, b in arcs) / np.pi


def gram_norm(arcs, beta, N=100, Mg=2 ** 19):
    """Norm of P_+ on span{e_j, |j|<=N} in L^2(W^2): sup |W P_+ f| / |W f|; a lower bound for the full norm."""
    u = -1 + (np.arange(Mg) + 0.5) * 2 / Mg
    w2 = np.exp(2 * np.pi * beta * conj_fn(u, arcs))
    c = np.fft.fft(w2) / Mg                                   # mean of w2 e^{-i pi k u_j} = c_k e^{-i pi k (-1 + 1/Mg)}
    k = np.arange(-2 * N, 2 * N + 1)
    ck = c[k % Mg] * np.exp(-1j * np.pi * k * (-1 + 1 / Mg))
    idx = np.arange(-N, N + 1)
    G = ck[(idx[:, None] - idx[None, :]) + 2 * N]
    G = (G + G.conj().T) / 2
    Lc = np.linalg.cholesky(G)
    Pm = np.diag((idx >= 0).astype(float))
    return np.linalg.norm(Lc.conj().T @ Pm @ np.linalg.inv(Lc.conj().T), 2)


def w1_riesz():
    rng = np.random.default_rng(7)
    worst = {}
    for beta in (0.1, 0.2, 0.3):
        bound = 1 / np.cos(np.pi * beta)
        for _ in range(25):
            m = int(rng.integers(1, 7))
            while True:
                pts = np.sort(rng.uniform(-1, 1, 2 * m))
                if np.all(np.diff(pts) > 0.02) and pts[0] + 2 - pts[-1] > 0.02:
                    break
            arcs = [(pts[2 * i], pts[2 * i + 1]) for i in range(m)]
            worst[beta] = max(worst.get(beta, 0), gram_norm(arcs, beta))
        one = [gram_norm([(-0.3, 0.4)], beta, N=n) for n in (12, 50, 200)]
        print(f"     beta={beta}: bound 1/cos={bound:.4f}; worst of 25 random multi-arc S: {worst[beta]:.4f}; one arc, N=12,50,200: " + " ".join(f"{v:.4f}" for v in one))
        check(f"W1 beta={beta}: Riesz norm on L^2(W^2) <= 1/cos(pi beta) (25 random S, 1..6 arcs; quadrature tolerance 1e-2)", worst[beta] <= bound * 1.01)
        check(f"W1 beta={beta}: one arc, norm increases with N and exceeds 0.85/cos(pi beta) at N=200", one[0] < one[1] < one[2] <= bound * 1.01 and one[2] > 0.85 * bound)


def w2_toeplitz():
    arcs = [(-0.5, 0.0), (0.3, 0.8)]
    M = 2 ** 14
    h = 2 / M
    u = -1 + (np.arange(M) + 0.5) * h
    one = np.zeros(M)
    for a, b in arcs:
        one[(u > a) & (u < b)] = 1
    Hs = conj_fn(u, arcs)
    k = np.fft.fftfreq(M, 1 / M)
    mask = (k >= 0) & (k < M / 2)
    Pp = lambda f: np.fft.ifft(mask * np.fft.fft(f))
    N = 400

    def onehat(j):
        if j == 0:
            return sum(b - a for a, b in arcs) / 2
        return sum((np.exp(-1j * np.pi * j * b) - np.exp(-1j * np.pi * j * a)) / (-1j * np.pi * j) / 2 for a, b in arcs)
    oh = {j: onehat(j) for j in range(-N, N)}
    for z in (1.5 + 0.3j, -0.4 + 0.2j, 0.5 + 0.5j):
        lam = np.log((z - 1) / z)
        al, be = lam.real, lam.imag / (2 * np.pi)
        sp, sm = 0.5 * (one + 1j * Hs), 0.5 * (one - 1j * Hs)
        php, phm = np.exp(lam * sp), np.exp(lam * sm)
        ph = {j: (1.0 if j == 0 else 0.0) + (np.exp(lam) - 1) * oh[j] for j in range(-N, N)}
        T = np.array([[ph[j - i] for i in range(N)] for j in range(N)])
        g = np.zeros(N, complex)
        g[0], g[1], g[3] = 1, 0.5, -0.3j
        x = np.linalg.solve(T, g)
        gf = sum(g[j] * np.exp(1j * np.pi * j * u) for j in range(4))
        Sg = Pp(gf / phm) / php
        cs = (np.fft.fft(Sg) / M * np.exp(-1j * np.pi * k * (-1 + h / 2)))[:12]
        err = np.linalg.norm(cs - x[:12]) / np.linalg.norm(x[:12])
        W = np.exp(np.pi * be * Hs)
        e1 = np.abs(np.abs(1 / php) - np.exp(-al * one / 2) * W).max()
        e2 = np.abs(np.abs(1 / phm) - np.exp(-al * one / 2) / W).max()
        check(f"W2 z={z}: beta={be:.3f}; phi_+^{{-1}}P_+ phi_-^{{-1}} g = T(phi)^{{-1}}g (rel err {err:.1e} < 1e-2); |phi_+^-1| = e^(-alpha 1_S/2)W, |phi_-^-1| = e^(-alpha 1_S/2)/W (err {max(e1, e2):.0e})",
              err < 1e-2 and max(e1, e2) < 1e-9)
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(200000):
        z = complex(rng.uniform(-3, 4), rng.uniform(-3, 3))
        if abs(z.imag) < 1e-9:
            continue
        lam = np.log((z - 1) / z)
        d = abs(z - min(max(z.real, 0), 1))
        worst = max(worst, (abs(z) / d) / (max(1, np.exp(-lam.real)) / np.cos(lam.imag / 2)))
    check("W2 ||T(phi)^{-1}|| = |z|/dist(z,[0,1]) <= max(1,e^{-alpha})/cos(pi beta) for 2e5 random z; max ratio (1 = equality attained)", 0.999999 <= worst <= 1 + 1e-9, f"{worst:.12f}")


c_cut = 0.2


def g_lens(s):
    """Logit-strip weight with poles at s = n +- i c_cut (n in Z): analytic only in |Im s| < c_cut, decay e^{-pi|Re s|}."""
    return np.sinh(2 * np.pi * c_cut) / (np.cosh(np.pi * s) * (np.cosh(2 * np.pi * c_cut) - np.cos(2 * np.pi * s)))


def h_lens(t):
    t = np.clip(np.asarray(t, float), 1e-300, 1 - 1e-16)
    return g_lens(np.log((1 - t) / t) / (2 * np.pi))


def w3_lens():
    nu = lambda e: 1 / (1 + np.exp(e))
    worst = dict(beta=0.0, zz=0.0, om=0.0, k=0.0)
    ts = np.r_[np.geomspace(1e-12, 0.5, 40), 1 - np.geomspace(1e-12, 0.5, 40)]
    for d0 in (0.05, 0.1, 0.2, 0.25):
        w = 1 / 4                                                  # exponent of the envelope; any w in (0, 1/2]
        for x in np.linspace(-3, 3, 121):                      # |x| <= 3: z - 1 is formed in double precision
            for sg in (1, -1):
                z = nu(2 * np.pi * (x + 1j * sg * d0))
                worst["beta"] = max(worst["beta"], abs(abs(np.angle((z - 1) / z)) / (2 * np.pi) - (0.5 - d0)))
                worst["zz"] = max(worst["zz"], abs(z * (1 - z)) * np.exp(2 * np.pi * abs(x)))
                dz = abs(z - min(max(z.real, 0), 1))
                worst["om"] = max(worst["om"], (1 + 1 / dz) * np.sin(2 * np.pi * d0) / (5 * np.exp(2 * np.pi * abs(x))))
                kz = ts * (1 - ts) / (z - ts)
                worst["k"] = max(worst["k"], np.max(np.abs(kz) / (2 * (ts * (1 - ts)) ** w * np.exp(2 * np.pi * w * abs(x)) / np.sin(np.pi * d0 / 2))))
    check("W3 |beta| = 1/2 - d0 on the lens contour nu(2 pi (x +- i d0)), d0 in {.05,.1,.2,.25}, max deviation", worst["beta"] < 1e-6, f"{worst['beta']:.1e}")
    check("W3 |z(1-z)| e^{2 pi|x|} <= 1 on the contour, max", worst["zz"] <= 1 + 1e-6, f"{worst['zz']:.4f}")
    check("W3 omega_z sin(2 pi d0) / (5 e^{2 pi|x|}) <= 1 on the contour, max", worst["om"] <= 1, f"{worst['om']:.4f}")
    check("W3 |k_z(t)| <= 2 [t(1-t)]^w e^{2 pi w |x|}/sin(pi d0/2), w=1/4, max ratio", worst["k"] <= 1, f"{worst['k']:.4f}")
    d0 = 0.15
    err = 0.0
    for t in (0.02, 0.3, 0.5, 0.83, 0.995):
        f = lambda x: 1j * (g_lens(x - 1j * d0) * t * (1 - t) / (nu(2 * np.pi * (x - 1j * d0)) - t) - g_lens(x + 1j * d0) * t * (1 - t) / (nu(2 * np.pi * (x + 1j * d0)) - t))
        val = quad(lambda x: f(x).real, -14, 14, limit=800)[0] + 1j * quad(lambda x: f(x).imag, -14, 14, limit=800)[0]
        err = max(err, abs(val - h_lens(t)))
    check("W3 Cauchy lens integral h(t) = i int [g(x-i d0) k_{z_-(x)}(t) - g(x+i d0) k_{z_+(x)}(t)] dx for the lens-only weight (c=0.2, d0=0.15), max error", err < 1e-8, f"{err:.1e}")


def w4_chain():
    mean = 2 * np.pi * quad(g_lens, -30, 30, limit=2000, points=[-1, 0, 1])[0]        # <h> = int h(nu(e)) de
    Ls = (100, 200, 400, 800, 1600)
    res = []
    for L in Ls:
        j = np.arange(1, L + 1)
        nocc = int(round(0.4 * L))
        V = np.sqrt(2 / (L + 1)) * np.sin(np.outer(j, np.arange(1, nocc + 1)) * np.pi / (L + 1))
        P = V @ V.T
        acc = []
        for sh in range(-3, 4):
            X = np.arange(int(0.15 * L) + sh, int(0.35 * L) + sh)
            Y = np.arange(int(0.6 * L) + sh, int(0.8 * L) + sh)
            ev = lambda S: np.clip(np.linalg.eigvalsh(P[np.ix_(S, S)]), 0, 1)
            exy, ex, ey = ev(np.r_[X, Y]), ev(X), ev(Y)
            Z2 = np.sum(P[np.ix_(X, Y)] ** 2)
            acc.append(h_lens(exy).sum() - h_lens(ex).sum() - h_lens(ey).sum() + 2 * mean * Z2)
        res.append(np.sqrt(np.mean(np.square(acc))))
    slope = np.polyfit(np.log(Ls), np.log(res), 1)[0]
    print(f"     <h> = {mean:.4f}; chain RMS residuals R(h) (7 shifts): " + " ".join(f"{v:.2e}" for v in res) + f"   fitted exponent {slope:.2f}")
    check("W4 chain, lens-only weight: residual R(h) decays with L (fitted exponent < -0.2, last < first)", slope < -0.2 and res[-1] < res[0], f"{slope:.2f}")


def main():
    w1_riesz()
    w2_toeplitz()
    w3_lens()
    w4_chain()
    print("ALL CHECKS PASSED" if not FAILS else "FAILED: " + "; ".join(FAILS))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
