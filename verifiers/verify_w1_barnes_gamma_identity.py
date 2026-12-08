#!/usr/bin/env python3
"""W1 Theorem BG (paper a research note, thm:BG): the Barnes/Gamma identity.

Checks, at 32 working digits (400 guard digits for the cancelling t-kernel), every closed form used in the analytic proof:
  (1) Re g_theta(f(xi)) = (1/2) log[(cosh(pi xi)+cos theta)/(cosh(pi xi)+1)]
      and the oddness of Im g_theta(f(xi))   [exact algebra, checked pointwise];
  (2) the Fourier transform
      int cos(s xi)/(cosh(pi xi)+cos theta) dxi = 2 sinh(theta s/pi)/(sin theta sinh s);
  (3) the derivative formula
      dB/db = 2[-gamma b + int_0^inf (b/(e^t-1) - sinh(bt) e^t/(e^t-1)^2) dt]
            = b[psi(1+b)+psi(1-b)-2]  = d/db log[G(1+b)G(1-b)];
  (4) the Weierstrass-product form of log[G(1+b)G(1-b)];
  (5) the identity BG itself, by direct quadrature, at several theta;
  (6) the integer-index entropy identification
      E_n = (1-n)^{-1} sum_{m in J_n} log[G(1+m/n)G(1-m/n)], n = 2, 3, 4.
These are high-precision numerical checks of identities proved analytically in
the paper; they are not the proof.
"""
# log: verify_w1_barnes_gamma_identity.txt
import mpmath as mp

mp.mp.dps = 32
TOL = mp.mpf('1e-25')


# The xi-integrands decay like exp(-pi|xi|) times a logarithm, so truncation
# at |xi| = 40 costs below 1e-50; t-integrands are written in e^{-t} form.
XS = [-40, -10, -3, 0, 3, 10, 40]


def f(x):
    return 1 / (1 + mp.exp(-mp.pi * x))


def g(theta, t):
    return mp.log(1 + (mp.expj(theta) - 1) * t) - 1j * theta * t


def repsi(x):
    return mp.re(mp.digamma(mp.mpf(1) / 2 + 1j * x / 2))


def lhs_bg(theta):
    val = mp.quad(lambda x: g(theta, f(x)) * repsi(x), XS)
    return -val / (2 * mp.pi)


def tkernel(b, t):
    # b/(e^t-1) - sinh(bt) e^t/(e^t-1)^2; the numerator is O(t^2) at t=0, so it
    # is evaluated with 400 guard digits (tanh-sinh nodes reach t ~ 1e-100).
    with mp.workdps(400):
        t = mp.mpf(t)
        v = (b * (1 - mp.exp(-t)) - mp.sinh(b * t)) * mp.exp(-t) / (-mp.expm1(-t)) ** 2
    return +v


def logGG(b):
    return mp.log(mp.barnesg(1 + b)) + mp.log(mp.barnesg(1 - b))


def main():
    thetas = [mp.mpf(s) for s in ('0.3', '1', '2', '2.5', '3.0', '-1.7')]
    # (1) real part and oddness
    worst = 0
    for th in thetas:
        for x in (mp.mpf('0.37'), mp.mpf('1.9'), mp.mpf('4.2')):
            r = mp.log((mp.cosh(mp.pi * x) + mp.cos(th)) / (mp.cosh(mp.pi * x) + 1)) / 2
            worst = max(worst, abs(mp.re(g(th, f(x))) - r),
                        abs(mp.im(g(th, f(x))) + mp.im(g(th, f(-x)))),
                        abs(mp.re(g(th, f(x))) - mp.re(g(th, f(-x)))))
    assert worst < TOL, worst
    print('CLOSED FORM: Re g(f) = log[(cosh pi xi+cos th)/(cosh pi xi+1)]/2, Im g(f) odd;'
          ' max dev', mp.nstr(worst, 3))
    # (2) Fourier transform of 1/(cosh(pi xi)+cos theta)
    worst = 0
    for th in thetas:
        for s in (mp.mpf('0.2'), mp.mpf(1), mp.mpf('3.5')):
            a = mp.quad(lambda x: mp.cos(s * x) / (mp.cosh(mp.pi * x) + mp.cos(th)),
                        XS)
            b = 2 * mp.sinh(th * s / mp.pi) / (mp.sin(th) * mp.sinh(s))
            worst = max(worst, abs(a - b))
    assert worst < TOL, worst
    print('FOURIER: int cos(s xi)/(cosh pi xi+cos th) = 2 sinh(th s/pi)/(sin th sinh s);'
          ' max dev', mp.nstr(worst, 3))
    # (3) derivative formula, and (4) product form
    worst3 = worst4 = 0
    for th in thetas:
        b = th / (2 * mp.pi)
        # dB/db = 2 pi dB/dtheta = (sin th / 2) int Re psi /(cosh pi xi + cos th) dxi
        dlhs = mp.sin(th) / 2 * mp.quad(
            lambda x: repsi(x) / (mp.cosh(mp.pi * x) + mp.cos(th)), XS)
        tint = mp.quad(lambda t: tkernel(b, t), [0, 1, 10, 200])
        form1 = 2 * (-mp.euler * b + tint)
        form2 = b * (mp.digamma(1 + b) + mp.digamma(1 - b) - 2)
        dG = mp.diff(logGG, b)
        worst3 = max(worst3, abs(dlhs - form1), abs(form1 - form2), abs(form2 - dG))
        prod = -(1 + mp.euler) * b ** 2 + mp.nsum(
            lambda k: k * mp.log(1 - b ** 2 / k ** 2) + b ** 2 / k, [1, mp.inf])
        worst4 = max(worst4, abs(prod - logGG(b)))
    assert worst3 < TOL, worst3
    assert worst4 < TOL, worst4
    print('DERIVATIVE: dB/db = 2[-gamma b + t-integral] = b[psi(1+b)+psi(1-b)-2] = (log GG)\';'
          ' max dev', mp.nstr(worst3, 3))
    print('PRODUCT: log G(1+b)G(1-b) = -(1+gamma)b^2 + sum_k[k log(1-b^2/k^2)+b^2/k];'
          ' max dev', mp.nstr(worst4, 3))
    # (5) BG itself
    for th in thetas:
        b = th / (2 * mp.pi)
        lhs = lhs_bg(th)
        assert abs(mp.im(lhs)) < TOL
        dev = abs(mp.re(lhs) - logGG(b))
        assert dev < TOL, (th, dev)
        print(f'BG: theta={mp.nstr(th, 3):>5}  B(theta)={mp.nstr(mp.re(lhs), 25)}  '
              f'log G(1+b)G(1-b)={mp.nstr(logGG(b), 25)}  dev={mp.nstr(dev, 3)}')
    # (6) integer entropy constants
    for n in (2, 3, 4):
        def Hn(t):
            return mp.log(t ** n + (1 - t) ** n) / (1 - n)
        En = -mp.quad(lambda x: Hn(f(x)) * repsi(x), XS) / (2 * mp.pi)
        ms = [mp.mpf(2 * j - (n - 1)) / 2 for j in range(n)]
        Bn = sum(logGG(m / n) for m in ms) / (1 - n)
        assert abs(En - Bn) < TOL, (n, En, Bn)
        print(f'ENTROPY: n={n}  E_n={mp.nstr(En, 25)}  Barnes sum={mp.nstr(Bn, 25)}')
    print('ALL CHECKS PASSED')


if __name__ == '__main__':
    main()
