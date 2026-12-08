#!/usr/bin/env python3
"""W1 E.5a-b: exact derivative/endpoints; numerical integrals and model sums.

Only the symbolic derivative and boundary evaluations are exact checks.
The quadratures and root sums do not prove an asymptotic summation theorem.
"""
# log: verify_w1_variance_sum.txt
import mpmath as mp
import sympy as sp


def main():
    t=sp.symbols('t',positive=True)
    F=t/(sp.exp(t)-1)
    integrand=1/(sp.exp(t)-1)-t*sp.exp(t)/(sp.exp(t)-1)**2
    assert sp.simplify(sp.diff(F,t)-integrand)==0
    assert sp.limit(F,t,0,dir='+')==1
    assert sp.limit(F,t,sp.oo)==0
    print('EXACT VI: residual integrand is d[t/(exp(t)-1)]/dt, endpoints 1 and 0')
    mp.mp.dps=35
    def w(x):
        return 1/(4*mp.cosh(mp.pi*x/2)**2)
    I=mp.quad(lambda x:w(x)*mp.re(mp.digamma(mp.mpf('.5')+1j*x/2)),[-mp.inf,0,mp.inf])
    assert abs(I+(1+mp.euler)/mp.pi)<mp.mpf('1e-28')
    for t0 in (mp.mpf('.25'),mp.mpf(1),mp.mpf(4)):
        a=mp.quad(lambda x:w(x)*mp.cos(t0*x/2),[-mp.inf,0,mp.inf])
        b=t0/(2*mp.pi*mp.sinh(t0/2))
        assert abs(a-b)<mp.mpf('1e-28')
    print('NUMERICAL VI: Fourier and digamma integrals agree to 28 digits')
    # Model levels G(xi)=pi(j+offset), with arbitrary offset: no fitted intercept.
    for A in (mp.mpf(8),mp.mpf(16),mp.mpf(32)):
        def G(x):
            return A*x/2-mp.im(mp.loggamma(mp.mpf('.5')+1j*x/2))
        g0=A/2-mp.digamma(mp.mpf('.5'))/2
        cut=mp.mpf(16)
        kmax=int(G(cut)/mp.pi)-1
        pred=(A+1+mp.euler)/(2*mp.pi**2)
        worst=mp.mpf(0)
        for offset in (mp.mpf('.13'),mp.mpf('.49')):
            total=mp.mpf(0)
            for j in range(-kmax,kmax+1):
                target=mp.pi*(j+offset)
                x=mp.findroot(lambda y:G(y)-target,(target/g0,target/g0+mp.mpf('.01')))
                total+=w(x)
            worst=max(worst,abs(total-pred))
        assert worst < mp.mpf('.01')
        print(f'NUMERICAL ES: log(LF)={int(A)}, max offset error={mp.nstr(worst,7)}')
    print('RESULT=PASS (VI derivative exact; integrals and ES sampled)')


if __name__=='__main__':
    main()
