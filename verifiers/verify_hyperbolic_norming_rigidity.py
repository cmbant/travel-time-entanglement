#!/usr/bin/env python3
"""Exact 2x2 norming-rigidity check for the hyperbolic saddle connection.

Colin de Verdiere--Parisse give, for a self-adjoint hyperbolic saddle,

    T = E [[1, i r], [i r, 1]],
    r = exp(-pi epsilon),
    |E|^2 = 1/(1+r^2).

The two coordinate-edge modules are the two sharp spatial-sign channels and
the two Fourier-edge modules are the two sharp spectral-sign channels.

If the physical Hilbert metric pulled back to the coordinate-edge coefficient
space is G=diag(g1,g2), spatial sharp-cut orthogonality has already made G
diagonal.  Spectral sharp-cut orthogonality says the same metric in the
Fourier-edge basis, T G T^*, is diagonal.  For r>0 this forces g1=g2.

Therefore the physical principal angle is the Euclidean angle of T itself and

    lambda = |T_11|^2 = 1/(1+r^2).

With epsilon=zeta/2 this is the universal logistic law
lambda=1/(1+exp(-pi*zeta)) with no independent norming scalar.
"""

from __future__ import annotations

import sympy as sp


def main() -> int:
    r, g1, g2 = sp.symbols("r g1 g2", positive=True, real=True)
    I = sp.I

    norm = 1 / sp.sqrt(1 + r**2)
    T = norm * sp.Matrix([[1, I * r], [I * r, 1]])
    eye = sp.eye(2)

    assert sp.simplify(T.conjugate().T * T - eye) == sp.zeros(2)
    print("symbolic_hyperbolic_connection_is_unitary=PASS")

    G = sp.diag(g1, g2)
    G_fourier = sp.simplify(T * G * T.conjugate().T)
    offdiag = sp.factor(G_fourier[0, 1])

    # (T G T^*)_{12} = -i r (g1-g2)/(1+r^2).  The sign matters only for the
    # record; what the rigidity argument uses is the nonvanishing coefficient
    # of (g1-g2) below.
    expected = -sp.I * r * (g1 - g2) / (1 + r**2)
    assert sp.simplify(offdiag - expected) == 0
    print("symbolic_dual_sharp_cut_orthogonality_equation=PASS")

    # Since r>0, offdiag=0 iff g1=g2.  Pin the coefficient of (g1-g2) to an
    # explicit value rather than asserting `!= 0`, which on a symbolic
    # expression only tests identity with SymPy's zero object and certifies
    # nothing.
    assert sp.simplify(
        offdiag.subs(g2, g1)
    ) == 0
    coeff = sp.simplify(sp.expand(offdiag) / (g1 - g2))
    assert sp.simplify(coeff + sp.I * r / (1 + r**2)) == 0
    # r>0 on the hyperbolic edge, so |coeff| = r/(1+r^2) > 0.
    assert sp.simplify(sp.Abs(coeff) - r / (1 + r**2)) == 0
    assert sp.simplify(sp.Abs(coeff).subs(r, sp.Rational(1, 2)) - sp.Rational(2, 5)) == 0
    print("symbolic_physical_channel_gram_is_scalar=PASS")

    # The first Fourier-sign axis represented in coordinate-edge
    # coefficients is T^* e1.  In a scalar metric its squared principal
    # overlap with the first coordinate-sign axis is |T_11|^2.
    lam = sp.simplify(T[0, 0] * sp.conjugate(T[0, 0]))
    assert sp.simplify(lam - 1 / (1 + r**2)) == 0
    print("symbolic_physical_angle_equals_flux_angle=PASS")

    eps = sp.symbols("eps", real=True)
    lam_eps = lam.subs(r, sp.exp(-sp.pi * eps))
    assert sp.simplify(
        lam_eps - 1 / (1 + sp.exp(-2 * sp.pi * eps))
    ) == 0
    print("symbolic_logistic_from_saddle_invariant=PASS")

    print("scope=EXACT_2X2_NORMING_RIGIDITY_GIVEN_HYPERBOLIC_EDGE_IDENTIFICATION")
    print("RESULT=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
