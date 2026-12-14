#!/usr/bin/env python3
"""A zero-dimensional copy of MFC's QBMM step for case.py, in PyTorch so the LSTM can be trained through it.

State: the normalized moments mu = (mu10, mu01, mu20, mu11, mu02) and the void fraction alpha, in a cell that never changes in
space (so n is constant and only the bubble sources act). As in src/simulation/m_qbmm.fpp:
  CHyQMOM (s_chyqmom): four nodes of weight 1/4 from the central moments,
  sources: S10 = <V>, S01 = <G/R>, S20 = 2<RV>, S11 = <V^2 + G>, S02 = 2<V G/R>, with the Rayleigh-Plesset
    G = R R'' = -1.5 V^2 + (R^-3 - p) / rho  (isothermal gas, pb0 = 1, no vapor, viscosity or surface tension);
    S10 and S20 are polynomial, so the quadrature gets them exactly and only mu01, mu11, mu02 carry closure error,
  void fraction: d alpha/dt = 4 pi n <R^2 V>, and the liquid pressure from the (constant) energy, p = (E/(1 - alpha) - Pi)/Gamma,
  time stepping: MFC's SSP-RK3.
Tensors are float64 with the moments on the last axis; any leading axes are a batch.

python3 qbmm.py runs/qbmm_r0.5 ...   compares this copy with MFC runs, save by save.
"""

import sys

import torch
from moments import GAM_L, P0, PI_INF_L, load

GAMMA_L, PI_L = 1.0 / (GAM_L - 1.0), GAM_L * (PI_INF_L / P0) / (GAM_L - 1.0)
RHO = 1.0  # q_prim(alpha_rho(1)): case.py sets the liquid partial density to 1


def nodes(mu):
    """CHyQMOM: abscissas (R, V) of the four nodes, each of weight 1/4."""
    m10, m01, m20, m11, m02 = mu.unbind(-1)
    c20, c11, c02 = m20 - m10**2, m11 - m10 * m01, m02 - m01**2
    up = torch.sqrt(torch.clamp(c20, min=1e-16))
    vf = c11 * up / c20  # the + node; the - node has -vf
    up3 = torch.sqrt(torch.clamp(c02 - vf**2, min=1e-16))  # c02 - sum over the two X nodes of (1/2) vf^2, floored as MFC does
    r = torch.stack([m10 - up, m10 - up, m10 + up, m10 + up], -1)
    v = torch.stack([m01 - vf - up3, m01 - vf + up3, m01 + vf - up3, m01 + vf + up3], -1)
    return r, v


def pressure(alpha, energy):
    return (energy / (1.0 - alpha) - PI_L) / GAMMA_L


def energy_of(p, alpha):
    return (1.0 - alpha) * (GAMMA_L * p + PI_L)


def rhs(mu, alpha, n, energy):
    """(d mu / dt, d alpha / dt) from the quadrature."""
    r, v = nodes(mu)
    g = -1.5 * v**2 + (r**-3.0 - pressure(alpha, energy)[..., None]) / RHO
    q = lambda f: 0.25 * f.sum(-1)  # noqa: E731
    dmu = torch.stack([q(v), q(g / r), 2.0 * q(r * v), q(v**2 + g), 2.0 * q(v * g / r)], -1)
    return dmu, 4.0 * torch.pi * n * q(r**2 * v)


def step(mu, alpha, n, energy, dt, extra=None):
    """One SSP-RK3 step; extra(mu, alpha) is an optional added d mu / dt (the learned correction), evaluated every stage."""

    def L(m, a):
        dm, da = rhs(m, a, n, energy)
        return (dm + extra(m, a), da) if extra else (dm, da)

    k, ka = L(mu, alpha)
    m1, a1 = mu + dt * k, alpha + dt * ka
    k, ka = L(m1, a1)
    m2, a2 = (3 * mu + m1 + dt * k) / 4, (3 * alpha + a1 + dt * ka) / 4
    k, ka = L(m2, a2)
    return (mu + 2 * m2 + 2 * dt * k) / 3, (alpha + 2 * a2 + 2 * dt * ka) / 3


def main():
    every = 20  # case.py's default save interval, in steps
    for d in sys.argv[1:]:
        t, n, mu_mfc, p, alpha = load(d)
        mu_mfc = torch.tensor(mu_mfc)
        dt = (t[1] - t[0]) / every
        mu, a = mu_mfc[0].clone(), torch.tensor(alpha[0])
        energy = energy_of(torch.tensor(p[0]), a)
        worst = 0.0
        for k in range(1, len(t)):
            for _ in range(every):
                mu, a = step(mu, a, n[0], energy, dt)
            worst = max(worst, float((torch.abs(mu - mu_mfc[k]) / mu_mfc[k].abs().max()).max()))
        print(f"{d}: max |copy - MFC| / |mu| over {len(t) - 1} saves = {worst:.2e}")


if __name__ == "__main__":
    main()
