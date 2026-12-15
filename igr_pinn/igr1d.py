#!/usr/bin/env python3
"""1-D compressible Euler with information geometric regularization (IGR), and the exact Riemann solution.

    rho_t + (rho u)_x = 0
    (rho u)_t + (rho u^2 + p + Sigma)_x = (mu u_x)_x
    E_t + ((E + p + Sigma) u)_x = (mu u u_x)_x,       E = p/(gamma - 1) + rho u^2/2
    Sigma/rho - alpha (Sigma_x/rho)_x = 2 alpha u_x^2

Discretised as in MFC's m_igr.fpp (5th-order linear reconstruction, Lax-Friedrichs flux, SSP-RK3), with two differences: alpha is a
fixed length^2 instead of alf_factor*dx^2, and the elliptic equation is solved exactly (tridiagonal) instead of by a few Jacobi sweeps.
alpha = 0 with mu > 0 is the viscous baseline; alpha = mu = 0 with limiter=True is plain shock capturing (MUSCL, minmod).

Cases: "sod" (Riemann data smoothed over delta, outflow ends) and "sine" (rho = p = 1, u = 1.5 sin(2 pi x), periodic; eq. 5.1 of
Schaefer, arXiv 2608.09759).

    python3 igr1d.py --case sod --alpha 1e-5 -N 4000
"""

import argparse

import numpy as np
from scipy.linalg import solve_banded

GAMMA = 1.4
CASES = {
    "sod": {"left": (1.0, 0.0, 1.0), "right": (0.125, 0.0, 0.1), "x0": 0.5, "T": 0.2, "periodic": False},
    "sine": {"amplitude": 1.5, "T": 0.25, "periodic": True},
}
_GL = np.polynomial.legendre.leggauss(4)


def prim(q, gamma=GAMMA):
    rho, m, E = q
    u = m / rho
    return rho, u, (gamma - 1.0) * (E - 0.5 * m * u)


def cons(rho, u, p, gamma=GAMMA):
    return np.stack([rho, rho * u, p / (gamma - 1.0) + 0.5 * rho * u * u])


def initial_state(x, case, delta=None):
    """Primitive (rho, u, p) at t = 0."""
    c = CASES[case]
    if case == "sine":
        return np.ones_like(x), c["amplitude"] * np.sin(2.0 * np.pi * x), np.ones_like(x)
    s = 0.5 * (1.0 - np.tanh((x - c["x0"]) / delta))
    return tuple(r + (l - r) * s for l, r in zip(c["left"], c["right"]))


def riemann_star(left, right, gamma=GAMMA):
    """Star pressure and velocity of the exact Riemann solution (Toro, ch. 4)."""
    (rl, ul, pl), (rr, ur, pr) = left, right
    g = gamma

    def f(p, rk, pk):
        ck = np.sqrt(g * pk / rk)
        if p > pk:
            a, b = 2.0 / ((g + 1.0) * rk), (g - 1.0) / (g + 1.0) * pk
            s = np.sqrt(a / (p + b))
            return (p - pk) * s, s * (1.0 - 0.5 * (p - pk) / (p + b))
        return 2.0 * ck / (g - 1.0) * ((p / pk) ** ((g - 1.0) / (2.0 * g)) - 1.0), (p / pk) ** (-(g + 1.0) / (2.0 * g)) / (rk * ck)

    p = 0.5 * (pl + pr)
    for _ in range(200):
        (fl, dfl), (fr, dfr) = f(p, rl, pl), f(p, rr, pr)
        dp = (fl + fr + ur - ul) / (dfl + dfr)
        p = max(p - dp, 1e-14)
        if abs(dp) < 1e-15 * p:
            break
    return p, 0.5 * (ul + ur) + 0.5 * (f(p, rr, pr)[0] - f(p, rl, pl)[0])


def _side(xi, state, ps, us, sign, gamma):
    """Solution on one side of the contact; sign = -1 for the left wave, +1 for the right."""
    r, u, p = state
    g = gamma
    c = np.sqrt(g * p / r)
    if ps > p:  # shock
        speed = u + sign * c * np.sqrt((g + 1.0) / (2.0 * g) * ps / p + (g - 1.0) / (2.0 * g))
        k = (g - 1.0) / (g + 1.0)
        rs = r * (ps / p + k) / (k * ps / p + 1.0)
        outer = sign * (xi - speed) > 0
        return [np.where(outer, a, b) for a, b in ((r, rs), (u, us), (p, ps))]
    cs = c * (ps / p) ** ((g - 1.0) / (2.0 * g))
    head, tail = u + sign * c, us + sign * cs
    cf = 2.0 / (g + 1.0) * (c + sign * (g - 1.0) / 2.0 * (xi - u))
    fan = (r * (cf / c) ** (2.0 / (g - 1.0)), 2.0 / (g + 1.0) * (sign * c + (g - 1.0) / 2.0 * u + xi), p * (cf / c) ** (2.0 * g / (g - 1.0)))
    star = (r * (ps / p) ** (1.0 / g), us, ps)
    outer, inner = sign * (xi - head) > 0, sign * (xi - tail) < 0
    return [np.where(outer, a, np.where(inner, b, f)) for a, b, f in zip((r, u, p), star, fan)]


def riemann_exact(x, t, case="sod", gamma=GAMMA):
    """Exact (rho, u, p) of the sharp Riemann problem at (x, t)."""
    c = CASES[case]
    ps, us = riemann_star(c["left"], c["right"], gamma)
    xi = (np.asarray(x, dtype=float) - c["x0"]) / t
    ql, qr = _side(xi, c["left"], ps, us, -1.0, gamma), _side(xi, c["right"], ps, us, 1.0, gamma)
    return tuple(np.where(xi < us, a, b) for a, b in zip(ql, qr))


def _pad(a, n, periodic):
    return np.pad(a, [(0, 0)] * (a.ndim - 1) + [(n, n)], mode="wrap" if periodic else "edge")


def sigma(rho, u, dx, alpha, periodic=False):
    """Entropic pressure from the elliptic equation (Sigma_x = 0 at the ends unless periodic)."""
    up = _pad(u, 2, periodic)
    ux = (-up[4:] + 8.0 * up[3:-1] - 8.0 * up[1:-3] + up[:-4]) / (12.0 * dx)
    inv = 1.0 / rho
    face = 0.5 * (inv[1:] + inv[:-1]) * alpha / dx**2  # alpha/(rho dx^2) on interior faces
    ab = np.zeros((3, rho.size))
    ab[0, 1:], ab[2, :-1] = -face, -face
    ab[1] = inv
    ab[1, :-1] += face
    ab[1, 1:] += face
    b = 2.0 * alpha * ux**2
    if not periodic:
        return solve_banded((1, 1), ab, b)
    # Sherman-Morrison for the two corner entries -w of the wrap-around face
    w = 0.5 * (inv[0] + inv[-1]) * alpha / dx**2
    ab[1, 0] += w
    ab[1, -1] += w
    g = -ab[1, 0]
    ab[1, 0] -= g
    ab[1, -1] -= w * w / g
    e = np.zeros_like(b)
    e[0], e[-1] = g, -w
    y, z = solve_banded((1, 1), ab, np.stack([b, e], axis=1)).T
    return y - z * (y[0] - w * y[-1] / g) / (1.0 + z[0] - w * z[-1] / g)


def _faces(a, limiter):
    """Left and right states on the faces of a 3-ghost-padded array of cell averages: 5th-order linear, or MUSCL with minmod."""
    n = a.shape[-1] - 5
    s = [a[..., k : k + n] for k in range(6)]
    if not limiter:
        return (2.0 * s[0] - 13.0 * s[1] + 47.0 * s[2] + 27.0 * s[3] - 3.0 * s[4]) / 60.0, (-3.0 * s[1] + 27.0 * s[2] + 47.0 * s[3] - 13.0 * s[4] + 2.0 * s[5]) / 60.0
    minmod = lambda a, b: np.where(a * b > 0, np.where(np.abs(a) < np.abs(b), a, b), 0.0)
    return s[2] + 0.5 * minmod(s[2] - s[1], s[3] - s[2]), s[3] - 0.5 * minmod(s[3] - s[2], s[4] - s[3])


def rhs(q, dx, alpha=0.0, mu=0.0, periodic=False, limiter=False, gamma=GAMMA):
    """dq/dt and the entropic pressure."""
    rho, u, _ = prim(q, gamma)
    sig = sigma(rho, u, dx, alpha, periodic) if alpha > 0 else np.zeros_like(rho)
    flux, speed, state = [], [], []
    for qf, sf in zip(_faces(_pad(q, 3, periodic), limiter), _faces(_pad(sig, 3, periodic), limiter)):
        r, v, p = prim(qf, gamma)
        flux.append(np.stack([qf[1], qf[1] * v + p + sf, (qf[2] + p + sf) * v]))
        speed.append(np.abs(v) + np.sqrt(gamma * np.maximum(p + sf, 1e-300) / r))
        state.append(qf)
    f = 0.5 * (flux[0] + flux[1]) - 0.5 * np.maximum(*speed) * (state[1] - state[0])
    if mu > 0:
        up = _pad(u, 1, periodic)
        tau = mu * (up[1:] - up[:-1]) / dx
        f[1] -= tau
        f[2] -= tau * 0.5 * (up[1:] + up[:-1])
    return -(f[:, 1:] - f[:, :-1]) / dx, sig


def solve(n, case="sod", alpha=0.0, mu=0.0, delta=None, times=None, limiter=False, gamma=GAMMA, cfl=0.4):
    """Advance `case` on n cells of [0, 1]. Returns cell centres and {t: (rho, u, p, Sigma)} at the requested times."""
    c = CASES[case]
    dx = 1.0 / n
    x = (np.arange(n) + 0.5) * dx
    q = sum(w * cons(*initial_state(x + 0.5 * dx * g, case, delta), gamma) for g, w in zip(*_GL)) / 2.0  # cell averages
    f = lambda q: rhs(q, dx, alpha, mu, c["periodic"], limiter, gamma)
    out, t = {}, 0.0
    for t_end in sorted(times or [c["T"]]):
        while t < t_end - 1e-14:
            rho, u, p = prim(q, gamma)
            dt = cfl * dx / np.max(np.abs(u) + np.sqrt(gamma * p / rho))
            if mu > 0:
                dt = min(dt, 0.2 * dx**2 * rho.min() / mu)
            dt = min(dt, t_end - t)
            q1 = q + dt * f(q)[0]
            q2 = 0.75 * q + 0.25 * (q1 + dt * f(q1)[0])
            q = (q + 2.0 * (q2 + dt * f(q2)[0])) / 3.0
            t += dt
        out[t_end] = (*prim(q, gamma), f(q)[1])
    return x, out


def jump_metrics(x, f, lo, hi, window):
    """Position (midpoint crossing) and 10-90% width of a monotone jump of f between levels lo and hi inside window = (a, b)."""
    m = (x >= window[0]) & (x <= window[1])
    xs, s = x[m], (f[m] - lo) / (hi - lo)
    if s[0] > s[-1]:
        xs, s = xs[::-1], s[::-1]
    s = np.maximum.accumulate(s)
    cross = lambda level: float(np.interp(level, s, xs))
    return cross(0.5), abs(cross(0.9) - cross(0.1))


def rel_l2(a, b):
    return float(np.sqrt(np.sum((a - b) ** 2) / np.sum(b**2)))


def sod_levels(gamma=GAMMA):
    """Densities either side of the contact and the shock of the Sod problem, and the two speeds."""
    c = CASES["sod"]
    ps, us = riemann_star(c["left"], c["right"], gamma)
    (rl, _, pl), (rr, _, pr) = c["left"], c["right"]
    k = (gamma - 1.0) / (gamma + 1.0)
    shock = np.sqrt(gamma * pr / rr) * np.sqrt((gamma + 1.0) / (2.0 * gamma) * ps / pr + (gamma - 1.0) / (2.0 * gamma))
    return {"rho_star_l": rl * (ps / pl) ** (1.0 / gamma), "rho_star_r": rr * (ps / pr + k) / (k * ps / pr + 1.0), "rho_r": rr, "contact": us, "shock": shock}


def sod_summary(x, rho, t, gamma=GAMMA):
    """Density error against the exact solution, and the position error and 10-90% width of the shock and the contact."""
    lv = sod_levels(gamma)
    x0 = CASES["sod"]["x0"]
    xc, xs = x0 + lv["contact"] * t, x0 + lv["shock"] * t
    half = 0.45 * (xs - xc)
    pos_s, w_s = jump_metrics(x, rho, lv["rho_r"], lv["rho_star_r"], (xs - half, min(xs + half, x[-1])))
    pos_c, w_c = jump_metrics(x, rho, lv["rho_star_r"], lv["rho_star_l"], (xc - half, xc + half))
    return {
        "err_exact": rel_l2(rho, riemann_exact(x, t)[0]),
        "shock_pos_err": pos_s - xs,
        "shock_width": w_s,
        "contact_pos_err": pos_c - xc,
        "contact_width": w_c,
        "tv_excess": float(np.abs(np.diff(rho)).sum() / (CASES["sod"]["left"][0] - lv["rho_r"]) - 1.0),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--case", choices=sorted(CASES), default="sod")
    ap.add_argument("--alpha", type=float, default=1e-5)
    ap.add_argument("--mu", type=float, default=0.0)
    ap.add_argument("--delta", type=float, default=None, help="width of the smoothed initial jump of the Sod case (default 2*sqrt(alpha))")
    ap.add_argument("-N", type=int, default=4000)
    a = ap.parse_args()
    T = CASES[a.case]["T"]
    x, out = solve(a.N, a.case, a.alpha, a.mu, a.delta or 2.0 * np.sqrt(a.alpha))
    rho, u, p, sig = out[T]
    print(f"t = {T}: rho in [{rho.min():.4f}, {rho.max():.4f}], max Sigma = {sig.max():.4f}, mass = {rho.mean():.10f}")
    if a.case == "sod":
        for k, v in sod_summary(x, rho, T).items():
            print(f"{k:16s} {v: .4e}")
