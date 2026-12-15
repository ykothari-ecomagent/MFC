"""Cached reference solutions from igr1d.solve, and the parameter choices shared by the solver checks and the PINN."""

import os

import numpy as np

import igr1d

HERE = os.path.dirname(os.path.abspath(__file__))
N_TIMES = 10
IC_WIDTH = 2.0  # initial Sod jump smoothed over delta = IC_WIDTH*sqrt(alpha); below about 2 the IGR solution is not monotone
MU_PER_SQRT_ALPHA = {"sod": 0.0519, "sine": 0.0519}  # viscosity giving the IGR shock width (fit in check_solver.py)
CELLS_PER_SQRT_ALPHA = 16


def times(case):
    return [round(igr1d.CASES[case]["T"] * k / N_TIMES, 6) for k in range(1, N_TIMES + 1)]


def length(case, alpha=0.0, mu=0.0):
    """sqrt(alpha), or for a viscous run the sqrt(alpha) of the IGR problem with the same shock width."""
    return float(np.sqrt(alpha)) if alpha > 0 else mu / MU_PER_SQRT_ALPHA[case]


def reference(case, alpha=0.0, mu=0.0, n=None, limiter=False):
    """x and fields[time index, (rho, u, p, Sigma), cell] at times(case), computed once and cached under ref/."""
    ell = length(case, alpha, mu) if alpha > 0 or mu > 0 else None
    n = n or int(np.ceil(CELLS_PER_SQRT_ALPHA / ell / 200.0)) * 200
    delta = IC_WIDTH * ell if ell else None
    path = os.path.join(HERE, "ref", f"{case}_a{alpha:.3e}_mu{mu:.3e}_n{n}{'_lim' if limiter else ''}.npz")
    if not os.path.exists(path):
        x, out = igr1d.solve(n, case, alpha, mu, delta, times(case), limiter)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez_compressed(path, x=x, fields=np.stack([np.stack(out[t]) for t in times(case)]))
    d = np.load(path)
    return d["x"], d["fields"]


def coarsen(f, factor=2):
    """Cell averages on a grid `factor` times coarser."""
    return f.reshape(*f.shape[:-1], -1, factor).mean(axis=-1)
