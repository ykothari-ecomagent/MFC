#!/usr/bin/env python3
"""Read a 0D_qbmm_lstm run: the moment history of its (identical) cells.

load(run) -> (t, n, mu, p, alpha), with mu[k] = (mu10, mu01, mu20, mu11, mu02) at save k, n the bubble number density.
"""

import glob
import os
import re

import numpy as np

SYS = 10  # alpha_rho, rho u, E, alpha, n, n mu10, n mu01, n mu20, n mu11, n mu02
GAM_L, PI_INF_L, P0 = 7.1, 306.0e6, 101325.0  # as in case.py


def read_inp(d):
    out = {}
    for name in ("pre_process.inp", "simulation.inp"):
        for line in open(os.path.join(d, name)):
            match = re.match(r"\s*([^=\s]+)\s*=\s*(\S+)", line)
            if match:
                out[match.group(1)] = match.group(2).strip("'\",")
    return out


def load(d, check_uniform=True):
    inp = read_inp(d)
    cells, dt = int(inp["m"]) + 1, float(inp["dt"])
    files = {int(m.group(1)): f for f in glob.glob(os.path.join(d, "restart_data", "*")) if (m := re.search(r"lustre_(\d+)\.dat$", f))}
    steps = sorted(files)
    q = np.array([np.fromfile(files[k], dtype=np.float64)[: SYS * cells].reshape(SYS, cells) for k in steps])
    if check_uniform:
        spread = np.nanmax(np.abs(q - q[:, :, :1]))
        assert not spread > 1e-12 * np.nanmax(np.abs(q)), f"{d}: cells differ by {spread}"
    c = q[:, :, 0]
    n = c[:, 4]
    gamma, pi_inf = 1.0 / (GAM_L - 1.0), GAM_L * (PI_INF_L / P0) / (GAM_L - 1.0)
    p = ((c[:, 2] - 0.5 * c[:, 1] ** 2 / c[:, 0]) / (1.0 - c[:, 3]) - pi_inf) / gamma
    return np.array(steps) * dt, n, c[:, 5:10] / n[:, None], p, c[:, 3]
