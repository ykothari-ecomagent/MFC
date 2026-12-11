"""Shared by train.py and compare.py: the case, the burn rate law, and MFC's serial output."""

import glob
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def case_dict(*args):
    out = subprocess.run([sys.executable, os.path.join(HERE, "case.py"), *args], capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def burn_source(ar1, ar2, p, a2, c):
    """Python twin of s_burn_rate + s_compute_reactive_burn (rburn%ta = 0): returns (mdot, rate)."""
    drive = (p - c["rburn%pign"]) / c["rburn%pref"]
    on = (drive > 0) & (a2 < 1)
    rate = np.where(on, c["rburn%k"] * (1 - a2) * np.maximum(drive, 0) ** c["rburn%n"], 0.0)
    return (ar1 + ar2) * rate, rate


def _record(path):
    """The one record of a Fortran unformatted sequential file (4-byte markers)."""
    raw = open(path, "rb").read()
    n = int(np.frombuffer(raw[:4], "<i4")[0])
    return np.frombuffer(raw[4 : 4 + n], "<f8")


def steps(run_dir):
    return sorted(int(os.path.basename(d)) for d in glob.glob(os.path.join(run_dir, "p_all", "p0", "*")) if os.path.basename(d).isdigit())


def model_inputs(f):
    """The surrogate's inputs (alpha_rho_1, alpha_rho_2, p, alpha_2) at every cell of a frame, one row per cell."""
    return np.stack([f["ar1"], f["ar2"], f["p"], f["a2"]], axis=1)


def in_reaction_zone(x, c):
    """Rows of model inputs inside the reaction zone: burning, partly burnt."""
    return (x[:, 3] > 0.01) & (x[:, 3] < 0.99) & (x[:, 2] > c["rburn%pign"])


def verify_states(run, c, n=4096, seed=1):
    """Inputs for `rosenna verify --inputs`: every reaction-zone state of the run and a fixed-seed sample of
    the rest. roseNNa's own random draw, uniform in [-2, 2], lies far below the ignition pressure."""
    zone = in_reaction_zone(run, c)
    rest = np.random.default_rng(seed).choice(np.flatnonzero(~zone), n - zone.sum(), replace=False)
    return np.concatenate([run[zone], run[np.sort(rest)]])


def read_step(run_dir, step, c):
    """Cell centres and primitive state at one saved step of a 1D, two-fluid, 5-equation run."""
    d = os.path.join(run_dir, "p_all", "p0", str(step))
    x_cb = _record(os.path.join(d, "x_cb.dat"))
    ar1, ar2, mom, E, a1, a2 = (_record(os.path.join(d, f"q_cons_vf{i}.dat")) for i in range(1, 7))
    rho = ar1 + ar2
    u = mom / rho
    g = a1 * c["fluid_pp(1)%gamma"] + a2 * c["fluid_pp(2)%gamma"]
    pi = a1 * c["fluid_pp(1)%pi_inf"] + a2 * c["fluid_pp(2)%pi_inf"]
    qv = ar1 * c["fluid_pp(1)%qv"] + ar2 * c["fluid_pp(2)%qv"]
    p = (E - 0.5 * rho * u**2 - qv - pi) / g
    return {"x": 0.5 * (x_cb[1:] + x_cb[:-1]), "ar1": ar1, "ar2": ar2, "rho": rho, "u": u, "p": p, "a1": a1, "a2": a2}
