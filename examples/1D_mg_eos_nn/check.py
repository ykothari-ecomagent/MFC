#!/usr/bin/env python3
"""Check the learned equation of state in MFC: that simulation uses it, and how the impact comes out.

    python3 check.py runs/exact runs/nn [--model eos.onnx]

1. Wiring. Probe 2 sits in the shocked plateau. From the final conserved state of the run with nn_eos, the pressure there follows
   from the network's coefficients, (rho e - Pi_nn)/Gamma_nn, and from the exact ones; MFC's probe must give the network's.
2. The impact. Shock speed and plateau density of both runs against the exact Hugoniot state, as MFC's convergence check
   measures them (front position from the integral of the density excess).
3. Cost per right-hand-side evaluation, from each run's time_data.dat.
"""

import argparse
import os
import re

import numpy as np
import onnxruntime as ort
from train import fluid, mfc_eos

HERE = os.path.dirname(os.path.abspath(__file__))


def read_inp(d):
    out = {}
    for name in ("pre_process.inp", "simulation.inp"):
        for line in open(os.path.join(d, name)):
            match = re.match(r"\s*([^=\s]+)\s*=\s*(\S+)", line)
            if match:
                out[match.group(1)] = match.group(2).strip("'\",")
    return out


def field(d, step, var, n):
    """q_cons_vf<var> at a save of a one-rank, parallel_io = F run (a 4-byte record length, then the values)."""
    with open(os.path.join(d, "p_all", "p0", str(step), f"q_cons_vf{var}.dat"), "rb") as f:
        f.read(4)
        return np.fromfile(f, dtype=np.float64, count=n)


def probe(d, i):
    """Rows of D/probe<i>_prim.dat: time, then density, velocity, pressure, ..."""
    return np.loadtxt(os.path.join(d, "D", f"probe{i}_prim.dat"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("exact")
    parser.add_argument("nn")
    parser.add_argument("--model", default=os.path.join(HERE, "eos.onnx"))
    args = parser.parse_args()
    eos, f = mfc_eos(), fluid()
    session = ort.InferenceSession(args.model)
    learned = lambda r: session.run(None, {"rho": np.array([[r]], np.float32)})[0][0].astype(float)  # noqa: E731

    # 1. Wiring: MFC's probed pressure in the plateau against the network's and the exact law's, on the same conserved state: the
    # last save the probe also wrote (it writes before each step, so not the final one), in the cell whose density it reports
    inp = read_inp(args.nn)
    n, nt, x2 = int(inp["m"]) + 1, int(inp["t_step_stop"]), float(inp["probe(2)%x"])
    step = (nt - 1) // int(inp["t_step_save"]) * int(inp["t_step_save"])
    row = probe(args.nn, 2)[step]
    rho, mom, energy = (field(args.nn, step, k, n) for k in (1, 2, 3))
    near = np.arange(int(x2 * n) - 2, int(x2 * n) + 3)
    j = near[np.argmin(np.abs(rho[near] - row[1]))]
    rhoe = energy[j] - 0.5 * mom[j] ** 2 / rho[j]
    g, pi, *_ = learned(rho[j])
    gx, pix, *_ = eos.eos_coefficients(rho[j], **f)
    p_nn, p_exact, p_mfc = (rhoe - pi) / g, (rhoe - pix) / gx, row[3]
    print(f"Wiring, step {step}, plateau cell {j} at x = {(j + 0.5) / n:.4f} (rho = {rho[j]:.6f}; the probe reports {row[1]:.6f}):")
    print(f"  MFC's probed pressure {p_mfc:.10f}")
    print(f"  from the network      {p_nn:.10f}   (relative difference {abs(p_mfc - p_nn) / p_nn:.1e})")
    print(f"  from the exact law    {p_exact:.10f}   (relative difference {abs(p_mfc - p_exact) / p_exact:.1e})")

    # 2. The impact against the exact Hugoniot state
    cfg = read_inp(args.exact)
    u_rel = 2.0 * float(cfg["patch_icpp(1)%vel(1)"])
    t_end = nt * float(cfg["dt"])
    u_s, rho_h = eos.hugoniot_state(0.5 * u_rel, f["rho0"], f["c0"], f["s"], f["s2"], f["s3"])
    print(f"\nImpact at U = {u_rel:g}, t = {t_end:g}: exact Hugoniot shock speed {u_s - 0.5 * u_rel:.5f}, plateau density {rho_h:.5f}")
    x = (np.arange(n) + 0.5) / n
    for name, d in (("exact EOS", args.exact), ("learned EOS", args.nn)):
        r = field(d, nt, 1, n)
        rho_s = float(np.median(r[np.abs(x - 0.5) < 0.02]))
        x_s = 0.5 + float(np.sum(r[x > 0.5] - f["rho0"]) / n) / (rho_s - f["rho0"])
        shock = (x_s - 0.5) / t_end
        cost = np.atleast_2d(np.loadtxt(os.path.join(d, "time_data.dat"), skiprows=1))[-1, 1]  # one line per run; the latest
        print(f"  {name:12s} shock speed {shock:.5f} ({abs(shock / (u_s - 0.5 * u_rel) - 1):.2%})  plateau density {rho_s:.5f} ({abs(rho_s / rho_h - 1):.2%})  RHS {cost:.2e} s")


if __name__ == "__main__":
    main()
