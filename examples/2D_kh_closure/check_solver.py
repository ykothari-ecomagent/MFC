#!/usr/bin/env python3
"""Check solver.py against MFC, from the narrowest piece to the whole run:

    python3 check_solver.py

1. one forward-Euler step without viscosity (runs/sitl_rk1_inviscid), then with it (runs/sitl_rk1): the RHS, and the viscous
   part alone (their difference), which is too small to show in the whole step;
2. one SSP-RK3 step (runs/sitl_rk3);
3. the adaptive run to t = 3 (runs/Re1e4_N64_hllc), save by save: the time step and every state;
4. gradients through 20 unrolled steps with a correction in the loop, against central finite differences.
The one-step runs start from save 10 of runs/Re1e4_N64_hllc (t = 1): see their case.py. Differences are relative to each
variable's largest magnitude; roundoff is about 1e-15 per step.
"""

import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import solver  # noqa: E402
from growth import load  # noqa: E402

NAMES = ("alpha_rho_1", "alpha_rho_2", "rho u", "rho v", "E", "alpha_1", "alpha_2")


def rel(a, b):
    """Per variable: max |a - b| over the variable's max |b|."""
    return [float(np.max(np.abs(a[i] - b[i])) / np.max(np.abs(b[i]))) for i in range(len(b))]


def run(name):
    _, t, q = load(os.path.join(HERE, "runs", name))
    return t, [torch.tensor(x) for x in q]


def one_step(name, n=64):
    """The start and end states of a fixed-dt run, which writes no time files."""
    d = os.path.join(HERE, "runs", name, "restart_data")
    return [torch.tensor(np.fromfile(os.path.join(d, f"lustre_{k}.dat"))[: 7 * n * n].reshape(7, n, n)) for k in (0, 1)]


def main():
    torch.set_default_dtype(torch.float64)
    dt = 1e-3  # the one-step runs' dt
    print("One step from the same state, solver.py vs MFC (relative max difference per variable; 'step' is the change MFC made):")
    print(f"  {'':22s}" + "".join(f"{n:>12s}" for n in NAMES))
    for name, label, step in (
        ("sitl_rk1_inviscid", "Euler, inviscid", lambda q: q + dt * solver.rhs(q, viscous=False)),
        ("sitl_rk1", "Euler, viscous", lambda q: q + dt * solver.rhs(q)),
        ("sitl_rk3", "RK3, viscous", lambda q: solver.rk3(q, dt)),
    ):
        q0, q1 = one_step(name)
        mine = step(q0)
        print(f"  {label:22s}" + "".join(f"{e:12.1e}" for e in rel(mine.numpy(), q1.numpy())))
        print(f"  {'  (step)':22s}" + "".join(f"{e:12.1e}" for e in rel(q1.numpy(), q0.numpy())))
        if name == "sitl_rk1_inviscid":
            mfc_inviscid, mine_inviscid = q1, mine
        if name == "sitl_rk1":
            e = rel((mine - mine_inviscid).numpy()[2:5], (q1 - mfc_inviscid).numpy()[2:5])
            size = max(float(torch.max(torch.abs((q1 - mfc_inviscid)[i])) / torch.max(torch.abs(q1 - q0)[i])) for i in range(2, 5))
            print(f"  {'viscous part alone':22s}{'':24s}" + "".join(f"{x:12.1e}" for x in e) + f"   (up to {size:.0e} of the step)")

    t_mfc, q_mfc = run("Re1e4_N64_hllc")
    start = time.time()
    with torch.no_grad():
        t_mine, q_mine = solver.rollout(q_mfc[0], t_stop=3.0, t_save=0.1)
    print(f"\nAdaptive run to t = 3 ({time.time() - start:.0f} s): {len(t_mine) - 1} saves here, {len(t_mfc) - 1} in MFC's run")
    print(f"  {'save':>4s} {'t (MFC)':>10s} {'t diff':>9s}  max relative difference over variables")
    for k in range(1, min(len(t_mine), len(t_mfc))):
        if k <= 3 or k % 5 == 0 or k == len(t_mfc) - 1:
            e = rel(q_mine[k].numpy(), q_mfc[k].numpy())
            print(f"  {k:4d} {t_mfc[k]:10.6f} {t_mine[k] - t_mfc[k]:9.1e}  {max(e):.1e} ({NAMES[int(np.argmax(e))]})")

    # Gradients: a correction theta * (rho v) on the y-momentum equation, 20 steps unrolled from t = 1 at a fixed dt, and a loss
    # on the final cross-stream momentum; autograd's d loss / d theta against a central difference
    q0, dt, steps = q_mfc[10], float(solver.time_step(q_mfc[10])), 20

    def loss(theta):
        def correction(x):
            return torch.cat([torch.zeros_like(x[..., :3, :, :]), theta * x[..., 3:4, :, :], torch.zeros_like(x[..., 4:, :, :])], -3)

        q = q0
        for _ in range(steps):
            q = solver.rk3(q, dt, correction=correction)
        return torch.mean(q[3] ** 2)

    theta = torch.tensor(0.5, requires_grad=True)
    start = time.time()
    value = loss(theta)
    value.backward()
    elapsed = time.time() - start
    eps = 1e-6
    with torch.no_grad():
        fd = (loss(torch.tensor(0.5 + eps)) - loss(torch.tensor(0.5 - eps))) / (2 * eps)
    print(
        f"\nGradient through {steps} unrolled RK3 steps: autograd {theta.grad.item():.10e}, finite difference {fd.item():.10e}"
        f" (relative difference {abs(theta.grad.item() / fd.item() - 1):.1e}); forward and backward {elapsed:.1f} s"
    )


if __name__ == "__main__":
    main()
