#!/usr/bin/env python3
"""Training data for the learned correction: what the coarse solver misses between two saves of the fine run.

    python3 targets.py runs/truth512 --coarse 128

For each pair of consecutive saves k, k+1 of the fine run, the fields are box-filtered onto the coarse grid. MFC's coarse solver
starts from filtered save k and steps exactly to the time of save k+1 at a fixed, CFL-limited dt. The correction it should have
had is the rate (filtered save k+1 - coarse result) / (t_k+1 - t_k), per conserved variable and cell. Writes <fine run>/targets<N>.npz:
  q      filtered conservative fields at every save, (saves, 7, N, N)
  t      save times
  corr   corrections for saves 0..saves-2, (saves-1, 7, N, N)
"""

import argparse
import concurrent.futures
import os
import re
import shutil
import subprocess

import numpy as np
from growth import NVAR, box, load

CFL, GAMMA = 0.2, 5.0 / 3.0  # the shipped case's cfl_target and both fluids' ratio of specific heats
HERE = os.path.dirname(os.path.abspath(__file__))


def stable_dt(q, dx):
    """MFC's inviscid CFL limit for a field: CFL dx / max(|u| + c, |v| + c)."""
    rho = q[0] + q[1]
    u, v = q[2] / rho, q[3] / rho
    p = (GAMMA - 1) * (q[4] - 0.5 * rho * (u * u + v * v))
    c = np.sqrt(GAMMA * p / rho)
    return CFL * dx / max((np.abs(u) + c).max(), (np.abs(v) + c).max())


def simulation_binary(run_log):
    """The simulation executable mfc.sh ran for a case, read from its log."""
    return re.findall(r"\S+/bin/simulation\b", open(run_log).read())[-1]


def step(args):
    """Advance filtered save k on the coarse grid to the time of save k+1 and return the result."""
    k, q0, tau, sim, tmpl, work = args
    d = os.path.join(work, f"s{k}")
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(os.path.join(d, "restart_data"))
    for f in ("lustre_x_cb.dat", "lustre_y_cb.dat"):
        shutil.copy(os.path.join(tmpl, "restart_data", f), os.path.join(d, "restart_data", f))
    q0.astype(np.float64).tofile(os.path.join(d, "restart_data", "lustre_0.dat"))
    n = q0.shape[-1]
    steps = int(np.ceil(tau / (0.9 * stable_dt(q0, 1.0 / n))))
    inp = open(os.path.join(tmpl, "simulation.inp")).read()
    fixed = {"cfl_adap_dt": "F", "dt": repr(float(tau / steps)), "t_step_start": "0", "t_step_stop": str(steps), "t_step_save": str(steps), "run_time_info": "F"}
    inp = "\n".join(line for line in inp.splitlines() if not re.match(r"\s*(cfl_target|n_start|t_stop|t_save|" + "|".join(fixed) + r")\s*=", line))
    inp = inp.replace("&user_inputs", "&user_inputs\n" + "\n".join(f"{k_} = {v}" for k_, v in fixed.items()), 1)
    open(os.path.join(d, "simulation.inp"), "w").write(inp + "\n")
    run = subprocess.run(["mpirun", "-np", "1", sim], cwd=d, capture_output=True, text=True, check=False)
    if run.returncode != 0:
        raise RuntimeError(f"simulation failed in {d}:\n{(run.stdout + run.stderr)[-2000:]}")
    q1 = np.fromfile(os.path.join(d, "restart_data", f"lustre_{steps}.dat"), dtype=np.float64)[: NVAR * n * n].reshape(NVAR, n, n)
    shutil.rmtree(d)
    return k, q1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("fine", help="Fine run directory.")
    parser.add_argument("--coarse", type=int, default=128, help="Coarse cells per side.")
    parser.add_argument("-j", type=int, default=6, help="Coarse runs at once.")
    args = parser.parse_args()

    n_fine, t, fields = load(args.fine)
    f = n_fine // args.coarse
    q = np.array([[box(x[i], f) for i in range(NVAR)] for x in fields])
    # The plain coarse run (runs/N<coarse>, run first) supplies the grid files, inputs and executable every step reuses
    tmpl = os.path.join(HERE, "runs", f"N{args.coarse}")
    sim = simulation_binary(os.path.join(tmpl, "run.log"))
    work = os.path.join(args.fine, "steps")
    shutil.rmtree(work, ignore_errors=True)
    jobs = [(k, q[k], t[k + 1] - t[k], sim, tmpl, work) for k in range(len(t) - 1)]
    corr = np.empty((len(jobs), NVAR, args.coarse, args.coarse))
    with concurrent.futures.ProcessPoolExecutor(args.j) as pool:
        for k, q1 in pool.map(step, jobs):
            corr[k] = (q[k + 1] - q1) / (t[k + 1] - t[k])
    out = os.path.join(args.fine, f"targets{args.coarse}.npz")
    np.savez_compressed(out, q=q, t=t, corr=corr)
    print(f"wrote {out}: {len(jobs)} steps; |corr| (rho u, rho v, E) rms {np.sqrt((corr[:, 2:5] ** 2).mean(axis=(0, 2, 3)))}")


if __name__ == "__main__":
    main()
