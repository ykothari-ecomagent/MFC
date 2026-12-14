#!/usr/bin/env python3
"""Monte Carlo truth for case.py, the paper's reference data: a population of independent bubbles (mc.c).

    python3 mc.py 0.2 0.25 ...   writes data/mc_r<ratio>.npz with t and mu (steps + 1, 5) at every case.py time step

Each bubble obeys R R'' + 1.5 R'^2 = R^-3 - p with p = 1/ratio held constant (case.py's liquid pressure moves by under 1e-4),
starting from case.py's population, R ~ N(1, 0.01) and R' ~ N(0, 0.05) independent. mc.c integrates each with RK4 at its own step,
which shrinks through a collapse: at ratio 0.2 some bubbles reach R = 0.017, and fixed steps overflow there.
"""

import argparse
import concurrent.futures
import os
import subprocess
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def build(work):
    exe = os.path.join(work, "mc")
    subprocess.run(["cc", "-O3", "-o", exe, os.path.join(HERE, "mc.c"), "-lm"], check=True)
    return exe


def run(exe, ratio, args, work):
    raw = os.path.join(work, f"mc_r{ratio:g}.bin")
    log = subprocess.run([exe, repr(ratio), str(args.bubbles), repr(args.dt), repr(args.tend), repr(args.frac), str(args.seed), raw], check=True, capture_output=True, text=True).stderr.strip()
    mu = np.fromfile(raw, dtype=np.float64).reshape(-1, 5)
    out = os.path.join(HERE, "data", f"mc_r{ratio:g}.npz")
    np.savez_compressed(out, t=np.arange(len(mu)) * args.dt, mu=mu, ratio=ratio, bubbles=args.bubbles)
    return f"wrote {out} ({log})"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ratios", type=float, nargs="+")
    parser.add_argument("--bubbles", type=int, default=100000, help="Population size (the paper's 1e5).")
    parser.add_argument("--dt", type=float, default=5e-4, help="case.py's time step, the output interval (default 5e-4).")
    parser.add_argument("--tend", type=float, default=10.0)
    parser.add_argument("--frac", type=float, default=0.05, help="Step as a fraction of the bubble's own time scale (default 0.05).")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("-j", type=int, default=6)
    args = parser.parse_args()
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        exe = build(work)
        with concurrent.futures.ThreadPoolExecutor(args.j) as pool:
            for line in pool.map(lambda r: run(exe, r, args, work), args.ratios):
                print(line)


if __name__ == "__main__":
    main()
