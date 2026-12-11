#!/usr/bin/env python3
"""Cost of the surrogate. (1) Per cell: the burn source MFC computes (truth) vs the generated nn_infer, both
built with MFC's release flags (-O3 -march=native) and called on states from the truth run. (2) Whole run:
MFC's own grind time (time_data.dat) for each run, best of --repeat. Writes results/bench.json.

Needs roseNNa and gfortran: run with MFC's venv python, e.g. ../../build/venv/bin/python bench.py
"""

import argparse
import json
import os
import re
import subprocess

import burn
import numpy as np
import onnxruntime as ort
from rosenna.emit_fortran import emit_fortran
from rosenna.frontend import load_graph
from rosenna.plan import build_plan

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=os.path.join(burn.HERE, "burn_rate.onnx"))
ap.add_argument("--cells", type=int, default=1 << 20)
ap.add_argument("--reps", type=int, default=20)
ap.add_argument("--repeat", type=int, default=3, help="whole-run repeats per configuration (0 skips)")
ap.add_argument("--fc", default="gfortran")
args = ap.parse_args()

OUT = os.path.join(burn.HERE, "results", "bench")
os.makedirs(OUT, exist_ok=True)
c = burn.case_dict()

# States: every cell of every truth frame, tiled to --cells, in Fortran (4, n) order.
truth = os.path.join(burn.HERE, "runs", "truth")
states = np.concatenate([burn.model_inputs(burn.read_step(truth, s, c)) for s in burn.steps(truth)])
states = np.resize(states, (args.cells, 4))
states.astype("<f8").tofile(os.path.join(OUT, "states.bin"))

plan = build_plan(load_graph(args.model, name="nn"), dtype="f64", embed=True)
with open(os.path.join(OUT, "nn_model.F90"), "w") as f:
    f.write(emit_fortran(plan))

n_check = min(args.cells, 65536)
DRIVER = f"""program bench
    use iso_fortran_env, only: real64, int64
    use nn_model, only: nn_infer
    implicit none
    integer, parameter :: n = {args.cells}, reps = {args.reps}
    real(real64), parameter :: k = {c["rburn%k"]!r}_real64, pign = {c["rburn%pign"]!r}_real64, &
        pref = {c["rburn%pref"]!r}_real64, ex = {c["rburn%n"]!r}_real64
    real(real64), allocatable :: x(:, :), yt(:, :), yn(:, :)
    integer(int64) :: t0, t1, rate
    integer :: i, r, u
    real(real64) :: s_truth, s_nn, ns_truth, ns_nn

    allocate (x(4, n), yt(4, n), yn(4, n))
    open (newunit=u, file='states.bin', access='stream', form='unformatted', status='old')
    read (u) x
    close (u)
    s_truth = 0; s_nn = 0
    call system_clock(t0, rate)
    do r = 1, reps
        do i = 1, n
            call truth(x(:, i), yt(:, i))
        end do
        s_truth = s_truth + yt(4, 1 + mod(r, n))
    end do
    call system_clock(t1)
    ns_truth = 1e9_real64*real(t1 - t0, real64)/real(rate, real64)/(real(n, real64)*reps)
    call system_clock(t0)
    do r = 1, reps
        do i = 1, n
            call nn_infer(x(:, i), yn(:, i))
        end do
        s_nn = s_nn + yn(4, 1 + mod(r, n))
    end do
    call system_clock(t1)
    ns_nn = 1e9_real64*real(t1 - t0, real64)/real(rate, real64)/(real(n, real64)*reps)
    print '(A,F10.3,A,F10.3,A,ES12.4)', 'truth_ns ', ns_truth, ' nn_ns ', ns_nn, ' checksum ', s_truth - s_nn
    open (newunit=u, file='nn_out.bin', access='stream', form='unformatted', status='replace')
    write (u) yn(:, 1:{n_check})
    close (u)
contains
    ! Twin of s_burn_rate + s_compute_reactive_burn (rburn%ta = 0): sources of (alpha_rho_1, alpha_rho_2, alpha_1, alpha_2).
    pure subroutine truth(s, y)
        real(real64), intent(in) :: s(4)
        real(real64), intent(out) :: y(4)
        real(real64) :: drive, rt
        drive = (s(3) - pign)/pref
        rt = 0
        if (drive > 0 .and. s(4) < 1) rt = k*(1 - s(4))*drive**ex
        y = [-(s(1) + s(2))*rt, (s(1) + s(2))*rt, -rt, rt]
    end subroutine
end program
"""
with open(os.path.join(OUT, "bench.f90"), "w") as f:
    f.write(DRIVER)
flags = ["-O3", "-march=native", "-cpp"]  # MFC's Release flags; --fastmath adds -ffast-math
env = {**os.environ, "MACOSX_DEPLOYMENT_TARGET": os.environ.get("MACOSX_DEPLOYMENT_TARGET", "27.0")}


def per_cell(extra):
    subprocess.run([args.fc, *flags, *extra, "nn_model.F90", "bench.f90", "-o", "bench"], cwd=OUT, check=True, env=env)
    line = subprocess.run(["./bench"], cwd=OUT, check=True, capture_output=True, text=True).stdout
    print(" ".join(extra) or "default flags", line.strip())
    return [float(v) for v in re.findall(r"_ns\s+([\d.]+)", line)]


_, ns_nn_fast = per_cell(["-ffast-math"])
ns_truth, ns_nn = per_cell([])  # last, so the onnxruntime check below reads this build's nn_out.bin
# The generated Fortran against onnxruntime on the same physical states (rosenna verify draws inputs near zero,
# below this model's ignition pressure, where both are exactly zero).
session = ort.InferenceSession(args.model)
ref = np.concatenate([session.run(None, {"state": row[None, :].astype(np.float32)})[0] for row in states[:n_check]])
got = np.fromfile(os.path.join(OUT, "nn_out.bin"), "<f8").reshape(n_check, 4)
scale = np.abs(ref).max(axis=0)
# Exact zeros, both ways. An extra burn is a state whose 1 - lambda is below float32 resolution: onnxruntime's
# float32 reference rounds it to fully burnt, while the double-precision code keeps its (tiny) rate.
extra = (got != 0) & (ref == 0)
check = {
    "states": n_check,
    "max_abs_err_over_output_max": float((np.abs(got - ref) / scale).max()),
    "missed_burn": int(((got == 0) & (ref != 0)).sum()),
    "extra_burn": int(extra.sum()),
    "extra_burn_max_over_output_max": float((np.abs(np.where(extra, got, 0)) / scale).max()),
}
print("generated vs onnxruntime:", check)

result = {
    "generated_vs_onnxruntime": check,
    "per_cell_ns": {"truth": ns_truth, "surrogate": ns_nn, "surrogate_fastmath": ns_nn_fast, "ratio": ns_nn / ns_truth},
    "model_params": plan.n_params,
    "cells": args.cells,
    "reps": args.reps,
}


def grind(run_dir):
    """MFC's grind time, ns per grid point per equation per RHS evaluation, from time_data.dat."""
    rows = open(os.path.join(run_dir, "time_data.dat")).read().split("\n")[1].split()
    return float(rows[2])


if args.repeat > 0:
    root = os.path.normpath(os.path.join(burn.HERE, "..", ".."))  # mfc.sh resolves build/ against the working directory
    result["grind_ns_per_gp_eq_rhs"] = {}
    for kind in ("truth", "surrogate"):
        run_dir = os.path.join(burn.HERE, "runs", kind)
        times = []
        for _ in range(args.repeat):
            subprocess.run(["./mfc.sh", "run", os.path.join(run_dir, "case.py"), "-t", "simulation", "--no-mpi", "--no-build"], cwd=root, check=True, capture_output=True, env=env)
            times.append(grind(run_dir))
        result["grind_ns_per_gp_eq_rhs"][kind] = {"best": min(times), "all": times}
        print(kind, "grind ns/gp/eq/rhs:", times)
    g = result["grind_ns_per_gp_eq_rhs"]
    result["grind_ratio"] = g["surrogate"]["best"] / g["truth"]["best"]

with open(os.path.join(burn.HERE, "results", "bench.json"), "w") as f:
    json.dump(result, f, indent=2)
print(json.dumps(result, indent=2))
