#!/usr/bin/env python3
"""A planar 2D drop under the balanced-force surface tension model (surface_tension_model = 2): the base case for a learned curvature.

This is the drop of MFC's own checks (toolchain/mfc/test/cases.py: _planar_drop, used by run_csf_static_drop and
run_csf_drop_period): radius R at the centre of [-2, 2]^2 with reflective walls, 5-equation model, HLLC/WENO5, started at its
Laplace pressure 1 + sigma/R. At rest it should stay at rest, so the spurious currents measure the curvature's error; with --mode2
it starts as r = R (1 + 0.05 cos 2 theta) and oscillates with Rayleigh's period.
"""

import argparse
import json
import os

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("-N", type=int, default=52, help="Cells per side (52 gives the checks' 13 cells per radius at R = 1).")
parser.add_argument("--R", type=float, default=1.0, help="Drop radius.")
parser.add_argument("--steps", type=int, default=400, help="Time steps (dt = 3.8e-3 at N = 52, scaled with 1/N).")
parser.add_argument("--saves", type=int, default=10)
parser.add_argument("--mode2", action="store_true", help="Start in a mode-2 shape (the period check) instead of at rest.")
parser.add_argument("--model", help="Take the curvature from this ONNX model (train.py's export) through nn_curvature.")
args, _ = parser.parse_known_args()

eps, sigma = 1e-9, 0.05
case = {
    "run_time_info": "T",
    "x_domain%beg": -2.0,
    "x_domain%end": 2.0,
    "y_domain%beg": -2.0,
    "y_domain%end": 2.0,
    "m": args.N - 1,
    "n": args.N - 1,
    "p": 0,
    "cyl_coord": "F",
    "dt": 3.8e-3 * 52 / args.N,
    "t_step_start": 0,
    "t_step_stop": args.steps,
    "t_step_save": max(1, args.steps // args.saves),
    "bc_x%beg": -3,
    "bc_x%end": -3,
    "bc_y%beg": -3,
    "bc_y%end": -3,
    "num_patches": 2,
    "num_fluids": 2,
    "model_eqns": 2,
    "mpp_lim": "F",
    "mixture_err": "T",
    "time_stepper": 3,
    "weno_order": 5,
    "weno_eps": 1.0e-16,
    "mapped_weno": "T",
    "mp_weno": "T",
    "weno_avg": "T",
    "riemann_solver": 2,
    "wave_speeds": 1,
    "avg_state": 2,
    "format": 1,
    "precision": 2,
    "parallel_io": "T",
    "prim_vars_wrt": "T",
    "cf_wrt": "T",
    "surface_tension": "T",
    "surface_tension_model": 2,
    "sigma": sigma,
    "fluid_pp(1)%eos": "stiffened_gas",
    "fluid_pp(1)%gamma": 1.0 / 3.4,
    "fluid_pp(1)%pi_inf": 4.4 / 3.4,
    "fluid_pp(2)%eos": "ideal_gas",
    "fluid_pp(2)%gamma": 2.5,
    # Surrounding gas, density 0.1
    "patch_icpp(1)%geometry": 3,
    "patch_icpp(1)%x_centroid": 0.0,
    "patch_icpp(1)%y_centroid": 0.0,
    "patch_icpp(1)%length_x": 8.0,
    "patch_icpp(1)%length_y": 8.0,
    "patch_icpp(1)%pres": 1.0,
    "patch_icpp(1)%alpha_rho(1)": eps,
    "patch_icpp(1)%alpha_rho(2)": 0.1 * (1.0 - eps),
    "patch_icpp(1)%alpha(1)": eps,
    "patch_icpp(1)%alpha(2)": 1.0 - eps,
    "patch_icpp(1)%cf_val": 0,
    # The drop, density 1, smoothed over about a cell (eta = 1/2 - tanh(0.95 (r - R)/dx)/2) and at its Laplace pressure
    "patch_icpp(2)%geometry": 2,
    "patch_icpp(2)%x_centroid": 0.0,
    "patch_icpp(2)%y_centroid": 0.0,
    "patch_icpp(2)%radius": args.R,
    "patch_icpp(2)%alter_patch(1)": "T",
    "patch_icpp(2)%smoothen": "T",
    "patch_icpp(2)%smooth_patch_id": 1,
    "patch_icpp(2)%smooth_coeff": 0.95,
    "patch_icpp(2)%pres": 1.0 + sigma / args.R,
    "patch_icpp(2)%alpha_rho(1)": 1.0 - eps,
    "patch_icpp(2)%alpha_rho(2)": 0.1 * eps,
    "patch_icpp(2)%alpha(1)": 1.0 - eps,
    "patch_icpp(2)%alpha(2)": eps,
    "patch_icpp(2)%cf_val": 1,
    **{f"patch_icpp({i})%vel({d})": 0.0 for i in (1, 2) for d in (1, 2)},
}
if args.mode2:
    case.update({"patch_icpp(2)%geometry": 13, "patch_icpp(2)%fourier_cos(2)": 0.05})
if args.model:  # the network reads the 9x9 block of c around each cell (curvature.R_STENCIL)
    case.update({"nn_curvature": "T", "nn_model_file": os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), args.model)), "nn_stencil": 4})
print(json.dumps(case))
