#!/usr/bin/env python3
"""A uniform, dilute bubbly liquid under a step in ambient pressure, solved with QBMM: the case of Bryngelson, Charalampopoulos,
Sapsis & Colonius (2020, Int. J. Multiphase Flow 127, 103262), in MFC, with an optional LSTM correction of the moment equations.

One bubble size (R0 = 1), isothermal Rayleigh-Plesset bubbles without viscosity or surface tension, and a Gaussian initial
population in (R, Rdot) with the paper's variances 0.01 and 0.05. Lengths are in R0, pressures in the bubbles' equilibrium
pressure, density in the liquid's, so the bubbles obey R R'' + 1.5 R'^2 = R^-3 - p. The liquid pressure p = 1/ratio, ratio being
the paper's p_o/p_inf. The domain is periodic and every cell is identical, so each cell is the zero-dimensional problem; the void
fraction is small enough (1e-8) that the bubbles barely move the liquid pressure.

--model adds an ONNX LSTM (train.py) through nn_source: it reads p, n and the moments mu10, mu01, mu20, mu11, mu02, carries its
(h, c) per cell, and adds n * (its correction to d mu / dt) to the conservative mu01, mu11 and mu02 equations.
"""

import argparse
import json
import math
import os

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--ratio", type=float, default=0.5, help="p_o/p_inf: bubble equilibrium over liquid pressure (default 0.5).")
parser.add_argument("--dt", type=float, default=5e-4, help="Fixed time step, also the LSTM's step (default 5e-4).")
parser.add_argument("--tend", type=float, default=10.0, help="End time (default 10).")
parser.add_argument("--save", type=int, default=20, help="Steps between saves (default 20).")
parser.add_argument("--model", help="Add this ONNX LSTM correction (train.py's export).")
parser.add_argument("--hidden", type=int, default=32, help="The LSTM's hidden size, so nn_state = 2 * hidden (default 32).")
args, _ = parser.parse_known_args()

GAM_L, PI_INF_L, P0 = 7.1, 306.0e6, 101325.0  # water (stiffened gas) with the bubbles' equilibrium pressure at 1 atm
ALPHA0, CELLS, DX = 1.0e-8, 31, 10.0
steps = round(args.tend / args.dt)

case = {
    "run_time_info": "F",
    "x_domain%beg": 0.0,
    "x_domain%end": CELLS * DX,
    "m": CELLS - 1,
    "n": 0,
    "p": 0,
    "dt": args.dt,
    "t_step_start": 0,
    "t_step_stop": steps,
    "t_step_save": args.save,
    "num_patches": 1,
    "model_eqns": "5eq",
    "num_fluids": 1,
    "mpp_lim": "F",
    "time_stepper": "rk3",
    "weno_order": 5,
    "weno_eps": 1.0e-16,
    "riemann_solver": "hllc",
    "wave_speeds": "direct",
    "avg_state": "arithmetic",
    "bc_x%beg": -1,
    "bc_x%end": -1,
    "format": "silo",
    "precision": "double",
    "parallel_io": "T",
    "patch_icpp(1)%geometry": 1,
    "patch_icpp(1)%x_centroid": 0.5 * CELLS * DX,
    "patch_icpp(1)%length_x": CELLS * DX,
    "patch_icpp(1)%vel(1)": 0.0,
    "patch_icpp(1)%pres": 1.0 / args.ratio,
    "patch_icpp(1)%alpha_rho(1)": 1.0,
    "patch_icpp(1)%alpha(1)": ALPHA0,
    "patch_icpp(1)%r0": 1.0,
    "patch_icpp(1)%v0": 0.0,
    "bubbles_euler": "T",
    "bubble_model": "rayleigh_plesset",
    "polytropic": "T",
    "polydisperse": "F",
    "nb": 1,
    "qbmm": "T",
    "dist_type": 1,
    "sigR": 0.1,
    "sigV": math.sqrt(0.05),
    "rhoRV": 0.0,
    "bub_pp%R0ref": 1.0,
    "bub_pp%p0ref": 1.0,
    "bub_pp%rho0ref": 1.0,
    "bub_pp%pv": 0.0,
    "bub_pp%gam_g": 1.0,
    "bub_pp%mu_l": 0.0,
    "fluid_pp(1)%gamma": 1.0 / (GAM_L - 1.0),
    "fluid_pp(1)%eos": "stiffened_gas",
    "fluid_pp(1)%pi_inf": GAM_L * (PI_INF_L / P0) / (GAM_L - 1.0),
}
if args.model:
    # 1D layout: alpha_rho = 1, u = 2, p = 3, alpha = 4, then n, mu10, mu01, mu20, mu11, mu02 = 5..10 (q_prim(5) is n itself)
    case.update({"nn_source": "T", "nn_model_file": os.path.abspath(args.model), "nn_state": 2 * args.hidden})
    case.update({f"nn_in({j})": i for j, i in enumerate((3, 5, 6, 7, 8, 9, 10), 1)})
    case.update({f"nn_out({j})": i for j, i in enumerate((7, 9, 10), 1)})  # mu01, mu11, mu02: the moments with closure error
print(json.dumps(case))
