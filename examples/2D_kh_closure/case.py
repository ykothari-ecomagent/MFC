#!/usr/bin/env python3
"""The shipped 2D_kelvin_helmholtz case at a chosen grid: the base flow for the learned mixing-viscosity study.

Everything comes from ../2D_kelvin_helmholtz/case.py except the grid and the number of saves. -N counts cells per side
(the shipped case has 513); powers of two let a fine run be box-filtered onto a coarse grid exactly.
"""

import argparse
import json
import os
import subprocess
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("-N", type=int, default=512, help="Cells per side.")
parser.add_argument("--saves", type=int, default=20, help="Saves over the run (the shipped case writes 100).")
parser.add_argument("--model", help="Add this learned correction (train.py's ONNX export) to the RHS.")
parser.add_argument("--stencil", type=int, default=1, help="The model's neighbourhood half-width (nn_stencil; the CNN uses 2).")
parser.add_argument("--riemann", choices=["hll", "hllc"], default="hll", help="Riemann solver (the shipped case uses HLL).")
parser.add_argument("--Re", type=float, help="Viscous variant: smooth tanh layers of thickness 0.05 and viscosity 1/Re in both fluids.")
parser.add_argument("--tend", type=float, help="End time (the shipped case stops at 1).")
parser.add_argument("--heldout", action="store_true", help="Viscous variant only: a different seed perturbation (modes 1 and 2, other phases) for testing.")
args, _ = parser.parse_known_args()

here = os.path.dirname(os.path.abspath(__file__))
case = json.loads(subprocess.check_output([sys.executable, os.path.join(here, "..", "2D_kelvin_helmholtz", "case.py")]))
case["m"] = case["n"] = args.N - 1
case["t_stop"] = args.tend or case["t_stop"]
case["t_save"] = case["t_stop"] / args.saves
case["riemann_solver"] = args.riemann
if args.Re:
    # Without viscosity the fine structure never converges with the grid (Lecoanet et al. 2016), so there is no truth to train
    # against. This variant smooths the shipped case's jumps into tanh layers, as they do, and keeps everything else: densities
    # 1 and 2, velocities -0.5 and 0.5, and hcid 207's perturbation, now written out because one smooth patch replaces two.
    eps, a, sig = 1e-6, 0.05, 0.05 / 2**0.5
    lower, upper = (f"exp(-(y - {y0})**2/(2*{sig}**2))" for y0 in (0.25, 0.75))
    vel_y = f"0.1*sin(4*pi*x)*({lower} + {upper})"
    if args.heldout:  # half the amplitude, and each layer seeded with one and two wavelengths at its own phases
        vel_y = f"0.05*(sin(2*pi*x) + sin(4*pi*x + 1.3))*{lower} + 0.05*(sin(2*pi*x + 2.1) + sin(4*pi*x))*{upper}"
    band = f"0.5*(tanh((y - 0.25)/{a}) - tanh((y - 0.75)/{a}))"  # 0 outside the strip, 1 inside
    alpha2 = f"({eps} + {1 - 2 * eps}*{band})"
    for key in [k for k in case if k.startswith("patch_icpp(")]:
        del case[key]
    case.update({"num_patches": 1, "viscous": "T", "fluid_pp(1)%Re(1)": args.Re, "fluid_pp(2)%Re(1)": args.Re})
    case.update(
        {
            f"patch_icpp(1)%{k}": v
            for k, v in {
                "geometry": 3,
                "x_centroid": 0.5,
                "y_centroid": 0.5,
                "length_x": 1.0,
                "length_y": 1.0,
                "pres": 2.5,
                "alpha(1)": f"1 - {alpha2}",
                "alpha(2)": alpha2,
                "alpha_rho(1)": f"1 - {alpha2}",
                "alpha_rho(2)": f"2*{alpha2}",
                "vel(1)": f"-0.5 + {band}",
                "vel(2)": vel_y,
            }.items()
        }
    )
if args.model:
    # Reads (u, v, alpha_1) over the cells within --stencil of each cell; corrects the RHS of (rho u, rho v, E). See train.py.
    case.update({"nn_source": "T", "nn_model_file": os.path.abspath(os.path.join(here, args.model)), "nn_stencil": args.stencil})
    case.update({f"nn_in({j})": i for j, i in enumerate((3, 4, 6), 1)})
    case.update({f"nn_out({j})": i for j, i in enumerate((3, 4, 5), 1)})
print(json.dumps(case))
