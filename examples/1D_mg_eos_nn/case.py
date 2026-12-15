#!/usr/bin/env python3
"""The symmetric Mie-Gruneisen impact of ../1D_mg_impact with a cubic Hugoniot fit, optionally with a learned equation of state.

The slabs close at speed U and each is brought to rest by a shock whose state lies on the Hugoniot u_s = c0 + s u_p + s2 u_p^2
+ s3 u_p^3. With s2 or s3 set, MFC's s_reference_curve finds u_p by an eight-step Newton solve in every call, the expensive
evaluation --model replaces: nn_eos takes fluid 1's (Gamma, Pi, dPi/drho, dGamma/drho) from the ONNX model (train.py) instead.
Probes in the left slab, which the shock never reaches, and in the shocked plateau record the pressure simulation computes
there (check.py).
"""

import argparse
import json
import os
import subprocess
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("-N", type=int, default=800)
parser.add_argument("--U", type=float, default=1.0, help="Closing speed of the two slabs.")
parser.add_argument("--s2", type=float, default=0.3, help="Quadratic Hugoniot coefficient (MFC's convergence check uses 0.3).")
parser.add_argument("--s3", type=float, default=0.05, help="Cubic Hugoniot coefficient (the check uses 0.05).")
parser.add_argument("--model", help="Use this ONNX equation of state (train.py's export) for fluid 1.")
args, _ = parser.parse_known_args()

here = os.path.dirname(os.path.abspath(__file__))
impact = os.path.join(here, "..", "1D_mg_impact", "case.py")
case = json.loads(subprocess.check_output([sys.executable, impact, "-N", str(args.N), "--U", str(args.U), "--s2", str(args.s2), "--s3", str(args.s3)]))
case.update({"probe_wrt": "T", "num_probes": 2, "probe(1)%x": 0.1, "probe(2)%x": 0.45, "fd_order": 1})  # ambient; shocked plateau
case["t_step_save"] = 20  # probes write every step; a save every 20 lets check.py compare them on the same state
if args.model:
    case.update({"nn_eos": "T", "nn_eos_fluid": 1, "nn_model_file": os.path.abspath(os.path.join(here, args.model))})
print(json.dumps(case))
