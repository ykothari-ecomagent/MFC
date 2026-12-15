#!/usr/bin/env python3
"""2D_rayleigh_taylor with its gravity source computed by MFC (truth) or by an ONNX model through nn_source.

Everything comes from ../2D_rayleigh_taylor/case.py; -N, --tend and --saves pass through. With --model, bf_y is off and the
model, compiled in through roseNNa, adds gravity in every cell: it reads the primitives (alpha_rho_1, alpha_rho_2, v) and its
two outputs, rho g and rho v g, go to the RHS of the y-momentum and total-energy equations.
"""

import argparse
import json
import os
import subprocess
import sys

NN_IN = (1, 2, 4)  # 6-equation model, 2 fluids, 2D primitives: alpha_rho_1, alpha_rho_2, u, v, ...
NN_OUT = (4, 5)  # conserved equations: rho v (y-momentum), E

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("-N", type=int, default=32, help="Cells per wavelength (the shipped default is 200).")
parser.add_argument("--tend", type=float, default=2.0, help="End time [s] (the shipped default).")
parser.add_argument("--saves", type=int, default=200, help="Number of saves (one per 0.01 s at the default end time).")
parser.add_argument("--model", help="ONNX gravity model, relative to this directory; omit for MFC's own gravity.")
args, _ = parser.parse_known_args()

here = os.path.dirname(os.path.abspath(__file__))
shipped = os.path.join(here, "..", "2D_rayleigh_taylor", "case.py")
case = json.loads(subprocess.check_output([sys.executable, shipped, "-N", str(args.N), "--tend", str(args.tend), "--saves", str(args.saves)]))

if args.model:
    for key in ("bf_y", "g_y", "k_y", "w_y", "p_y"):
        case.pop(key)
    case["nn_source"] = "T"
    case["nn_model_file"] = os.path.join(here, args.model)
    for j, idx in enumerate(NN_IN, 1):
        case[f"nn_in({j})"] = idx
    for j, idx in enumerate(NN_OUT, 1):
        case[f"nn_out({j})"] = idx
        case[f"nn_out_positive({j})"] = "F"

print(json.dumps(case))
