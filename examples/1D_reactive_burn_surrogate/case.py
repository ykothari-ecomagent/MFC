#!/usr/bin/env python3
# The 1D_reactive_burn detonation with its burn source either computed (truth) or replaced by a learned
# surrogate (--surrogate): reactive_burn off, and nn_source adds the ONNX model's outputs to the RHS.
# See README.md; train.py writes burn_rate.onnx.
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

parser = argparse.ArgumentParser(prog="1D_reactive_burn_surrogate")
parser.add_argument("--mfc", type=json.loads, default="{}", metavar="DICT", help="MFC toolchain state.")
parser.add_argument("--res", type=float, default=0.5, help="Resolution multiplier: m=3000*res.")
parser.add_argument("--tend", type=float, default=8.0e-6, help="Physical end time [s].")
parser.add_argument("--frames", type=int, default=40, help="Number of saved output frames.")
parser.add_argument("--surrogate", action="store_true", help="Replace the burn source with nn_model_file.")
parser.add_argument("--model", default=os.path.join(HERE, "burn_rate.onnx"), help="ONNX surrogate.")
parser.add_argument("--limit", choices=["all", "volume"], default="all", help="Outputs nn_out_positive limits: all, or the volume fractions only.")
args = parser.parse_args()

base = os.path.join(HERE, "..", "1D_reactive_burn", "case.py")
cmd = [sys.executable, base, "--res", str(args.res), "--tend", str(args.tend), "--frames", str(args.frames)]
case = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
case["parallel_io"] = "F"
case["run_time_info"] = "F"

if args.surrogate:
    # 1D, 5-equation, two fluids: cont 1-2 (alpha_rho), mom 3, E 4 (p in primitives), adv 5-6 (alpha).
    # Inputs: alpha_rho_1, alpha_rho_2, p, alpha_2. Outputs: d(alpha_rho_1, alpha_rho_2, alpha_1, alpha_2)/dt.
    # nn_out_positive limits the source where it would drive one of those negative within a step; --limit volume
    # leaves the partial densities free to go negative, as the truth's reactant density does.
    case["reactive_burn"] = "F"
    case["nn_source"] = "T"
    case["nn_model_file"] = os.path.abspath(args.model)
    for j, idx in enumerate([1, 2, 4, 6], start=1):
        case[f"nn_in({j})"] = idx
    for j, idx in enumerate([1, 2, 5, 6], start=1):
        case[f"nn_out({j})"] = idx
        case[f"nn_out_positive({j})"] = "T" if args.limit == "all" or idx >= 5 else "F"

if __name__ == "__main__":
    print(json.dumps(case))
