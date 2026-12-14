#!/usr/bin/env python3
"""Check that MFC applies the correction exactly as train.py computes it: same neighbourhood inputs, same order, same outputs.

    python3 check_wiring.py runs/truth512/targets128.npz [--run N128_cnn --model correction_cnn.onnx --stencil 2]

Starts the plain coarse solver (runs/N128) and the corrected one (runs/<run>, default N128_nn) from the same filtered save and
advances both by one tiny step. Their difference over that step is the correction MFC applied, which must match onnxruntime
evaluating the model on train.py's features of the same state.
"""

import argparse
import os

import numpy as np
import onnxruntime as ort
from targets import simulation_binary, step
from train import OUTPUTS, features

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", help="targets<N>.npz from targets.py")
    parser.add_argument("--save", type=int, default=60, help="Filtered save to start from (mid roll-up by default).")
    parser.add_argument("--run", default="N128_nn", help="The corrected run (its run.log names the executable).")
    parser.add_argument("--model", default="correction.onnx")
    parser.add_argument("--stencil", type=int, default=1, help="The model's neighbourhood half-width (case.py's --stencil).")
    args = parser.parse_args()

    q0 = np.load(args.data)["q"][args.save]
    n, tau = q0.shape[-1], 1e-7
    work = os.path.join(HERE, "runs", "wiring")
    q = {}
    for run in ("N128", args.run):
        d = os.path.join(HERE, "runs", run)
        q[run] = step((0, q0, tau, simulation_binary(os.path.join(d, "run.log")), d, os.path.join(work, run)))[1]
    applied = ((q[args.run] - q["N128"]) / tau)[list(OUTPUTS)].reshape(len(OUTPUTS), -1).T

    session = ort.InferenceSession(os.path.join(HERE, args.model))
    x = features(q0[None], args.stencil).astype(np.float32)
    expected = np.concatenate([session.run(None, {"x": row[None]})[0] for row in x])  # roseNNa needs a fixed batch of 1
    err = np.abs(applied - expected).max(0) / np.abs(expected).max(0)
    print(f"max |MFC - onnxruntime| / max |correction|  (rho u, rho v, E): {err}")
    raise SystemExit(0 if err.max() < 1e-3 else 1)


if __name__ == "__main__":
    main()
