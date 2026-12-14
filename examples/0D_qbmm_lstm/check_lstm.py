#!/usr/bin/env python3
"""Check that MFC runs the LSTM exactly as trained: MFC + LSTM against qbmm.py's copy + the same LSTM, save by save.

    python3 check_lstm.py runs/lstm_r0.5 [--model lstm.onnx]

Loads the weights MFC compiled in (the ONNX file) into train.py's Corrector, runs it inside qbmm.py's copy of MFC's QBMM step
from the run's own initial state (every stage adds the correction, the (h, c) state advancing once per step from the step's
starting state, as nn_source does), and reports the largest difference from MFC's saved moments. Also prints the errors of plain
QBMM and QBMM + LSTM against the Monte Carlo truth, for context.
"""

import argparse
import os

import numpy as np
import onnx
import torch
from moments import load
from onnx import numpy_helper
from qbmm import energy_of, step
from train import Corrector, error, rollout

torch.set_default_dtype(torch.float64)
HERE = os.path.dirname(os.path.abspath(__file__))


def from_onnx(path):
    """train.Corrector with the ONNX file's weights (float64 copies of what MFC compiled in)."""
    graph = onnx.load(path).graph
    w = {i.name: torch.tensor(numpy_helper.to_array(i).astype(np.float64)) for i in graph.initializer}
    lstm = next(node for node in graph.node if node.op_type == "LSTM")
    wx, rh, b = (w[name] for name in lstm.input[1:4])
    hidden = rh.shape[-1]
    model = Corrector(hidden, torch.zeros(6), torch.ones(6), torch.ones(3))
    gates = lambda a: torch.cat([a[k * hidden : (k + 1) * hidden] for k in (0, 2, 3, 1)])  # ONNX i, o, f, c -> torch i, f, g, o  # noqa: E731
    with torch.no_grad():
        model.scale.weight.copy_(w["scale.weight"])
        model.scale.bias.copy_(w["scale.bias"])
        model.head.weight.copy_(w["head.weight"])
        model.head.bias.copy_(w["head.bias"])
        model.lstm.weight_ih_l0.copy_(gates(wx[0]))
        model.lstm.weight_hh_l0.copy_(gates(rh[0]))
        model.lstm.bias_ih_l0.copy_(gates(b[0, : 4 * hidden]))
        model.lstm.bias_hh_l0.copy_(gates(b[0, 4 * hidden :]))
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--model", default=os.path.join(HERE, "lstm.onnx"))
    parser.add_argument("--every", type=int, default=20, help="Steps between the run's saves (case.py's --save).")
    args = parser.parse_args()

    t, n, mu_mfc, p, alpha = load(args.run)
    dt = (t[1] - t[0]) / args.every
    steps = (len(t) - 1) * args.every
    mu0, a0 = torch.tensor(mu_mfc[:1]), torch.tensor(alpha[:1])
    energy = energy_of(torch.tensor(p[:1]), a0)
    model = from_onnx(args.model)
    with torch.no_grad():
        traj, _ = rollout(model, mu0, a0, n[0], energy, dt, steps, None)
        base, m, a = [], mu0, a0
        for _ in range(steps):
            m, a = step(m, a, n[0], energy, dt)
            base.append(m)
    copy = torch.cat([mu0, traj[args.every - 1 :: args.every, 0]]).numpy()
    base = torch.cat([mu0, torch.stack(base)[args.every - 1 :: args.every, 0]]).numpy()
    diff = np.abs(copy - mu_mfc).max(0) / np.abs(mu_mfc).max(0)
    print(f"{args.run}: max |MFC + LSTM - copy + LSTM| / max |mu|, per moment (mu10 mu01 mu20 mu11 mu02): {np.array2string(diff, precision=2)}")

    ratio = float(np.round(1.0 / p[0], 6))
    mc = np.load(os.path.join(HERE, "data", f"mc_r{ratio:g}.npz"))
    truth = mc["mu"][:: args.every][: len(t)]
    print(
        f"  vs Monte Carlo (RMS error / RMS change; mu01 mu11 mu02): plain QBMM {np.array2string(error(torch.tensor(base), torch.tensor(truth)).numpy()[[1, 3, 4]], precision=3)}"
        f", MFC + LSTM {np.array2string(error(torch.tensor(mu_mfc), torch.tensor(truth)).numpy()[[1, 3, 4]], precision=3)}"
    )


if __name__ == "__main__":
    main()
