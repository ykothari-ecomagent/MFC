#!/usr/bin/env python3
"""Check that MFC applies the trained correction exactly as training did: run solver.py from the same initial state with the
exported weights (float32, as roseNNa compiles them) and compare it with MFC's run, save by save.

    python3 check_sitl.py        (after train_sitl.py and eval_sitl.sh)
"""

import os
import sys

import numpy as np
import onnx
import torch
from onnx import numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import solver  # noqa: E402
from growth import load  # noqa: E402
from train_sitl import FieldCorrection  # noqa: E402


def main():
    torch.set_default_dtype(torch.float64)
    # The float32 weights MFC compiled in (normalisation and scale folded in), on the whole field in float64 as roseNNa computes
    weights = {w.name: torch.tensor(numpy_helper.to_array(w), dtype=torch.float64) for w in onnx.load(os.path.join(HERE, "correction_sitl.onnx")).graph.initializer}
    model = FieldCorrection(weights["conv1.weight"].shape[0], [0.0] * 3, [1.0] * 3, [1.0] * 3)
    model.cnn.load_state_dict(weights)

    _, t_mfc, q_mfc = load(os.path.join(HERE, "runs", "sitl_hllc_cnn"))
    q0 = torch.tensor(q_mfc[0])
    with torch.no_grad():
        t_mine, q_mine = solver.rollout(q0, t_stop=3.0, t_save=0.1, correction=model)
    print(f"MFC + CNN vs solver.py + the exported CNN, from the same state ({len(t_mfc) - 1} saves):")
    for k in (1, 2, 5, 10, 20, len(t_mfc) - 1):
        diff = max(float(np.max(np.abs(q_mine[k].numpy()[i] - q_mfc[k][i])) / np.max(np.abs(q_mfc[k][i]))) for i in range(solver.NVAR))
        print(f"  save {k:2d}  t = {t_mfc[k]:.6f} (diff {t_mine[k] - t_mfc[k]:.1e})  max relative difference {diff:.1e}")


if __name__ == "__main__":
    main()
