#!/usr/bin/env python3
"""Train a network to stand in for the Mie-Gruneisen equation of state of case.py, and export it as eos.onnx for nn_eos.

    python3 train.py

The network maps density to the four coefficients MFC's s_eos_coefficients returns, Gamma, Pi, dPi/drho and dGamma/drho of
rho e = Gamma(rho) p + Pi(rho), for fluid 1 of case.py (its Hugoniot with the cubic fit, Gruneisen coefficient and rho0). Its
training data are those coefficients from toolchain/mfc/eos.py, the Python twin of MFC's reference curves, at densities from
slight release up past the shocked state of the fastest impact (--umax); no simulation is needed. Input and output scaling are
folded into the first and last layers, so MFC passes the raw density and gets the raw coefficients.
"""

import argparse
import copy
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np
import torch
from torch import nn

torch.set_default_dtype(torch.float64)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")


def mfc_eos():
    """toolchain/mfc/eos.py, loaded on its own (it imports nothing from the mfc package)."""
    spec = importlib.util.spec_from_file_location("mfc_eos", os.path.join(ROOT, "toolchain", "mfc", "eos.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fluid(extra=()):
    """Fluid 1's Mie-Gruneisen parameters from case.py: rho0, c0, s, Gruneisen, its slope a, s2, s3."""
    cfg = json.loads(subprocess.check_output([sys.executable, os.path.join(HERE, "case.py"), *extra]))
    get = lambda k, d=None: float(cfg.get(f"fluid_pp(1)%mg_{k}", d))  # noqa: E731
    return dict(rho0=get("rho0"), c0=get("c0"), s=get("s"), gruneisen=get("gruneisen"), gruneisen_a=get("gruneisen_a", 0.0), s2=get("s2", 0.0), s3=get("s3", 0.0))


def coefficients(eos, rho, f):
    return np.array([eos.eos_coefficients(r, **f) for r in rho])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--umax", type=float, default=1.5, help="Fastest closing speed to cover (case.py's default U is 1).")
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--iters", type=int, default=6000)
    parser.add_argument("--out", default=os.path.join(HERE, "eos.onnx"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)

    eos, f = mfc_eos(), fluid()
    _, rho_hi = eos.hugoniot_state(0.5 * args.umax, f["rho0"], f["c0"], f["s"], f["s2"], f["s3"])
    rho = np.linspace(0.95 * f["rho0"], 1.05 * rho_hi, 20001)
    y = coefficients(eos, rho, f)
    mx, sx = rho.mean(), rho.std()
    my, sy = y.mean(0), np.where(y.std(0) > 0, y.std(0), 1.0)  # Gamma is constant when the Gruneisen slope is 0

    net = nn.Sequential(nn.Linear(1, args.width), nn.Tanh(), nn.Linear(args.width, args.width), nn.Tanh(), nn.Linear(args.width, 4))
    xt, yt = torch.tensor((rho[:, None] - mx) / sx), torch.tensor((y - my) / sy)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.iters)
    for it in range(args.iters):
        loss = ((net(xt) - yt) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if it % 1500 == 1499:
            print(f"iter {it + 1:5d}  loss (scaled) {loss.item():.3e}")

    with torch.no_grad():  # fold: net((rho - mx) / sx) * sy + my
        first, last = net[0], net[-1]
        first.bias -= first.weight[:, 0] * mx / sx
        first.weight /= sx
        last.weight *= torch.tensor(sy)[:, None]
        last.bias.copy_(last.bias * torch.tensor(sy) + torch.tensor(my))
    # Single-precision weights, as rosenna verify's onnxruntime reference needs (MFC still computes in double). Pin the model to the
    # exact coefficients at rho0: the slabs' ambient pressure (1e-3) is far below Pi's scale, so an error in Pi there that is
    # negligible on the Hugoniot would swamp it. Shifting the last layer's biases makes rho0 exact at no cost.
    net32 = copy.deepcopy(net).float()
    with torch.no_grad():
        at_rho0 = net32(torch.tensor([[f["rho0"]]], dtype=torch.float32))[0]
        net32[-1].bias -= at_rho0 - torch.tensor(coefficients(eos, [f["rho0"]], f)[0], dtype=torch.float32)
        err = np.abs(net32(torch.tensor(rho[:, None], dtype=torch.float32)).double().numpy() - y)
    names = ("Gamma", "Pi", "dPi/drho", "dGamma/drho")
    print(f"\ndensity {rho[0]:.3f} to {rho[-1]:.3f}; largest absolute error: " + ", ".join(f"{n} {e:.2e}" for n, e in zip(names, err.max(0))))
    torch.onnx.export(net32, torch.zeros(1, 1, dtype=torch.float32), args.out, input_names=["rho"], output_names=["coefficients"], opset_version=17, dynamo=False)
    np.save(os.path.splitext(args.out)[0] + "_verify_inputs.npy", np.random.default_rng(0).uniform(rho[0], rho[-1], (256, 1)))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
