#!/usr/bin/env python3
"""Train the gravity surrogate for 2D_rayleigh_taylor_surrogate; writes gravity.onnx (learned) and exact.onnx (control).

MFC's gravity (m_body_forces, bf_y) adds in every cell
    rho g      to the y-momentum equation, rho = alpha_rho_1 + alpha_rho_2
    rho v g    to the total-energy equation
gravity.onnx is a plain MLP from (alpha_rho_1, alpha_rho_2, v) to those two sources. It never sees the formula, only samples
of it. exact.onnx computes the formula itself with fixed weights (two linear maps and a product), so a run with it separates
what the hook changes from what the training loses.

States: a random draw from every cell of every save of runs/truth, plus random states over a box 10% wider than the run's ranges. Input and
output scaling are folded into the first and last layers: MFC passes raw primitives and receives raw sources.

    build/venv/bin/python train.py      (needs torch and onnx)
"""

import argparse
import glob
import os
import re

import numpy as np
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
TRUTH = os.path.join(HERE, "runs", "truth")

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--hidden", type=int, default=32, help="Width of the two hidden layers.")
parser.add_argument("--n-run", type=int, default=300_000, help="Truth-run states, drawn at random from every cell of every save.")
parser.add_argument("--n-box", type=int, default=200_000, help="Random states over the widened box.")
parser.add_argument("--adam", type=int, default=3000, help="Adam iterations (full batch).")
parser.add_argument("--lbfgs", type=int, default=100, help="L-BFGS iterations after Adam.")
args = parser.parse_args()
torch.manual_seed(0)
rng = np.random.default_rng(0)


def read_inp(d):
    out = {}
    for name in ("pre_process.inp", "simulation.inp"):
        for line in open(os.path.join(d, name)):
            match = re.match(r"\s*([^=\s]+)\s*=\s*(\S+)", line)
            if match:
                out[match.group(1)] = match.group(2).strip("'\",")
    return out


def truth_states():
    """(alpha_rho_1, alpha_rho_2, v) of every cell of every save of the truth run."""
    inp = read_inp(TRUTH)
    cells = (int(inp["m"]) + 1) * (int(inp["n"]) + 1)
    rows = []
    for f in glob.glob(os.path.join(TRUTH, "restart_data", "lustre_*.dat")):
        if re.search(r"lustre_\d+\.dat$", f):
            q = np.fromfile(f, dtype=np.float64)
            q = q.reshape(q.size // cells, cells)  # conserved variables, one row each
            rows.append(np.stack([q[0], q[1], q[3] / (q[0] + q[1])], axis=1))
    return np.concatenate(rows), float(inp["g_y"])


def label(x, g):
    rho = x[:, 0] + x[:, 1]
    return np.stack([rho * g, rho * x[:, 2] * g], axis=1)


all_states, g = truth_states()
run = all_states[rng.choice(len(all_states), min(args.n_run, len(all_states)), replace=False)]
lo, hi = run.min(axis=0), run.max(axis=0)
lo, hi = lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo)
box = lo + (hi - lo) * rng.random((args.n_box, 3))
n_test = args.n_box // 5
x_train = np.concatenate([run, box[n_test:]])
x_test = box[:n_test]
y_train, y_test = label(x_train, g), label(x_test, g)
sx, sy = np.abs(np.concatenate([lo[None], hi[None]])).max(axis=0), np.abs(y_train).max(axis=0)
print(
    f"{len(run)} truth states + {args.n_box - n_test} random (+ {n_test} held out); "
    f"alpha_rho_1 in [{lo[0]:.3g}, {hi[0]:.3g}], alpha_rho_2 in [{lo[1]:.3g}, {hi[1]:.3g}], v in [{lo[2]:.3g}, {hi[2]:.3g}] m/s, g = {g}"
)

torch.set_default_dtype(torch.float64)
net = nn.Sequential(nn.Linear(3, args.hidden), nn.Tanh(), nn.Linear(args.hidden, args.hidden), nn.Tanh(), nn.Linear(args.hidden, 2))
X, Y = torch.tensor(x_train / sx), torch.tensor(y_train / sy)

opt = torch.optim.Adam(net.parameters(), lr=3e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.adam)
for it in range(args.adam):
    loss = ((net(X) - Y) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    sched.step()
    if it % 1000 == 0:
        print(f"adam {it:5d}  rms {loss.item() ** 0.5:.3e}")

opt = torch.optim.LBFGS(net.parameters(), lr=1.0, max_iter=args.lbfgs, history_size=50, line_search_fn="strong_wolfe")


def closure():
    opt.zero_grad()
    loss = ((net(X) - Y) ** 2).mean()
    loss.backward()
    return loss


opt.step(closure)
print(f"lbfgs        rms {closure().item() ** 0.5:.3e}  (relative to the largest source)")

# Fold the scaling in: the first layer reads raw primitives, the last writes raw sources
with torch.no_grad():
    net[0].weight /= torch.tensor(sx)
    net[-1].weight *= torch.tensor(sy)[:, None]
    net[-1].bias *= torch.tensor(sy)


class Exact(nn.Module):
    """rho g and (rho g) v with fixed weights: the formula itself."""

    def __init__(self):
        super().__init__()
        self.rho_g = nn.Linear(3, 1, bias=False)
        self.v = nn.Linear(3, 1, bias=False)
        with torch.no_grad():
            self.rho_g.weight[:] = torch.tensor([[g, g, 0.0]])
            self.v.weight[:] = torch.tensor([[0.0, 0.0, 1.0]])

    def forward(self, x):
        rg = self.rho_g(x)
        return torch.cat([rg, rg * self.v(x)], dim=-1)


for model, name in ((net, "gravity.onnx"), (Exact(), "exact.onnx")):
    torch.onnx.export(model.eval(), torch.zeros(1, 3), os.path.join(HERE, name), input_names=["state"], output_names=["source"], opset_version=17, dynamo=False)
    print(f"wrote {name}")


def report(what, x, y):
    with torch.no_grad():
        err = (net(torch.tensor(x)).numpy() - y) / sy
    print(f"{what:>18}: max |error| {np.abs(err).max(axis=0)} rms {np.sqrt((err**2).mean(axis=0))} (fraction of the largest source)")


report("held-out random", x_test, y_test)
report("truth-run states", run, label(run, g))
np.save(os.path.join(HERE, "verify_states.npy"), run[rng.choice(len(run), 4096, replace=False)])
