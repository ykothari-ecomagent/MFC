#!/usr/bin/env python3
"""Train an MLP surrogate for the reactive-burn source and export it as burn_rate.onnx.

States come from the truth run (every cell of every saved frame) plus random states spanning the same
ranges; labels come from the burn rate law (burn.burn_source), standing in for an expensive model.
The exported graph is what MFC runs per cell: inputs (alpha_rho_1, alpha_rho_2, p, alpha_2), outputs the
RHS sources of (alpha_rho_1, alpha_rho_2, alpha_1, alpha_2). The network learns g(state), how fast the
remaining reactant burns; the graph forms the burn rate r = relu(1 - lambda) relu(g), so the burn stops
exactly when the reactant is spent, and the mass transfer m = rho r exactly. A fixed +-1 layer then makes
mass and volume exchange conservative. Input and output scaling are folded into the trained layers.

Needs torch and onnx: python3 train.py
"""

import argparse
import json
import os
import time

import burn
import numpy as np
import torch
from torch import nn

ap = argparse.ArgumentParser()
ap.add_argument("--truth", default=os.path.join(burn.HERE, "runs", "truth"))
ap.add_argument("--out", default=os.path.join(burn.HERE, "burn_rate.onnx"))
ap.add_argument("--width", type=int, default=32)
ap.add_argument("--act", choices=["relu", "tanh"], default="relu")
ap.add_argument("--epochs", type=int, default=400)
ap.add_argument("--n-box", type=int, default=200_000)
ap.add_argument("--n-zone", type=int, default=50_000, help="states jittered around the truth run's reaction zone")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--floor", type=float, default=1e-2, help="relative-error floor, in units of each source's maximum")
ap.add_argument("--margin", type=float, default=2e-3, help="below the ignition pressure, push g below -margin")
ap.add_argument("--meta", default=os.path.join(burn.HERE, "results", "train.json"), help="training summary")
args = ap.parse_args()

rng = np.random.default_rng(args.seed)
torch.manual_seed(args.seed)
c = burn.case_dict()

# States
frames = [burn.read_step(args.truth, s, c) for s in burn.steps(args.truth)]
run = np.concatenate([burn.model_inputs(f) for f in frames])
rho_lo, rho_hi = np.min([f["rho"].min() for f in frames]), np.max([f["rho"].max() for f in frames])
p_lo, p_hi = run[:, 2].min(), run[:, 2].max()


def box(n):
    """Random states over the run's ranges, weighted to the edges of the burn: a fifth at lambda = 0 or 1 or past
    1 (an overshoot, where the source must stay off), a fifth nearly burnt, a third near the ignition pressure."""
    lam = rng.uniform(0, 1, n)
    lam[: n // 10] = 0.0
    lam[n // 10 : n // 5] = np.where(rng.uniform(size=n // 10) < 2 / 3, 1.0, rng.uniform(1, 1.2, n // 10))
    lam[n // 5 : 2 * n // 5] = 1.0 - 10.0 ** rng.uniform(-4, -1, n // 5)
    p = rng.uniform(p_lo, 1.1 * p_hi, n)
    p[n // 5 : n // 5 + n // 3] = rng.uniform(p_lo, 3 * c["rburn%pign"], n // 3)
    rho1, rho2 = rng.uniform(rho_lo, rho_hi, n), rng.uniform(rho_lo, rho_hi, n)
    return np.stack([rho1 * (1 - lam), rho2 * lam, p, lam], axis=1)


zone = burn.in_reaction_zone(run, c)


def near_zone(n):
    """States jittered (+-5%) around the truth run's reaction zone: it is a few cells wide, so only a few hundred
    of the run's states lie in it, and it is where the burn rate sets the detonation's structure and speed."""
    x = run[zone][rng.integers(zone.sum(), size=n)] * rng.uniform(0.95, 1.05, size=(n, 4))
    x[:, 3] = np.clip(x[:, 3], 0.0, 1.0)
    return x


def label(x):
    """(mdot, rate) from the burn law."""
    return np.stack(burn.burn_source(x[:, 0], x[:, 1], x[:, 2], x[:, 3], c), axis=1)


x_train = np.concatenate([run, box(args.n_box), near_zone(args.n_zone)])
x_test = box(args.n_box // 4)
y_train, y_test = label(x_train), label(x_test)
# Input scales put the ignition threshold near 0.5 (p / pref); the rate scale maps the burn rate to [0, 1].
sx = np.array([rho_hi, rho_hi, c["rburn%pref"], 1.0])
sr = y_train[:, 1].max()
print(f"{len(run)} run states ({zone.sum()} in the reaction zone) + {args.n_box} random + {args.n_zone} near the zone; p in [{p_lo:.3g}, {p_hi:.3g}] Pa, rho in [{rho_lo:.4g}, {rho_hi:.4g}]")


# Model
def act():
    return nn.ReLU() if args.act == "relu" else nn.Tanh()


# g is trained with a linear head; the ReLU that clips it to zero is added at export (a ReLU head can die at init).
net = nn.Sequential(nn.Linear(4, args.width), act(), nn.Linear(args.width, args.width), act(), nn.Linear(args.width, 1))
X, R = torch.tensor(x_train / sx, dtype=torch.float32), torch.tensor(y_train[:, 1:] / sr, dtype=torch.float32)
LEFT = torch.relu(1 - X[:, 3:])  # unburnt fraction, the factor the graph applies exactly
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
FLOOR, MARGIN = args.floor, args.margin


def loss_fn(g, left, r):
    """Relative error of the rate (1 - lambda) g, with a floor, where the truth burns. Where the truth does not
    burn but reactant is left (below the ignition pressure), a penalty on g above -MARGIN, so the export-time
    ReLU clips it to exactly zero; past full burn the unburnt fraction already makes the rate zero."""
    live = r > 0
    rel = ((left * g - r) / (r + FLOOR)) ** 2
    dead = torch.relu(g + MARGIN) ** 2 / FLOOR**2
    return torch.where(live, rel, torch.where(left > 0, dead, torch.zeros_like(g))).mean()


sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
t0 = time.time()
for epoch in range(args.epochs):
    for idx in torch.randperm(len(X)).split(4096):
        opt.zero_grad()
        loss = loss_fn(net(X[idx]), LEFT[idx], R[idx])
        loss.backward()
        opt.step()
    sched.step()
    if epoch % 50 == 0 or epoch == args.epochs - 1:
        with torch.no_grad():
            print(f"epoch {epoch:4d}  loss {loss_fn(net(X), LEFT, R).item():.3e}")
train_seconds = time.time() - t0


class Source(nn.Module):
    """What MFC runs per cell: raw state in, (-m, +m, -r, +r) out, with r = relu(1 - lambda) relu(g) and
    m = rho r. Only g is learned; the unburnt fraction, the density and the +-1 map are fixed layers."""

    def __init__(self, g):
        super().__init__()
        self.g = g
        self.left = nn.Linear(4, 1)  # 1 - lambda
        self.rho = nn.Linear(4, 1, bias=False)  # alpha_rho_1 + alpha_rho_2
        self.mix = nn.Linear(2, 4, bias=False)
        with torch.no_grad():
            self.left.weight.copy_(torch.tensor([[0.0, 0.0, 0.0, -1.0]]))
            self.left.bias.fill_(1.0)
            self.rho.weight.copy_(torch.tensor([[1.0, 1.0, 0.0, 0.0]]))
            self.mix.weight.copy_(torch.tensor([[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]]))

    def forward(self, x):
        r = torch.relu(self.left(x)) * torch.relu(self.g(x))
        return self.mix(torch.cat([self.rho(x) * r, r], dim=1))


# Fold scaling into g, then export
with torch.no_grad():
    first, head = net[0], net[4]
    first.weight /= torch.tensor(sx, dtype=torch.float32)  # x / sx folded in
    head.weight *= float(sr)  # sr * relu(z) = relu(sr * z), sr > 0
    head.bias *= float(sr)
model = Source(net).eval()
torch.onnx.export(model, torch.zeros(1, 4), args.out, input_names=["state"], output_names=["source"], opset_version=17, dynamo=False)


# A-priori accuracy
def predict(x):
    with torch.no_grad():
        out = model(torch.tensor(x, dtype=torch.float32)).double().numpy()
    return np.stack([out[:, 1], out[:, 3]], axis=1)  # (mdot, rate)


def report(name, x, y):
    pred = predict(x)
    live, dead = y[:, 1] > 0, y[:, 1] == 0
    rel = np.linalg.norm(pred[live] - y[live], axis=0) / np.linalg.norm(y[live], axis=0)
    return {
        "set": name,
        "n": int(len(x)),
        "burning": int(live.sum()),
        "rel_l2_mdot": float(rel[0]),
        "rel_l2_rate": float(rel[1]),
        "false_burn_fraction": float((pred[dead, 1] > 0).mean()) if dead.any() else 0.0,
        "false_burn_max_rate_over_k": float(pred[dead, 1].max() / c["rburn%k"]) if dead.any() else 0.0,
    }


stats = [report("held-out random", x_test, y_test), report("truth-run states", run, label(run)), report("truth reaction zone", run[zone], label(run[zone]))]
for s in stats:
    print(json.dumps(s))
meta = {
    "width": args.width,
    "act": args.act,
    "epochs": args.epochs,
    "floor": args.floor,
    "margin": args.margin,
    "structure": "r = relu(1 - lambda) relu(g), m = rho r; g learned",
    "params": sum(p.numel() for p in net.parameters()),
    "train_seconds": train_seconds,
    "a_priori": stats,
}
os.makedirs(os.path.dirname(args.meta), exist_ok=True)
with open(args.meta, "w") as f:
    json.dump(meta, f, indent=2)
np.save(os.path.join(os.path.dirname(os.path.abspath(args.out)), "verify_states.npy"), burn.verify_states(run, c))
print(f"wrote {args.out} ({meta['params']} parameters, trained in {train_seconds:.0f} s)")
