#!/usr/bin/env python3
"""Train the LSTM correction of MFC's QBMM moment equations and export it as lstm.onnx for case.py --model.

    python3 train.py        (after mc.py and the plain runs runs/qbmm_r<ratio>)

As in Bryngelson et al. (2020), a single-layer LSTM corrects the right-hand side of the moment equations,
d mu / dt = f_QBMM(mu) + f_ML, using Monte Carlo data at p_o/p_inf = 0.35, 0.45, ..., 0.85 (below about 0.3 even the exact
correction cannot keep MFC's four-node closure stable). Only mu01, mu11 and mu02 are corrected: the mu10 and mu20 equations are
polynomial, so the quadrature gets them exactly. Where the paper feeds 32 past values, this LSTM carries its (h, c) forward, the
form roseNNa runs in MFC: one LSTM step per time step, taken from the step's starting state.

Training has two stages. First, a priori: fit the one-step mismatch (mu_MC[k+1] - step(mu_MC[k])) / dt, step() being qbmm.py's
copy of MFC's step. Then through the solver (Um et al. 2020): roll the copy forward 50-400 steps with the LSTM in the loop from
Monte Carlo states and backpropagate the trajectory error, so the LSTM learns from the states its own corrections produce.
The exported graph reads (p, n, mu) and returns n * f_ML, MFC's moment equations being for n mu; scalings are fixed layers.
"""

import argparse
import copy
import os

import numpy as np
import torch
from moments import load
from qbmm import energy_of, pressure, step
from torch import nn

torch.set_default_dtype(torch.float64)
HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = (0.35, 0.45, 0.55, 0.65, 0.75, 0.85)
TEST = (0.4, 0.5, 0.6)
OUT = (1, 3, 4)  # mu01, mu11, mu02


def case_data(ratio):
    """Monte Carlo moments, void fraction, constants and a priori targets for one ratio, at every case.py step."""
    mc = np.load(os.path.join(HERE, "data", f"mc_r{ratio:g}.npz"))
    t_mc, mu = mc["t"], torch.tensor(mc["mu"])
    t, n, _, p, alpha = load(os.path.join(HERE, "runs", f"qbmm_r{ratio:g}"))
    a = torch.tensor(np.interp(t_mc, t, alpha))  # the void fraction barely moves; take MFC's to set the liquid pressure
    energy = energy_of(torch.tensor(p[0]), torch.tensor(alpha[0]))
    dt = float(t_mc[1] - t_mc[0])
    nxt, _ = step(mu[:-1], a[:-1], n[0], energy, dt)
    target = ((mu[1:] - nxt) / dt)[:, OUT]
    return dict(mu=mu, alpha=a, n=float(n[0]), energy=energy, dt=dt, target=target, feat=features(mu, a, energy))


def features(mu, alpha, energy):
    return torch.cat([pressure(alpha, energy)[..., None], mu], -1)


class Corrector(nn.Module):
    """x = (p, n, mu, h, c) -> (n * f_ML, h', c'): the layout roseNNa concatenates into nn_source's x and y."""

    def __init__(self, hidden, mx, sx, sy):
        super().__init__()
        self.scale = nn.Linear(6, 6)  # (feature - mean) / std, fixed
        self.lstm = nn.LSTM(6, hidden)
        self.head = nn.Linear(hidden, len(OUT))
        self.spread = nn.Linear(1, len(OUT), bias=False)  # n -> (n, n, n), fixed
        with torch.no_grad():
            self.scale.weight.copy_(torch.diag(1 / sx))
            self.scale.bias.copy_(-mx / sx)
            self.spread.weight.fill_(1.0)
            self.head.weight.mul_(sy[:, None])  # outputs in MFC's units from the start; the head learns at unit scale through sy
            self.head.bias.mul_(sy)
        for m in (self.scale, self.spread):
            m.requires_grad_(False)

    def cell(self, x, state):
        """One LSTM step on x (B, 6): (f_ML (B, 3), new state)."""
        out, state = self.lstm(self.scale(x)[None], state)
        return self.head(out[0]), state

    def forward(self, p, n, mu, h, c):
        out, (hn, cn) = self.lstm(self.scale(torch.cat([p, mu], -1)).unsqueeze(0), (h, c))
        return self.spread(n) * self.head(torch.squeeze(out, 0)), hn, cn


def embed(f):
    """(B, 3) corrections -> (B, 5) d mu / dt additions."""
    full = torch.zeros(*f.shape[:-1], 5)
    full[..., OUT] = f
    return full


def rollout(model, mu, alpha, n, energy, dt, steps, state):
    """QBMM + LSTM in qbmm.py's copy from (mu, alpha), shapes (B, 5) and (B,): every stage adds f_ML(stage state, h), and the
    state advances once per step from the step's starting state (stage 1's LSTM call), as nn_source does in MFC."""
    out = []
    for _ in range(steps):
        f1, nxt = model.cell(features(mu, alpha, energy), state)
        stage = [0]

        def extra(m, a, f1=f1, state=state):
            stage[0] += 1
            return embed(f1 if stage[0] == 1 else model.cell(features(m, a, energy), state)[0])

        mu, alpha = step(mu, alpha, n, energy, dt, extra=extra)
        state = nxt
        out.append(mu)
    return torch.stack(out), state


def error(mu, mu_mc):
    """RMS over time of each moment's error, over the RMS of its change from the initial value (the size of the dynamics)."""
    return torch.sqrt(((mu - mu_mc) ** 2).mean(0) / ((mu_mc - mu_mc[0]) ** 2).mean(0))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=100, help="A priori epochs.")
    parser.add_argument("--iters", type=int, default=150, help="Through-the-solver iterations.")
    parser.add_argument("--chunk", type=int, default=500, help="A priori truncated backpropagation length in steps.")
    parser.add_argument("--out", default=os.path.join(HERE, "lstm.onnx"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    data = {r: case_data(r) for r in TRAIN + TEST}
    tr = [data[r] for r in TRAIN]
    feat = torch.stack([d["feat"][:-1] for d in tr], 1)  # (T, B, 6)
    target = torch.stack([d["target"] for d in tr], 1)  # (T, B, 3)
    mu_mc = torch.stack([d["mu"] for d in tr], 1)  # (T + 1, B, 5)
    alpha = torch.stack([d["alpha"] for d in tr], 1)
    energy = torch.stack([d["energy"] for d in tr])
    n, dt = tr[0]["n"], tr[0]["dt"]
    mx, sx = feat.reshape(-1, 6).mean(0), feat.reshape(-1, 6).std(0) + 1e-12
    sy = target.reshape(-1, 3).std(0)
    smu = (mu_mc - mu_mc[0]).reshape(-1, 5).std(0)  # moment scales for the trajectory loss
    model = Corrector(args.hidden, mx, sx, sy)
    params = [p for p in model.parameters() if p.requires_grad]

    # 1. A priori: teacher-forced one-step targets
    opt = torch.optim.Adam(params, lr=3e-3)
    for epoch in range(args.epochs):
        state = None
        for s in range(0, len(feat), args.chunk):
            out, state = model.lstm(model.scale(feat[s : s + args.chunk]), state)
            loss = (((model.head(out) - target[s : s + args.chunk]) / sy) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            state = tuple(v.detach() for v in state)
        if epoch % 25 == 24:
            print(f"a priori epoch {epoch + 1:4d}  last chunk loss (scaled) {loss.item():.4f}")

    # 2. Through the solver: multi-step rollouts of the copy with the LSTM in the loop
    opt = torch.optim.Adam(params, lr=1e-3)
    for it in range(args.iters):
        horizon = 50 if it < args.iters // 3 else 200 if it < 2 * args.iters // 3 else 400
        if it % 10 == 0:  # the LSTM state along the Monte Carlo path, to start each rollout from
            with torch.no_grad():
                hs, state = [], None
                for s in range(0, len(feat), 100):
                    hs.append(state)
                    _, state = model.lstm(model.scale(feat[s : s + 100]), state)
        k0 = int(rng.integers(0, (len(feat) - horizon) // 100)) * 100
        state0 = hs[k0 // 100]
        traj, _ = rollout(model, mu_mc[k0], alpha[k0], n, energy, dt, horizon, state0)
        loss = (((traj - mu_mc[k0 + 1 : k0 + 1 + horizon]) / smu) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if it % 25 == 24 or it == args.iters - 1:
            print(f"solver-in-the-loop iter {it + 1:4d}  horizon {horizon:3d}  trajectory loss {loss.item():.3e}")

    # 3. A posteriori over whole runs, every ratio at once
    print("\nA posteriori, in qbmm.py's copy of MFC's step: RMS error over time / RMS of the moment's change, per moment")
    rs = TRAIN + TEST
    with torch.no_grad():
        mu0 = torch.stack([data[r]["mu"][0] for r in rs])
        a0 = torch.stack([data[r]["alpha"][0] for r in rs])
        en = torch.stack([data[r]["energy"] for r in rs])
        steps = len(data[rs[0]]["mu"]) - 1
        traj, _ = rollout(model, mu0, a0, n, en, dt, steps, None)
        base, m, a = [], mu0, a0
        for _ in range(steps):
            m, a = step(m, a, n, en, dt)
            base.append(m)
        base = torch.stack(base)
    print(f"{'ratio':>6} {'set':>5} {'QBMM (mu01 mu11 mu02)':>26} {'QBMM + LSTM':>26}  LSTM error / QBMM error")
    for i, r in enumerate(rs):
        truth = data[r]["mu"][1:]
        e0, e1 = error(base[:, i], truth)[list(OUT)], error(traj[:, i], truth)[list(OUT)]
        fmt = lambda e: np.array2string(e.numpy(), precision=3)  # noqa: E731
        print(f"{r:6.2f} {'test' if r in TEST else 'train':>5} {fmt(e0):>26} {fmt(e1):>26}  {fmt(e1 / e0)}")

    # Single-precision weights: onnxruntime (rosenna verify's reference) has no double LSTM; MFC still computes in double
    h = args.hidden
    torch.save(model.state_dict(), os.path.splitext(args.out)[0] + ".pt")
    dummy = tuple(torch.zeros(s, dtype=torch.float32) for s in ((1, 1), (1, 1), (1, 5), (1, 1, h), (1, 1, h)))
    torch.onnx.export(copy.deepcopy(model).float(), dummy, args.out, input_names=["p", "n", "mu", "h", "c"], output_names=["corr", "h_next", "c_next"], opset_version=17, dynamo=False)
    rows = []  # roseNNa verify inputs: realistic (p, n, mu) with a random state
    for r in TEST:
        f = data[r]["feat"]
        for k in rng.choice(len(f), 20, replace=False):
            rows.append(np.concatenate([[float(f[k, 0]), n], f[k, 1:].numpy(), 0.3 * rng.standard_normal(2 * h)]))
    np.save(os.path.join(HERE, "verify_inputs.npy"), np.array(rows))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
