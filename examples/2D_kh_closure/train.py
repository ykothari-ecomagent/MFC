#!/usr/bin/env python3
"""Train the learned correction and export it as ONNX for MFC's nn_source: an MLP, or a CNN.

    python3 train.py runs/truth512/targets128.npz                                  # MLP on 3x3 neighbourhoods
    python3 train.py runs/truth512/targets128.npz --arch cnn --out correction_cnn.onnx   # CNN on 5x5 neighbourhoods

Per coarse cell, the model reads (u, v, alpha_1) over the (2r+1)^2 cells around it (r = --stencil, case.py's nn_stencil), ordered
as m_nn_source gathers them (variable, then y offset, then x offset with x fastest), and returns the corrections to the RHS of
(rho u, rho v, E) that targets.py measured. That order is a 3-channel image in PyTorch's (C, H, W) layout, so the CNN reshapes
it and applies two 3x3 convolutions. Scalings are folded into the first and last layers (for the CNN, per channel into the first
convolution), so MFC passes raw primitives and gets raw rates. Validation holds out whole saves at random.
"""

import argparse
import os

import numpy as np
import torch
from torch import nn

OUTPUTS = (2, 3, 4)  # rho u, rho v, E among the 7 conservative variables
HERE = os.path.dirname(os.path.abspath(__file__))


def features(q, r=1):
    """(saves, 7, N, N) conservative fields -> (saves * N * N, 3 (2r+1)^2) stencil inputs, rows ordered save, y, x."""
    rho = q[:, 0] + q[:, 1]
    cols = []
    for a in (q[:, 2] / rho, q[:, 3] / rho, q[:, 5]):  # u, v, alpha_1: primitive variables 3, 4, 6
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                cols.append(np.roll(a, shift=(-dy, -dx), axis=(1, 2)).ravel())  # value at (y + dy, x + dx); the box is periodic
    return np.stack(cols, axis=1)


class CNN(nn.Module):
    """(B, 3 k^2) neighbourhood -> (B, 3): reshape to (B, 3, k, k), two 3x3 convolutions (k -> k - 4), then a linear head."""

    def __init__(self, r, width, n_out):
        super().__init__()
        self.k = 2 * r + 1
        self.conv1, self.conv2 = nn.Conv2d(3, width, 3), nn.Conv2d(width, width, 3)
        self.head = nn.Linear(width * (self.k - 4) ** 2, n_out)

    def forward(self, x):
        z = torch.tanh(self.conv2(torch.tanh(self.conv1(x.reshape(-1, 3, self.k, self.k)))))
        return self.head(z.flatten(1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", help="targets<N>.npz from targets.py")
    parser.add_argument("--arch", choices=["mlp", "cnn"], default="mlp")
    parser.add_argument("--stencil", type=int, help="Neighbourhood half-width r (default: 1 for the MLP, 2 for the CNN).")
    parser.add_argument("--width", type=int, help="Hidden width or channels (default: 64 for the MLP, 16 for the CNN).")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--out", default=os.path.join(HERE, "correction.onnx"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    r = args.stencil or (2 if args.arch == "cnn" else 1)
    width = args.width or (16 if args.arch == "cnn" else 64)

    d = np.load(args.data)
    saves = len(d["corr"])
    x = features(d["q"][:saves], r)
    y = d["corr"][:, OUTPUTS].transpose(0, 2, 3, 1).reshape(-1, len(OUTPUTS))
    val_saves = rng.choice(saves, size=max(1, saves // 5), replace=False)
    is_val = np.isin(np.repeat(np.arange(saves), x.shape[0] // saves), val_saves)

    mx, sx = x[~is_val].mean(0), x[~is_val].std(0) + 1e-12
    if args.arch == "cnn":  # one scale per channel, so it folds into the shared convolution weights
        k2 = (2 * r + 1) ** 2
        mx, sx = (np.repeat(v.reshape(3, k2).mean(1), k2) for v in (mx, sx))
    sy = y[~is_val].std(0)
    xt = torch.tensor((x - mx) / sx, dtype=torch.float32)
    yt = torch.tensor(y / sy, dtype=torch.float32)
    tr, va = torch.tensor(~is_val), torch.tensor(is_val)

    if args.arch == "cnn":
        net = CNN(r, width, y.shape[1])
    else:
        net = nn.Sequential(nn.Linear(x.shape[1], width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(), nn.Linear(width, y.shape[1]))
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    batches = int(tr.sum()) // 4096
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=args.epochs * batches)
    xtr, ytr = xt[tr], yt[tr]
    for epoch in range(args.epochs):
        perm = torch.randperm(len(xtr))
        for b in range(batches):
            i = perm[b * 4096 : (b + 1) * 4096]
            loss = ((net(xtr[i]) - ytr[i]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        if epoch % 5 == 4 or epoch == args.epochs - 1:
            with torch.no_grad():
                r2 = 1 - ((net(xt[va]) - yt[va]) ** 2).mean(0) / yt[va].var(0)
            print(f"epoch {epoch + 1:3d}  train mse {loss.item():.3e}  held-out R^2 (rho u, rho v, E) {np.round(r2.numpy(), 3)}")

    # Fold the scaling into the first and last layers: net((x - mx) / sx) * sy
    with torch.no_grad():
        if args.arch == "cnn":
            first, last = net.conv1, net.head
            m, s = (torch.tensor(v[:: (2 * r + 1) ** 2], dtype=torch.float32) for v in (mx, sx))  # per channel
            first.bias -= (first.weight * (m / s)[None, :, None, None]).sum((1, 2, 3))
            first.weight /= s[None, :, None, None]
        else:
            first, last = net[0], net[-1]
            first.bias -= first.weight @ torch.tensor(mx / sx, dtype=torch.float32)
            first.weight /= torch.tensor(sx, dtype=torch.float32)
        last.weight *= torch.tensor(sy, dtype=torch.float32)[:, None]
        last.bias *= torch.tensor(sy, dtype=torch.float32)
    torch.onnx.export(net, torch.zeros(1, x.shape[1]), args.out, input_names=["x"], output_names=["y"], opset_version=17, dynamo=False)
    np.save(os.path.splitext(args.out)[0] + "_verify_inputs.npy", x[rng.choice(len(x), 256, replace=False)])
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
