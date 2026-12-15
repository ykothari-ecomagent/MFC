#!/usr/bin/env python3
"""Train a CNN that estimates interface curvature from the colour function around a cell, and export it as ONNX for roseNNa.

    python3 train.py [--out curvature_cnn.onnx]

Input: the 9x9 block of c around a cell (curvature.R_STENCIL), as a 1-channel image. Output: kappa h, the interface's curvature
times the cell width, so one model serves any uniform grid (MFC divides by h). Four 3x3 convolutions shrink 9x9 to 1x1, then a
linear layer; tanh between. Training data are synthetic (curvature.samples), smoothed as MFC initializes them, with no
simulation: drops and bubbles of radius 2 to 60 cells, half of them rippled (r = R (1 + eps cos(k theta + phase)), wavelengths
down to 4 cells) so that the network gives short ripples their restoring force, and some straight interfaces. The loss is
relative to |kappa h| + 0.02, so large drops count too. Afterwards it prints, for MFC's own estimate and the model's (both
followed by MFC's |grad c|-weighted average, as in MFC), the rms error of kappa R on whole circular drops and the response to
ripples of k waves (curvature.circle_errors, curvature.ripple_response).
"""

import argparse
import os

import numpy as np
import torch
from curvature import R_STENCIL, blocks, circle_errors, drop, learned, mfc_curvature, ripple_response, samples
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))


def net(width):
    layers, cin = [], 1
    for _ in range(R_STENCIL):  # each valid 3x3 convolution trims one cell per side: 9 -> 7 -> 5 -> 3 -> 1
        layers += [nn.Conv2d(cin, width, 3), nn.Tanh()]
        cin = width
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(width, 1))


def report(model):
    """Circle errors and ripple response, MFC's estimate against the model's."""
    cnn = learned(lambda b: model(torch.tensor(b[:, None], dtype=torch.float32)).detach().numpy().ravel())
    mfc = lambda c, h: mfc_curvature(c, h)[0]  # noqa: E731
    print("whole circular drops, s = 0.95 (MFC's smoothing): rms error of kappa R over interface cells")
    print(f"{'R [cells]':>10} {'cells':>6} {'MFC':>8} {'CNN':>8}")
    for (R, cells, e_mfc), (_, _, e_cnn) in zip(circle_errors(mfc), circle_errors(cnn)):
        print(f"{R:10d} {cells:6d} {e_mfc:8.4f} {e_cnn:8.4f}")
    print("ripples r = 13 (1 + 0.01 cos k theta): estimated cos(k theta) curvature over exact")
    print(f"{'k':>4} {'wavelength':>11} {'MFC':>7} {'CNN':>7}")
    for (k, wl, r_mfc), (_, _, r_cnn) in zip(ripple_response(mfc), ripple_response(cnn)):
        print(f"{k:4d} {wl:6.1f} cells {r_mfc:7.2f} {r_cnn:7.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", type=int, default=400_000)
    parser.add_argument("--rippled", type=float, default=0.5, help="Fraction of rippled interfaces (0: circles only, as curvature_cnn_circles.onnx).")
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--out", default=os.path.join(HERE, "curvature_cnn.onnx"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    x, y = samples(args.samples, rng, rippled=args.rippled)
    xv, yv = samples(args.samples // 10, rng, rippled=args.rippled)
    scale = float(np.std(y))
    xt, yt = torch.tensor(x[:, None], dtype=torch.float32), torch.tensor(y / scale, dtype=torch.float32)[:, None]
    xvt, yvt = torch.tensor(xv[:, None], dtype=torch.float32), torch.tensor(yv, dtype=torch.float32)[:, None]
    wt = 1.0 / (np.abs(y) + 0.02) ** 2
    wt = torch.tensor(wt / wt.mean(), dtype=torch.float32)[:, None]

    model = net(args.width)
    batch = 2048
    steps = args.epochs * (len(xt) // batch)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    for epoch in range(args.epochs):
        perm = torch.randperm(len(xt))
        for b in range(len(xt) // batch):
            i = perm[b * batch : (b + 1) * batch]
            loss = (wt[i] * (model(xt[i] - 0.5) - yt[i]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        if epoch % 10 == 9 or epoch == args.epochs - 1:
            with torch.no_grad():
                err = model(xvt - 0.5) * scale - yvt
            print(f"epoch {epoch + 1:3d}  loss {loss.item():.3e}  held-out rms |kappa h| error {err.pow(2).mean().sqrt().item():.2e}")

    # Fold the input shift (c - 1/2) into the first convolution and the output scale into the last layer
    with torch.no_grad():
        first, last = model[0], model[-1]
        first.bias -= 0.5 * first.weight.sum(dim=(1, 2, 3))
        last.weight *= scale
        last.bias *= scale
    model.eval()
    torch.onnx.export(model, torch.zeros(1, 1, 2 * R_STENCIL + 1, 2 * R_STENCIL + 1), args.out, input_names=["c"], output_names=["kappa_h"], opset_version=17, dynamo=False)
    print(f"wrote {args.out} ({sum(p.numel() for p in model.parameters())} parameters)")

    report(model)
    # Realistic verification inputs for rosenna verify: interface blocks of a circular and a rippled drop
    out = []
    for eps, k in ((0.0, 0), (0.01, 16)):
        c = drop(60, 1.0, 13, eps, k, centre=(0.3, 0.2), extent=30)
        _, w = mfc_curvature(c, 1.0)
        out.append(blocks(c)[(w > 0.05).ravel()][:128])
    np.save(os.path.join(HERE, "verify_blocks.npy"), np.concatenate(out).reshape(-1, (2 * R_STENCIL + 1) ** 2))


if __name__ == "__main__":
    main()
