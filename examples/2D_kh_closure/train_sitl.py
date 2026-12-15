#!/usr/bin/env python3
"""Train the CNN correction through the solver (Um et al. 2020) for the viscous 64^2 case, and export it for nn_source.

    python3 train_sitl.py                       # after runs/Re1e4_N512_hllc and runs/Re1e4_N512_hllc_dense
    python3 case.py -N 64 --riemann hllc --Re 1e4 --model correction_sitl.onnx --stencil 2 ...   (run it in MFC)

The truth is MFC's 512^2 run box-filtered onto 64^2. Each training window starts from a filtered state and runs solver.py (MFC's
64^2 step, reproduced to roundoff) with the network in the loop, every RK stage, as nn_source applies it in MFC. The loss is
the velocity and volume-fraction mismatch against the filtered truth at the window's saves, and it is backpropagated through
every step. Windows grow from 1 to 5 save intervals (0.02 to 0.1 time units, about 16 to 80 steps). Only t <= 2 is used for
training; t in (2, 3] is never seen.

The network is train.py's CNN (5x5 neighbourhood of u, v, alpha_1 -> corrections to the RHS of rho u, rho v, E), applied to the
whole periodic field as the equivalent convolutional net; the export is the per-cell form MFC gathers, with the input
normalisation and output scale folded into its first and last layers.
"""

import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import solver  # noqa: E402
from growth import box, load  # noqa: E402
from train import CNN, features  # noqa: E402

N = 64
T_TRAIN = 2.0


class FieldCorrection(nn.Module):
    """train.CNN on every cell of a periodic N x N field at once: q (..., 7, N, N) -> RHS correction (..., 7, N, N)."""

    def __init__(self, width, mx, sx, sy):
        super().__init__()
        self.cnn = CNN(2, width, 3)
        nn.init.zeros_(self.cnn.head.weight)  # start from the plain solver
        nn.init.zeros_(self.cnn.head.bias)
        for name, v in (("mx", mx), ("sx", sx), ("sy", sy)):
            self.register_buffer(name, torch.as_tensor(v, dtype=torch.float64)[:, None, None])

    def forward(self, q):
        batched = q.dim() == 4
        q = q if batched else q[None]
        rho = torch.clamp(q[:, 0] + q[:, 1], min=solver.SGM_EPS)
        x = (torch.stack([q[:, 2] / rho, q[:, 3] / rho, q[:, 5]], 1) - self.mx) / self.sx
        z = F.pad(x, (2, 2, 2, 2), mode="circular")
        z = torch.tanh(self.cnn.conv2(torch.tanh(self.cnn.conv1(z))))  # 5x5 neighbourhood -> one value per cell
        y = (torch.einsum("bwyx,ow->boyx", z, self.cnn.head.weight) + self.cnn.head.bias[:, None, None]) * self.sy
        zeros = torch.zeros_like(q[:, :2])
        out = torch.cat([zeros, y, zeros], 1)
        return out if batched else out[0]

    def export(self, path):
        """The per-cell CNN, x = (u, v, alpha_1) over the 5x5 neighbourhood in nn_source's order -> (rho u, rho v, E) rates."""
        net = CNN(2, self.cnn.conv1.out_channels, 3)
        net.load_state_dict(self.cnn.state_dict())
        with torch.no_grad():
            m, s, sy = self.mx[:, 0, 0], self.sx[:, 0, 0], self.sy[:, 0, 0]
            net.conv1.bias -= (net.conv1.weight * (m / s)[None, :, None, None]).sum((1, 2, 3))
            net.conv1.weight /= s[None, :, None, None]
            net.head.weight *= sy[:, None]
            net.head.bias *= sy
        net = net.float()
        torch.onnx.export(net, torch.zeros(1, 75, dtype=torch.float32), path, input_names=["x"], output_names=["y"], opset_version=17, dynamo=False)
        return net


def filtered(run, cache):
    """(times, states) of a 512^2 run box-filtered onto 64^2, cached as npz."""
    if not os.path.exists(cache):
        n, t, q = load(os.path.join(HERE, "runs", run))
        f = n // N
        np.savez(cache, t=t, q=np.array([[box(x[i], f) for i in range(solver.NVAR)] for x in q]))
    d = np.load(cache)
    return torch.tensor(d["t"]), torch.tensor(d["q"])


def mismatch(q, ref):
    """Mean squared velocity and volume-fraction mismatch, per batch entry."""
    P, R = solver.to_primitive(q), solver.to_primitive(ref)
    return ((P[:, 2:4] - R[:, 2:4]) ** 2).sum(1).mean((-2, -1)) + ((P[:, 5] - R[:, 5]) ** 2).mean((-2, -1))


def advance(q, dt_total, model):
    """Advance each batch entry by its own dt_total in a common number of equal RK3 steps at most the CFL step, checkpointing
    each step so backpropagation stores only the states."""
    with torch.no_grad():
        dt_cfl = solver.time_step(q)
    steps = int(torch.ceil(torch.max(dt_total / dt_cfl)))
    dt = dt_total / steps
    for _ in range(steps):
        if model is None or not torch.is_grad_enabled():
            q = solver.rk3(q, dt, correction=model)
        else:
            q = checkpoint(solver.rk3, q, dt, True, model, use_reentrant=False)
    return q, steps


def window_loss(t, q, starts, length, model):
    """Mean mismatch at each save of windows [k, k + length] started from the filtered truth at k."""
    x, total, steps = q[starts], 0.0, 0
    for j in range(1, length + 1):
        x, n = advance(x, t[starts + j] - t[starts + j - 1], model)
        total, steps = total + mismatch(x, q[starts + j]), steps + n
    return total / length, steps


def free_run(t_ref, q_ref, model):
    """From the filtered truth at t = 0, run to each reference save in turn (no resets); the velocity gap at each,
    as growth.py measures it: mean |(u, v) - (u, v)_ref|."""
    q, gaps = q_ref[:1], [0.0]
    with torch.no_grad():
        for k in range(1, len(t_ref)):
            q, _ = advance(q, (t_ref[k] - t_ref[k - 1]).reshape(1), model)
            P, R = solver.to_primitive(q[0]), solver.to_primitive(q_ref[k])
            gap = float(torch.mean(torch.hypot(P[2] - R[2], P[3] - R[3])))
            gaps.append(gap if math.isfinite(gap) else float("inf"))
            if not math.isfinite(gap):
                break
    return gaps


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--stages", default="1:16:150,2:8:100,5:4:100", help="length:batch:iterations per curriculum stage")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--out", default=os.path.join(HERE, "correction_sitl.onnx"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    t, q = filtered("Re1e4_N512_hllc_dense", os.path.join(HERE, "runs", "Re1e4_N512_hllc_dense", "filtered64.npz"))
    t_ref, q_ref = filtered("Re1e4_N512_hllc", os.path.join(HERE, "runs", "Re1e4_N512_hllc", "filtered64.npz"))
    assert torch.allclose(q[0], q_ref[0]) and float(t[-1]) >= T_TRAIN - 1e-9

    # Input normalisation per channel (u, v, alpha_1) over the training saves; output scale a guess at the correction's size
    x = features(q.numpy(), 2)
    mx, sx = (v.reshape(3, 25).mean(1) for v in (x.mean(0), x.std(0)))
    model = FieldCorrection(args.width, mx, sx + 1e-12, [0.05, 0.05, 0.05])

    # The per-cell export is the same function as the field net: check on one state before training
    with torch.no_grad():
        nn.init.normal_(model.cnn.head.weight, std=0.1)
        cells = features(q[10:11].numpy(), 2)
        per_cell = model.export(args.out)(torch.tensor(cells, dtype=torch.float32)).double().numpy()
        field = model(q[10]).numpy()[2:5].reshape(3, -1).T
        print(f"per-cell export vs field net: max |diff| {np.max(np.abs(per_cell - field)):.1e} (float32 weights)")
        nn.init.zeros_(model.cnn.head.weight)

    plain = free_run(t_ref, q_ref, None)
    print("plain 64^2 velocity gap at t = 1, 2, 3: " + ", ".join(f"{plain[k]:.5f}" for k in (10, 20, 30)), flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best, it = None, 0
    for stage in args.stages.split(","):
        length, batch, iters = map(int, stage.split(":"))
        starts_all = np.arange(0, int(np.searchsorted(t.numpy(), T_TRAIN - 1e-9)) - length + 1)
        with torch.no_grad():
            base, _ = window_loss(t, q, torch.tensor(starts_all), length, None)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=args.lr / 10)
        print(f"\nstage: windows of {length} saves, batch {batch}, {iters} iterations; {len(starts_all)} windows", flush=True)
        for i in range(iters):
            start = time.time()
            starts = torch.tensor(rng.choice(starts_all, size=batch, replace=False))
            loss, steps = window_loss(t, q, starts, length, model)
            ratio = (loss / base[starts]).mean()  # 1 = the plain solver's mismatch on the same windows
            opt.zero_grad()
            ratio.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            it += 1
            if i % 10 == 0 or i == iters - 1:
                print(f"  it {it:4d}  loss / plain {ratio.item():.4f}  ({steps} steps, {time.time() - start:.1f} s)", flush=True)
            if i % 50 == 49 or i == iters - 1:
                gaps = free_run(t_ref, q_ref, model)
                score = max(gaps[1:21])  # t <= 2 only: (2, 3] stays unseen
                print(
                    "  free run velocity gap at t = 1, 2, 3: "
                    + ", ".join(f"{gaps[k]:.5f}" if k < len(gaps) else "blew up" for k in (10, 20, 30))
                    + f"   (plain {plain[10]:.5f}, {plain[20]:.5f}, {plain[30]:.5f})",
                    flush=True,
                )
                if best is None or score < best[0]:
                    best = (score, {k: v.clone() for k, v in model.state_dict().items()}, it)
                    torch.save(best[1], os.path.splitext(args.out)[0] + ".pt")

    model.load_state_dict(best[1])
    net = model.export(args.out)
    np.save(os.path.splitext(args.out)[0] + "_verify_inputs.npy", features(q[::10].numpy(), 2)[rng.choice(N * N * len(q[::10]), 256, replace=False)])
    print(f"\nkept iteration {best[2]} (worst velocity gap over t <= 2: {best[0]:.5f}); wrote {args.out} ({sum(p.numel() for p in net.parameters())} weights)")


if __name__ == "__main__":
    main()
