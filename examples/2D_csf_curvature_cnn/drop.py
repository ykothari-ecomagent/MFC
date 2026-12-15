#!/usr/bin/env python3
"""Measure a drop run the way MFC's checks do (toolchain/mfc/test/convergence.py), and the curvature estimates on its fields.

    python3 drop.py runs/static [runs/mode2] [--model curvature_cnn.onnx]

At rest (run_csf_static_drop): the largest speed over the saves in units of the capillary velocity sqrt(sigma/(rho R)), which
the check bounds by 0.04 (and which the docstring puts at 0.02 for this model, 1e-7 with exact curvature), and the core - far
pressure jump over sigma/R (within 2%). Mode 2 (run_csf_drop_period): the period of D = (<x^2> - <y^2>)/(<x^2> + <y^2>) from its
first zero crossings against Rayleigh's 2 pi/omega, omega^2 = 6 sigma/((rho_in + rho_out) R^3), whether the run reached its
end, and the amplitudes of the interface's shape modes k over time (a ripple surface tension fails to restore grows there). At
rest it also compares, over the interface cells of the last save, MFC's curvature estimate (and the model's, with --model, both
followed by MFC's weighted average) with the exact 1/R.
"""

import argparse
import glob
import os
import re

import numpy as np
from curvature import learned, mfc_curvature

NVAR = 8  # alpha_rho_1, alpha_rho_2, rho u, rho v, E, alpha_1, alpha_2, c (indices.dat)


def read_inp(d):
    out = {}
    for name in ("pre_process.inp", "simulation.inp"):
        for line in open(os.path.join(d, name)):
            match = re.match(r"\s*([^=\s]+)\s*=\s*(\S+)", line)
            if match:
                out[match.group(1)] = match.group(2).strip("'\",")
    return out


def load(d):
    inp = read_inp(d)
    n = int(inp["m"]) + 1
    files = {int(m.group(1)): f for f in glob.glob(os.path.join(d, "restart_data", "*")) if (m := re.search(r"lustre_(\d+)\.dat$", f))}
    steps = sorted(files)
    q = np.array([np.fromfile(files[k], dtype=np.float64)[: NVAR * n * n].reshape(NVAR, n, n) for k in steps])
    return inp, n, np.array(steps) * float(inp["dt"]), q


def fields(inp, q):
    rho = q[0] + q[1]
    u, v = q[2] / rho, q[3] / rho
    gam = q[5] * float(inp["fluid_pp(1)%gamma"]) + q[6] * float(inp["fluid_pp(2)%gamma"])
    pinf = q[5] * float(inp.get("fluid_pp(1)%pi_inf", 0)) + q[6] * float(inp.get("fluid_pp(2)%pi_inf", 0))
    return rho, u, v, (q[4] - 0.5 * rho * (u * u + v * v) - pinf) / gam, q[7]


def shape_modes(c, X, Y, h, ks, sub=4, wedges=96):
    """Amplitudes of r(theta)'s cos/sin(k theta) modes, r(theta) from the area of c in each angular wedge (cells split sub x sub)."""
    xs = X[0, 0] - h / 2 + (np.arange(X.shape[1] * sub) + 0.5) * h / sub
    th = np.arctan2(*np.meshgrid(xs, xs)[::-1]).ravel()
    dth = 2 * np.pi / wedges
    area = np.bincount(((th + np.pi) / dth).astype(int) % wedges, weights=np.kron(c, np.ones((sub, sub))).ravel() * (h / sub) ** 2, minlength=wedges)
    r, centres = np.sqrt(2 * area / dth), -np.pi + (np.arange(wedges) + 0.5) * dth
    return [2 * abs(np.mean(r * np.exp(-1j * k * centres))) for k in ks]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--model", help="ONNX curvature model (train.py) to evaluate on the same fields.")
    args = parser.parse_args()
    model = None
    if args.model:
        import onnxruntime as ort  # noqa: PLC0415

        session = ort.InferenceSession(args.model)
        model = learned(lambda b: np.concatenate([session.run(None, {"c": x[None, None].astype(np.float32)})[0] for x in b]).ravel())

    for d in args.runs:
        inp, n, t, q = load(d)
        sigma, R = float(inp["sigma"]), float(inp["patch_icpp(2)%radius"])
        h = (float(inp["x_domain%end"]) - float(inp["x_domain%beg"])) / n
        xc = float(inp["x_domain%beg"]) + (np.arange(n) + 0.5) * h
        X, Y = np.meshgrid(xc, xc)
        dist = np.hypot(X, Y)
        print(f"{d}: {n}x{n}, R = {R} ({R / h:.1f} cells), {len(t)} saves to t = {t[-1]:.2f}")
        rho, u, v, p, c = fields(inp, q[-1])
        if "fourier_cos(2)" not in " ".join(inp):
            umax = max(float(np.max(np.hypot(*fields(inp, x)[1:3]))) for x in q)
            ucap = np.sqrt(sigma / (rho.max() * R))
            core, far = dist < 0.4 * R, dist > 1.6 * R
            print(f"  max speed {umax / ucap:.3e} of sqrt(sigma/(rho R)) (check: <= 0.04)")
            print(f"  core - far pressure {(p[core].mean() - p[far].mean()) / (sigma / R):.4f} of sigma/R (check: 1 +- 0.02)")
        else:
            D = []
            for x in q:
                cc = x[7]
                a, b = float(np.sum(cc * X**2)), float(np.sum(cc * Y**2))
                D.append((a - b) / (a + b))
            zeros = [t[i] - D[i] * (t[i + 1] - t[i]) / (D[i + 1] - D[i]) for i in range(len(D) - 1) if D[i] * D[i + 1] < 0]
            period = 2 * (zeros[1] - zeros[0]) if len(zeros) > 1 else float("nan")
            exact = 2 * np.pi / np.sqrt(6 * sigma / ((rho.max() + rho.min()) * R**3))
            end = int(inp["t_step_stop"]) * float(inp["dt"])
            print(f"  period {period:.4f} vs Rayleigh {exact:.4f}: rel. diff {abs(period / exact - 1):.4f} (check: <= 0.08)")
            print(f"  reached t = {t[-1]:.2f} of {end:.2f}: {'complete' if t[-1] >= end - 1e-9 else 'STOPPED EARLY'}")
            ks = (2, 4, 8, 12, 16)
            print("  shape mode amplitudes, r(theta) = R + sum a_k cos(k theta + phi_k):  " + "  ".join(f"{'k=' + str(k):>7}" for k in ks))
            for i in sorted({0, *(int(np.argmin(np.abs(t - tt))) for tt in (2.0, 3.4, 4.1, 6.8)), len(t) - 1}):
                print(f"    t = {t[i]:5.2f}" + " " * 52 + "  ".join(f"{a:7.4f}" for a in shape_modes(q[i][7], X, Y, h, ks)))
            continue

        kap, w = mfc_curvature(c, h)
        band = w > 0.05 / h  # interface cells: |grad c| above 5% of a one-cell jump
        print(f"  curvature over {band.sum()} interface cells, kappa R (exact 1):")
        print(f"    MFC estimate   mean {np.mean(kap[band] * R):.4f}  rms err {np.sqrt(np.mean((kap[band] * R - 1) ** 2)):.4f}")
        if model is not None:
            k = model(c, h)[band]
            print(f"    learned        mean {np.mean(k * R):.4f}  rms err {np.sqrt(np.mean((k * R - 1) ** 2)):.4f}")


if __name__ == "__main__":
    main()
