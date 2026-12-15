#!/usr/bin/env python3
"""Compare the truth, exact and learned runs of 2D_rayleigh_taylor_surrogate.

    build/venv/bin/python compare.py [--export figures/data]

Per run it prints the instability's growth rate (fitted as ../2D_rayleigh_taylor/check_rt.py does, but from the restart
files, so no post_process is needed) against linear theory; the mixing width W = int 4 <alpha_1> (1 - <alpha_1>) dy at the last
save, <.> the horizontal average (0 for a flat interface, it grows as the fluids interpenetrate); the heavy-fluid volume
fraction's mean and largest difference from truth at the last save; the largest |v| in the top and bottom tenths of the domain, which should stay near rest (a biased
gravity there unbalances the hydrostatic pressure); and the median wall time per step.
"""

import argparse
import glob
import math
import os
import re
import sys

import numpy as np
from scipy.optimize import curve_fit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "2D_rayleigh_taylor"))
from check_rt import KA0, LAM, RHO_H, RHO_L, linear_growth  # noqa: E402

RUNS = ("truth", "exact", "learned")


def read_inp(d):
    out = {}
    for name in ("pre_process.inp", "simulation.inp"):
        for line in open(os.path.join(d, name)):
            match = re.match(r"\s*([^=\s]+)\s*=\s*(\S+)", line)
            if match:
                out[match.group(1)] = match.group(2).strip("'\",")
    return out


def load(d):
    """times, [(alpha_1, v)] per save as (ny, nx) arrays, the grid, and the run's inputs."""
    inp = read_inp(d)
    nx, ny = int(inp["m"]) + 1, int(inp["n"]) + 1
    files = {int(m.group(1)): f for f in glob.glob(os.path.join(d, "restart_data", "*")) if (m := re.search(r"lustre_(\d+)\.dat$", f))}
    saves = []
    for step in sorted(files):
        q = np.fromfile(files[step], dtype=np.float64)
        q = q.reshape(q.size // (nx * ny), ny, nx)  # conserved variables, [var, y, x]
        saves.append((q[5], q[3] / (q[0] + q[1])))
    x0, x1 = float(inp["x_domain%beg"]), float(inp["x_domain%end"])
    y0, y1 = float(inp["y_domain%beg"]), float(inp["y_domain%end"])
    x = x0 + (np.arange(nx) + 0.5) * (x1 - x0) / nx
    y = y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny
    return np.array(sorted(files)) * float(inp["dt"]), saves, x, y, inp


def amplitude(alpha, x, y, k):
    """cos(k x) coefficient of the light-fluid column height, as check_rt.amplitude."""
    eta = ((1.0 - alpha) * (y[1] - y[0])).sum(axis=0)
    return -2.0 * float(np.mean(eta * np.cos(k * x)))


def mixing_width(alpha, y):
    """int 4 <alpha> (1 - <alpha>) dy with <.> the horizontal average: the width of the layer where the fluids interpenetrate."""
    mean = alpha.mean(axis=1)
    return float((4.0 * mean * (1.0 - mean)).sum() * (y[1] - y[0]))


def growth_rate(t, amp, k, n_guess, ka_max=0.25):
    over = k * amp > ka_max
    end = int(np.argmax(over)) if over.any() else amp.size
    a0 = KA0 / k
    popt, _ = curve_fit(lambda s, A, n, B, m: A * np.exp(n * s) + B * np.exp(-m * s), t[:end], amp[:end], p0=(0.5 * a0, n_guess, 0.5 * a0, n_guess), maxfev=20000)
    return popt[1]


def wall_per_step(d):
    """Median of the per-step times MFC printed: unlike its running average, a pause (the machine sleeping) does not move it."""
    steps = re.findall(r"t/step\s+([0-9.Ee+-]+)s", open(os.path.join(d, "run.log")).read())
    return float(np.median([float(s) for s in steps[1:]])) if len(steps) > 1 else float("nan")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--export", metavar="DIR", help="Write the data and images figures/*.tex read to this directory.")
    parser.add_argument("--ylim", type=float, nargs=2, metavar=("LO", "HI"), help="Height range of the field images [m] (default: the last save's mixing zone, on 0.2 m ticks).")
    args = parser.parse_args()

    runs = {r: load(os.path.join(HERE, "runs", r)) for r in RUNS if glob.glob(os.path.join(HERE, "runs", r, "restart_data", "lustre_*.dat"))}
    t, truth, x, y, inp = runs["truth"]
    k = 2.0 * math.pi / LAM
    g = -float(inp["g_y"])
    n_lin = linear_growth(k, g, 1.0 / float(inp["fluid_pp(1)%Re(1)"]), 1.0 / float(inp["fluid_pp(2)%Re(1)"]))
    n_inv = math.sqrt((RHO_H - RHO_L) / (RHO_H + RHO_L) * g * k)
    far = (y < 0.1 * y[-1]) | (y > 0.9 * y[-1])

    print(f"N = {x.size} cells per wavelength, t = 0..{t[-1]:.3f} s, {t.size} saves; linear theory n = {n_lin:.4f} 1/s")
    print(f"{'run':>8} {'n [1/s]':>9} {'vs theory':>10} {'vs truth':>10} {'W [m]':>8} {'vs truth':>10} {'mean|da|':>10} {'max|da|':>10} {'far |v|':>10} {'s/step':>8}")
    rows = {}
    for name, (tr, saves, *_rest) in runs.items():
        amp = np.array([amplitude(a, x, y, k) for a, _ in saves])
        n = growth_rate(tr, amp, k, n_inv)
        diff = [np.abs(a - at) for (a, _), (at, _) in zip(saves, truth)]
        width = np.array([mixing_width(a, y) for a, _ in saves])
        rows[name] = dict(t=tr, amp=amp, n=n, width=width, diff=np.array([d.mean() for d in diff]), alphas=[a for a, _ in saves])
        # Hydrostatic drift, judged in the linear phase only: later the spike itself drives the far field.
        far_v = max(np.abs(v[far]).max() for (_, v), a in zip(saves, amp) if k * a <= 0.25)
        n_truth, w_truth = rows["truth"]["n"], rows["truth"]["width"][-1]
        print(
            f"{name:>8} {n:9.4f} {n / n_lin - 1:+10.3%} {n / n_truth - 1:+10.2e} {width[-1]:8.4f} {width[-1] / w_truth - 1:+10.2e} "
            f"{diff[-1].mean():10.2e} {diff[-1].max():10.2e} {far_v:10.2e} "
            f"{wall_per_step(os.path.join(HERE, 'runs', name)) * 1e3:7.2f}m"
        )

    if args.export:
        export(rows, x, y, n_lin, args.export, args.ylim)


def export(rows, x, y, n_lin, out, ylim):
    """Data and images for figures/*.tex (TikZ/pgfplots), as text, rasters with no text, and macros in meta.tex:
    amplitude (amp.txt, with linear theory in lin.txt while it stays within the data), mixing width (mix.txt) and difference
    (diff.txt) histories; the truth run's heavy-fluid volume fraction at four times and the learned - truth difference at the
    last, cropped to ylim (default: the last save's mixing zone, padded out to the figure's 0.2 m y-ticks); and the numbers the figures need."""
    import matplotlib.pyplot as plt  # noqa: PLC0415

    os.makedirs(out, exist_ok=True)
    t = rows["truth"]["t"]
    table = lambda name, cols, head: np.savetxt(os.path.join(out, name), np.column_stack(cols), header=head, comments="")  # noqa: E731
    table("amp.txt", [t] + [rows[r]["amp"] for r in RUNS], "t truth exact learned")
    a_lin = rows["truth"]["amp"][0] * np.exp(n_lin * (t - t[0]))
    lin = a_lin <= rows["truth"]["amp"].max()
    table("lin.txt", [t[lin], a_lin[lin]], "t linear")
    table("mix.txt", [t] + [rows[r]["width"] for r in RUNS], "t truth exact learned")
    diffs = np.column_stack([t[1:]] + [rows[r]["diff"][1:] for r in RUNS[1:]])
    table("diff.txt", [diffs], "t exact learned")

    dy = y[1] - y[0]
    if ylim is None:
        mean = rows["truth"]["alphas"][-1].mean(axis=1)
        zone = y[(mean > 1e-3) & (mean < 1 - 1e-3)]
        ylim = (max(y[0] - dy / 2, math.floor(5 * (zone.min() - 0.05)) / 5), min(y[-1] + dy / 2, math.ceil(5 * (zone.max() + 0.05)) / 5))
    keep = (y > ylim[0]) & (y < ylim[1])
    snaps = [int(np.argmin(np.abs(t - f * t[-1]))) for f in (0.25, 0.5, 0.75, 1.0)]
    for i, j in enumerate(snaps, 1):
        raster(rows["truth"]["alphas"][j][keep], lambda v: np.stack([1.0 - v] * 3, axis=-1), os.path.join(out, f"alpha_truth_{i}.png"), plt)
    d = rows["learned"]["alphas"][-1] - rows["truth"]["alphas"][-1]
    scale = 10.0 ** math.floor(math.log10(np.abs(d).max()))
    dmax = math.ceil(np.abs(d).max() / scale) * scale  # colour-bar range: the largest difference, rounded up to one digit
    blue, red = np.array([37, 91, 207]) / 255, np.array([207, 37, 37]) / 255  # RYB2, RYB1 of tikz_preamble.tex
    raster(np.clip(d[keep] / dmax, -1, 1), lambda s: 1.0 + np.clip(-s, 0, 1)[..., None] * (blue - 1.0) + np.clip(s, 0, 1)[..., None] * (red - 1.0), os.path.join(out, "alpha_diff.png"), plt)

    amp = np.concatenate([rows[r]["amp"] for r in RUNS])
    width = max(rows[r]["width"].max() for r in RUNS)
    macros = dict(
        xlo=x[0] - (x[1] - x[0]) / 2,
        xhi=x[-1] + (x[1] - x[0]) / 2,
        ylo=y[keep][0] - dy / 2,
        yhi=y[keep][-1] + dy / 2,
        dmax=dmax,
        tend=float(f"{t[-1]:.3g}"),
        **log_axis("amp", amp.min(), amp.max()),
        wmax=math.ceil(10 * width) / 10,
        **log_axis("diff", diffs[:, 1:].min(), diffs[:, 1:].max()),
        **{f"t{c}": float(f"{t[j]:.2g}") for c, j in zip("abcd", snaps)},
    )
    with open(os.path.join(out, "meta.tex"), "w") as f:  # round off cell-centre arithmetic (and -0) so pgfplots gets e.g. 0, not -4e-19
        f.writelines(f"\\newcommand{{\\rt{k}}}{{{round(v, 9) + 0.0:.6g}}}\n" if isinstance(v, float) else f"\\newcommand{{\\rt{k}}}{{{v}}}\n" for k, v in macros.items())
    print(f"wrote {out}/: amp.txt, lin.txt, mix.txt, diff.txt, alpha_truth_[1-4].png, alpha_diff.png, meta.tex (field crop y = {ylim[0]:.2f}..{ylim[1]:.2f} m)")


def log_axis(name, lo, hi, max_ticks=6):
    """Macros <name>min, <name>max and <name>tickten for a log axis over [lo, hi]: decades in equal steps of at most max_ticks
    labels, widened at the bottom so the axis ends on labelled ticks at both ends."""
    a, b = math.floor(math.log10(lo)), math.ceil(math.log10(hi))
    step = math.ceil((b - a) / (max_ticks - 1))
    a = b - step * math.ceil((b - a) / step)
    return {f"{name}min": f"1e{a}", f"{name}max": f"1e{b}", f"{name}tickten": ",".join(map(str, range(a, b + 1, step)))}


def raster(field, color, path, plt, px=1200):
    """field[y, x] (y up) as an RGB image, each cell an integer block of pixels so cells stay sharp in the PDF."""
    rgb = np.clip(color(np.flipud(field)), 0, 1)
    rep = max(1, px // field.shape[0])
    plt.imsave(path, np.repeat(np.repeat(rgb, rep, axis=0), rep, axis=1))


if __name__ == "__main__":
    main()
