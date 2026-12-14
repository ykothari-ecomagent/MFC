#!/usr/bin/env python3
"""Instability growth and mixing of 2D_kh_closure runs, and each run's distance from the finest run of its Riemann solver.

    python3 growth.py runs/N128 runs/N256 runs/N512 [--plot growth.png]

A run's reference is the finest run given with the same Riemann solver (directory names containing "hllc" are HLLC, all
others HLL; "nn" marks the learned correction, which runs on HLL). Per save it prints
  KE_y   <rho v^2>/2, the kinetic energy of the cross-stream velocity: zero for the unperturbed layers, it grows as they roll up
  mixed  <4 alpha_1 (1 - alpha_1)>: 0 where either fluid is pure, 1 where they are 50/50
  err    <|alpha_1 - alpha_1,ref|>, with the reference box-filtered onto the run's grid
  verr   <|(u, v) - (u, v)_ref|>, likewise; with viscosity the velocity converges with the grid, alpha_1 (never diffused) need not
"""

import argparse
import glob
import os
import re

import numpy as np

NVAR = 7  # 5-equation model, 2 fluids, 2D: alpha_rho_1, alpha_rho_2, rho u, rho v, E, alpha_1, alpha_2


def read_inp(d):
    out = {}
    for name in ("pre_process.inp", "simulation.inp"):
        for line in open(os.path.join(d, name)):
            match = re.match(r"\s*([^=\s]+)\s*=\s*(\S+)", line)
            if match:
                out[match.group(1)] = match.group(2).strip("'\",")
    return out


def load(d):
    """(N, times, fields) of a parallel_io run; fields[k] is (NVAR, N, N), indexed [var, y, x]."""
    inp = read_inp(d)
    n = int(inp["m"]) + 1
    files = {int(m.group(1)): f for f in glob.glob(os.path.join(d, "restart_data", "*")) if (m := re.search(r"lustre_(\d+)\.dat$", f))}
    saves = sorted(files)
    fields = [np.fromfile(files[k], dtype=np.float64)[: NVAR * n * n].reshape(NVAR, n, n) for k in saves]
    # Adaptive dt lands a save near, not on, k * t_save; restart_data/time_<k>.dat holds the time reached
    times = [np.fromfile(os.path.join(d, "restart_data", f"time_{k}.dat"), dtype=np.float64)[0] if k else 0.0 for k in saves]
    return n, np.array(times), fields


def box(a, f):
    """Mean over f x f blocks."""
    n = a.shape[0] // f
    return a.reshape(n, f, n, f).mean(axis=(1, 3))


def metrics(q):
    rho = q[0] + q[1]
    alpha = q[5]
    return 0.5 * np.mean(q[3] ** 2 / rho), np.mean(4 * alpha * (1 - alpha))


def velocity_gap(q, r, f):
    """Mean |(u, v) - (u, v)_ref|, with the reference's density and momentum box-filtered onto the run's grid before dividing."""
    rho, rho_r = q[0] + q[1], box(r[0] + r[1], f)
    return np.mean(np.hypot(q[2] / rho - box(r[2], f) / rho_r, q[3] / rho - box(r[3], f) / rho_r))


def solver(name):
    return "HLLC" if "hllc" in name else "HLL"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="Run directories.")
    parser.add_argument("--plot", help="Write a figure to this file.")
    parser.add_argument("--diff", choices=["alpha", "velocity"], default="velocity", help="Difference the figure plots (err or verr).")
    args = parser.parse_args()

    runs = {os.path.basename(os.path.normpath(d)): load(d) for d in args.runs}
    ref = {s: max((runs[k][0], k) for k in runs if solver(k) == s)[1] for s in map(solver, runs)}
    table = {}
    for name, (n, t, q) in runs.items():
        ref_n, _, ref_q = runs[ref[solver(name)]]
        ke, mixed = np.array([metrics(x) for x in q]).T
        # Compared save by save: every run saves at the same nominal times, reached to within a fraction of a step
        err = np.array([np.mean(np.abs(x[5] - box(r[5], ref_n // n))) for x, r in zip(q, ref_q)])
        verr = np.array([velocity_gap(x, r, ref_n // n) for x, r in zip(q, ref_q)])
        table[name] = dict(n=n, t=t, ke=ke, mixed=mixed, err=err, verr=verr, alpha=q[-1][5], ref=ref[solver(name)])

    cols = ("KE_y", "mixed", "err", "verr")
    print(f"{'t':>5} " + " ".join(f"{name + ' ' + col:>16}" for name in table for col in cols))
    for i, ti in enumerate(next(iter(table.values()))["t"]):
        print(f"{ti:5.2f} " + " ".join(f"{r['ke'][i]:16.3e} {r['mixed'][i]:16.4f} {r['err'][i]:16.4f} {r['verr'][i]:16.4f}" for r in table.values()))

    if args.plot:
        plot(table, args.plot, "verr" if args.diff == "velocity" else "err")


def end_labels(ax, ends, color, gap=0.07):
    """Label each line at its last point, spreading the labels apart in axes fraction so they never overlap."""
    to_frac = lambda x, y: ax.transLimits.transform(ax.transScale.transform((x, y)))  # noqa: E731
    pts = sorted(((to_frac(x, y), text) for x, y, text in ends), key=lambda e: e[0][1])
    ys = [p[1] for p, _ in pts]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    shift = max(0.0, ys[-1] - 0.98)
    for (p, text), y in zip(pts, ys):
        ax.annotate(text, xy=p, xycoords="axes fraction", xytext=(p[0] + 0.015, y - shift), textcoords="axes fraction", va="center", color=color)


def plot(table, path, diff):
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415
    from matplotlib.colors import LinearSegmentedColormap  # noqa: PLC0415

    ink, ink2, grid = "#191919", "#666666", "#e7e7e7"
    corrected = {name: "nn" in name for name in table}  # names with "cnn" are the CNN correction, other "nn" the MLP
    kind = {k: (" + CNN correction" if "cnn" in k else " + MLP correction") if corrected[k] else "" for k in table}
    both = len({solver(k) for k in table}) > 1
    if both:  # hue by method (HLL blue, HLLC aqua, learned correction orange); dashes mark the coarser grids
        finest = max(r["n"] for r in table.values())
        color = {k: "#f47230" if corrected[k] else {"HLL": "#257de0", "HLLC": "#00b894"}[solver(k)] for k in table}
        style = {k: "-" if r["n"] == finest else "--" for k, r in table.items()}
    else:  # ordinal blue by grid, coarse light to fine dark; orange for the learned correction
        ramp = ["#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96"]  # steps 250-650
        k = sum(not c for c in corrected.values())
        blues = iter(ramp[round(i * (len(ramp) - 1) / max(k - 1, 1))] for i in range(k)) if k > 1 else iter(ramp[4:5])
        color = {k: ("#00b894" if "cnn" in k else "#f47230") if c else next(blues) for k, c in corrected.items()}
        style = dict.fromkeys(table, "-")
    label = {k: f"{r['n']}²" + (f" {solver(k)}" if both else "") + kind[k] for k, r in table.items()}
    fluids = LinearSegmentedColormap.from_list("fluids", ["#257de0", "#efefef", "#ec4647"])  # fluid 2 | mixed | fluid 1
    plt.rcParams.update({"font.size": 9, "text.color": ink, "axes.labelcolor": ink2, "xtick.color": ink2, "ytick.color": ink2})

    fig = plt.figure(figsize=(3.2 * len(table), 6.4), constrained_layout=True)
    sub = fig.subfigures(2, 1, height_ratios=[1.15, 1])
    top = sub[0].subplots(1, len(table))
    for ax, (name, r) in zip(np.atleast_1d(top), table.items()):
        im = ax.imshow(r["alpha"], origin="lower", extent=(0, 1, 0, 1), cmap=fluids, vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(label[name], color=ink)
        ax.set_xticks([])
        ax.set_yticks([])
    sub[0].colorbar(im, ax=top, shrink=0.8, label="fluid 1 volume fraction (0.5 = fully mixed)")
    sub[0].suptitle(f"Fluid 1 volume fraction at t = {next(iter(table.values()))['t'][-1]:.2f}", color=ink)

    left, right = sub[1].subplots(1, 2)
    panels = ((left, "ke", list(table)), (right, diff, [k for k in table if table[k]["ref"] != k]))  # a reference's error is 0
    for ax, key, names in panels:
        for name in names:
            ax.plot(table[name]["t"], table[name][key], color=color[name], ls=style[name], lw=2, label=label[name])
    left.set_yscale("log")
    left.set_title("Cross-stream kinetic energy (instability growth)", color=ink)
    ref = label[next(iter(table.values()))["ref"]]
    right.set_title("Difference from the finest run with the same solver" if both else f"Difference from {ref}, averaged onto each grid", color=ink)
    for ax in (left, right):
        ax.set_xlabel("t")
        ax.grid(color=grid, lw=0.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color(grid)
        ax.spines["bottom"].set_color(grid)
        ax.legend(frameon=False, loc="upper left", title="run")
        ax.set_xlim(right=ax.get_xlim()[1] * 1.22)
    right.set_ylabel("mean |α₁ − α₁,ref|" if diff == "err" else "mean |u − u_ref|")
    for ax, key, names in panels:
        end_labels(ax, [(table[k]["t"][-1], table[k][key][-1], label[k]) for k in names], ink2)
    fig.savefig(path, dpi=160, facecolor="#ffffff")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
