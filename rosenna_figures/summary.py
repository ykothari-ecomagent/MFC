#!/usr/bin/env python3
"""One figure, one panel per case: each network running inside MFC against its reference, from the runs' saved output.

Run with MFC's venv from the repository root: build/venv/bin/python rosenna_figures/summary.py
"""

import importlib.util
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
EX = os.path.join(ROOT, "examples")

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
REF = dict(color="#bdbdbd", lw=6, solid_capstyle="round")  # the reference, drawn wide so a matching line shows on top of it
BASE = dict(color=TEXT, lw=1.4, ls=(0, (4, 3)))  # MFC without the network
NET1 = dict(color="#257de0", lw=2)


def module(case, name):
    """An example's analysis script, imported by path with its own folder on sys.path for its sibling imports."""
    d = os.path.join(EX, case)
    sys.path.insert(0, d)
    spec = importlib.util.spec_from_file_location(f"{case}_{name}", os.path.join(d, f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    sys.path.remove(d)
    return m


def rayleigh_taylor(ax):
    rt = module("2D_rayleigh_taylor_surrogate", "compare")
    for run, style, label in (("truth", REF, "MFC gravity"), ("learned", NET1, "MLP source term")):
        t, saves, _, y, _ = rt.load(os.path.join(EX, "2D_rayleigh_taylor_surrogate", "runs", run))
        ax.plot(t, [rt.mixing_width(a, y) for a, _ in saves], label=label, **style)
    ax.set(xlabel="t (s)", ylabel="mixing width (m)")
    return "Rayleigh–Taylor, 2-D", "MLP replaces gravity (source term)", "Growth rate within 0.14% of MFC gravity", {}


def kh_gap(ax, ref, tag):
    """The relative L2 velocity error, |(u, v) - (u, v)_ref| / |(u, v)_ref| over all cells, of the 64^2 runs (plain, and with the
    CNN trained through the solver) against the 512^2 run box-filtered onto 64^2, save by save; returns its change at each save."""
    kh = module("2D_kh_closure", "growth")
    truth = np.load(os.path.join(EX, "2D_kh_closure", "runs", ref, "filtered64.npz"))["q"]

    def velocity(x):  # momentum over density, so the filtered truth's velocity is box(rho u) / box(rho)
        return np.stack([x[2], x[3]]) / (x[0] + x[1])

    errors = {}
    for v, style, label in (("plain", BASE, "64², MFC alone"), ("cnn", NET1, "64² + CNN")):
        _, t, q = kh.load(os.path.join(EX, "2D_kh_closure", "runs", f"{tag}_hllc_{v}"))
        errors[v] = np.array([np.linalg.norm(velocity(x) - velocity(r)) / np.linalg.norm(velocity(r)) for x, r in zip(q, truth)])
        ax.plot(t, 100 * errors[v], label=label, **style)
    ax.set(xlabel="t", ylabel="relative L2 velocity error vs 512² (%)", ylim=(0, None))
    return t, np.divide(errors["cnn"], errors["plain"], out=np.ones_like(errors["plain"]), where=errors["plain"] > 0) - 1


def kelvin_helmholtz(ax):
    t, change = kh_gap(ax, "Re1e4_N512_hllc", "sitl")
    ax.axvspan(2.0, t[-1] + 0.15, color="#f0f0f0", lw=0, zorder=0)  # the period training never saw
    ax.set_xlim(right=t[-1] + 0.15)
    ax.text(2.05, 0.03, "never trained on", transform=ax.get_xaxis_transform(), ha="left", va="bottom", fontsize=8.5, color=TEXT2)
    k = int(np.argmin(np.abs(t - 2.0)))
    return "Kelvin–Helmholtz, 2-D, viscous", "CNN (5×5) trained through a PyTorch copy of MFC", f"Error vs 512² {change[k]:+.0%} at t = 2".replace("-", "−"), {}


def kelvin_helmholtz_heldout(ax):
    t, change = kh_gap(ax, "Heldout_N512_hllc", "heldout")
    k2, k3 = (int(np.argmin(np.abs(t - x))) for x in (2.0, 3.0))
    return "Kelvin–Helmholtz, a flow never seen", "Same CNN, a different initial perturbation", f"Error vs 512² {change[k2]:+.0%} at t = 2, {change[k3]:+.0%} at t = 3".replace("-", "−"), {}


def qbmm(ax):
    mom = module("0D_qbmm_lstm", "moments")
    mc = np.load(os.path.join(EX, "0D_qbmm_lstm", "data", "mc_r0.5.npz"))
    ax.plot(mc["t"], mc["mu"][:, 1], label="Monte Carlo", **REF)
    err = {}
    for run, style, label in (("qbmm_r0.5", BASE, "QBMM"), ("lstm_r0.5", NET1, "QBMM + LSTM")):
        t, _, mu, _, _ = mom.load(os.path.join(EX, "0D_qbmm_lstm", "runs", run))
        ax.plot(t, mu[:, 1], label=label, **style)
        ref = np.interp(t, mc["t"], mc["mu"][:, 1])
        err[run] = np.sqrt(np.mean((mu[:, 1] - ref) ** 2) / np.mean((ref - ref[0]) ** 2))  # as train.error: over the RMS change
    ax.set(xlabel="t", ylabel="μ₀₁ (mean wall velocity)", ylim=(-0.68, 0.9), yticks=np.arange(-0.6, 0.61, 0.2))
    result = f"μ₀₁ error {err['lstm_r0.5']:.2f} vs QBMM's {err['qbmm_r0.5']:.2f}: the LSTM drifts"
    return "Bubble population (QBMM), 0-D", "LSTM corrects moments, memory per cell", result, dict(loc="upper center", ncol=3, columnspacing=1.0, handlelength=1.6)


def drop(ax):
    dr = module("2D_csf_curvature_cnn", "drop")
    periods = {}
    for run, style, label in (("mode2", REF, "MFC curvature"), ("mode2_cnn", NET1, "CNN curvature")):
        inp, n, t, q = dr.load(os.path.join(EX, "2D_csf_curvature_cnn", "runs", run))
        h = (float(inp["x_domain%end"]) - float(inp["x_domain%beg"])) / n
        X, Y = np.meshgrid(*[float(inp["x_domain%beg"]) + (np.arange(n) + 0.5) * h] * 2)
        a, b = (np.array([np.sum(x[7] * Z**2) for x in q]) for Z in (X, Y))
        D = (a - b) / (a + b)  # elongation along x: the mode-2 shape's sign and size
        ax.plot(t, D, label=label, **style)
        zeros = [t[i] - D[i] * (t[i + 1] - t[i]) / (D[i + 1] - D[i]) for i in range(len(D) - 1) if D[i] * D[i + 1] < 0]
        rho = dr.fields(inp, q[-1])[0]
        exact = 2 * np.pi / np.sqrt(6 * float(inp["sigma"]) / ((rho.max() + rho.min()) * float(inp["patch_icpp(2)%radius"]) ** 3))
        periods[run] = abs(2 * (zeros[1] - zeros[0]) / exact - 1)
    ax.axhline(0, color=GRID, lw=1, zorder=0)
    ax.set(xlabel="t", ylabel="drop elongation")
    result = f"Stable; period off theory: MFC {periods['mode2']:.0%}, CNN {periods['mode2_cnn']:.0%}"
    return "Oscillating drop, 2-D", "CNN replaces surface-tension curvature", result, dict(loc="lower left")


def equation_of_state(ax):
    eos = module("1D_mg_eos_nn", "check")
    for run, style, label in (("exact", REF, "Mie–Grüneisen EOS"), ("nn", NET1, "MLP EOS")):
        d = os.path.join(EX, "1D_mg_eos_nn", "runs", run)
        inp = eos.read_inp(d)
        n = int(inp["m"]) + 1
        ax.plot((np.arange(n) + 0.5) / n, eos.field(d, int(inp["t_step_stop"]), 1, n), label=label, **style)
    ax.set(xlabel="x", ylabel="density", ylim=(0.97, 1.5))
    return "Slab impact, 1-D", "MLP replaces the equation of state", "Shock speed within 0.17% (MFC's own EOS: 0.11%)", dict(loc="upper center", ncol=2)


def style(ax, title, sub, result, legend):
    """Header: the case, how the network enters MFC, and the result; the legend where the panel leaves room."""
    ax.set_title(f"{title}\n\n", loc="left", fontsize=11.5, fontweight="bold", color=TEXT, pad=4)
    ax.text(0, 1.085, sub, transform=ax.transAxes, fontsize=9.5, color=TEXT2, va="bottom")
    ax.text(0, 1.02, result, transform=ax.transAxes, fontsize=9.5, color=TEXT, va="bottom")
    ax.legend(**{"loc": "upper left", "handlelength": 2.2, **legend}, fontsize=8.5, frameon=False, labelcolor=TEXT)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9c9c9c")
    ax.tick_params(colors=TEXT2, labelsize=8.5)
    ax.xaxis.label.set(color=TEXT2, fontsize=9)
    ax.yaxis.label.set(color=TEXT2, fontsize=9)


def main():
    fig, axes = plt.subplots(2, 3, figsize=(13.3, 7.6), facecolor="#ffffff")
    panels = (rayleigh_taylor, kelvin_helmholtz, kelvin_helmholtz_heldout, qbmm, drop, equation_of_state)
    for ax, panel in zip(axes.flat, panels):
        style(ax, *panel(ax))
        print(f"{panel.__name__}: done")

    # The key: one strip along the bottom
    key = [(REF, "reference: MFC's own model, the 512² run, or Monte Carlo"), (BASE, "MFC without the network"), (NET1, "network compiled into MFC by roseNNa")]
    handles = [plt.Line2D([], [], **s) for s, _ in key]
    fig.legend(handles, [text for _, text in key], loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=3, frameon=False, fontsize=10, labelcolor=TEXT, handlelength=3)

    fig.tight_layout(h_pad=2.2, w_pad=2.0, rect=(0, 0.05, 1, 1))
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "summary.png")
    fig.savefig(out, dpi=200, facecolor="#ffffff")
    print(out)


if __name__ == "__main__":
    main()
