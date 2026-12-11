#!/usr/bin/env python3
"""Compare the surrogate run against the truth run: field errors, detonation front and speed, peak
pressure, admissibility, burn completion. Writes results/metrics<tag>.json, results/*<tag>.png and
results/model.png (the network against the burn law). Needs numpy, matplotlib and onnxruntime.
  python compare.py                                   # runs/truth vs runs/surrogate (the training resolution)
  python compare.py --res 1.0 --suffix _res1          # runs/truth_res1 vs runs/surrogate_res1 (twice as fine)
  python compare.py --variant _vol                    # runs/truth vs runs/surrogate_vol (--limit volume)"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import burn  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--res", default="0.5", help="the runs' --res, which sets dt")
ap.add_argument("--suffix", default="", help="run-directory and output-file suffix")
ap.add_argument("--variant", default="", help="surrogate run-directory infix, e.g. _vol for runs/surrogate_vol<suffix>")
args = ap.parse_args()

TRUTH, SURR = (os.path.join(burn.HERE, "runs", k + args.suffix) for k in ("truth", "surrogate" + args.variant))
TAG = args.variant + args.suffix
OUT = os.path.join(burn.HERE, "results")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
STYLE = {"truth": dict(color="#257de0", ls="-", lw=2), "surrogate": dict(color="#f47230", ls="--", lw=2)}

c = burn.case_dict("--res", args.res)
steps = sorted(set(burn.steps(TRUTH)) & set(burn.steps(SURR)))
t = np.array(steps) * c["dt"]
T = [burn.read_step(TRUTH, s, c) for s in steps]
S = [burn.read_step(SURR, s, c) for s in steps]
x = T[0]["x"]
dx = x[1] - x[0]


def front(f):
    """Rightmost position where the product fraction crosses 0.5, interpolated between cells."""
    i = np.nonzero(f["a2"] >= 0.5)[0]
    if len(i) == 0 or i[-1] + 1 >= len(x):
        return np.nan
    i = i[-1]
    a, b = f["a2"][i], f["a2"][i + 1]
    return x[i] + dx * (a - 0.5) / (a - b)


def rel_l1(a, b):
    return float(np.abs(a - b).sum() / max(np.abs(b).sum(), 1e-300))


def burnout(f):
    """Reactant left: volume fraction 1 - lambda, and mass fraction alpha_rho_1 / rho (negative if over-burnt)."""
    y1 = f["ar1"] / f["rho"]
    return {"volume_mean": float(np.mean(f["a1"])), "volume_max": float(f["a1"].max()), "mass_mean": float(y1.mean()), "mass_min": float(y1.min())}


xf = {"truth": np.array([front(f) for f in T]), "surrogate": np.array([front(f) for f in S])}
fit = (t > 0.25 * t[-1]) & np.isfinite(xf["truth"]) & np.isfinite(xf["surrogate"])
speed = {k: float(np.polyfit(t[fit], v[fit], 1)[0]) for k, v in xf.items()}
peak = {"truth": np.array([f["p"].max() for f in T]), "surrogate": np.array([f["p"].max() for f in S])}
err_p = np.array([rel_l1(s["p"], f["p"]) for s, f in zip(S, T)])
err_lam = np.array([rel_l1(s["a2"], f["a2"]) for s, f in zip(S, T)])
err_rho = np.array([rel_l1(s["rho"], f["rho"]) for s, f in zip(S, T)])
late = t > 0.25 * t[-1]

metrics = {
    "frames": len(steps),
    "front_exits_us": float(t[np.argmax(~np.isfinite(xf["truth"]) & (t > t[1]))] * 1e6) if (~np.isfinite(xf["truth"][1:])).any() else None,
    "t_end_us": float(t[-1] * 1e6),
    "detonation_speed_m_s": speed,
    "detonation_speed_rel_err": abs(speed["surrogate"] - speed["truth"]) / speed["truth"],
    "front_offset_max_cells": float(np.nanmax(np.abs(xf["surrogate"] - xf["truth"])) / dx),
    "peak_pressure_GPa_mean_late": {k: float(v[late].mean() / 1e9) for k, v in peak.items()},
    "peak_pressure_rel_err_mean_late": float(np.mean(np.abs(peak["surrogate"][late] - peak["truth"][late]) / peak["truth"][late])),
    "rel_l1_pressure": {"max": float(err_p.max()), "final": float(err_p[-1])},
    "rel_l1_density": {"max": float(err_rho.max()), "final": float(err_rho[-1])},
    "rel_l1_product_fraction": {"max": float(err_lam.max()), "final": float(err_lam[-1])},
    "admissible": {
        "min_alpha_1": float(min(f["a1"].min() for f in S)),
        "max_alpha_2": float(max(f["a2"].max() for f in S)),
        "min_alpha_rho": float(min(min(f["ar1"].min(), f["ar2"].min()) for f in S)),
    },
    "final_unburnt": {k: burnout(run[-1]) for k, run in (("truth", T), ("surrogate", S))},
    "mass_rel_diff_final": float(abs(S[-1]["rho"].sum() - T[-1]["rho"].sum()) / T[-1]["rho"].sum()),
}
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, f"metrics{TAG}.json"), "w") as f:
    json.dump(metrics, f, indent=2)
print(json.dumps(metrics, indent=2))


# Figures
def style(ax, xlabel, ylabel):
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)


plt.rcParams.update({"font.family": "sans-serif", "text.color": INK})

# Profiles at three times: pressure (top) and product fraction (bottom).
inside = np.flatnonzero(np.isfinite(xf["truth"]))
picks = inside[[len(inside) // 4, len(inside) // 2, len(inside) - 1]]
fig, axes = plt.subplots(2, 3, figsize=(12, 5.6), sharex="col", constrained_layout=True)
for col, k in enumerate(picks):
    for name, run in (("truth", T), ("surrogate", S)):
        axes[0, col].plot(x * 1e3, run[k]["p"] / 1e9, label=name, **STYLE[name])
        axes[1, col].plot(x * 1e3, run[k]["a2"], label=name, **STYLE[name])
    axes[0, col].set_title(f"t = {t[k] * 1e6:.1f} µs", color=INK, fontsize=10, loc="left")
    style(axes[0, col], "", "pressure [GPa]" if col == 0 else "")
    style(axes[1, col], "x [mm]", "product fraction λ" if col == 0 else "")
    axes[1, col].set_ylim(-0.03, 1.03)
axes[0, 0].legend(frameon=False, fontsize=9)
fig.suptitle(f"Reactive-burn detonation, {len(x)} cells: computed burn source (truth) vs learned surrogate", color=INK, fontsize=11, x=0.01, ha="left")
fig.savefig(os.path.join(OUT, f"profiles{TAG}.png"), dpi=150)

# Front position over time, then its offset in cells (separate charts: different units).
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6), constrained_layout=True)
for name in ("truth", "surrogate"):
    a1.plot(t * 1e6, xf[name] * 1e3, label=f"{name}: D = {speed[name]:.0f} m/s", **STYLE[name])
style(a1, "t [µs]", "front position [mm]")
a1.legend(frameon=False, fontsize=9)
a1.set_title("Detonation front (λ = 0.5)", color=INK, fontsize=10, loc="left")
a2.plot(t * 1e6, (xf["surrogate"] - xf["truth"]) / dx, color=STYLE["surrogate"]["color"], lw=2)
a2.axhline(0, color=INK2, lw=0.8)
style(a2, "t [µs]", "surrogate − truth [cells]")
a2.set_title("Front offset", color=INK, fontsize=10, loc="left")
fig.savefig(os.path.join(OUT, f"front{TAG}.png"), dpi=150)

# Relative L1 field error over time (one unit, one axis).
fig, ax = plt.subplots(figsize=(6.5, 3.6), constrained_layout=True)
for label, err, col in (("pressure", err_p, "#257de0"), ("density", err_rho, "#f47230"), ("product fraction", err_lam, "#00b894")):
    ax.semilogy(t[1:] * 1e6, np.maximum(err[1:], 1e-16), color=col, lw=2, label=label)
exits = t[np.argmax(~np.isfinite(xf["truth"]) & (t > t[1]))] if (~np.isfinite(xf["truth"][1:])).any() else None
if exits is not None:
    ax.axvline(exits * 1e6, color=INK2, lw=0.8, ls=":")
    ax.annotate("front leaves domain", (exits * 1e6, 0.03), xycoords=("data", "axes fraction"), ha="right", va="bottom", fontsize=8, color=INK2, xytext=(-4, 0), textcoords="offset points")
style(ax, "t [µs]", "relative L1 error vs truth")
ax.legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0.3, 0.0))
ax.set_title("Surrogate field error", color=INK, fontsize=10, loc="left")
fig.savefig(os.path.join(OUT, f"error{TAG}.png"), dpi=150)

# Burn completion at the last frame: what is left, by volume (log) and by mass (can go negative).
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6), constrained_layout=True)
for name, run in (("truth", T), ("surrogate", S)):
    f = run[-1]
    a1.semilogy(x * 1e3, np.maximum(f["a1"], 1e-6), label=name, **STYLE[name])
    a2.plot(x * 1e3, 100 * f["ar1"] / f["rho"], label=name, **STYLE[name])
a1.set_ylim(5e-7, 2e-2)
a1.annotate("truth: machine zero, drawn at 1e-6", (x[-1] * 1e3, 1.4e-6), ha="right", va="bottom", fontsize=8, color=INK2)
style(a1, "x [mm]", "unburnt volume fraction 1 − λ")
a1.set_title(f"Reactant left by volume, t = {t[-1] * 1e6:.1f} µs", color=INK, fontsize=10, loc="left")
a1.legend(frameon=False, fontsize=9, loc="center right")
a2.axhline(0, color=INK2, lw=0.8)
style(a2, "x [mm]", "reactant mass fraction α₁ρ₁/ρ [%]")
a2.set_title("Reactant left by mass (negative: burnt more than there was)", color=INK, fontsize=10, loc="left")
fig.savefig(os.path.join(OUT, f"burnout{TAG}.png"), dpi=150)


def model_figure(path):
    """The network against the burn law it learned, off the run: the tail of the burn and the ignition threshold."""
    sess = ort.InferenceSession(path)
    name = sess.get_inputs()[0].name
    rho = 2400.0

    def rates(lam, p):
        x = np.stack([rho * (1 - lam), rho * lam, p, lam], axis=1)
        nn = np.array([sess.run(None, {name: r[None].astype(np.float32)})[0][0, 3] for r in x])
        return burn.burn_source(*x.T, c)[1], nn

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    u = np.logspace(-4, 0, 120)
    for pg in (10, 20, 35):
        law, nn = rates(1 - u, np.full_like(u, pg * 1e9))
        a1.loglog(u, law, label="burn law" if pg == 10 else None, **STYLE["truth"])
        a1.loglog(u, np.maximum(nn, 1e2), label="surrogate" if pg == 10 else None, **STYLE["surrogate"])
        a1.annotate(f"{pg} GPa", (1, law[-1]), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=INK2)
    a1.set_ylim(1e2, 3e8)
    style(a1, "unburnt fraction 1 − λ", "burn rate dλ/dt [1/s]")
    a1.set_title("End of the burn (surrogate rates of 0 drawn at the axis)", color=INK, fontsize=10, loc="left")
    a1.legend(frameon=False, fontsize=9, loc="upper left")
    p = np.linspace(0, 3e9, 300)
    law, nn = rates(np.zeros_like(p), p)
    a2.plot(p / 1e9, law / 1e6, label="burn law", **STYLE["truth"])
    a2.plot(p / 1e9, nn / 1e6, label="surrogate", **STYLE["surrogate"])
    a2.axvline(c["rburn%pign"] / 1e9, color=INK2, lw=0.8, ls=":")
    a2.annotate("ignition pressure", (c["rburn%pign"] / 1e9, 0.95), xycoords=("data", "axes fraction"), xytext=(4, 0), textcoords="offset points", fontsize=8, color=INK2, va="top")
    style(a2, "pressure [GPa]", "burn rate dλ/dt [10⁶/s]")
    a2.set_title("Ignition threshold (unburnt, λ = 0)", color=INK, fontsize=10, loc="left")
    a2.legend(frameon=False, fontsize=9, loc="lower right")
    fig.savefig(os.path.join(OUT, "model.png"), dpi=150)


model_figure(os.path.join(burn.HERE, "burn_rate.onnx"))
print(f"wrote {OUT}/{{profiles,front,error,burnout}}{TAG}.png and {OUT}/model.png")
