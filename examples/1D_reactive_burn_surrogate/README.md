# 1D reactive-burn detonation with a learned burn source

The `1D_reactive_burn` condensed-phase detonation, run twice: with MFC computing its burn source (truth),
and with that source replaced by a small neural network trained on the truth run and compiled into MFC
through [roseNNa](https://github.com/comp-physics/roseNNa). It exercises MFC's general learned-source hook
(`nn_source`) end to end on a laptop CPU: train, plug in, run, measure.

## Run it

```sh
./run.sh
```

runs the truth case, trains the model (`train.py`), checks the generated code against onnxruntime
(`rosenna verify`), builds and runs the surrogate case, then compares (`compare.py`) and times
(`bench.py`) the two. Each step can be run on its own. It needs:

- one Python 3.11+ environment, MFC's own (roseNNa requires 3.11). `./mfc.sh` builds `build/venv` from the
  first `python3`, so create it with 3.11 first (replacing an existing one means removing `build/venv` and
  `build/pyproject.toml`), then add roseNNa and PyTorch to it:
  `python3.11 -m venv build/venv && ./mfc.sh validate examples/1D_reactive_burn_surrogate/case.py`, then
  `build/venv/bin/pip install torch "rosenna @ git+https://github.com/comp-physics/roseNNa#subdirectory=python"`.
  It needs roseNNa's `Mul` and `rosenna verify --inputs`, neither merged upstream yet.
  `TRAIN_PYTHON` names another Python for training only.
- MFC built without MPI is enough (`MFC_FLAGS`, default `--no-mpi -j 8`)

Each run writes to its own directory under `runs/` (`case.py` there wraps the one here). `runs/*_res1`
repeat the comparison at twice the resolution, which the model never saw:
`../../mfc.sh run runs/truth_res1/case.py -t pre_process simulation --no-mpi`, the same for
`runs/surrogate_res1`, then `python compare.py --res 1.0 --suffix _res1`.
`runs/surrogate_vol*` repeat the surrogate runs with `nn_out_positive` on the volume fractions only
(`case.py --limit volume`; see Results), compared with `python compare.py --variant _vol` (add
`--res 1.0 --suffix _res1` for the finer one).

## The hook

`nn_source = 'T'` compiles the ONNX model `nn_model_file` into simulation and adds, in every cell and RHS
evaluation, its outputs to the right-hand side:

| Parameter | Meaning |
|---|---|
| `nn_model_file` | ONNX model, relative to the case directory; its weights are compiled in |
| `nn_in(i)` | primitive-variable index of model input `i` |
| `nn_out(k)` | equation index whose RHS receives model output `k` |
| `nn_out_positive(k)` | if `T`, output `k` may not drive its conserved variable negative within a time step |

The toolchain generates the module with roseNNa at build time, in the precision MFC is built in, and keys
the build on the model's bytes, so a new model rebuilds simulation. Where an output flagged
`nn_out_positive` would overdraw its variable, the cell's whole output vector is scaled down, which keeps
any exchange the model expresses between equations conservative.

Here (1D, 5-equation, two fluids): inputs are `alpha_rho_1, alpha_rho_2, p, alpha_2` (`nn_in` = 1, 2, 4,
6) and the outputs are the sources of `alpha_rho_1, alpha_rho_2, alpha_1, alpha_2` (`nn_out` = 1, 2, 5, 6).

## The surrogate

MFC's burn law (`s_burn_rate`) is a pressure-driven programmed burn: above the ignition pressure the burn
rate is r = d(lambda)/dt = k (1 - lambda) ((p - pign)/pref)^n, and the mass moved from reactant to
product is m = rho r. The network learns only g(state), how fast the remaining reactant burns: here
k ((p - pign)/pref)^n, but it is given the whole state and never the formula. The exported graph forms
r = relu(1 - lambda) relu(g) and m = rho r with fixed layers and roseNNa's `Mul`, and writes
`(-m, +m, -r, +r)`. g is an MLP, 4 -> 64 -> 64 -> 1 with ReLU (4,545 parameters, about 50 s to train on
this CPU). Training data: every cell of every saved truth frame, random states over the same ranges, and
states jittered around the truth run's reaction zone; labels come from the burn law (`burn.burn_source`,
the twin of `s_burn_rate`). What makes it work:

1. **Exact zeros.** relu(1 - lambda) makes the rate exactly zero once burnt, whatever g does. Below the
   ignition pressure, a ReLU on g (added at export; trained without it so it cannot die) and a loss term
   that pushes g below a small margin there give exactly no burn.
2. **Conservation and consistency by construction.** The fixed last layer moves mass and volume between
   the fluids in balance, and m = rho r exactly, so mass and volume burn out together. Input and output
   scaling are folded into g's first and last layers: MFC passes raw primitives and receives raw sources.
3. **Training data covers the reaction zone.** It is 2-4 cells wide, so 158 of the truth run's 61,541
   states lie in it; the states jittered around it are what fixed the detonation speed.

A first model learned m and r directly (4 -> 64 -> 64 -> 2, ReLU at the output, a margin below zero
wherever the truth is zero). It matched the rate to 1.3% in the reaction zone and, in MFC, the detonation
speed to 0.8% (1.1% at 3,000 cells) and the peak pressure to 3.1%, but it did not finish the burn: the margin at lambda = 1 cut its rate to zero once 1 - lambda fell below 0.2-0.9%, and with m and r
off by different errors, mass and volume ran out at different times. Smaller margins or error floors
traded that for false ignition below the ignition pressure or an 8% rate error. The structure above
removes the problem rather than tuning around it.

## Results

A priori (`results/train.json`, relative L2 error of the burn rate / mass transfer):

| States | Burn rate | Mass transfer |
|---|---|---|
| Truth reaction zone | 0.002% | 0.002% |
| All truth-run states | 0.003% | 0.002% |
| Held-out random | 0.005% | 0.005% |

No state where the truth does not burn gets a nonzero burn. The errors are this small because g is a ramp
in pressure here, which a ReLU network represents almost exactly: the comparison below tests the coupling
more than the learning.

A posteriori, MFC truth vs surrogate (`results/metrics*.json`), with `nn_out_positive` on the volume
fractions only (`--limit volume`, `runs/surrogate_vol*`) or on the partial densities too (the default):

| | 1,500 cells, volume | 1,500 cells, default | 3,000 cells (unseen), volume | 3,000 cells, default |
|---|---|---|---|---|
| Detonation speed (truth 8189 / 8173 m/s) | +0.002% | -0.69% | -0.001% | -0.45% |
| Peak (von Neumann) pressure | 0.37% | 2.8% | 1.1% | 1.6% |
| Pressure, max relative L1 | 0.11% | 2.5% | 0.32% | 1.7% |
| Density, max relative L1 | 0.07% | 0.70% | 0.18% | 0.47% |
| Product fraction, max relative L1 | 0.01% | 2.0% | 0.004% | 1.3% |
| Front offset, max | 0.06 cells | 9.3 cells | 0.06 cells | 10.9 cells |
| Reactant left at 8 us, by volume / mass | 0 / -1.4% | 1.4% / 0.003% | 0 / -0.86% | 0.89% / 0.001% |

![Profiles](results/profiles.png)
![Front](results/front.png)
![Error](results/error.png)
![Burn completion](results/burnout.png)
![Model](results/model.png)

The figures show the default 1,500-cell runs; `compare.py` writes the same set for the others. The two limits differ because of
MFC's burn law, not the model. The law takes mass at rho r and volume at r. On the grid, shock compression
moves the reactant's volume fraction ahead of its mass fraction (alpha is advected non-conservatively,
alpha_rho conservatively), so the mass runs out first and the truth keeps burning: at 8 us `alpha_rho_1`
is negative in 1,462 of 1,501 cells, -1.4% of the mass (`burnout.png`, right). Limited on the volume
fractions only, the surrogate follows it and matches the truth to the digits above. Limited on the partial
densities too, so that no model can make a density negative, it stops at zero reactant mass, 0.9-1.4% of
the volume short of lambda = 1 (`burnout.png`, left). The truth's extra burnt mass releases that much more
energy, and detonation speed goes as its square root: hence the default runs' 0.7% and 0.45% slower fronts.

Cost (`results/bench.json`, one Apple-silicon core, gfortran 14 `-O3 -march=native`):

| | Truth | Surrogate |
|---|---|---|
| Burn source per cell | 1.40 ns | 2,139 ns (841 ns with `-ffast-math`) |
| Whole run, ns per grid point, equation and RHS | 40 | 372 (9.3x) |

`rosenna verify` cannot check this model on its own random inputs: they are drawn from [-2, 2], far below
the ignition pressure, where the model is exactly off. `train.py` therefore writes `verify_states.npy`
(the truth run's 158 reaction-zone states and a sample of the rest, 4,096 rows), and `run.sh` verifies on
those: both backends pass, within 6e-7 (relative) of onnxruntime's float32 reference. `bench.py` repeats
the check for the `-O3 -march=native` build it times, on 65,536 states. It finds no missed burns; the
generated code burns where onnxruntime does not only where 1 - lambda is below float32 resolution, which
the float32 reference rounds to fully burnt (rates of at most 4e-8 of the output's range).

A 4,500-parameter network costs about 1,500 times this closed-form rate law, so here the surrogate shows
the workflow and its accuracy, not a speedup: one pays off where the source it replaces costs more than
about 2 us per cell (stiff chemistry, tabulated equations of state, sub-grid models), or once the cost
below comes down.

## Limits

- The model is called once per cell from MFC's loop over the grid. roseNNa's dense layers sum each output
  as one dependent chain, which gfortran vectorizes only under `-ffast-math`; summing all outputs of a
  layer together, in the same order, would vectorize without it and give identical results.
- Weights are embedded in the source, so models stay under roseNNa's 1M-parameter embedding threshold.
- Tested on CPU only. The hook uses MFC's GPU macros, but no GPU build has run it.
