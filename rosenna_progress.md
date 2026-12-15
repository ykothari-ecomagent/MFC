# Neural networks inside MFC through roseNNa: progress update

Branch `mixing-layer-closure`. Links point into this checkout (file:line).

**In one line:** three kinds of network (MLP, CNN, LSTM), trained in PyTorch and compiled to Fortran by roseNNa, now run
inside MFC in six cases and at three different places in the solver. In every case, MFC was checked to apply each network
exactly as trained.

---

## 1. What roseNNa does

Your understanding is right: **PyTorch → ONNX → (roseNNa) → Fortran**.

1. **Train in Python.** Any framework works; here it's PyTorch.
2. **Export to ONNX** with `torch.onnx.export`. ONNX is a standard file format that describes a network as a graph of
   operations (matrix multiply, convolution, LSTM, tanh, ...) plus its weights. PyTorch, TensorFlow and Keras all write it.
3. **roseNNa reads the ONNX file and generates source code**, a Fortran module and/or a C library, written specifically for
   that one network:
   - every loop bound and array size is a fixed number;
   - small models have their weights embedded as constants;
   - there's no parsing, memory allocation or file I/O at run time.

   The result is one `pure` routine, `infer(x, y)`, which a solver can call per grid cell, including inside a GPU loop.

   Internally roseNNa ([doc/methodology.md](../roseNNa/doc/methodology.md)) loads the graph, pre-computes everything
   constant, refuses unsupported operations by name, plans the buffers, emits Fortran/C, and verifies the result against
   onnxruntime (the reference ONNX implementation).
4. **The solver calls the generated routine.** roseNNa does no training and needs no Python when the simulation runs.

roseNNa supports MLPs, CNNs (1-D and 2-D convolutions, pooling), and RNNs (LSTM, GRU).

The current roseNNa is a code generator. The original version, described in its paper (Bati & Bryngelson, *Comp. Phys.
Comm.* 2024), parsed model files at run time.

**How it's wired into MFC.** A case file names an ONNX model (`nn_model_file`).
- At build time, MFC's toolchain calls roseNNa's Python API to generate a module `nn_model` with a routine `nn_infer`, plus
  a small header `nn.fpp` holding the model's widths, its neighbourhood size and its memory size.
- MFC compiles them into the `simulation` executable. The weights are compiled in, so a new model triggers a rebuild.
- One of three hooks then calls `nn_infer` per cell:

| Hook (case parameter) | Where in MFC | The network... |
|---|---|---|
| `nn_source` | end of the right-hand side, [m_rhs.fpp:1007](src/simulation/m_rhs.fpp:1007) | adds its outputs to chosen equations' right-hand sides (source terms) |
| `nn_curvature` | surface tension, [m_surface_tension.fpp:486](src/simulation/m_surface_tension.fpp:486) | replaces MFC's interface-curvature estimate |
| `nn_eos` | equation of state, [m_eos.fpp:254](src/common/m_eos.fpp:254) | replaces a fluid's equation-of-state coefficients |

Two extensions to `nn_source` let other network types plug in:
- `nn_stencil = r`: the network reads each input variable over the (2r+1)ᵈ neighbouring cells, not just the cell itself.
  This is what a CNN needs.
- `nn_state = s`: each cell carries `s` values of the network's memory between time steps (an LSTM's h and c).

---

## 2. The cases

| # | Case | Network | Where in MFC | Inputs | Verified in MFC |
|---|---|---|---|---|---|
| 1 | 1-D reactive-burn detonation | MLP (4→64→64→1, ReLU, with fixed physics layers) | source term | one cell | detonation speed within 0.002% of truth |
| 2 | 2-D Rayleigh–Taylor, gravity replaced | MLP (~1,250 parameters, tanh) | source term | one cell | growth rate −0.14% vs truth |
| 3 | 2-D Kelvin–Helmholtz, coarse-grid correction | MLP (27→64→64→3) **and** CNN (2 conv layers) | source term | 3×3 and 5×5 neighbourhood | applied correction = onnxruntime to 4e-5 / 6e-5 |
| 4 | 0-D bubble population (QBMM), Spencer's 2020 case | **LSTM** (hidden 32) | source term, with memory | moments + memory | 20,000 steps match the Python reference to 1e-12 |
| 5 | 2-D drop, surface-tension curvature | **CNN** (9×9 → 4 conv layers) | **curvature** | 9×9 colour function | curvature = onnxruntime to 1.7e-6 |
| 6 | 1-D Mie–Grüneisen impact | MLP (1→w→w→4, tanh) | **equation of state** | density | pressure = the network's to 2.7e-7 |

So that's three network types (MLP, CNN, LSTM) at three places in MFC (source term, curvature, equation of state).

### Case 1: 1-D reactive burn ([example](examples/1D_reactive_burn_surrogate/README.md))
A condensed-phase detonation where the network replaces MFC's burn law (`s_burn_rate`). Fixed layers build in exact zeros
and mass conservation.
- **Result:** with the limiter on the volume fractions, the detonation speed is within 0.002% and the peak pressure within
  0.37% at the training resolution, and within 0.001% and 1.1% at twice that resolution, which it never saw.
- **Status:** done before this work. Commit `7f6bd44a` added the `nn_source` hook and `3990b1bb` the example.

### Case 2: 2-D Rayleigh–Taylor ([case.py](examples/2D_rayleigh_taylor_surrogate/case.py), [train.py](examples/2D_rayleigh_taylor_surrogate/train.py), [compare.py](examples/2D_rayleigh_taylor_surrogate/compare.py))
A heavy fluid above a light one, with MFC's gravity turned off and an MLP adding ρg and ρvg instead.
- **The control:** a second network with fixed weights computes the exact formula, and it matches truth to 1.6e-5, which
  separates what the hook changes from what training loses.
- **Result:** the learned run's growth rate is 6.4370 1/s against truth's 6.4461 (−0.14%; linear theory gives 6.5067), and
  its mixing width at 2 s is 0.7785 m against 0.7787.
- **Caveat:** the network learns a known, cheap term. It proves the pipeline, not a speed-up.

### Case 3: 2-D Kelvin–Helmholtz ([case.py](examples/2D_kh_closure/case.py), [targets.py](examples/2D_kh_closure/targets.py), [train.py](examples/2D_kh_closure/train.py), [check_wiring.py](examples/2D_kh_closure/check_wiring.py), [growth.py](examples/2D_kh_closure/growth.py))
The network corrects a 128² run toward a 512² run averaged down to 128².
- **Training data:** MFC's own coarse solver is restarted from averaged fine states and stepped forward. The difference
  from the next fine state is the correction it missed.
- **The two networks:**
  - an MLP on 3×3 neighbourhoods;
  - a CNN that treats the 5×5 neighbourhood as a 3-channel image (u, v, α): two 3×3 convolutions, then a linear layer.

  [check_wiring.py](examples/2D_kh_closure/check_wiring.py) confirms MFC applies each exactly as onnxruntime evaluates it.
- **Accuracy:** both overshoot, because they were trained one step at a time and their corrections compound (Um et al.
  2020).
  - The MLP gives 2.4× too much cross-stream energy at t = 0.5.
  - The CNN tracks the instability's growth within about 10% at t = 0.6.
  - Both end further from 512² than plain 128²: field difference 0.134 (MLP) and 0.101 (CNN) against 0.076.
  - Cost is 8–9× per step.
- **What we learned along the way** (figures `hllc.png`, `viscous.png`):
  - Switching the Riemann solver from HLL to HLLC, with no ML at all, recovers most of the coarse grid's missing growth:
    from 29% to 76% of its 512² counterpart at t = 0.5.
  - Without viscosity there is no converged truth: 512² HLL and HLLC differ by more than coarse and fine do.
  - A viscous variant (`--Re`, smooth layers) converges at 512², where HLL and HLLC agree within 0.1% in peak energy.
- **Trained through the solver (viscous, 64², HLLC):**
  - [solver.py](examples/2D_kh_closure/solver.py) is a PyTorch copy of MFC's step for this case: WENO5, HLLC, viscous
    stress, RK3 and the adaptive time step. [check_solver.py](examples/2D_kh_closure/check_solver.py) shows it matches MFC
    to 1e-15 per step and 6e-13 over the 2,500-step run.
  - [train_sitl.py](examples/2D_kh_closure/train_sitl.py) trains the same 5×5 CNN with the solver in the loop. The truth is
    512² averaged to 64². Windows grow from 16 to 80 steps, using t ≤ 2 only.
  - In MFC ([eval_sitl.sh](examples/2D_kh_closure/eval_sitl.sh), figure `sitl.png`), from the same initial state. The error
    is the relative L2 velocity error against the 512² run averaged to 64², ‖(u, v) − (u, v)₅₁₂‖ / ‖(u, v)₅₁₂‖ over all
    cells:

    | t | velocity error vs 512², plain 64² → with CNN | cross-stream energy vs 512², plain → with CNN |
    |---|---|---|
    | 1 | 1.14% → 0.71% (−38%) | −14% → −6% |
    | 2 | 2.59% → 1.60% (−38%) | −13% → −1% |
    | 3 (never trained on) | 3.66% → 3.34% (−9%) | −10% → −1% |

  - [check_sitl.py](examples/2D_kh_closure/check_sitl.py): MFC's run with the compiled CNN matches the PyTorch copy with the
    exported weights to 8e-13, so MFC applies the network exactly as trained.
  - Cost is 5.6× per step.
  - **A flow it never saw** (`case.py --heldout`, figure `heldout.png`): each layer seeded with one and two wavelengths at
    other phases and half the amplitude, which grows into one large wave instead of two vortex pairs. No retraining:

    | t | velocity error vs 512², plain 64² → with CNN | cross-stream energy vs 512², plain → with CNN |
    |---|---|---|
    | 1 | 0.70% → 0.46% (−35%) | −12% → −4% |
    | 2 | 2.18% → 1.23% (−44%) | −10% → −1% |
    | 3 | 5.37% → 4.21% (−22%) | −5% → +3% |

  - **Limit:** the correction acts on momentum and energy, so the volume fraction stays as smeared as plain 64².

### Case 4: QBMM bubble moments with an LSTM ([case.py](examples/0D_qbmm_lstm/case.py), [mc.c](examples/0D_qbmm_lstm/mc.c), [qbmm.py](examples/0D_qbmm_lstm/qbmm.py), [train.py](examples/0D_qbmm_lstm/train.py), [check_lstm.py](examples/0D_qbmm_lstm/check_lstm.py))
This is the case from Bryngelson, Charalampopoulos, Sapsis & Colonius (2020, *IJMF* 127): a population of Rayleigh–Plesset
bubbles under a step in pressure, using MFC's QBMM (CHyQMOM) closure. It runs as a uniform, periodic domain, so it's
effectively zero-dimensional.
- **The ingredients:**
  - **Truth:** Monte Carlo of 10⁵ bubbles ([mc.c](examples/0D_qbmm_lstm/mc.c), with per-bubble adaptive steps).
  - **A Python copy of MFC's step:** [qbmm.py](examples/0D_qbmm_lstm/qbmm.py), in PyTorch, matching MFC to 1e-12.
  - **The network:** an LSTM that corrects the μ01, μ11 and μ02 equations. It reads the pressure, n and the moments, and
    carries its h and c per cell through `nn_state`.
- **Verified in MFC:** MFC + LSTM matches the Python copy + the same LSTM to 1e-12 over 20,000 steps
  ([check_lstm.py](examples/0D_qbmm_lstm/check_lstm.py)).
- **Accuracy:** worse than plain QBMM (μ01 error 0.28 against 0.068 at pressure ratio 0.5). The LSTM's memory drifts over
  long runs.
- **Findings:**
  - MFC's 4-node closure can't be stabilised by any correction of this form for pressure ratios ≤ 0.3, even with the exact
    targets.
  - μ10 and μ20 need no correction: their equations are polynomial, so the quadrature is exact.

### Case 5: surface-tension curvature with a CNN ([README](examples/2D_csf_curvature_cnn/README.md), [train.py](examples/2D_csf_curvature_cnn/train.py), [drop.py](examples/2D_csf_curvature_cnn/drop.py))
A CNN estimates interface curvature from the 9×9 colour function around a cell, replacing MFC's estimate in balanced-force
surface tension. It's trained on synthetic drops, so no simulation is needed.

| | MFC's curvature | CNN, trained on circles | CNN, trained with ripples |
|---|---|---|---|
| static drop, spurious speed | 0.0207 | **0.0112** | 0.0252 |
| static drop, pressure jump (exact 1) | 1.0041 | **1.0013** | 0.9848 |
| mode-2 oscillating drop | runs; period 5.2% from theory | **unstable** (5-cell ripples grow; aborts at t = 7) | runs; period 14.7% from theory |

- The circle-trained CNN halves the spurious currents, but it gives short ripples no restoring force.
- Adding ripples to the training fixes that stability but costs accuracy at this network size.
- Cost is about 30× per step.

### Case 6: learned equation of state ([case.py](examples/1D_mg_eos_nn/case.py), [train.py](examples/1D_mg_eos_nn/train.py), [check.py](examples/1D_mg_eos_nn/check.py))
A 1-D Mie–Grüneisen slab impact with a cubic Hugoniot. Here MFC's reference curve does an 8-step Newton solve on every call,
and an MLP maps density to the four equation-of-state coefficients (Γ, Π, dΠ/dρ, dΓ/dρ) instead. It's trained on the Python
copy of MFC's reference curves, so no simulation is needed.
- **Verified in MFC:** in the shocked plateau, MFC's pressure matches the network's to 2.7e-7 and differs from the exact
  law's by 1.7e-3, so MFC really is using the network.
- **Result:** shock speed within 0.17% of the exact Hugoniot (the exact equation of state gives 0.11%), plateau density within
  0.05% (exact: 0.03%).
- **Cost:** about 10× the Newton solve per step.

---

## 3. The code written in MFC

### Fortran (`src/`)
- [m_nn.fpp](src/simulation/m_nn.fpp): the module behind the source-term and curvature hooks.
  - The fypp constants `NS` (memory size) and `NPO` (physical outputs) are at [line 8](src/simulation/m_nn.fpp:8).
  - [`nn_gather`, line 12](src/simulation/m_nn.fpp:12): collects a cell's inputs over the neighbourhood in a fixed
    order (variable, then z, y, x offset with x fastest), which is also the channel-by-row-by-column layout a CNN expects.
  - [Per-cell memory, line 51](src/simulation/m_nn.fpp:51): `nn_state(j, k, l, i, slot)`, cell-first like MFC's other
    per-cell arrays, with two slots: every stage reads the current one, stage 1 writes the other.
  - [`s_initialize_nn_module`, line 60](src/simulation/m_nn.fpp:60): sets and checks the variable indices against
    `sys_size` and the neighbourhood against the ghost cells, and allocates the memory.
    [`s_finalize_nn_module`, line 84](src/simulation/m_nn.fpp:84) frees it.
  - [`s_compute_nn_source`, line 99](src/simulation/m_nn.fpp:99), the source-term hook:
    - [at stage 1, it swaps the memory slots](src/simulation/m_nn.fpp:112), so last step's output becomes this step's input;
    - [the per-cell loop](src/simulation/m_nn.fpp:116) gathers inputs and [appends the memory](src/simulation/m_nn.fpp:124);
    - it [calls the network](src/simulation/m_nn.fpp:127) and applies the [positivity limiter](src/simulation/m_nn.fpp:132);
    - it [adds the outputs to the RHS](src/simulation/m_nn.fpp:137) and [stores the next memory](src/simulation/m_nn.fpp:143).
  - [`s_compute_nn_curvature`, line 158](src/simulation/m_nn.fpp:158): the curvature hook's per-cell call.
- [m_rhs.fpp:1007](src/simulation/m_rhs.fpp:1007): calls the source-term hook, passing the Runge–Kutta stage.
- [m_start_up.fpp:942](src/simulation/m_start_up.fpp:942) and [:1463](src/simulation/m_start_up.fpp:1463): set up and tear down the module.
- [m_surface_tension.fpp:476](src/simulation/m_surface_tension.fpp:476), `s_compute_csf_curvature`: with `nn_curvature` it
  takes the [curvature from the network](src/simulation/m_surface_tension.fpp:486) instead of
  [`s_compute_csf_kappa_raw`](src/simulation/m_surface_tension.fpp:541).
- [m_eos.fpp:241](src/common/m_eos.fpp:241), `s_eos_coefficients`: with `nn_eos` it takes
  [fluid `NN_EOS_FLUID`'s coefficients from the network](src/common/m_eos.fpp:254).
- [defaults/nn.fpp](src/common/include/defaults/nn.fpp:1): the compile-time defaults (no model, a single cell, no memory, no
  equation of state). Builds without a model are unchanged.
- [m_global_parameters.fpp:696](src/simulation/m_global_parameters.fpp:696): parameter defaults.

### Toolchain (`toolchain/mfc/`)
- [nn_source.py](toolchain/mfc/nn_source.py): the bridge to roseNNa.
  - [`curvature` / `eos` / `enabled`, lines 18–35](toolchain/mfc/nn_source.py:18): which hook is on.
  - [`stencil`, line 71](toolchain/mfc/nn_source.py:71) and [`state`, line 77](toolchain/mfc/nn_source.py:77): the
    neighbourhood half-widths and the memory size.
  - [`fpp`, line 82](toolchain/mfc/nn_source.py:82): writes `nn.fpp`.
  - [`generate`, line 105](toolchain/mfc/nn_source.py:105): calls roseNNa (`load_graph`, `build_plan`, `emit_fortran`) and
    checks the model's input and output widths against the case.
  - [`fingerprint`, line 54](toolchain/mfc/nn_source.py:54): changing the model changes the build.
- [run/input.py:181](toolchain/mfc/run/input.py:181): writes `nn_model.fpp` and `nn.fpp` at build time.
- [build.py:325](toolchain/mfc/build.py:325): rebuilds `simulation` when the model or its neighbourhood changes.
- [params/definitions.py:457](toolchain/mfc/params/definitions.py:457) and [:727](toolchain/mfc/params/definitions.py:727):
  registers the parameters `nn_source`, `nn_curvature`, `nn_eos`, `nn_eos_fluid`, `nn_model_file`, `nn_stencil`,
  `nn_state`, `nn_in`, `nn_out` and `nn_out_positive`.
- [case_validator.py:3206](toolchain/mfc/case_validator.py:3206): checks combinations, for example that curvature requires
  `surface_tension_model = 2` on a Cartesian grid.
- [test_nn_source.py](toolchain/mfc/test_nn_source.py:64): 11 tests, all passing. They compile the generated module and
  compare it with onnxruntime, check the widths with a neighbourhood and with memory, and cover the curvature and
  equation-of-state models.
- Docs: [case.md:1533](docs/documentation/case.md:1533) (parameter table and explanations).

---

## 4. Where things stand

- **Committed** (pushed to `origin/mixing-layer-closure`):
  - `7f6bd44a`: the `nn_source` hook;
  - `3990b1bb`: case 1;
  - `2a4adabb`: `nn_stencil`, `nn_state` and cases 3 and 4.
- **Staged, not committed:** the `nn_curvature` and `nn_eos` hooks (with their toolchain, tests and docs) and cases 2, 5
  and 6.

## 5. What's established

1. **Any of the three network types can be compiled into MFC and called per cell**, at the right-hand side, inside a
   physics model (curvature) or in the thermodynamics (equation of state). Each was verified: roseNNa's Fortran against
   onnxruntime, then MFC's use of it against an independent reference.
2. **Accuracy is good where the network stands in for a well-defined local function:** gravity, the burn law, the equation
   of state, and curvature on a static drop. It's poor where the network corrects a solver over thousands of steps (cases 3
   and 4) when trained one step at a time, because the corrections compound.
   - Training through a differentiable copy of the solver (Um et al. 2020; List, Chen & Thuerey 2022) fixes this for the
     viscous Kelvin–Helmholtz case: the CNN in MFC cuts the error of 64² by about 40%, on the training flow and on a
     different flow it never saw.
   - It does not fix it for the bubble LSTM, which was also trained this way. The LSTM's horizon (400 steps) is 50× shorter
     than its run.
3. **Cost on this CPU is 8–30× per step for the network,** so speed-ups aren't demonstrated. roseNNa's code is written to
   run in GPU loops, but GPU runs haven't been tried (this Mac has no NVIDIA or AMD GPU).
4. **A recurrent model's memory isn't saved in restart files,** so the case checker refuses restarts and AMR for runs
   with `nn_state`.

## 6. Possible next steps
- A wider curvature network, or one trained on blocks taken from MFC runs, to keep both the stability and the accuracy.
- Training through the solver for the Kelvin–Helmholtz correction (a differentiable twin of MFC's coarse step).
- Another network type that roseNNa supports (a GRU), or another place in MFC (the viscosity law, the QBMM quadrature itself).
- GPU runs on a cluster, to measure the networks' cost where MFC is normally run.
