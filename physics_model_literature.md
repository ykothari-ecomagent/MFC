# Literature map: learned solver components and general physics models

Compiled 15 December 2026. The question: has anyone built a pretrained model that emits a small solver component (flux, closure,
equation of state) for a new case, with stability guaranteed for any emitted weights, inside a compressible multiphase solver?

## How this was searched

- **arXiv API:** 31 boolean queries over titles and abstracts, crossing five keyword groups: cross-case learning (hypernetwork,
  meta-learning, in-context, foundation model), solver component (flux, Riemann solver, WENO, limiter, closure, equation of state),
  guarantee (entropy stable, positivity, TVD, by construction), multiphase, and learned.
- **OpenAlex:** 12 full-text searches, plus every paper citing 30 seed papers (about 4,900 citing records).
- **OpenReview:** 26 search terms over ICLR 2027 submissions; 373 PDE-related submissions kept.
- **Corpus:** 9,805 deduplicated records, filtered by regular expressions on title and abstract, then read by hand.
- **Read in full (main text):** HFluxNO, HyPINO, NeurDE, Hyper-CFCNN, the in-context closure paper, the learned TVD limiter,
  Solver-as-Teacher. Appendices came through model summaries and are less reliable.
- **Not covered:** Google Scholar, papers with no abstract in the index (623 records), NeurIPS 2027 and ICML 2027 submissions,
  unpublished work. "Found nothing" below means nothing in this corpus.

## 1. One model emits or conditions a solver component across PDEs or cases

| Paper | What is emitted | Guarantee | Notes |
|---|---|---|---|
| HFluxNO, Kim and Ko, [arXiv 2605.05488](https://arxiv.org/abs/2605.05488), [ICLR 2027 submission](https://openreview.net/forum?id=Jv7ay9nWBN) | All weights (72k to 180k) of a flux network, from a 20-step trajectory | Conservation only | 1-D cubic, shallow water, viscous Burgers; 2-D cubic; 2-D Euler at 128². On Euler it oscillates and loses positivity. Baselines are learned models only. One-step training, periodic grids, fixed time step. Future work: build dissipation and positivity into the flux. |
| Hyper-CFCNN, Chen, Guo and Zhong, [arXiv 2605.13106](https://arxiv.org/abs/2605.13106) | Weights of a CNN that sets WENO5 weights, from grid spacing and initial data | Conservation | 1-D only. "Comparable to classical WENO5", not better. Entropy stability and positivity listed as open. |
| Alioth, [ICLR 2027 submission](https://openreview.net/forum?id=cUGfSvgV1y) | Coarse spaces for domain decomposition and algebraic multigrid | Accuracy set by the solver | 48% fewer iterations than the Nicolaides coarse space. Uses the phrase "generates solver components across problems and solvers". |
| DISCO, Morel, Han and Oyallon, [arXiv 2504.19496](https://arxiv.org/abs/2504.19496), ICML 2025 | A 200k-parameter evolution operator (an emulator) | None | Follow-up: [neural operator splitting](https://arxiv.org/abs/2602.00884), ICML 2026. |
| HyPINO, Bischof et al., [arXiv 2509.05117](https://arxiv.org/abs/2509.05117), NeurIPS 2025 | Weights of a PINN (3 layers of 32 units) | None | Linear 2-D second-order PDEs with constant coefficients. See section 5. |
| Graph hypernetworks for PINNs, [arXiv 2609.19915](https://arxiv.org/abs/2609.19915) | Codes that initialise a factorised PINN | None | Label-free training; reaction-diffusion systems. |
| Newton-PINet, [arXiv 2611.20609](https://arxiv.org/abs/2611.20609), NeurIPS 2026 | Meta-learned PINN with Newton linearisation | None | Claims up to three orders of magnitude lower error than recent neural solvers. |
| In-context constitutive modelling, [arXiv 2604.23098](https://arxiv.org/abs/2604.23098) | Hyperelastic constitutive response, used inside finite elements | Not stated | Solid mechanics. |
| HyperCAN, [arXiv 2408.06017](https://arxiv.org/abs/2408.06017) | Constitutive model weights for metamaterials | Not checked | Solid mechanics. |
| Meta-MgNet, [arXiv 2010.14088](https://arxiv.org/abs/2010.14088) | Multigrid smoothers for parameterised PDEs | Not checked | 2020. |
| Learning to Discretize, [arXiv 1905.11079](https://arxiv.org/abs/1905.11079) | A reinforcement-learning policy for WENO weights | None | 2019; generalises across fluxes and grids. |
| In-context multi-fidelity closure, [arXiv 2610.38179](https://arxiv.org/abs/2610.38179) | A coarse-to-fine map | None | Downscaling, not a term inside a time stepper. |
| Unified turbulence model, [arXiv 2509.17189](https://arxiv.org/abs/2509.17189) | One closure across flow regimes | Frame invariance | Multi-task, not emitted weights. |

No hypernetwork-emitted or meta-learned sub-grid closure used inside a time stepper turned up.

## 2. Guaranteed for any weights, one PDE or family

| Paper | Guarantee | How |
|---|---|---|
| van Gastelen, Edeling and Sanderse, [arXiv 2301.13770](https://arxiv.org/abs/2301.13770), [2504.05868](https://arxiv.org/abs/2504.05868) | Energy stability | Skew-symmetric network. Stable but more dissipative in 2-D LES. |
| Gelb group: [2411.01746](https://arxiv.org/abs/2411.01746), [2507.01795](https://arxiv.org/abs/2507.01795), [2601.21080](https://arxiv.org/abs/2601.21080) | Conservation, entropy stability, hyperbolicity | Learned flux in an entropy-stable scheme; learned convex entropy. |
| Charles and Ray, [arXiv 2403.14848](https://arxiv.org/abs/2403.14848) | Entropy stability, third order | WENO weights confined to a convex polygon. |
| Huang, Sebastian and Viswanathan, [arXiv 2503.09625](https://arxiv.org/abs/2503.09625) | TVD, second order | Sigmoid blend of Minmod and Superbee. Gains are marginal: 2.39e-6 against 3.06e-6 for the MC limiter on advection; Superbee wins on Burgers. Runs in OpenFOAM. |
| Suh, MacArt, Olson and Freund, [arXiv 2408.03413](https://arxiv.org/abs/2408.03413) | Boundedness | Parameters rescaled onto a feasible set during training. |
| Timofeyev group, [arXiv 2407.17214](https://arxiv.org/abs/2407.17214), [2602.00378](https://arxiv.org/abs/2602.00378) | Bounds near shocks | Learned sub-grid flux with convex limiting, shallow water. |
| Gueyffier, [arXiv 2607.20171](https://arxiv.org/abs/2607.20171) | No new extrema, positivity | Limiter capped from the local flow. Asks what the network then contributes. |
| Christlieb group, e.g. [2109.00700](https://arxiv.org/abs/2109.00700), [2604.20143](https://arxiv.org/abs/2604.20143), [2611.14894](https://arxiv.org/abs/2611.14894) | Hyperbolicity of a learned moment closure | Constrained closure form. Relevant to moment methods such as QBMM. |
| FV-GNO, [ICLR 2027 submission](https://openreview.net/forum?id=cx6FU2U8kh) | Local balance for arbitrary parameters | Learns interface states; the numerical flux is prescribed. Claims to beat second-order finite-volume schemes. |
| Zhang and Dawson, [arXiv 2610.35265](https://arxiv.org/abs/2610.35265) | Consistency, mirror symmetry | Learned multidimensional Riemann flux. |
| Zhang and Karniadakis, [arXiv 2609.19647](https://arxiv.org/abs/2609.19647) | Well-posedness of a neural closure | Tangent-dissipation constraint. |
| Stevens and Colonius, [arXiv 2002.02521](https://arxiv.org/abs/2002.02521) | Consistency | Post-processing of network output. No stability proof. |
| Magiera et al., [arXiv 1904.12794](https://arxiv.org/abs/1904.12794) | Constraint-aware Riemann solutions | 2019. |
| El-Kabid, Bayen and Piccoli, [arXiv 2612.13344](https://arxiv.org/abs/2612.13344); [(U)NFV, 2505.23702](https://arxiv.org/abs/2505.23702) | Entropy admissibility by training loss | Unsupervised neural finite-volume solvers. Not by construction. |

## 3. Learned components in compressible multiphase solvers

- JAX-Fluids, [arXiv 2203.13760](https://arxiv.org/abs/2203.13760): a Rusanov flux whose dissipation is a network. [JAX-Fluids 2.0](https://arxiv.org/abs/2402.05193) adds the five-equation diffuse-interface model and scales to 512 GPUs.
- deepMTBVD, [arXiv 2402.03002](https://arxiv.org/abs/2402.03002): a network picks the reconstruction per cell.
- Network multi-material Riemann solvers: Journal of Computational Science 2024, Computer Physics Communications 2024, Physics of Fluids 2022 and 2025 (titles in the corpus; not read).
- Phase-equilibrium tabulation for transcritical flows, [arXiv 2610.26984](https://arxiv.org/abs/2610.26984).
- Neptuna benchmark, [arXiv 2607.22280](https://arxiv.org/abs/2607.22280), NeurIPS 2026 datasets track.
- JAX-Shock, [arXiv 2601.04400](https://arxiv.org/abs/2601.04400): HLLC plus a neural flux.

None of these is cross-case. The differentiable solver, the five-equation model and the benchmark all come from one group (Adams, TU Munich).

## 4. Hybrid solvers at the top venues

- INC, Wei, Franz, List and Thuerey, [arXiv 2511.12764](https://arxiv.org/abs/2511.12764), NeurIPS 2025: the correction enters as a right-hand-side term, as `nn_source` does. Theory on error amplification; up to 330× speed-up claimed in 3-D turbulence.
- Solver-as-Teacher, [arXiv 2611.37497](https://arxiv.org/abs/2611.37497): a solver labels the states a foundation model visits. Up to 90% lower 50-step error.
- NeurDE, [arXiv 2501.06933](https://arxiv.org/abs/2501.06933): a ~1,000-parameter closure inside a lattice Boltzmann solver beats FNO and Walrus on shock problems. One model per system; no equal-cost classical baseline.
- ICLR 2027 submissions: [PARA](https://openreview.net/forum?id=r406Tukywm) (local stencils, scale normalisation), [HybridOSS](https://openreview.net/forum?id=mSociLhLgn) (closure with scale splitting).
- Rollout benchmark, [arXiv 2610.31935](https://arxiv.org/pdf/2610.31935); small models with priors, [arXiv 2605.25949](https://arxiv.org/abs/2605.25949); weak baselines, [arXiv 2407.07218](https://arxiv.org/abs/2407.07218).

## 5. Conditioning and accuracy of physics-informed training

- CPINNs, [arXiv 2204.11144](https://arxiv.org/abs/2204.11144), ICLR 2023.
- HyPINO numbers (mean squared error on seven benchmarks): zero-shot 1.7e-4 to 2.9e-1; after ten refinement rounds 8.0e-5 to 1.2e-1. Trained with AdamW on Huber residuals. Does not cite CPINNs or natural-gradient methods.
- Preconditioned Physics-Informed Neural Operator Training, Wen, Mishra and Zeinhofer (ETH Zürich), [arXiv 2609.36216](https://arxiv.org/abs/2609.36216), [ICLR 2027 submission](https://openreview.net/forum?id=cfjgk1urWf): the loss is the squared norm of the finite-element residual after one multigrid cycle. Conditioning goes from h⁻⁴ to O(1) for elliptic problems. Label-free training then matches supervised training at 1 to 5% relative error on Poisson, Allen-Cahn and Stokes. Grid-based operators only; needs a good preconditioner per problem class; convection-dominated and wave problems left as future work. Mishra is also an author of HyPINO.
- Second-order PINN training: [2402.10680](https://arxiv.org/abs/2402.10680), [2505.21404](https://arxiv.org/abs/2505.21404), [2604.05230](https://arxiv.org/abs/2604.05230), [LANCE](https://openreview.net/forum?id=zR2KPjuusu). Near single precision on single problems.
- Shocks: [wPINNs, 2207.08483](https://arxiv.org/abs/2207.08483); [weak and entropy PINNs, 2603.24819](https://arxiv.org/abs/2603.24819); [front tracking](https://openreview.net/forum?id=DpLp2eA4v0) and [FLINT](https://openreview.net/forum?id=3JtrrxdF8t), ICLR 2027 submissions; [UM-PINN, 2604.00029](https://arxiv.org/abs/2604.00029) reports 1.8e-2 relative density error on Sod.

No paper pairs a game (competitive or adversarial) formulation with hypernetwork or operator training.

## 6. Information geometric regularization

- [Cao and Schäfer, 2308.14127](https://arxiv.org/abs/2308.14127); [finite-volume IGR, 2604.06546](https://arxiv.org/abs/2604.06546); [adjoints, 2608.09759](https://arxiv.org/abs/2608.09759); [1-D shock profiles, 2607.12693](https://arxiv.org/abs/2607.12693) (width scales with the square root of the parameter); [discontinuous Galerkin, 2608.02223](https://arxiv.org/abs/2608.02223).

No neural solver or neural operator uses IGR, in this corpus or among ICLR 2027 submissions.

## 7. Guarantees for multicomponent equations without learning

- Entropy-stable multicomponent Euler: [1904.00972](https://arxiv.org/abs/1904.00972), [2001.05710](https://arxiv.org/abs/2001.05710).
- Invariant-domain-preserving multi-species Euler: [2505.09581](https://arxiv.org/abs/2505.09581).
- Five-equation model: a kinetic-energy- and entropy-preserving scheme, [2205.05217](https://arxiv.org/abs/2205.05217); positivity-preserving, [2208.04488](https://arxiv.org/abs/2208.04488).

So partial theory exists for the five-equation model. No single scheme was found that proves both entropy stability and invariant-domain preservation for it.

## What is still untouched in this corpus

1. Entropy or positivity guarantees for an emitted flux. HFluxNO's authors name it as future work.
2. Any equal-cost comparison of an emitted component against a classical scheme.
3. A game formulation for amortised physics-informed training.
4. IGR as the formulation for a neural solver.
5. Emitted components for compressible multiphase flow.
