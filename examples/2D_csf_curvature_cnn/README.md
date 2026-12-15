# Learned interface curvature (CNN) for the balanced-force surface tension model

A convolutional network that estimates interface curvature from the colour function around a cell and replaces the curvature
in MFC's balanced-force surface tension (`surface_tension_model = 2`, `s_compute_csf_curvature`) through `nn_curvature`. Two
models: one trained on circles halves the spurious currents of a drop at rest but lets short ripples grow on an oscillating
drop until MFC aborts; one trained on rippled interfaces as well keeps that drop stable to the end but gets its oscillation
period 15% wrong and slowly pumps it (Results). Neither yet beats MFC's own estimate everywhere.

## Files

| File | What it does |
|---|---|
| `case.py` | The planar drop of MFC's own checks (`_planar_drop` in `toolchain/mfc/test/cases.py`): radius 1, 13 cells per radius, at rest at its Laplace pressure; `--mode2` starts it deformed; `--model` takes the curvature from the network (`nn_curvature`) |
| `curvature.py` | MFC's curvature estimate in numpy (`mfc_curvature`, `weighted_average`), MFC's smoothed drops, circular or rippled (`drop`), synthetic training blocks (`samples`), and the circle-error and ripple-response measures |
| `train.py` | Trains the CNN on synthetic interfaces and exports `curvature_cnn.onnx`; `--rippled 0` trains on circles only |
| `drop.py` | Measures a run as MFC's checks do (spurious speed and pressure jump at rest; Rayleigh period for mode 2, plus whether the run finished and its interface's shape modes) and compares the curvature estimates on its fields |
| `curvature_cnn.onnx`, `curvature_cnn_circles.onnx` | The model trained with ripples (used by `runs/*_cnn`) and the earlier one trained on circles only |

    python3 train.py
    python3 -m rosenna verify curvature_cnn.onnx --inputs verify_blocks.npy --precision double
    ../../mfc.sh run runs/static/case.py -t pre_process simulation -n 1    # and runs/mode2, runs/static_cnn, runs/mode2_cnn
    python3 drop.py runs/static runs/static_cnn runs/mode2 runs/mode2_cnn --model curvature_cnn.onnx

## The network

Input: the 9x9 block of `c` around a cell (one channel). Output: kappa h, curvature times the cell width, so one model serves
any uniform grid. Four 3x3 convolutions (tanh) shrink 9x9 to 1x1, then a linear layer: 7,137 parameters. Trained on synthetic
blocks smeared as MFC initializes them (`1/2 - tanh(s (r - R(theta))/dx)/2`, s from 0.5 to 1.5), labelled with the
interface's curvature where the block's ray crosses it, so the label is uniform across the diffuse interface as the
balanced-force model wants. No simulation is needed. `curvature_cnn_circles.onnx`: 300,000 blocks of drops, bubbles and
straight interfaces, radius 2 to 60 cells. `curvature_cnn.onnx`: 400,000 blocks, half of them rippled, R(theta) =
R (1 + eps cos(k theta + phase)) with wavelengths down to 4 cells.

## Results

All curvature numbers below are after MFC's |grad c|-weighted average, which MFC applies to either estimate.

MFC today, on this case (matches the checks' own figures): static drop spurious speed 0.0207 sqrt(sigma/(rho R)) (check <=
0.04), pressure jump 1.0041 sigma/R (check 1 +- 0.02), mode-2 period 5.2% from Rayleigh's (check <= 8%).

Curvature error on whole circular drops, rms of kappa R - 1 over the interface cells:

| R [cells] | 3 | 5 | 8 | 13 | 20 | 40 |
|---|---|---|---|---|---|---|
| MFC estimate | 0.271 | 0.153 | 0.094 | 0.063 | 0.048 | 0.038 |
| CNN, circles | 0.021 | 0.017 | 0.012 | 0.015 | 0.019 | 0.029 |
| CNN, with ripples | 0.087 | 0.037 | 0.027 | 0.030 | 0.039 | 0.068 |

Response to a ripple r = R (1 + 0.01 cos k theta) on a 13-cell drop, the cos(k theta) part of the estimated curvature over the
exact one (1 is right, below 1 too little restoring force, below 0 a push the wrong way):

| k (wavelength) | 2 (41 cells) | 4 (20) | 6 (14) | 8 (10) | 10 (8) | 12 (7) | 16 (5) |
|---|---|---|---|---|---|---|---|
| MFC estimate | 0.95 | 1.11 | 0.78 | 0.66 | 0.51 | 0.37 | 0.17 |
| CNN, circles | 1.17 | 0.78 | 0.58 | 0.37 | 0.20 | 0.06 | -0.05 |
| CNN, with ripples | 0.78 | 0.90 | 0.98 | 0.95 | 0.89 | 0.80 | 0.57 |

In MFC (`runs/static_cnn`, `runs/mode2_cnn`):

| | MFC's curvature | CNN, circles | CNN, with ripples |
|---|---|---|---|
| static drop, largest spurious speed | 0.0207 | 0.0112 | 0.0252 |
| static drop, pressure jump | 1.0041 | 1.0013 | 0.9848 |
| mode-2 drop finishes (t = 11.4) | yes | no: aborts at t = 7 | yes |
| mode-2 k = 16 ripple amplitude at the end | 0.0067 | 0.047 (at t = 6.95) | 0.0067 |
| mode-2 period vs Rayleigh | 5.2% | - | 14.7% |
| mode-2 amplitude, t = 0 to 11.4 | 0.050 to 0.039 | - | 0.050 to 0.083 |

The circle-trained network fails on a ripple it does not restore. Surface tension damps a short ripple through its extra
curvature, and that network barely sees it: a 5-cell ripple gets no restoring force, slightly the wrong way, and in its
mode-2 run exactly that mode (k = 16) grows fivefold between t = 3.4 and 4.1, while it stays flat in `runs/mode2`. (It is not
noise in the curvature: on `runs/mode2`'s fields that network's curvature is smoother than MFC's, and its response to
grid-scale perturbations of c is no larger.)

Training on ripples fixes that: every k gets a restoring force of the right sign and the k = 16 ripple stays flat to the end.
But it costs accuracy elsewhere with the same small network: twice the circle error, a curvature about 1% low on the static
drop (hence the pressure jump of 0.985), and a mode-2 oscillation that runs 15% fast and grows instead of decaying. The
held-out error of the ripple-trained network (rms kappa h 0.044) is 4.6 times the circle-trained one's: 7,137 parameters fit
circles well and circles with ripples only roughly. A wider network, a narrower ripple range (the strongest ripples vary
the curvature by up to 300%), or training on blocks taken from MFC runs are the next things to try. With either model each
step costs about 30 times more here.

## The MFC hook

`nn_curvature = 'T'` with `nn_model_file` and `nn_stencil` compiles the model in (through the `nn_source` toolchain; see the
`nn_curvature` entry in `docs/documentation/case.md`). In `s_compute_csf_curvature` the model's kappa h over the cell width
replaces `s_compute_csf_kappa_raw` (the smoothing, normals and -div n); the |grad c|-weighted average and `curvature_cap`
apply as before. The 9x9 block needs 4 ghost cells, which WENO5 without viscosity has (`buff_size = 4`). A temporary dump of
`csf_kappa_raw` from the first call matched onnxruntime on the same c to 1.7e-6 (circle model) and 4.4e-6 (ripple model) in
every cell, and without a model the drop runs are bit-identical to those before the change.
