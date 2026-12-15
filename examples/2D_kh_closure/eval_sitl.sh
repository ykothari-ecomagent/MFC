#!/bin/bash
# Run the correction trained through the solver (train_sitl.py) inside MFC, next to the plain 64^2 run, both from a 512^2 run's
# initial state box-filtered onto 64^2, and compare them with that 512^2 run, filtered (growth.py). From the MFC root:
#     examples/2D_kh_closure/eval_sitl.sh                               # the training flow: runs/sitl_hllc_{plain,cnn}
#     examples/2D_kh_closure/eval_sitl.sh Heldout_N512_hllc heldout     # the held-out flow: runs/heldout_hllc_{plain,cnn}
set -eu
REF=${1:-Re1e4_N512_hllc}
TAG=${2:-sitl}
K=examples/2D_kh_closure
PY=$PWD/build/venv/bin/python
for v in plain cnn; do
    d=$K/runs/${TAG}_hllc_$v
    ./mfc.sh run $d/case.py -t pre_process --mpi -n 1 > $d/pre.log 2>&1
    (cd $K && $PY -c "import train_sitl as t; t.filtered('$REF', 'runs/$REF/filtered64.npz')[1][0].numpy().tofile('runs/${TAG}_hllc_$v/restart_data/lustre_0.dat')")
    ./mfc.sh run $d/case.py -t simulation --mpi -n 1 > $d/run.log 2>&1
    echo "$d: $(ls $d/restart_data | grep -c -E '^lustre_[0-9]+\.dat$') saves"
done
cd $K && $PY growth.py runs/$REF runs/${TAG}_hllc_plain runs/${TAG}_hllc_cnn --plot $TAG.png
