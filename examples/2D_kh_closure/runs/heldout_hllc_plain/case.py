#!/usr/bin/env python3
"""The held-out viscous 64² case (case.py --heldout) to t = 3, no correction, started from the 512² run's
initial state box-filtered onto 64² (see eval_sitl.sh), the state train_sitl.py starts from."""

import os
import runpy
import sys

sys.argv += ["-N", "64", "--riemann", "hllc", "--Re", "1e4", "--tend", "3", "--saves", "30", "--heldout"]
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "case.py"), run_name="__main__")
