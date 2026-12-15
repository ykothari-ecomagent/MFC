#!/usr/bin/env python3
"""One fixed-dt step (time_stepper = 1) of the 64² case without viscosity, for checking solver.py against MFC (check_solver.py)."""

import json
import os
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
case = json.loads(subprocess.check_output([sys.executable, os.path.join(here, "..", "..", "case.py"), "-N", "64", "--riemann", "hllc", "--Re", "1e4"]))
for key in ("t_stop", "t_save", "cfl_adap_dt", "cfl_target", "n_start"):
    case.pop(key, None)
case.update({"time_stepper": 1, "dt": 1e-3, "t_step_start": 0, "t_step_stop": 1, "t_step_save": 1, "viscous": "F"})
for key in ("fluid_pp(1)%Re(1)", "fluid_pp(2)%Re(1)"):
    case.pop(key)
print(json.dumps(case))
