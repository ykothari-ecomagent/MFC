#!/usr/bin/env python3
# Runs ../../case.py here, so MFC writes this run's output in this directory.
import os
import runpy
import sys

sys.argv += ["-N", "512", "--riemann", "hllc", "--Re", "1e4", "--tend", "3", "--saves", "30", "--heldout"]
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "case.py"), run_name="__main__")
