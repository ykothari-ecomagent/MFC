#!/usr/bin/env python3
# Runs ../../case.py here, so MFC writes this run's output in this directory.
import os
import runpy
import sys

here = os.path.dirname(os.path.abspath(__file__))
sys.argv += ["--ratio", "0.5", "--model", os.path.join(here, "..", "..", "lstm.onnx")]
runpy.run_path(os.path.join(here, "..", "..", "case.py"), run_name="__main__")
