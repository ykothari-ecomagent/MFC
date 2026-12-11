"""Learned pointwise source term: compile a case's ONNX model into simulation through roseNNa.

roseNNa (https://github.com/comp-physics/roseNNa) is imported lazily, so it is needed only by cases that set nn_source = 'T'.
"""

import hashlib
import os
import typing

from . import common
from .params.definitions import NNIO

MODULE_NAME = "nn"  # roseNNa symbol prefix: module nn_model, routine nn_infer


def enabled(params: dict) -> bool:
    return params.get("nn_source", "F") == "T"


def model_path(params: dict, case_dir: str) -> str:
    path = params["nn_model_file"]
    path = path if os.path.isabs(path) else os.path.join(case_dir, path)
    if not os.path.isfile(path):
        raise common.MFCException(f"nn_model_file '{params['nn_model_file']}' not found (looked for {path}).")
    return path


def _rosenna():
    try:
        from rosenna.emit_fortran import emit_fortran  # noqa: PLC0415
        from rosenna.frontend import load_graph  # noqa: PLC0415
        from rosenna.plan import build_plan  # noqa: PLC0415
    except ImportError as e:
        raise common.MFCException("nn_source = 'T' needs roseNNa: pip install 'rosenna @ git+https://github.com/comp-physics/roseNNa#subdirectory=python'") from e
    return load_graph, build_plan, emit_fortran


def fingerprint(path: str) -> str:
    """The model's bytes and the generator's version decide the generated module, so they key the build."""
    from importlib.metadata import version  # noqa: PLC0415

    with open(path, "rb") as f:
        return hashlib.sha256(f.read() + version("rosenna").encode()).hexdigest()


def _indices(params: dict, name: str) -> typing.List[int]:
    """Leading set entries of nn_in or nn_out; the rest must be unset."""
    values = [params.get(f"{name}({j})") for j in range(1, NNIO + 1)]
    count = next((j for j, v in enumerate(values) if v is None), len(values))
    if any(v is not None for v in values[count:]):
        raise common.MFCException(f"{name}(1:{count}) must be set contiguously from {name}(1).")
    return [int(v) for v in values[:count]]


def generate(params: dict, case_dir: str, single: bool) -> typing.Tuple[str, int, int]:
    """Return the Fortran module and its input and output widths, checked against nn_in and nn_out."""
    load_graph, build_plan, emit_fortran = _rosenna()
    plan = build_plan(load_graph(model_path(params, case_dir), name=MODULE_NAME), dtype="f32" if single else "f64", embed=True)
    n_in, n_out = int(plan.input.shape[0]), int(plan.output.shape[0])
    for name, width in (("nn_in", n_in), ("nn_out", n_out)):
        got = len(_indices(params, name))
        if got != width:
            raise common.MFCException(f"{params['nn_model_file']} has {width} {'inputs' if name == 'nn_in' else 'outputs'} but {name} sets {got}.")
    return emit_fortran(plan), n_in, n_out
