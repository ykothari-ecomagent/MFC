"""Learned source term: compile a case's ONNX model into simulation through roseNNa.

roseNNa (https://github.com/comp-physics/roseNNa) is imported lazily, so it is needed only by cases that set nn_source = 'T'.
"""

import hashlib
import math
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


def stencil(params: dict) -> typing.Tuple[int, int, int]:
    """Half-widths in x, y, z of the cell neighbourhood the model reads nn_in over; 0 in dimensions the case does not have."""
    r = int(params.get("nn_stencil", 0))
    return r, r if int(params.get("n", 0)) > 0 else 0, r if int(params.get("p", 0)) > 0 else 0


def state(params: dict) -> int:
    """Recurrent state values per cell (an LSTM's h and c), read after the model's inputs and returned after its outputs."""
    return int(params.get("nn_state", 0))


def fpp(params: dict, n_in: int = 1, n_out: int = 1) -> str:
    """nn.fpp: whether a model is compiled in, its widths, the stencil it gathers inputs over, and its recurrent state."""
    on = enabled(params)
    rx, ry, rz = stencil(params) if on else (0, 0, 0)
    n_var = len(_indices(params, "nn_in")) if on else 1
    n_state = state(params) if on else 0
    values = (("NN_MODEL", on), ("NN_N_IN", n_in), ("NN_N_OUT", n_out), ("NN_N_VAR", n_var), ("NN_RX", rx), ("NN_RY", ry), ("NN_RZ", rz), ("NN_N_STATE", n_state))
    return "".join(f"#:set {k} = {v}\n" for k, v in values)


def generate(params: dict, case_dir: str, single: bool) -> typing.Tuple[str, int, int]:
    """Return the Fortran module and its widths, checked against nn_in (over the stencil) and nn_out, each plus nn_state."""
    load_graph, build_plan, emit_fortran = _rosenna()
    plan = build_plan(load_graph(model_path(params, case_dir), name=MODULE_NAME), dtype="f32" if single else "f64", embed=True)
    n_in, n_out = int(plan.input.shape[0]), int(plan.output.shape[0])
    cells, n_state = math.prod(2 * r + 1 for r in stencil(params)), state(params)
    for name, width, per in (("nn_in", n_in, cells), ("nn_out", n_out, 1)):
        got = len(_indices(params, name))
        if got * per + n_state != width:
            over = f" over {per} stencil cells ({got * per})" if per > 1 else ""
            plus = f" plus nn_state = {n_state}" if n_state else ""
            raise common.MFCException(f"{params['nn_model_file']} has {width} {'inputs' if name == 'nn_in' else 'outputs'} but {name} sets {got}{over}{plus}.")
    return emit_fortran(plan), n_in, n_out
