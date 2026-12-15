"""Generate the learned-source module from an ONNX model, compile it as MFC's build does, and compare with onnxruntime."""

import os
import subprocess

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
pytest.importorskip("rosenna")

from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from mfc import common, nn_source  # noqa: E402
from mfc.test_thermochem import COMPILER_FLAGS, ROOT, fortran_compiler, fypp  # noqa: E402

N_IN, N_HID, N_OUT = 3, 8, 2

DRIVER = f"""
program driver
    use m_precision_select, only: wp
    use nn_model, only: nn_infer
    implicit none
    real(wp) :: x({N_IN}), y({N_OUT})
    integer :: i, n
    read (*, *) n
    do i = 1, n
        read (*, *) x
        call nn_infer(x, y)
        print '(*(ES26.17E3))', y
    end do
end program
"""


def _model(path, seed=0, n_in=N_IN, n_out=N_OUT):
    """A float32 Gemm-Relu-Gemm MLP, as torch.onnx.export writes one."""
    rng = np.random.default_rng(seed)
    w1, b1 = rng.normal(size=(N_HID, n_in)), rng.normal(size=N_HID)
    w2, b2 = rng.normal(size=(n_out, N_HID)), rng.normal(size=n_out)
    inits = [numpy_helper.from_array(a.astype(np.float32), n) for a, n in ((w1, "w1"), (b1, "b1"), (w2, "w2"), (b2, "b2"))]
    nodes = [
        helper.make_node("Gemm", ["x", "w1", "b1"], ["h"], transB=1),
        helper.make_node("Relu", ["h"], ["r"]),
        helper.make_node("Gemm", ["r", "w2", "b2"], ["y"], transB=1),
    ]
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, n_in])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, n_out])
    # IR version 8 goes with opset 17; a newer onnx would stamp its own, which an older onnxruntime refuses.
    graph = helper.make_graph(nodes, "mlp", [x], [y], inits)
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), str(path))
    return path


def _params(path, n_in=N_IN, n_out=N_OUT):
    params = {"nn_source": "T", "nn_model_file": str(path)}
    params.update({f"nn_in({j})": j for j in range(1, n_in + 1)})
    params.update({f"nn_out({j})": j for j in range(1, n_out + 1)})
    return params


@pytest.mark.parametrize("precision", ["dp", "sp"])
def test_generated_module_matches_onnxruntime(tmp_path, precision):
    if os.environ.get("MFC_SKIP_COMPILER_TESTS", "") == "1":
        pytest.skip("MFC_SKIP_COMPILER_TESTS=1 — skipping tests that compile Fortran")
    found = fortran_compiler()
    if found is None or found[1] not in COMPILER_FLAGS:
        pytest.skip("a supported Fortran compiler ($FC, ftn or gfortran) is required")
    compiler, family = found

    model = _model(tmp_path / "mlp.onnx")
    code, n_in, n_out = nn_source.generate(_params(model), str(tmp_path), single=precision == "sp")
    assert (n_in, n_out) == (N_IN, N_OUT)
    module = fypp(tmp_path, "nn_model", code, family)
    (tmp_path / "driver.f90").write_text(DRIVER)
    flags = COMPILER_FLAGS[family]["base"] + COMPILER_FLAGS[family][None] + (["-DMFC_SINGLE_PRECISION"] if precision == "sp" else [])
    sources = [ROOT / "src/common/m_precision_select.f90", module, tmp_path / "driver.f90"]
    subprocess.run([compiler, *flags, "-O0", *map(str, sources), "-o", "driver"], cwd=tmp_path, check=True, capture_output=True, text=True)

    x = np.random.default_rng(1).normal(size=(32, N_IN))
    stdin = f"{len(x)}\n" + "\n".join(" ".join(repr(float(v)) for v in row) for row in x)
    out = subprocess.run(["./driver"], cwd=tmp_path, input=stdin, check=True, capture_output=True, text=True).stdout
    got = np.array([[float(v) for v in line.split()] for line in out.strip().splitlines()])
    session = ort.InferenceSession(str(model))
    ref = np.concatenate([session.run(None, {"x": row[None, :].astype(np.float32)})[0] for row in x])
    # The model is float32, so onnxruntime's reference is too: compare at float32 tolerance in both precisions.
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


def test_widths_must_match_nn_in_and_nn_out(tmp_path):
    model = _model(tmp_path / "mlp.onnx")
    with pytest.raises(common.MFCException, match="3 inputs but nn_in sets 2"):
        nn_source.generate(_params(model, n_in=2), str(tmp_path), single=False)
    with pytest.raises(common.MFCException, match="2 outputs but nn_out sets 3"):
        nn_source.generate(_params(model, n_out=3), str(tmp_path), single=False)


def test_stencil_multiplies_the_input_width(tmp_path):
    model = _model(tmp_path / "mlp.onnx")  # N_IN = 3 inputs
    # One variable over a 3-cell stencil in 1D (n = 0) is 3 inputs; in 2D it is 9.
    params = {**_params(model, n_in=1), "nn_stencil": 1, "n": 0}
    nn_source.generate(params, str(tmp_path), single=False)
    with pytest.raises(common.MFCException, match="3 inputs but nn_in sets 1 over 9 stencil cells"):
        nn_source.generate({**params, "n": 10}, str(tmp_path), single=False)


def test_fpp_describes_model_and_stencil(tmp_path):
    params = {**_params(tmp_path / "mlp.onnx", n_in=2), "nn_stencil": 1, "n": 10, "p": 0}
    assert nn_source.fpp(params, 18, 3).splitlines() == [
        "#:set NN_MODEL = True",
        "#:set NN_N_IN = 18",
        "#:set NN_N_OUT = 3",
        "#:set NN_N_VAR = 2",
        "#:set NN_RX = 1",
        "#:set NN_RY = 1",
        "#:set NN_RZ = 0",
        "#:set NN_N_STATE = 0",
        "#:set NN_EOS = False",
        "#:set NN_EOS_FLUID = 0",
    ]
    # Without a model it writes the defaults a build without nn.fpp falls back to
    defaults = [line for line in (ROOT / "src/common/include/defaults/nn.fpp").read_text().splitlines() if line.startswith("#:set")]
    assert nn_source.fpp({}).splitlines() == defaults


def test_state_adds_to_both_widths(tmp_path):
    model = _model(tmp_path / "mlp.onnx")  # 3 inputs, 2 outputs: 2 variables + 1 state in, 1 output + 1 state out
    params = {**_params(model, n_in=2, n_out=1), "nn_state": 1}
    nn_source.generate(params, str(tmp_path), single=False)
    assert "#:set NN_N_STATE = 1" in nn_source.fpp(params, 3, 2)
    with pytest.raises(common.MFCException, match="3 inputs but nn_in sets 2 plus nn_state = 2"):
        nn_source.generate({**params, "nn_state": 2}, str(tmp_path), single=False)


def test_curvature_model_reads_the_colour_function(tmp_path):
    # In 1D with nn_stencil = 1 the curvature model reads the colour function over 3 cells and returns kappa h
    params = {"nn_curvature": "T", "nn_model_file": str(_model(tmp_path / "kappa.onnx", n_out=1)), "nn_stencil": 1, "n": 0}
    assert nn_source.enabled(params) and nn_source.curvature(params)
    nn_source.generate(params, str(tmp_path), single=False)
    assert {"#:set NN_MODEL = True", "#:set NN_N_VAR = 1", "#:set NN_RX = 1", "#:set NN_RY = 0"} <= set(nn_source.fpp(params, 3, 1).splitlines())
    with pytest.raises(common.MFCException, match="curvature model reads the colour function over 9 stencil cells"):
        nn_source.generate({**params, "n": 10}, str(tmp_path), single=False)
    with pytest.raises(common.MFCException, match="3 inputs and 2 outputs"):
        nn_source.generate({**params, "nn_model_file": str(_model(tmp_path / "mlp.onnx"))}, str(tmp_path), single=False)


def test_eos_model_maps_density_to_four_coefficients(tmp_path):
    # rho -> (Gamma, Pi, dPi/drho, dGamma/drho), as s_eos_coefficients returns them, for fluid nn_eos_fluid
    params = {"nn_eos": "T", "nn_eos_fluid": 2, "nn_model_file": str(_model(tmp_path / "eos.onnx", n_in=1, n_out=4))}
    assert nn_source.enabled(params) and nn_source.eos(params) and not nn_source.curvature(params)
    nn_source.generate(params, str(tmp_path), single=False)
    assert {"#:set NN_EOS = True", "#:set NN_EOS_FLUID = 2", "#:set NN_N_VAR = 1"} <= set(nn_source.fpp(params, 1, 4).splitlines())
    with pytest.raises(common.MFCException, match="3 inputs and 2 outputs, but an equation of state reads the density and returns 4"):
        nn_source.generate({**params, "nn_model_file": str(_model(tmp_path / "mlp.onnx"))}, str(tmp_path), single=False)


def test_indices_must_be_contiguous(tmp_path):
    params = _params(_model(tmp_path / "mlp.onnx"))
    params["nn_in(5)"] = 1
    with pytest.raises(common.MFCException, match="contiguously"):
        nn_source.generate(params, str(tmp_path), single=False)


def test_model_path_is_relative_to_the_case(tmp_path):
    _model(tmp_path / "mlp.onnx")
    assert nn_source.model_path({"nn_model_file": "mlp.onnx"}, str(tmp_path)) == str(tmp_path / "mlp.onnx")
    with pytest.raises(common.MFCException, match="not found"):
        nn_source.model_path({"nn_model_file": "missing.onnx"}, str(tmp_path))


def test_fingerprint_tracks_the_model(tmp_path):
    a, b = _model(tmp_path / "a.onnx", seed=0), _model(tmp_path / "b.onnx", seed=1)
    assert nn_source.fingerprint(str(a)) == nn_source.fingerprint(str(a))
    assert nn_source.fingerprint(str(a)) != nn_source.fingerprint(str(b))
