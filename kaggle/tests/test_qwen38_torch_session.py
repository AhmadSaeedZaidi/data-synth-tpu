"""Session budgets, isolated runtime packaging and failure fallback."""

import importlib.util
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from qwen38_torch.session import run_investigation


def test_builder_packages_candidate_without_enabling_it_for_model(tmp_path):
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "torch_builder", root / "scripts/build_qwen38_notebook.py"
    )
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    stage = builder.build(tmp_path / "stage", torch_comparison=True)
    with zipfile.ZipFile(stage / "dataset/qwen38-runtime.bundle") as z:
        for name in [
            "qwen38_torch/session.py",
            "qwen38_torch/vision_check.py",
            "qwen38_torch/distributed_check.py",
            "packed_q6/reference.py",
            "packed_q6/layout.py",
            "qwen38_torch/precision_check.py",
            "requirements-torchtpu.txt",
        ]:
            assert name in z.namelist()
        assert "torch-tpu==0.3.0" in z.read("requirements-torchtpu.txt").decode()
    config = json.loads((stage / "build.json").read_text())["config"]
    assert (
        config["torch_comparison"]
        and config["quant"] == "q6"
        and config["expert_compute"] == "bf16"
    )
    assert config["deadline_seconds"] == 21600 and not config["rounding_probe"]

    extracted = tmp_path / "runtime"
    with zipfile.ZipFile(stage / "dataset/qwen38-runtime.bundle") as z:
        z.extractall(extracted)
    # Run outside this checkout and remove its import path. Finding the module
    # in the working tree must not conceal a missing upload dependency again.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from qwen38_torch.comparison import fixtures; "
            "rows=list(fixtures(1,False)); assert len(rows)==3; "
            "from packed_q6 import pack_q6; assert callable(pack_q6)",
        ],
        cwd=tmp_path,
        env=dict(
            os.environ, PYTHONPATH=str(extracted), OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2"
        ),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("setup_status", ["passed", "failed"])
def test_optional_candidate_failure_does_not_skip_baseline(tmp_path, monkeypatch, setup_status):
    from qwen38_tpu import experiments

    commands = []

    def probe(command, output, directory, *, timeout, monitor):
        assert 0 < timeout <= 930
        commands.append(command)
        return dict(status=setup_status if output.stem == "setup" else "passed")

    monkeypatch.setattr(experiments, "run_probe", probe)
    report = run_investigation({}, tmp_path, None, remaining_seconds=20000)
    assert report["tasks"]["jax"]["status"] == "passed"
    assert report["full_model_backend"] == "jax" and not report["production_enabled"]
    if setup_status == "failed":
        assert len(commands) == 2 and report["status"] == "incomplete"
    else:
        assert len(commands) == 10 and report["status"] == "passed"
        assert report["tasks"]["ep4-tp2"]["status"] == "passed"
        assert report["tasks"]["precision-explicit_x6"]["status"] == "passed"
        # The candidate environment must not become a Kaggle output databundle.
        environment = Path(commands[0][-1])
        assert environment.is_absolute() and not environment.is_relative_to(tmp_path)


def test_investigation_skips_when_full_model_budget_is_needed(tmp_path, monkeypatch):
    from qwen38_tpu import experiments

    monkeypatch.setattr(
        experiments, "run_probe", lambda *a, **kw: pytest.fail("No time for optional work")
    )
    report = run_investigation({}, tmp_path, None, remaining_seconds=14400)
    assert report["status"] == "skipped" and not report["tasks"]


def test_unclean_experimental_shutdown_still_prevents_model_launch(tmp_path, monkeypatch):
    from qwen38_tpu import experiments

    def unsafe(*a, **kw):
        raise RuntimeError("Probe descendants still own the TPU")

    monkeypatch.setattr(experiments, "run_probe", unsafe)
    with pytest.raises(RuntimeError, match="still own the TPU"):
        run_investigation({}, tmp_path, None, remaining_seconds=20000)
