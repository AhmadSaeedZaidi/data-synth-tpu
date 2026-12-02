"""Native port gates use original bytes and independent host arithmetic."""

import json
import os
import subprocess
import sys
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from packed_q6.reference import decode_reference, fixture  # noqa: E402
from qwen38_torch.experts import Placement, expert_partials, shard_packed  # noqa: E402
from qwen38_torch.ops import (  # noqa: E402
    decode_rows,
    fp16_field,
    matmul_bf16_x6,
    quantize_cache,
    read_cache,
    round_bf16_float32,
)


def as_numpy(value):
    return value.detach().float().numpy()


def test_six_product_emulation_against_fp64_and_fullgraph_capture():
    from qwen38_torch.precision_check import fixtures

    for name, x, w in fixtures(cpu=True):
        torch._dynamo.reset()
        compiled = torch.compile(matmul_bf16_x6, backend="eager", fullgraph=True, dynamic=False)
        reference = x.astype(np.float64) @ w.astype(np.float64).swapaxes(-1, -2)
        actual = as_numpy(compiled(torch.from_numpy(x), torch.from_numpy(w)))
        np.testing.assert_allclose(actual, reference, atol=1e-5, rtol=1e-5, err_msg=name)
    with pytest.raises(ValueError, match="FP32 operands"):
        matmul_bf16_x6(torch.ones(1, 4, dtype=torch.bfloat16), torch.ones(2, 4))


def test_all_finite_fp16_scale_fields_and_signed_zero():
    bits = np.arange(65536, dtype=np.uint16)
    bits = bits[(bits & 0x7C00) != 0x7C00]
    raw = bits.view(np.uint8).reshape(-1, 2).copy()
    result = as_numpy(fp16_field(torch.from_numpy(raw)))
    reference = bits.view(np.float16).astype(np.float32)
    np.testing.assert_array_equal(result.view(np.uint32), reference.view(np.uint32))


def test_bf16_ties_and_special_values_match_host_conversion():
    high = np.arange(65536, dtype=np.uint32) << 16
    values = (high[:, None] | np.array([0, 0x7FFF, 0x8000, 0x8001], np.uint32)).view(np.float32)
    with np.errstate(invalid="ignore", over="ignore"):
        expected = values.astype(ml_dtypes.bfloat16).astype(np.float32)
    actual = as_numpy(round_bf16_float32(torch.from_numpy(values.copy())))
    finite = ~np.isnan(expected)
    np.testing.assert_array_equal(actual[finite].view(np.uint32), expected[finite].view(np.uint32))
    assert np.array_equal(np.isnan(actual), np.isnan(expected))


@pytest.mark.parametrize("width", [1, 255, 256, 512])
def test_q6_decoder_matches_independent_original_byte_oracle(width):
    raw = fixture(3, width)
    # Include batch/grouped leading axes and partial blocks.
    actual = as_numpy(decode_rows(torch.from_numpy(raw[None]), "Q6_K", width))[0]
    np.testing.assert_array_equal(actual, decode_reference(raw, width))


def q8_fixture(outputs, inputs, seed=123):
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, (outputs, inputs // 32, 34), dtype=np.uint8)
    scale = rng.choice(np.array([-0.002, 0, 0.002], dtype="<f2"), raw.shape[:2])
    raw[..., :2] = scale.view(np.uint8).reshape(*scale.shape, 2)
    return raw


def q8_numpy(raw, width):
    scales = np.ascontiguousarray(raw[..., :2]).view("<f2").reshape(raw.shape[:-1])
    return (raw[..., 2:].view(np.int8).astype(np.float32) * scales[..., None]).reshape(-1, width)


def test_q8_decoder_and_torch_export_have_no_graph_breaks():
    raw = q8_fixture(3, 64)
    np.testing.assert_array_equal(
        as_numpy(decode_rows(torch.from_numpy(raw), "Q8_0", 64)), q8_numpy(raw, 64)
    )

    class Decode(torch.nn.Module):
        def forward(self, packed):
            return decode_rows(packed, "Q6_K", 256, dtype=torch.bfloat16)

    sample = torch.from_numpy(fixture(2, 256))
    exported = torch.export.export(Decode(), (sample,), strict=True)
    np.testing.assert_array_equal(as_numpy(exported.module()(sample)), as_numpy(Decode()(sample)))


@pytest.mark.parametrize("batch", [1, 2, 4, 8])
def test_q8_scale_rounding_and_ragged_token_read(batch):
    rng = np.random.default_rng(12)
    source = rng.normal(size=(batch, 2, 64)).astype(np.float32)
    source[0, 0] = 0
    source[0, 1, 0] = 1
    scale = np.float32(1 / 127).astype(ml_dtypes.bfloat16).astype(np.float32)
    source[0, 1, 1] = 64.501 * scale  # Codes differ if the rounded divisor is elided.
    grouped = source.reshape(batch, 2, 2, 32)
    expected_scale = (np.max(np.abs(grouped), -1) / 127).astype(ml_dtypes.bfloat16)
    divisor = np.where(expected_scale == 0, 1, expected_scale.astype(np.float32))
    expected = np.clip(np.rint(grouped / divisor[..., None]), -127, 127).astype(np.int8)
    codes, scales = quantize_cache(torch.from_numpy(source))
    np.testing.assert_array_equal(codes.numpy(), expected.reshape(source.shape))
    np.testing.assert_array_equal(as_numpy(scales), expected_scale.astype(np.float32))
    plane = torch.zeros((batch * 4, 7), dtype=torch.bfloat16)
    cache = torch.zeros((batch, 7, 128), dtype=torch.int8)
    plane[:, 3] = scales.reshape(-1)
    cache[:, 3] = codes.reshape(batch, -1)
    indices = torch.tensor([[3, 0, 3, 6]] * batch)
    actual = read_cache(cache, plane, indices, 2, 64, dtype=torch.float32)
    reconstructed = expected * expected_scale.astype(np.float32)[..., None]
    reference = np.zeros((batch, 4, 2, 64), np.float32)
    reference[:, 0] = reference[:, 2] = reconstructed.reshape(source.shape)
    np.testing.assert_array_equal(as_numpy(actual), reference)


def test_packed_ownership_is_lossless_without_rank_replication():
    plan = Placement(8, 256, 64, ep=4, tp=2)
    gate = np.stack([fixture(64, 256, seed=i) for i in range(8)])
    down = np.stack([q8_fixture(256, 64, seed=i) for i in range(8)])
    shards = [shard_packed(gate, gate, down, plan, ep, tp) for ep in range(4) for tp in range(2)]
    assert sum(s[0].nbytes for s in shards) == gate.nbytes
    assert sum(s[2].nbytes for s in shards) == down.nbytes
    for ep in range(4):
        pieces = shards[ep * 2 : (ep + 1) * 2]
        np.testing.assert_array_equal(
            np.concatenate([s[0] for s in pieces], axis=1), gate[ep * 2 : ep * 2 + 2]
        )
        np.testing.assert_array_equal(
            np.concatenate([s[2] for s in pieces], axis=2), down[ep * 2 : ep * 2 + 2]
        )


def test_serial_grouped_experts_against_float64_host_reference():
    plan = Placement(4, 256, 64, ep=1, tp=1, group_size=2)
    gate = np.stack([fixture(64, 256, seed=20 + i) for i in range(4)])
    up = np.stack([fixture(64, 256, seed=40 + i) for i in range(4)])
    down = np.stack([q8_fixture(256, 64, seed=60 + i) for i in range(4)])
    rng = np.random.default_rng(17)
    x = rng.normal(0, 0.02, (4, 256)).astype(np.float32)
    ids = np.array([[0, 0], [3, 1], [2, 0], [1, 3]])
    weights = np.array([[0.3, 0.7], [0.5, 0.5], [0, 0], [0.8, 0.2]], np.float32)
    actual = expert_partials(
        *(torch.from_numpy(a) for a in (gate, up, down, x, ids, weights)), plan, 0, lambda y: y
    )
    expected = np.zeros(x.shape, np.float64)
    for e in range(4):
        g = x.astype(np.float64) @ decode_reference(gate[e], 256).astype(np.float64).T
        u = x.astype(np.float64) @ decode_reference(up[e], 256).astype(np.float64).T
        value = ((g / (1 + np.exp(-g))) * u) @ q8_numpy(down[e], 64).astype(np.float64).T
        route = np.sum(np.where(ids == e, weights, 0), axis=-1)
        expected += value * route[:, None]
    np.testing.assert_allclose(as_numpy(actual), expected, rtol=2e-5, atol=2e-6)
    assert torch.count_nonzero(actual[2]) == 0


def test_compiled_expert_graph_is_static_and_preserves_all_routes():
    plan = Placement(4, 256, 64, ep=1, tp=1)
    gate = torch.from_numpy(np.stack([fixture(64, 256, seed=i) for i in range(4)]))
    down = torch.from_numpy(np.stack([q8_fixture(256, 64, seed=i) for i in range(4)]))
    x = torch.zeros(2, 256)
    ids, weights = torch.tensor([[0, 3], [1, 1]]), torch.tensor([[0.5, 0.5], [0.0, 0.0]])

    def run(g, u, d, x, ids, w):
        return expert_partials(g, u, d, x, ids, w, plan, 0, lambda v: v)

    compiled = torch.compile(run, backend="eager", fullgraph=True, dynamic=False)
    torch.testing.assert_close(
        compiled(gate, gate, down, x, ids, weights), run(gate, gate, down, x, ids, weights)
    )


@pytest.mark.parametrize("gate_type,up_type", [("Q8_0", "Q8_0"), ("Q8_0", "Q6_K")])
def test_mixed_precision_checkpoint_layers_keep_their_original_codes(gate_type, up_type):
    plan = Placement(4, 256, 64, ep=1, tp=2, gate_type=gate_type, up_type=up_type)
    gate = np.stack([q8_fixture(64, 256, seed=i) for i in range(4)])
    up = np.stack(
        [
            (
                q8_fixture(64, 256, seed=10 + i)
                if up_type == "Q8_0"
                else fixture(64, 256, seed=10 + i)
            )
            for i in range(4)
        ]
    )
    down = np.stack([q8_fixture(256, 64, seed=20 + i) for i in range(4)])
    pieces = [shard_packed(gate, up, down, plan, 0, tp) for tp in range(2)]
    for i, axis in [(0, 1), (1, 1), (2, 2)]:
        np.testing.assert_array_equal(
            np.concatenate([s[i] for s in pieces], axis=axis), (gate, up, down)[i]
        )
    serial = Placement(4, 256, 64, ep=1, tp=1, gate_type=gate_type, up_type=up_type)
    x = np.random.default_rng(21).normal(0, 0.01, (2, 256)).astype(np.float32)
    ids = np.array([[0, 3], [1, 1]])
    weights = np.array([[0.3, 0.7], [0, 0]], np.float32)
    actual = expert_partials(
        *(torch.from_numpy(a) for a in (gate, up, down, x, ids, weights)), serial, 0, lambda v: v
    )
    expected = np.zeros(x.shape, np.float64)
    for e in range(4):
        g = x.astype(np.float64) @ q8_numpy(gate[e], 256).astype(np.float64).T
        matrix = q8_numpy(up[e], 256) if up_type == "Q8_0" else decode_reference(up[e], 256)
        u = x.astype(np.float64) @ matrix.astype(np.float64).T
        value = ((g / (1 + np.exp(-g))) * u) @ q8_numpy(down[e], 64).astype(np.float64).T
        expected += value * np.where(ids == e, weights, 0).sum(-1)[:, None]
    np.testing.assert_allclose(as_numpy(actual), expected, atol=2e-6, rtol=2e-5)


def test_real_process_group_expert_tensor_reductions(tmp_path):
    environment = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    environment["PYTHONPATH"] = (
        str(Path(__file__).resolve().parents[1]) + os.pathsep + environment.get("PYTHONPATH", "")
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "qwen38_torch.distributed_check",
            "--output",
            str(tmp_path / "result.json"),
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout[-1000:] + result.stderr[-3000:]
    report = json.loads((tmp_path / "result.json").read_text())
    assert report["status"] == "PASS" and report["world_size"] == 4
    assert report["ep"] == 2 and report["tp"] == 2 and report["dtype"] == "bfloat16"


def test_comparison_supervisor_runs_isolated_interpreter_and_does_not_emit_cpu_speed(tmp_path):
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [
            sys.executable,
            str(root / "scripts/compare_qwen38_torchtpu.py"),
            "--correctness-only",
            "--python",
            sys.executable,
            "--jax-python",
            sys.executable,
            "--methods",
            "jax",
            "torch_compile",
            "--output",
            str(tmp_path),
            "--timeout-seconds",
            "90",
        ],
        capture_output=True,
        text=True,
        timeout=100,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads((tmp_path / "comparison.json").read_text())
    assert report["status"] == "PASS"
    methods = report["methods"]
    assert len(methods["jax"]["cases"]) == len(methods["torch_compile"]["cases"]) == 12
    for left, right in zip(methods["jax"]["cases"], methods["torch_compile"]["cases"], strict=True):
        assert left["name"] == right["name"] and left["input_sha256"] == right["input_sha256"]
        assert "latency_ms" not in left and "latency_ms" not in right


def test_unavailable_hybrid_is_retained_and_independent_work_continues(tmp_path):
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [
            sys.executable,
            str(root / "scripts/compare_qwen38_torchtpu.py"),
            "--correctness-only",
            "--python",
            sys.executable,
            "--methods",
            "hybrid",
            "torch_eager",
            "--output",
            str(tmp_path),
            "--timeout-seconds",
            "90",
        ],
        capture_output=True,
        text=True,
        timeout=100,
    )
    assert result.returncode == 1, result.stderr
    report = json.loads((tmp_path / "comparison.json").read_text())
    assert report["status"] == "INCOMPLETE"
    assert report["methods"]["hybrid"]["status"] == "failed"
    assert report["methods"]["torch_eager"]["status"] == "passed"


def test_hybrid_wrappers_trace_existing_jax_math_without_cpu_tensor_conversion(monkeypatch):
    import inspect
    from types import SimpleNamespace

    import jax
    from qwen38_torch.hybrid import register_cache_read, register_projection

    captured = {}

    def register(name, fn):
        signature = inspect.signature(fn, eval_str=True)
        assert all(p.annotation is jax.Array for p in signature.parameters.values())
        assert signature.return_annotation is jax.Array
        captured[name] = fn
        return fn

    monkeypatch.setattr(
        torch, "tpu", SimpleNamespace(pallas=SimpleNamespace(jax_op=register)), raising=False
    )
    projection = register_projection("test_qwen::projection", "Q6_K", 256)
    raw = fixture(3, 256)
    x = np.full((2, 256), 0.125, np.float32).astype(ml_dtypes.bfloat16)
    actual = np.asarray(jax.jit(projection)(x, raw))
    weight = decode_reference(raw, 256).astype(ml_dtypes.bfloat16).astype(np.float32)
    expected = (x.astype(np.float64) @ weight.astype(np.float64).T).astype(np.float32)
    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-6)
    read = register_cache_read("test_qwen::cache", 2, 32)
    codes = np.full((2, 8, 64), 3, np.int8)
    scales = np.full((4, 8), 0.125, ml_dtypes.bfloat16)
    indices = np.array([[0, 4, 7], [1, 1, 2]], np.int32)
    np.testing.assert_array_equal(
        np.asarray(jax.jit(read)(codes, scales, indices)).astype(np.float32),
        np.full((2, 3, 2, 32), 0.375, np.float32),
    )
    assert len(captured) == 2


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_native_vision_matches_frozen_official_pytorch_reference(dtype):
    import hashlib

    from qwen38_torch.vision import VisionEncoder
    from qwen38_tpu.config import VisionConfig

    root = Path(__file__).resolve().parents[1] / "qwen38_tpu/fixtures"
    fixture_name = "long-reference" if dtype == torch.bfloat16 else "tiny-reference"
    manifest = json.loads((root / (fixture_name + ".json")).read_text())
    path = root / (fixture_name + ".npz")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["fixture_sha256"]
    c = VisionConfig(**manifest["vision_config"])
    with np.load(path, allow_pickle=False) as a:

        def array(name):
            value = torch.from_numpy(a[name].copy())
            rounded = value.ndim >= 2 or (name.endswith("bias") and "norm" not in name)
            return value.to(dtype) if rounded else value

        def pair(prefix):
            return {key: array(prefix + "." + key) for key in ("weight", "bias")}

        patch = pair("model.visual.patch_embed.proj")
        patch["weight"] = patch["weight"].reshape(c.hidden, -1)
        weights = dict(
            patch=patch,
            position=array("model.visual.pos_embed.weight"),
            post_norm=pair("model.visual.merger.norm"),
            merge_up=pair("model.visual.merger.linear_fc1"),
            merge_down=pair("model.visual.merger.linear_fc2"),
            blocks=[
                {
                    target: pair(f"model.visual.blocks.{i}.{source}")
                    for target, source in [
                        ("ln1", "norm1"),
                        ("ln2", "norm2"),
                        ("qkv", "attn.qkv"),
                        ("out", "attn.proj"),
                        ("up", "mlp.linear_fc1"),
                        ("down", "mlp.linear_fc2"),
                    ]
                }
                for i in range(c.layers)
            ],
        )
        model = VisionEncoder(weights, c)
        pixels = torch.from_numpy(a["pixels"].copy()).to(dtype)
        # The two frozen images have separate attention contexts.
        outputs = []
        offset = 0
        for grid in a["grids"]:
            count = int(np.prod(grid))
            image = pixels[offset : offset + count]
            grid = tuple(int(n) for n in grid)
            encoded = model(image, grid)
            compiled = torch.compile(model, backend="eager", fullgraph=True, dynamic=False)
            torch.testing.assert_close(compiled(image, grid), encoded)
            outputs.append(encoded)
            offset += count
        actual = as_numpy(torch.cat(outputs))
        expected = a["bf16_vision" if dtype == torch.bfloat16 else "vision"]
    np.testing.assert_allclose(
        actual,
        expected,
        rtol=0.01 if dtype == torch.bfloat16 else 2e-5,
        atol=0.008 if dtype == torch.bfloat16 else 2e-6,
    )
    assert len(list(model.buffers())) > 10
