"""Teacher forcing exposes batch drift without inserting scored answers."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from qwen38_tpu.batch_diagnostic import diagnose


class Engine:
    config = SimpleNamespace(generation_eos=(4,))

    def __init__(self, nonfinite=False):
        self.inputs, self.released, self.nonfinite = [], 0, nonfinite

    def release_state(self):
        self.released += 1

    def logits(self, *, row=None):
        values = np.zeros((self.batch, 5), np.float32)
        values[:, (1, 2, 4)[self.step]] = 2
        if self.batch == 4 and self.step == 0:
            values[:, 3] = np.nan if self.nonfinite else 3
        if row is not None:
            # The selected row has a different hidden state, and the full
            # batch projection introduces an independent extra difference.
            values[row, 3] = 1
            return values[row : row + 1]
        return values

    def forward(self, embedding, *args):
        self.inputs.append(embedding.copy())
        self.step += 1


def run(tmp_path, engine, **options):
    def prefill(engine, chunk, hasher, ngrams, tokens, emit, *, observe):
        engine.batch, engine.step = len(chunk), 0
        for first in (0, 4, 8):
            embeddings = np.ones((len(chunk), 4, 3), np.float32)
            observe(first, "embeddings", embeddings)
            observe(first, 0, embeddings)
            observe(first, 1, embeddings * engine.batch)
        return engine.logits(), None, 0

    prompts = [
        dict(case=dict(name=name), ids=list(range(10)), next_position=10)
        for name in ("red", "circles7", "circles3", "read_text_stop_7")
    ]
    hasher = SimpleNamespace(step=lambda ids, h, active: (ids[:, None], h))
    table = SimpleNamespace(gather=lambda ids, **kwargs: ids)
    report = diagnose(
        engine,
        prompts,
        hasher,
        table,
        table,
        prefill,
        lambda **kw: None,
        tmp_path / "diagnostic.json",
        **options,
    )
    return report


def test_diagnostic_keeps_target_prefix_identical_and_records_drift(tmp_path):
    engine = Engine()
    result = run(tmp_path, engine)
    assert result["status"] == "MEASURED"
    assert not result["included_in_quality"] and not result["timed_benchmark"]
    assert result["reference"]["tokens"] == [1, 2, 4]
    assert len(result["cases"]) == 2
    assert all(c["first_argmax_difference"] == 0 for c in result["cases"])
    # B4 wanted token 3, but the target consumes B1's token 1 in both layouts.
    assert engine.inputs[2][0, 0] == 1
    assert engine.inputs[4][3, 0] == 1
    assert engine.released == 6
    assert result["control_status"] == "MEASURED"
    assert set(result["prefill_comparisons"]) == {
        "identical_b4",
        "mixed_b4",
        "identical_b2",
        "single_active_b4",
    }
    for name in ("identical_b4", "mixed_b4", "single_active_b4"):
        comparison = result["prefill_comparisons"][name]
        first = comparison["first_different_sample"]
        assert first["chunk_start"] == 0 and first["stage"] == 1
        assert first["max_absolute_difference"] == 3
        assert {sample["chunk_start"] for sample in comparison["samples"]} == {0, 8}
        assert comparison["samples"][-1]["token_positions"] == [8, 9]
        assert comparison["readout_shape_delta"]["max_absolute_difference"] == 2
        assert comparison["delta_with_same_b1_readout"]["max_absolute_difference"] == 1


def test_nonfinite_diagnostic_logits_remain_a_hard_failure(tmp_path):
    engine = Engine(nonfinite=True)
    with pytest.raises(FloatingPointError, match="Nonfinite"):
        run(tmp_path, engine)
    assert engine.released == 3
    assert json.loads((tmp_path / "diagnostic.json").read_text())["status"] == "ERROR"


def test_diagnostic_budget_preserves_report_and_releases_state(tmp_path):
    ticks = iter([0, 2])
    engine = Engine()
    report = run(tmp_path, engine, seconds=1, clock=lambda: next(ticks))
    assert report["status"] == "SKIPPED_BUDGET"
    assert engine.released == 2
