"""Bounded teacher-forced evidence for batch-sensitive OCR, outside speed tests."""

import time

import numpy as np
from glm53_offload import tracing
from glm53_offload.diagnostics import atomic_json


class DiagnosticBudgetExpired(Exception):
    pass


def differences(actual, expected):
    delta = actual.astype(np.float64) - expected.astype(np.float64)
    return dict(
        max_absolute_difference=float(np.max(np.abs(delta))),
        relative_l2_difference=float(np.linalg.norm(delta) / max(np.linalg.norm(expected), 1e-30)),
    )


def diagnose(
    engine,
    prompts,
    hasher,
    ngrams,
    tokens,
    prefill,
    emit,
    destination,
    *,
    seconds=480,
    steps=64,
    clock=time.monotonic,
):
    """Compare identical target histories at B1, four copies and mixed B4.

    Compare sampled prompt inputs and layer outputs, then isolate the output
    projection by applying its B1 program to the B4 target hidden state. Other
    mixed-batch rows decode normally. Only the target is teacher-forced.
    Nonfinite logits propagate to the trial's hard correctness gate.
    """
    target = next((p for p in prompts if p["case"]["name"] == "read_text_stop_7"), None)
    report = dict(
        status="RUNNING",
        scope="teacher_forced_batch_logit_comparison",
        included_in_quality=False,
        timed_benchmark=False,
        max_steps=steps,
        cases=[],
        prefill_comparisons={},
    )
    atomic_json(destination, report)
    if target is None or len(prompts) < 4:
        report.update(status="SKIPPED", reason="target_or_cohort_unavailable")
        atomic_json(destination, report)
        return report
    deadline = clock() + seconds
    reference_samples = {}

    def check_budget():
        if clock() >= deadline:
            raise DiagnosticBudgetExpired()

    def progress(**fields):
        check_budget()
        emit(**fields)

    def replay(name, chunk, row, reference=None, *, prefill_only=False):
        engine.release_state()
        progress(stage="batch_divergence", detail=f"prefill batch={len(chunk)} row={row}")
        samples = []
        prompt_length = len(target["ids"])

        def observe(first, stage, values):
            valid = min(prompt_length - first, values.shape[1])
            if valid <= 0 or (first > 0 and first + valid < prompt_length):
                return
            check_budget()
            # Compare the start, midpoint and end of the first and last
            # target chunks. Read only this row, never a layer's entire state.
            offsets = np.unique([0, valid // 2, valid - 1])
            sample = np.asarray(values[row, offsets, :], dtype=np.float32)
            key = (first, stage)
            if reference is None:
                reference_samples[key] = sample
            else:
                samples.append(
                    dict(
                        chunk_start=first,
                        stage=stage,
                        token_positions=(first + offsets).tolist(),
                        **differences(sample, reference_samples[key]),
                    )
                )

        logits, history, _ = prefill(
            engine, chunk, hasher, ngrams, tokens, progress, observe=observe
        )
        if reference is not None:
            check_budget()
            full = np.asarray(logits, dtype=np.float32)
            singleton = np.asarray(engine.logits(row=row), dtype=np.float32)[0]
            active_prompt_rows = [bool(len(p["ids"])) for p in chunk]
            if not np.isfinite(full[active_prompt_rows]).all() or not np.isfinite(singleton).all():
                raise FloatingPointError("Nonfinite logits in batch divergence diagnostic")
            report["prefill_comparisons"][name] = dict(
                samples=samples,
                first_different_sample=next(
                    (s for s in samples if s["max_absolute_difference"] > 0), None
                ),
                # Hold the prefilled hidden fixed and change only the output
                # projection shape, then compare the two B1 readouts.
                readout_shape_delta=differences(full[row], singleton),
                delta_with_same_b1_readout=differences(singleton, reference[1][0]),
            )
            atomic_json(destination, report)
            if prefill_only:
                return None
        active = np.ones(len(chunk), bool)
        records, scores, chosen = [], [], []
        for step in range(steps if reference is None else len(reference[0])):
            values = np.asarray(logits, dtype=np.float32)
            if values.ndim != 2 or values.shape[0] != len(chunk):
                raise ValueError("Diagnostic logits have the wrong batch shape")
            if not np.isfinite(values[active]).all():
                raise FloatingPointError("Nonfinite logits in batch divergence diagnostic")
            ids = np.argmax(values, axis=-1).astype(np.int64)
            vector = values[row].copy()
            selected = int(ids[row])
            top = np.argpartition(vector, -min(5, len(vector)))[-5:]
            top = top[np.argsort(vector[top])[::-1]]
            record = dict(
                step=step,
                argmax=selected,
                active_rows=int(active.sum()),
                top_ids=top.tolist(),
                top_logits=vector[top].tolist(),
            )
            if reference is not None:
                ids[row] = reference[0][step]
                base = reference[1][step]
                drift = differences(vector, base)
                record.update(
                    reference_token=int(ids[row]),
                    argmax_matches_reference=selected == int(ids[row]),
                    reference_token_rank=int(np.count_nonzero(vector > vector[ids[row]])) + 1,
                    max_logit_absolute_difference=drift["max_absolute_difference"],
                    relative_l2_difference=drift["relative_l2_difference"],
                )
            records.append(record)
            scores.append(vector)
            chosen.append(int(ids[row]))
            if int(ids[row]) in engine.config.generation_eos:
                break
            active &= ~np.isin(ids, engine.config.generation_eos)
            progress(stage="batch_divergence", detail=f"batch={len(chunk)} step={step}")
            hashes, history = hasher.step(ids, history, active)
            positions = np.asarray([[p["next_position"] + step] * 3 for p in chunk])
            engine.forward(
                tokens.gather(ids[:, None], active=active),
                ngrams.gather(hashes, active=active),
                positions,
                active,
            )
            logits = engine.logits()
        return chosen, scores, records

    try:
        with tracing.span("batch_divergence_diagnostic") as span:
            reference = replay("reference_b1", [target], 0)
            report["reference"] = dict(tokens=reference[0], steps=reference[2])
            atomic_json(destination, report)
            for name, chunk, row in (
                ("identical_b4", [target] * 4, 0),
                ("mixed_b4", [p for p in prompts if p is not target][:3] + [target], 3),
            ):
                _, _, records = replay(name, chunk, row, reference)
                mismatch = next(
                    (r["step"] for r in records if not r["argmax_matches_reference"]), None
                )
                report["cases"].append(
                    dict(name=name, target_row=row, steps=records, first_argmax_difference=mismatch)
                )
                atomic_json(destination, report)
            report["status"] = "MEASURED"
            # Both controls use the same target pixels and token positions.
            # B2 already crosses the prefill expert tiling threshold; padded B4
            # preserves the compiled shape while removing other active routes.
            padded = {**target, "ids": (), "positions": (), "visual": {}}
            for name, chunk, row in (
                ("identical_b2", [target] * 2, 0),
                ("single_active_b4", [padded] * 3 + [target], 3),
            ):
                try:
                    replay(name, chunk, row, reference, prefill_only=True)
                except DiagnosticBudgetExpired:
                    report["control_status"] = "PARTIAL_BUDGET"
                    break
            else:
                report["control_status"] = "MEASURED"
            span.update(status=report["status"], cases=len(report["cases"]))
    except DiagnosticBudgetExpired:
        report["status"] = "PARTIAL_BUDGET" if report["prefill_comparisons"] else "SKIPPED_BUDGET"
    except Exception as error:
        report.update(status="ERROR", error_type=type(error).__name__)
        raise
    finally:
        engine.release_state()
        atomic_json(destination, report)
    return report
