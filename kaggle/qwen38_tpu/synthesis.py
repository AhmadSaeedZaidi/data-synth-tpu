"""Provenance-bound teacher requests. Scored fixtures stay in the evaluation report."""

import hashlib
import json
import time
import zipfile
from pathlib import Path

from glm53_offload.diagnostics import atomic_json

from .config import MODEL_REVISION
from .trial import update_summaries


def fingerprint(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def load_packet(path, expected):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
        raise ValueError("Synthesis bundle digest differs")
    with zipfile.ZipFile(path) as archive:
        if sum(i.file_size for i in archive.infolist()) > 96 << 20:
            raise ValueError("Synthesis packet exceeds expansion budget")
        manifest = json.loads(archive.read("manifest.json"))
        images = {}
        identities = set()
        for key, condition in (("requests", "image_only"), ("reserve_requests", "damage_grounded")):
            rows = manifest[key]
            if len(rows) != 6 or len({r["episode_id"] for r in rows}) != len(rows):
                raise ValueError("Synthesis cohort differs")
            for row in rows:
                identity = row["request_sha256"]
                payload = {k: v for k, v in row.items() if k != "request_sha256"}
                frames, case = row["frames"], row["case"]
                names = [f["sha256"] for f in frames]
                if (
                    fingerprint(payload) != identity
                    or identity in identities
                    or row["model_revision"] != MODEL_REVISION
                    or row["effort"] != "xhigh"
                    or row["condition"] != condition
                    or case["images"] != names
                    or len(names) != 8
                    or [c["image"] for c in case["content"] if c["type"] == "image"] != names
                    or any(
                        a["timestamp_ms"] >= b["timestamp_ms"]
                        or a["frame_index"] >= b["frame_index"]
                        for a, b in zip(frames, frames[1:])
                    )
                ):
                    raise ValueError("Synthesis request identity, condition or frame order differs")
                identities.add(identity)
                for name in names:
                    if name not in images:
                        blob = archive.read(f"images/{name}.png")
                        if hashlib.sha256(blob).hexdigest() != name:
                            raise ValueError("Synthesis frame hash differs")
                        images[name] = blob
        return manifest, images


def run_card(
    config,
    directory,
    report,
    packet,
    prepared,
    evaluation,
    execute,
    diagnose,
    emit,
    *,
    clock=time.monotonic,
):
    from .evaluation.pair_review_reference import parse_pair_review

    start = config["session_started_monotonic"]
    hard_stop = start + config["deadline_seconds"] - 720
    directory = Path(directory)
    receipts = directory / "synthesis"
    receipts.mkdir(exist_ok=True)
    identity = dict(
        runtime=config["runtime_bundle_sha256"],
        packet=config["synthesis_sha256"],
        model=MODEL_REVISION,
        quant=config["quant"],
        effort=config["reasoning_effort"],
        cache=config["kv_cache_dtype"],
        context=config["max_context"],
        batch=1,
    )
    all_tasks = packet["requests"] + packet["reserve_requests"]
    ledger = {r["request_sha256"]: "pending" for r in all_tasks}
    report["synthesis"] = dict(identity=identity, requests=ledger, training_ready=False)
    by_name = {p["case"]["name"]: p for p in evaluation}

    def save():
        update_summaries(report)
        atomic_json(receipts / "ledger.json", report["synthesis"])
        atomic_json(directory / "report.json", report)

    def produce(requests, cutoff):
        durations = []
        for request in requests:
            key = request["request_sha256"]
            path = receipts / f"{key}.json"
            if path.is_file():
                receipt = json.loads(path.read_text())
                if (
                    receipt["identity"] != identity
                    or receipt["request_sha256"] != key
                    or receipt["episode_id"] != request["episode_id"]
                    or receipt["condition"] != request["condition"]
                ):
                    raise ValueError("Synthesis resume identity differs")
                ledger[key] = receipt["status"]
                save()
                continue
            estimate = max([900, *durations])
            if clock() + estimate > cutoff:
                break
            emit(stage="synthesis", detail=request["case"]["name"])
            result = execute([prepared[key]])
            durations.append(result["prefill_seconds"] + result["decode_seconds"])
            row = result["cases"][0]
            valid = row["passed"] is True
            parsed = (
                parse_pair_review(
                    row["answer"], request["case"]["match"]["duration_seconds"]
                ).model_dump()
                if valid
                else None
            )
            state = "proposal_only" if valid else "invalid_response"
            receipt = dict(
                identity=identity,
                request_sha256=key,
                episode_id=request["episode_id"],
                frames=request["frames"],
                condition=request["condition"],
                grounding_source_sha256=request.get("grounding_source_sha256"),
                status=state,
                training_ready=False,
                parsed=parsed,
                result=result,
            )
            atomic_json(path, receipt)
            ledger[key] = state
            save()

    def evaluate(prompt):
        emit(stage="evaluation_batch", detail=prompt["case"]["name"])
        record = execute([prompt])
        report["evaluation_results"].append(record)
        save()
        return record["cases"][0]

    def stop(status):
        report["status"] = status
        save()

    sentinel = evaluate(by_name["colour_red"])
    if not sentinel["passed"]:
        stop("QUALITY_FAILED")
        return
    # Reserve the full control suite if the initial load was slow.
    produce(packet["requests"], min(start + 2.5 * 3600, hard_stop - 75 * 60))
    for prompt in evaluation:
        if prompt["case"]["name"] != sentinel["name"]:
            if clock() >= hard_stop - 900:
                stop("PARTIAL_BUDGET")
                return
            evaluate(prompt)
    report["evaluation_coverage"] = "COMPLETE"
    if report["quality"]["failed_cases"]:
        stop("QUALITY_FAILED")
        return
    matched = [p for p in evaluation if p["case"]["group"] == "beamng_pipeline_review"]
    matched += [
        by_name[n]
        for n in ("read_text_stop_7", "spatial_rotate", "format_identifiers", "format_annotation")
    ]
    report["matched_case_names"] = [p["case"]["name"] for p in matched]
    for i in range(0, len(matched), 2):
        if clock() + 1000 > hard_stop:
            break
        chunk = matched[i : i + 2]
        emit(stage="batch_qualification", detail=",".join(p["case"]["name"] for p in chunk))
        profile = "mixed-b2" if i == 0 else None
        result = execute(chunk, profile=profile)
        report["batch_results"].append(dict(**result, requested_batch=2))
        save()
    complete = len(report["batch_results"]) * 2 == len(matched)
    report["benchmark_coverage"] = "COMPLETE" if complete else "PARTIAL"

    def clocks(cohorts):
        return dict(
            requests=sum(len(c["cases"]) for c in cohorts),
            prepared_seconds=sum(c["prefill_seconds"] + c["decode_seconds"] for c in cohorts),
            vision_prepare_seconds=sum(c["vision_prepare_seconds"] for c in cohorts),
            vision_inclusive_seconds=sum(c["vision_inclusive_seconds"] for c in cohorts),
            schema_valid_proposals=sum(
                r["passed"] is True
                for c in cohorts
                for r in c["cases"]
                if r["group"] == "beamng_pipeline_review"
            ),
            correct_labeled=sum(
                r["passed"] is True
                for c in cohorts
                for r in c["cases"]
                if r["group"] != "beamng_pipeline_review"
            ),
        )

    paired = {r["name"] for cohort in report["batch_results"] for r in cohort["cases"]}
    report["matched_clocks"] = {
        "b1": clocks([c for c in report["evaluation_results"] if c["cases"][0]["name"] in paired]),
        "b2": clocks(report["batch_results"]),
        "scope": "same requests; shared vision preparation charged per request at both shapes",
        "promotion": "requires independent visual review",
    }
    if not report["quality"]["failed_cases"]:
        cutoff = min(start + 295 * 60, hard_stop - 30 * 60)
        produce(packet["requests"], cutoff)
        produce(packet["reserve_requests"], cutoff)
    if clock() + 120 < min(start + 320 * 60, hard_stop):
        report["layer_zero"] = diagnose(by_name["read_text_stop_7"])
    primary_complete = all(
        ledger[r["request_sha256"]] == "proposal_only" for r in packet["requests"]
    )
    if report["quality"]["failed_cases"] or "invalid_response" in ledger.values():
        stop("QUALITY_FAILED")
    else:
        stop("PASS" if primary_complete and complete else "PARTIAL_BUDGET")
