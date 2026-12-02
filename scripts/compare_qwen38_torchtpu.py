#!/usr/bin/env python3
"""Run bounded backend comparisons in separate processes; never queue a notebook.

Use --correctness-only locally. Hardware comparisons are single-chip subgraphs,
not full-model throughput. Integrate this useful investigation into a larger
trial before consuming a Kaggle TPU queue slot.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "output/current/qwen38-torchtpu/comparison"
    )
    parser.add_argument("--correctness-only", action="store_true")
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=["jax", "torch_eager", "torch_compile", "hybrid"],
        default=None,
    )
    parser.add_argument("--timeout-seconds", type=int, default=900)
    parser.add_argument("--worker-seconds", type=int, default=180)
    parser.add_argument(
        "--python",
        type=Path,
        default=Path(sys.executable),
        help="Isolated experiment environment containing both pinned CPU frameworks",
    )
    parser.add_argument(
        "--jax-python",
        type=Path,
        help="Separate validated JAX TPU environment; overrides --python for JAX only",
    )
    args = parser.parse_args()
    if not 30 <= args.timeout_seconds <= 1800 or not 10 <= args.worker_seconds <= 600:
        parser.error("Bound the investigation to 30..1800 seconds, workers to 10..600 seconds")
    methods = args.methods or (
        ["jax", "torch_eager", "torch_compile"]
        if args.correctness_only
        else ["jax", "torch_eager", "torch_compile", "hybrid"]
    )
    sys.path.insert(0, str(ROOT / "kaggle"))
    from qwen38_torch.comparison import save
    from qwen38_tpu.experiments import run_probe

    args.output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    report = dict(
        status="RUNNING",
        production_enabled=False,
        methods={},
        correctness_only=args.correctness_only,
    )
    destination = args.output / "comparison.json"
    for method in methods:
        remaining = args.timeout_seconds - (time.monotonic() - start)
        if remaining < 30:
            report["methods"][method] = dict(
                status="SKIPPED", reason="shared_investigation_deadline"
            )
            continue
        # Preserve optional local tool paths, without importing both device
        # runtimes in the parent. Each worker tree must release TPU ownership.
        command = [
            # Resolving a venv's python symlink would bypass its pyvenv.cfg.
            str(
                (args.jax_python if method == "jax" and args.jax_python else args.python).absolute()
            ),
            "-m",
            "qwen38_torch.comparison",
            "--method",
            method,
            "--output",
            str((args.output / f"{method}.json").resolve()),
        ]
        if args.correctness_only:
            command.append("--correctness-only")
        result = run_probe(
            command,
            args.output / f"{method}.json",
            args.output,
            timeout=min(args.worker_seconds, remaining - 20),
        )
        report["methods"][method] = result
        save(destination, report)
    report.update(
        status="PASS"
        if all(r.get("status") == "passed" for r in report["methods"].values())
        else "INCOMPLETE",
        elapsed_seconds=time.monotonic() - start,
    )
    save(destination, report)
    print(
        json.dumps(
            dict(
                status=report["status"],
                methods={k: v.get("status") for k, v in report["methods"].items()},
            )
        )
    )
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
