"""Ensure the frozen evaluation reference matches src/data_synth/verification.py."""

import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
VERIFICATION_PATH = REPO_ROOT / "src/data_synth/verification.py"
EVALUATION_DIR = REPO_ROOT / "kaggle/qwen38_tpu/evaluation"
ANNOTATION_REFERENCE_PATH = EVALUATION_DIR / "annotation_reference.py"
PROVENANCE_PATH = EVALUATION_DIR / "reference-provenance.json"


def test_annotation_reference_matches_verification_module_and_provenance():
    verification_bytes = VERIFICATION_PATH.read_bytes()
    annotation_bytes = ANNOTATION_REFERENCE_PATH.read_bytes()
    assert annotation_bytes == verification_bytes, (
        "kaggle/qwen38_tpu/evaluation/annotation_reference.py has drifted from "
        "src/data_synth/verification.py"
    )

    provenance = json.loads(PROVENANCE_PATH.read_text(encoding="utf-8"))
    entry = provenance["annotation_reference.py"]
    assert entry["source"] == "src/data_synth/verification.py"
    assert entry["copied_verbatim"] is True
    assert hashlib.sha256(annotation_bytes).hexdigest() == entry["sha256"]
