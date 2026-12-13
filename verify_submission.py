"""Rebuild all archived experiment summaries in temporary directories."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STUDIES = (
    ("adaptive-study", "admission", "analyze_admission_study.py", ("summary.json", "repetitions.csv")),
    ("factorial-study", "factorial", "analyze_factorial.py",
     ("summary.json", "repetitions.csv", "priority-windows.csv")),
)


def call(script, *args):
    subprocess.run([sys.executable, str(script), *map(str, args)], check=True,
                   env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), stdout=subprocess.DEVNULL)


def expect_same(rebuilt, archive):
    if rebuilt.read_bytes() != archive.read_bytes():
        raise ValueError(f"Recomputed artifact differs: {archive.relative_to(ROOT)}")


def main():
    with tempfile.TemporaryDirectory(prefix="course-qa-") as tmp:
        scratch = Path(tmp)
        base = ROOT / "project"
        base_receipt = scratch / "base-receipt.json"
        call(base / "scripts/verify_archive.py", "--output", base_receipt)
        expect_same(base_receipt, base / "results/qa-reproduction/offline-receipt.json")
        receipt = json.loads(base_receipt.read_text())
        workload = (base / "data/qa/requests.jsonl").read_bytes()
        for folder, artifact, analyzer, filenames in STUDIES:
            study = ROOT / "studies" / folder
            expect_same(study / "data/qa/requests.jsonl", base / "data/qa/requests.jsonl")
            expect_same(study / "environment/model-verified.json", base / "environment/model-verified.json")
            expect_same(study / "requirements-cu124-hashed.lock", base / "requirements-cu124-hashed.lock")
            source = study / "results" / artifact
            design = json.loads((source / "design.json").read_text())
            if design["workload_sha256"] != hashlib.sha256(workload).hexdigest():
                raise ValueError(f"Workload checksum differs: {folder}")
            output = scratch / folder
            shutil.copytree(source, output)
            call(study / "scripts" / analyzer, output)
            call(study / "scripts/compare_admission_outputs.py", output)
            for filename in (*filenames, "output-check.json"):
                expect_same(output / filename, source / filename)
                receipt["matching_reports"].append(f"studies/{folder}/results/{artifact}/{filename}")
            receipt["matching_replay_summaries"] += sum(1 for _ in output.rglob("metrics.json"))
        receipt["matching_analysis_artifacts"] = len(receipt["matching_reports"])
        print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
