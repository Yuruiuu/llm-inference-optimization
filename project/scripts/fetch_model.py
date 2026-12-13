"""Verify or download the exact archived Qwen snapshot without credentials."""
import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/Qwen2.5-7B-Instruct"


def digest(path):
    sha256 = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(8 * 1024**2), b""):
            sha256.update(block)
    return sha256.hexdigest()


def verified(path, entry):
    return (path.is_file() and path.stat().st_size == entry["Size"]
            and digest(path) == entry["Sha256"])


def fetch(url, path, entry):
    temporary = path.with_name(path.name + ".part")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=90) as response, temporary.open("wb") as file:
                for block in iter(lambda: response.read(8 * 1024**2), b""):
                    file.write(block)
            if not verified(temporary, entry):
                raise ValueError(f"Downloaded file fails SHA-256 or size check: {path.name}")
            temporary.replace(path)
            return
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "environment/model-verified.json").read_text())
    MODEL.mkdir(parents=True, exist_ok=True)
    for entry in manifest["files"]:
        path = MODEL / entry["Path"]
        if not verified(path, entry):
            if args.verify_only:
                raise SystemExit(f"Missing or mismatched: {path}")
            url = f"{manifest['source']}/models/{manifest['repository']}/resolve/{entry['Revision']}/{entry['Path']}"
            fetch(url, path, entry)
        print("VERIFIED", entry["Path"], flush=True)


if __name__ == "__main__":
    main()
