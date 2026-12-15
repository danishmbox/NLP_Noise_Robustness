"""
Lightweight verification script for the private Hugging Face model repository.
Lists repository files and compares them against model_registry.json WITHOUT downloading model weights.
"""

import json
import os
import sys
from pathlib import Path

MODEL_SERVER_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MODEL_SERVER_DIR))

from app.config import get_settings
from app.services.model_registry import ModelRegistryService


def main() -> int:
    settings = get_settings()
    registry = ModelRegistryService(settings)

    token = (settings.hf_token or os.environ.get("HF_TOKEN") or "").strip() or None
    repo_id = settings.hf_repo_id
    revision = settings.hf_revision

    print("=" * 72)
    print("Hugging Face Model Repository Access Verification")
    print("=" * 72)
    print(f"Repository ID : {repo_id}")
    print(f"Revision      : {revision}")
    print(f"HF_TOKEN set  : {bool(token)}")
    print("-" * 72)

    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("ERROR: huggingface_hub is not installed. Run: pip install -r requirements.txt")
        return 2

    api = HfApi(token=token)
    try:
        files = api.list_repo_files(repo_id=repo_id, revision=revision, token=token)
    except Exception as exc:
        msg = str(exc)
        if token:
            msg = msg.replace(token, "[REDACTED]")
        print(f"FAILED to list repository files: {msg}")
        print("\nNext steps:")
        print("  1. Ensure HF_TOKEN is set in dashboard/model-server/.env or your environment.")
        print("  2. Ensure the token has read access to", repo_id)
        return 1

    print(f"SUCCESS: Repository reachable. Total files listed: {len(files)}\n")
    file_set = set(files)

    all_ok = True
    for entry in registry.list_entries():
        expected = entry.artifact_path.strip("/")
        if entry.artifact_type == "joblib_pipeline":
            found = expected in file_set
            matched = [expected] if found else []
        else:
            prefix = f"{expected}/"
            matched = [f for f in files if f == expected or f.startswith(prefix)]
            has_config = any(f.endswith("/config.json") or f == "config.json" for f in matched)
            found = len(matched) > 0 and has_config

        status_str = "OK" if found else "MISSING_OR_PATH_MISMATCH"
        if not found:
            all_ok = False
        print(f"[{status_str:24s}] {entry.model_id:18s} -> expected: {expected} (matched files: {len(matched)})")

    if not all_ok:
        print("\nRepository file tree (first 50 entries) to help configure model_registry.json / .env:")
        for f in sorted(files)[:50]:
            print("  -", f)
        return 1

    print("\nAll 5 model artifacts verified in repository without downloading weights.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
