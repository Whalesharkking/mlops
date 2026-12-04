"""Deploy the page folder to a Hugging Face Static Space, then smoke-test the live page.

    python -m nectarflow.inference.deploy site      # needs HF_TOKEN and HF_SPACE_ID

The upload is one commit on the Space repo. Then the live health.json is polled until it
shows the deploy id and the model version of this build, otherwise the job fails.
"""

import json
import logging
import os
import sys
import time
from pathlib import Path

import requests
from huggingface_hub import HfApi

log = logging.getLogger("nectarflow.inference")

SMOKE_TIMEOUT_S = 300
SMOKE_INTERVAL_S = 15
CHECKED_KEYS = ("deploy_id", "model_version", "status")


def space_url(space_id: str) -> str:
    """Public URL of a Static Space, https://<owner>-<name>.static.hf.space."""
    owner, name = space_id.split("/")
    return f"https://{owner}-{name}".lower().replace("_", "-").replace(".", "-") + ".static.hf.space"


def upload(site: Path, space_id: str, token: str) -> str:
    api = HfApi(token=token)
    api.create_repo(space_id, repo_type="space", space_sdk="static", exist_ok=True)
    info = api.upload_folder(
        repo_id=space_id, repo_type="space", folder_path=site, commit_message="deploy forecast page"
    )
    return info.oid


def smoke_test(url: str, expected: dict, http=requests, timeout_s: int = SMOKE_TIMEOUT_S) -> dict:
    """Poll health.json (with a cache buster) until it shows this build. Raises on timeout."""
    deadline = time.monotonic() + timeout_s
    seen: object = None
    while True:
        try:
            resp = http.get(f"{url}/health.json", params={"t": expected["deploy_id"]}, timeout=30)
            if resp.ok:
                seen = resp.json()
                if isinstance(seen, dict) and all(seen.get(k) == v for k, v in expected.items()):
                    return seen
        except (requests.RequestException, ValueError) as err:
            seen = str(err)
        if time.monotonic() >= deadline:
            raise RuntimeError(f"{url} does not serve this build after {timeout_s} s, last seen: {seen}")
        time.sleep(SMOKE_INTERVAL_S)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = sys.argv[1:] if argv is None else argv
    site = Path(args[0] if args else "site")
    space_id, token = os.environ.get("HF_SPACE_ID"), os.environ.get("HF_TOKEN")
    if not space_id or not token:
        log.error("HF_SPACE_ID and HF_TOKEN are required")
        return 1
    health = json.loads((site / "health.json").read_text())
    commit = upload(site, space_id, token)
    url = space_url(space_id)
    log.info("uploaded %s to %s (commit %s), checking %s", site, space_id, commit[:8], url)
    smoke_test(url, {k: health[k] for k in CHECKED_KEYS})
    log.info(
        "smoke test passed: %s serves model %s, status %s", url, health["model_version"], health["status"]
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
