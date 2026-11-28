"""Reproducibly download clinical trial records from the ClinicalTrials.gov REST API v2.

Search used to build the trial set (Type 2 diabetes OR heart failure):
    https://clinicaltrials.gov/api/v2/studies?format=json&pageSize=200
        &query.cond=Type+2+Diabetes+OR+Heart+Failure

ClinicalTrials.gov updates records continuously and orders search results by
relevance, so re-running the search later returns a different set. Reproducibility
is therefore handled in two modes:

* ``--refresh``: run the search (``--pages`` x 200 studies), save the raw pages,
  and write a **pin manifest** (``reports/trial_manifest.json``): every NCT ID
  plus the SHA-256 of each study record (canonical JSON) and of each raw page.
* default: re-fetch exactly the pinned NCT IDs (``filter.ids``) and verify each
  record's SHA-256 against the manifest. Records that sponsors have updated
  since pinning are listed. ``--strict`` turns any mismatch into an error.

Raw JSON goes to ``data/raw/`` (git-ignored). The manifest is tracked.

Usage:
    python src/download_data.py                # reproduce the pinned trial set
    python src/download_data.py --strict       # fail if any record changed upstream
    python src/download_data.py --refresh      # re-run the search and re-pin
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

API = "https://clinicaltrials.gov/api/v2/studies"
QUERY_COND = "Type 2 Diabetes OR Heart Failure"
PAGE_SIZE = 200
DEFAULT_PAGES = 2

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
MANIFEST = REPO_ROOT / "reports" / "trial_manifest.json"

log = logging.getLogger("download_data")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def study_digest(study: dict) -> str:
    """SHA-256 of a study record serialised canonically (sorted keys, no whitespace)."""
    return sha256_bytes(json.dumps(study, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                        .encode("utf-8"))


def nct_id(study: dict) -> str:
    return study["protocolSection"]["identificationModule"]["nctId"]


def get(params: dict, retries: int = 4) -> bytes:
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(API, params=params, timeout=120, headers={"Accept": "application/json"})
            r.raise_for_status()
            return r.content
        except requests.RequestException as exc:
            wait = 2 ** attempt
            log.warning("Attempt %d/%d failed (%s); retrying in %ds", attempt, retries, exc, wait)
            time.sleep(wait)
    raise RuntimeError(f"ClinicalTrials.gov API request failed: {params}")


def fetch_pages(base_params: dict, max_pages: int, out_dir: Path, prefix: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.json"):
        old.unlink()
    paths, token = [], None
    for page in range(1, max_pages + 1):
        params = dict(base_params, format="json", pageSize=PAGE_SIZE)
        if token:
            params["pageToken"] = token
        content = get(params)
        path = out_dir / f"{prefix}_page{page:02d}.json"
        path.write_bytes(content)
        paths.append(path)
        token = json.loads(content).get("nextPageToken")
        log.info("Saved %s (%.1f MB)", path.name, len(content) / 1e6)
        if not token:
            break
    return paths


def load_studies(paths: list[Path]) -> list[dict]:
    studies = []
    for p in paths:
        studies += json.loads(p.read_bytes())["studies"]
    return studies


def refresh(pages: int) -> int:
    paths = fetch_pages({"query.cond": QUERY_COND}, pages, RAW_DIR, "search")
    studies = load_studies(paths)
    manifest = {
        "api": API,
        "query": {"query.cond": QUERY_COND, "pageSize": PAGE_SIZE, "pages": pages},
        "pinned_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_studies": len(studies),
        "page_sha256": {p.name: sha256_bytes(p.read_bytes()) for p in paths},
        "studies": {nct_id(s): study_digest(s) for s in sorted(studies, key=nct_id)},
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2))
    log.info("Pinned %d studies in %s", len(studies), MANIFEST.relative_to(REPO_ROOT))
    return 0


def reproduce(strict: bool) -> int:
    if not MANIFEST.exists():
        log.error("No manifest at %s; run with --refresh first.", MANIFEST)
        return 2
    manifest = json.loads(MANIFEST.read_text())
    pinned: dict[str, str] = manifest["studies"]
    ids = sorted(pinned)
    paths: list[Path] = []
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for old in RAW_DIR.glob("*.json"):
        old.unlink()
    for i in range(0, len(ids), PAGE_SIZE):
        chunk = ids[i:i + PAGE_SIZE]
        content = get({"filter.ids": ",".join(chunk), "format": "json", "pageSize": PAGE_SIZE})
        path = RAW_DIR / f"pinned_page{i // PAGE_SIZE + 1:02d}.json"
        path.write_bytes(content)
        paths.append(path)
    studies = {nct_id(s): s for s in load_studies(paths)}

    missing = sorted(set(ids) - set(studies))
    changed = sorted(n for n in ids if n in studies and study_digest(studies[n]) != pinned[n])
    unchanged = len(ids) - len(missing) - len(changed)
    report = {"checked_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "pinned": len(ids), "verified_unchanged": unchanged,
              "changed_upstream": changed, "missing_upstream": missing}
    (RAW_DIR / "verification.json").write_text(json.dumps(report, indent=2))
    log.info("SHA-256 verified %d/%d pinned records unchanged; %d updated upstream; %d missing",
             unchanged, len(ids), len(changed), len(missing))
    if changed:
        log.warning("Updated since pinning (results may differ slightly): %s", ", ".join(changed[:20]))
    if strict and (changed or missing):
        log.error("--strict: upstream records differ from the pinned manifest.")
        return 3
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--refresh", action="store_true", help="re-run the search and re-pin the trial set")
    p.add_argument("--pages", type=int, default=DEFAULT_PAGES, help="search pages of 200 (with --refresh)")
    p.add_argument("--strict", action="store_true", help="fail if any pinned record changed upstream")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for name in ("urllib3",):
        logging.getLogger(name).setLevel(logging.WARNING)
    return refresh(args.pages) if args.refresh else reproduce(args.strict)


if __name__ == "__main__":
    sys.exit(main())
