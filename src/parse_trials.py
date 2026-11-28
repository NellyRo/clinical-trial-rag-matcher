"""Parse ClinicalTrials.gov API v2 study records into a tabular eligibility schema.

For each study this extracts identifiers, status, phase, conditions/keywords,
the brief summary and the structured eligibility fields (sex, minimum/maximum
age, healthy volunteers), and splits the free-text ``eligibilityCriteria`` into
separate **inclusion** and **exclusion** criterion lists.

Splitting rules
---------------
* A *section header* is a short line mentioning "inclusion" or "exclusion"
  (e.g. ``Inclusion Criteria:``, ``Key Exclusion Criteria:``,
  ``Exclusion criteria for blood draw:``). Every following line belongs to that
  section until the next header.
* Each bullet (``*``, ``-``, ``•``, ``1.``, ``a)``) or plain line is one criterion.
  Markdown escapes used by ClinicalTrials.gov (``\\>``, ``\\~``) are removed.
* Text before any header is kept as ``preamble`` (never treated as a criterion).

Outputs:
    data/processed/trials_parsed.parquet   one row per trial
    data/processed/criteria.parquet        one row per criterion (nct_id, section, text)
    reports/parse_summary.json

Usage:
    python src/parse_trials.py
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
REPORTS_DIR = REPO_ROOT / "reports"

HEADER = re.compile(r"^[\W\d_]*(?:[A-Za-z/()#\- ]{0,40}?\b)?(inclusion|exclusion)s?\b[^\n]{0,80}$", re.I)
BULLET = re.compile(r"^\s*(?:[*\-•·▪o]|\d{1,2}[.)]|[a-zA-Z][.)]|\(\w{1,3}\))\s+")
AGE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(year|month|week|day|hour|minute)s?\s*$", re.I)
UNIT_TO_YEARS = {"year": 1.0, "month": 1 / 12, "week": 1 / 52.18, "day": 1 / 365.25,
                 "hour": 1 / 8766, "minute": 1 / 525960}

log = logging.getLogger("parse_trials")


def unescape(text: str) -> str:
    return re.sub(r"\\([<>~=*_\-\[\]()#+.!|])", r"\1", text)


def parse_age(value: str | None) -> float | None:
    """'50 Years' -> 50.0, '6 Months' -> 0.5, None/'N/A' -> None."""
    if not value:
        return None
    m = AGE.match(value)
    if not m:
        return None
    return round(float(m.group(1)) * UNIT_TO_YEARS[m.group(2).lower()], 3)


INLINE_HEADER = re.compile(
    r"^\s*(?:key |main |major )?(inclusion|exclusion)\s+criteria(?:\s+(?:were|are|included|include|is))?\s*:",
    re.I)
MID_LINE_HEADER = re.compile(
    r"(?<!\bkey)(?<!\bmain)(?<!\bmajor)\s+(?=(?:key |main |major )?(?:inclusion|exclusion)\s+criteria\s*:)", re.I)


def is_header(line: str) -> str | None:
    """Return 'inclusion'/'exclusion' if the line is a section header."""
    s = BULLET.sub("", line).strip()  # '* INCLUSION CRITERIA' is still a header
    m = INLINE_HEADER.match(s)
    if m:  # 'Inclusion Criteria: <criterion text on the same line>'
        return m.group(1).lower()
    if not s or len(s) > 90:
        return None
    m = HEADER.match(s)
    if not m:
        return None
    # A header names the section; a sentence that merely mentions the word is not one.
    if not (re.search(r"criteri", s, re.I) or s.endswith(":") or len(s.split()) <= 3):
        return None
    return m.group(1).lower()


def split_criteria(text: str | None) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {"preamble": [], "inclusion": [], "exclusion": []}
    if not text:
        return out
    section = "preamble"
    lines = []
    for line in unescape(text).splitlines():
        # 'HbA1c 7-10% Exclusion Criteria: - Females ...' -> split sections written on one line
        lines += MID_LINE_HEADER.split(line)
    for raw in lines:
        if not raw.strip():
            continue
        kind = is_header(raw)
        if kind:
            section = kind
            # "Inclusion Criteria: adults with T2D" -> keep the trailing text as a criterion
            stripped = BULLET.sub("", raw)
            tail = stripped.split(":", 1)[1].strip() if ":" in stripped else ""
            tail = BULLET.sub("", tail).strip()
            if len(tail) >= 3:
                out[section].append(tail)
            continue
        item = BULLET.sub("", raw).strip()
        if len(item) >= 3:
            out[section].append(item)
    # Unlabelled bullets followed by an explicit exclusion section are the inclusion list.
    if out["preamble"] and out["exclusion"] and not out["inclusion"]:
        out["inclusion"], out["preamble"] = out["preamble"], []
    return out


def parse_study(study: dict) -> dict:
    ps = study["protocolSection"]
    ident, status = ps["identificationModule"], ps.get("statusModule", {})
    elig = ps.get("eligibilityModule", {})
    cond = ps.get("conditionsModule", {})
    design = ps.get("designModule", {})
    crit = split_criteria(elig.get("eligibilityCriteria"))
    return {
        "nct_id": ident["nctId"],
        "title": ident.get("briefTitle", ""),
        "official_title": ident.get("officialTitle", ""),
        "overall_status": status.get("overallStatus"),
        "study_type": design.get("studyType"),
        "phases": ",".join(design.get("phases", []) or []),
        "conditions": cond.get("conditions", []) or [],
        "keywords": cond.get("keywords", []) or [],
        "brief_summary": ps.get("descriptionModule", {}).get("briefSummary", ""),
        "sex": (elig.get("sex") or "ALL").upper(),
        "min_age_years": parse_age(elig.get("minimumAge")),
        "max_age_years": parse_age(elig.get("maximumAge")),
        "healthy_volunteers": bool(elig.get("healthyVolunteers", False)),
        "inclusion": crit["inclusion"],
        "exclusion": crit["exclusion"],
        "preamble": crit["preamble"],
        "n_inclusion": len(crit["inclusion"]),
        "n_exclusion": len(crit["exclusion"]),
        "eligibility_text": elig.get("eligibilityCriteria", "") or "",
    }


def load_raw(raw_dir: Path = RAW_DIR) -> list[dict]:
    studies: dict[str, dict] = {}
    for path in sorted(raw_dir.glob("*page*.json")):
        for s in json.loads(path.read_bytes())["studies"]:
            studies[s["protocolSection"]["identificationModule"]["nctId"]] = s
    if not studies:
        raise FileNotFoundError(f"No study pages in {raw_dir}; run src/download_data.py first")
    return [studies[k] for k in sorted(studies)]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Parse ClinicalTrials.gov v2 eligibility criteria")
    p.add_argument("--raw", type=Path, default=RAW_DIR)
    p.add_argument("--out", type=Path, default=PROCESSED_DIR)
    p.add_argument("--reports", type=Path, default=REPORTS_DIR)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    trials = pd.DataFrame([parse_study(s) for s in load_raw(args.raw)])
    criteria = pd.DataFrame([
        {"nct_id": r.nct_id, "section": sec, "idx": i, "text": t}
        for r in trials.itertuples() for sec in ("inclusion", "exclusion")
        for i, t in enumerate(getattr(r, sec))
    ])
    args.out.mkdir(parents=True, exist_ok=True)
    trials.to_parquet(args.out / "trials_parsed.parquet", index=False)
    criteria.to_parquet(args.out / "criteria.parquet", index=False)

    summary = {
        "trials": int(len(trials)),
        "trials_with_inclusion_and_exclusion": int(((trials.n_inclusion > 0) & (trials.n_exclusion > 0)).sum()),
        "trials_without_any_criteria": int(((trials.n_inclusion == 0) & (trials.n_exclusion == 0)).sum()),
        "criteria_total": int(len(criteria)),
        "inclusion_criteria": int((criteria.section == "inclusion").sum()),
        "exclusion_criteria": int((criteria.section == "exclusion").sum()),
        "median_inclusion_per_trial": float(trials.n_inclusion.median()),
        "median_exclusion_per_trial": float(trials.n_exclusion.median()),
        "sex": trials.sex.value_counts().to_dict(),
        "with_min_age": int(trials.min_age_years.notna().sum()),
        "with_max_age": int(trials.max_age_years.notna().sum()),
        "overall_status": trials.overall_status.value_counts().to_dict(),
    }
    args.reports.mkdir(parents=True, exist_ok=True)
    (args.reports / "parse_summary.json").write_text(json.dumps(summary, indent=2))
    log.info("Parsed %s", json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
