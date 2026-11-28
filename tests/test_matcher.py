"""Tests for eligibility parsing, rule guardrails and end-to-end trial matching.

Unit tests use hand-written criteria text and synthetic trials. Integration tests
use the pinned ClinicalTrials.gov data and are skipped only if the pipeline has
not been run yet.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from parse_trials import parse_age, parse_study, split_criteria  # noqa: E402

PARSED = ROOT / "data" / "processed" / "trials_parsed.parquet"
needs_data = pytest.mark.skipif(not PARSED.exists(), reason="run src/parse_trials.py first")

CRITERIA_TEXT = """Inclusion Criteria:

* Adults aged 18-75 years with type 2 diabetes
* HbA1c 7.0-10.5%
* Stable metformin dose for at least 3 months

Exclusion Criteria:

* Type 1 diabetes
* eGFR \\< 30 mL/min/1.73m2
* Pregnant or breastfeeding women
"""


# --------------------------------------------------------------------------- #
# 1. Inclusion / exclusion parsing and age / sex constraints
# --------------------------------------------------------------------------- #
def test_split_criteria_separates_sections():
    out = split_criteria(CRITERIA_TEXT)
    assert out["inclusion"] == ["Adults aged 18-75 years with type 2 diabetes", "HbA1c 7.0-10.5%",
                                "Stable metformin dose for at least 3 months"]
    assert out["exclusion"] == ["Type 1 diabetes", "eGFR < 30 mL/min/1.73m2", "Pregnant or breastfeeding women"]
    assert not any("criteria" in c.lower() for c in out["inclusion"] + out["exclusion"])


@pytest.mark.parametrize("text,inc,exc", [
    ("* INCLUSION CRITERIA\n* adult\n* EXCLUSION CRITERIA\n* pregnancy", ["adult"], ["pregnancy"]),
    ("Inclusion Criteria: adults with heart failure\nExclusion Criteria: dialysis", ["adults with heart failure"], ["dialysis"]),
    ("Key Inclusion Criteria:\n1. LVEF <= 40%\nKey Exclusion Criteria:\n1. LVAD", ["LVEF <= 40%"], ["LVAD"]),
    ("* Age > 65\n* T2D diagnosis\n\nExclusion Criteria:\n\n* Dementia", ["Age > 65", "T2D diagnosis"], ["Dementia"]),
    ("Inclusion criteria: - HbA1c 7-10% Exclusion Criteria: - Females who are pregnant",
     ["HbA1c 7-10%"], ["Females who are pregnant"]),
])
def test_split_criteria_header_variants(text, inc, exc):
    out = split_criteria(text)
    assert out["inclusion"] == inc
    assert out["exclusion"] == exc


def test_criterion_mentioning_inclusion_is_not_a_header():
    out = split_criteria("Exclusion Criteria:\n* Inclusion in other studies\n* Prior MI")
    assert out["exclusion"] == ["Inclusion in other studies", "Prior MI"]


@pytest.mark.parametrize("value,years", [("50 Years", 50.0), ("6 Months", 0.5), ("18 years", 18.0),
                                         (None, None), ("N/A", None)])
def test_parse_age(value, years):
    assert parse_age(value) == years


def test_parse_study_structured_fields():
    study = {"protocolSection": {
        "identificationModule": {"nctId": "NCT00000001", "briefTitle": "Test"},
        "statusModule": {"overallStatus": "RECRUITING"},
        "conditionsModule": {"conditions": ["Type 2 Diabetes"]},
        "eligibilityModule": {"eligibilityCriteria": CRITERIA_TEXT, "sex": "FEMALE",
                              "minimumAge": "18 Years", "maximumAge": "75 Years"}}}
    row = parse_study(study)
    assert (row["sex"], row["min_age_years"], row["max_age_years"]) == ("FEMALE", 18.0, 75.0)
    assert row["n_inclusion"] == 3 and row["n_exclusion"] == 3


def test_age_and_sex_constraints_enforced():
    from matcher import Patient, check_eligibility
    trial = {"min_age_years": 18.0, "max_age_years": 75.0, "sex": "FEMALE", "inclusion": [], "exclusion": []}
    ok = Patient("a", 50, "FEMALE", "x")
    assert check_eligibility(ok, trial) == []
    rules = lambda p: {v["rule"] for v in check_eligibility(p, trial)}  # noqa: E731
    assert rules(Patient("b", 17, "FEMALE", "x")) == {"age"}
    assert rules(Patient("c", 80, "FEMALE", "x")) == {"age"}
    assert rules(Patient("d", 50, "MALE", "x")) == {"sex"}


@needs_data
def test_real_trials_parsed_cleanly():
    t = pd.read_parquet(PARSED)
    assert len(t) >= 200
    both = ((t.n_inclusion > 0) & (t.n_exclusion > 0)).mean()
    assert both >= 0.95, both
    crit = [c for col in ("inclusion", "exclusion") for lst in t[col] for c in lst]
    assert all(len(c.strip()) >= 3 for c in crit)
    assert not any(c.lower().rstrip(":").strip() in ("inclusion criteria", "exclusion criteria") for c in crit)
    assert set(t.sex) <= {"ALL", "MALE", "FEMALE"}
    has_both = t.min_age_years.notna() & t.max_age_years.notna()
    assert (t.loc[has_both, "min_age_years"] <= t.loc[has_both, "max_age_years"]).all()


# --------------------------------------------------------------------------- #
# 2. Exclusion conflicts are filtered even when similarity is high
# --------------------------------------------------------------------------- #
def test_exclusion_rules_ground_their_decision():
    from matcher import Patient, check_eligibility
    patient = Patient("p", 60, "FEMALE", "x", conditions=["type 2 diabetes"],
                      medications=["empagliflozin 10 mg", "metformin"], labs={"hba1c": 9.4, "egfr": 25})
    trial = {"min_age_years": 18, "max_age_years": None, "sex": "ALL",
             "inclusion": ["HbA1c 7.0-10.5%"],
             "exclusion": ["Current treatment with SGLT2 inhibitors", "eGFR < 30 mL/min",
                           "Any glucose-lowering drug other than metformin is allowed"]}
    v = check_eligibility(patient, trial)
    assert {x["rule"] for x in v} == {"exclusion_term", "exclusion_threshold"}
    assert {x["criterion"] for x in v} == {"Current treatment with SGLT2 inhibitors", "eGFR < 30 mL/min"}


def test_negated_mentions_do_not_trigger():
    from matcher import Patient, check_eligibility
    patient = Patient("p", 60, "MALE", "x", conditions=["heart failure"], medications=["metformin"])
    trial = {"sex": "ALL", "inclusion": [],
             "exclusion": ["Patients without heart failure", "Any diabetes drug other than metformin"]}
    assert check_eligibility(patient, trial) == []


@pytest.fixture(scope="module")
def synthetic_index(tmp_path_factory):
    from matcher import TrialIndex
    trials = pd.DataFrame([
        {"nct_id": "NCT_A", "title": "Insulin glargine titration in type 2 diabetes",
         "conditions": ["Type 2 Diabetes"], "keywords": ["insulin"], "brief_summary": "Basal insulin titration.",
         "sex": "ALL", "min_age_years": 18.0, "max_age_years": None,
         "inclusion": ["Type 2 diabetes treated with basal insulin glargine"],
         "exclusion": ["Pregnant or breastfeeding women"]},
        {"nct_id": "NCT_B", "title": "Heart failure telemonitoring",
         "conditions": ["Heart Failure"], "keywords": [], "brief_summary": "Remote monitoring of HF.",
         "sex": "ALL", "min_age_years": 18.0, "max_age_years": None,
         "inclusion": ["Chronic heart failure NYHA II-III"], "exclusion": ["Dialysis"]},
        {"nct_id": "NCT_C", "title": "Lifestyle programme for type 2 diabetes",
         "conditions": ["Type 2 Diabetes"], "keywords": [], "brief_summary": "Diet and exercise coaching.",
         "sex": "ALL", "min_age_years": 18.0, "max_age_years": None,
         "inclusion": ["Adults with type 2 diabetes"], "exclusion": ["Severe hypoglycemia"]},
    ])
    return TrialIndex(trials, "minilm", cache_dir=tmp_path_factory.mktemp("emb"))


def test_high_similarity_trial_with_exclusion_conflict_is_filtered(synthetic_index):
    from matcher import Patient
    pregnant = Patient("p", 31, "FEMALE",
                       "31-year-old pregnant woman with type 2 diabetes on basal insulin glargine titration",
                       conditions=["type 2 diabetes", "pregnancy"], medications=["insulin glargine"])
    dense = synthetic_index.match(pregnant, k=3, mode="dense")
    assert dense[0]["nct_id"] == "NCT_A"  # semantically the closest trial
    hybrid = synthetic_index.match(pregnant, k=3, mode="hybrid")
    assert "NCT_A" not in [r["nct_id"] for r in hybrid]
    _, decisions = synthetic_index.rank(pregnant, "hybrid")
    viol = decisions[synthetic_index.trial_pos["NCT_A"]]
    assert viol and viol[0]["criterion"] == "Pregnant or breastfeeding women"


@needs_data
def test_real_benchmark_conflict_is_removed_by_guardrails():
    """C05: liraglutide user vs. a metabolic-syndrome trial excluding liraglutide injections."""
    from matcher import TrialIndex, load_benchmark, load_trials
    pair = next(p for p in load_benchmark() if p["pair_id"] == "C05")
    index = TrialIndex(load_trials(), "minilm")
    dense_order, _ = index.rank(pair["patient_obj"], "dense")
    assert index.trials.iloc[dense_order[0]]["nct_id"] == pair["nct_id"]  # dense ranks it first
    hybrid_order, decisions = index.rank(pair["patient_obj"], "hybrid")
    assert index.trial_pos[pair["nct_id"]] not in hybrid_order
    assert "liraglutide" in decisions[index.trial_pos[pair["nct_id"]]][0]["criterion"].lower()


# --------------------------------------------------------------------------- #
# 3. End-to-end query: ranked, grounded, valid scores
# --------------------------------------------------------------------------- #
@needs_data
@pytest.mark.parametrize("pair_id", ["E03", "E13"])
def test_end_to_end_query_returns_grounded_ranked_trials(pair_id):
    from matcher import TrialIndex, load_benchmark, load_trials
    trials = load_trials()
    pair = next(p for p in load_benchmark() if p["pair_id"] == pair_id)
    index = TrialIndex(trials, "minilm")
    results = index.match(pair["patient_obj"], k=5, mode="hybrid")

    assert 1 <= len(results) <= 5
    scores = [r["score"] for r in results]
    assert all(np.isfinite(s) and -1.0 <= s <= 1.0 for s in scores)
    assert scores == sorted(scores, reverse=True)
    assert len({r["nct_id"] for r in results}) == len(results)
    by_id = trials.set_index("nct_id")
    for r in results:
        assert r["violations"] == []  # hybrid never returns a rule-violating trial
        assert r["inclusion_snippets"], r["nct_id"]
        for snip in r["inclusion_snippets"]:
            assert -1.0 <= snip["similarity"] <= 1.0
            # grounded: every snippet is verbatim criterion text of that trial
            assert any(c.startswith(snip["text"]) for c in by_id.loc[r["nct_id"], "inclusion"])
    assert results[0]["nct_id"] == pair["nct_id"]
