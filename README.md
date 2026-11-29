# Clinical Trial Matching with Retrieval + Eligibility Guardrails

## At a glance

| | |
|---|---|
| **Question** | Can rule-based eligibility checks stop semantic search from recommending clinical trials a patient is excluded from? |
| **Data** | 400 type 2 diabetes and heart-failure trials from the ClinicalTrials.gov API v2; 30 hand-annotated patient-trial pairs. |
| **Methods** | Sentence embeddings (MiniLM, S-PubMedBert) with FAISS retrieval, eligibility guardrails (age, sex, exclusion terms with negation, lab thresholds), grounded criterion snippets. |
| **Key result** | Guardrails cut excluded trials appearing in the top 5 from **30–40% to 10%** and raised Exclusion-Conflict Precision from 0.67 to **0.83–0.86**, at the cost of 6 false rejections of eligible patients. |
| **Engineering** | 21 tests (criteria parsing, exclusion filtering, grounded results), Docker. |

![Dense vs hybrid retrieval](reports/retrieval_comparison.png)

A reproducible, CPU-only pipeline that matches patient profiles to **real ClinicalTrials.gov eligibility criteria**. It does this in four steps:

1. **downloads** 400 type 2 diabetes and heart-failure trials from the official ClinicalTrials.gov REST API v2, pinned and SHA-256 verified;
2. **parses** each trial's free-text eligibility into separate inclusion and exclusion criteria, plus structured age and sex limits;
3. **retrieves** candidate trials with local sentence-embedding models and a FAISS index (the retrieval step of a RAG system);
4. applies **deterministic eligibility guardrails** (age, sex, exclusion terms with negation handling, lab thresholds) and evaluates everything on **30 hand-annotated patient–trial pairs**.

Every number and the chart below come from a real end-to-end run, reproduced in a clean Docker build.

> Patient vignettes are **synthetic**. Trial data are public ClinicalTrials.gov records. This is a research prototype, not a clinical decision tool.

---

## 1. Why pure vector similarity fails on exclusion criteria

Embedding models measure *topical* similarity, and an exclusion criterion is topically about the very thing it excludes. A patient note saying *"uses daily liraglutide injections"* is semantically close to a trial whose exclusion criterion reads *"Injection of insulin or liraglutide"*. So a naive retriever ranks that trial **higher** because of the clause that rules the patient out.

This is visible in the real run. With all criteria embedded, MiniLM ranks the excluded trial **#1** for the liraglutide patient (pair C05). Across the 10 conflict pairs, **40%** of the excluded trials land in the top 5.

Removing exclusion text from the index ("inclusion-only" retrieval) doesn't fix it (leakage 50% / 30%). The patient still fits the trial's topic; the model simply can't see the disqualifying fact. Eligibility is a logical question (is X present and not negated? is HbA1c above 8.5%?), so it needs explicit rules on top of retrieval.

## 2. Architecture

```
ClinicalTrials.gov API v2 ──► download_data.py ──► data/raw/*.json (400 studies, SHA-256 pinned)
                                                        │
                                                        ▼
                                                  parse_trials.py
              ┌─────────────────────────────────────────┴───────────────────────────┐
              │ trials_parsed.parquet: nct_id, title, conditions, sex, min/max age,  │
              │   inclusion[], exclusion[]          criteria.parquet: 1 row/criterion│
              └─────────────────────────────────────────┬───────────────────────────┘
                                                        ▼
                                matcher.py  (TrialIndex)
   chunks: header (title+conditions+summary) │ 1 per inclusion criterion │ 1 per exclusion criterion
   embed: all-MiniLM-L6-v2 / S-PubMedBert-MS-MARCO ──► FAISS IndexFlatIP (cosine)
                                                        │
   patient narrative ──► embed ──► chunk similarities ──► trial score = mean of top-3 chunks
                                                        │
             ┌──────────────────────────┬───────────────┴───────────────┐
             ▼                          ▼                               ▼
     dense (all chunks)      dense (header + inclusion)      hybrid = inclusion-only top-50
                                                              ─► check_eligibility() guardrails
                                                              ─► top-5 + grounded snippets
```

**Guardrails (`check_eligibility`)** use the patient's structured profile (age, sex, conditions, medications, labs):

| Rule | Example criterion | Triggers when |
|---|---|---|
| Age / sex | `minimumAge 50 Years`, `sex MALE` | patient outside the bounds |
| Exclusion term | "Injection of insulin or liraglutide" | a patient condition or drug (with synonyms and drug classes, e.g. empagliflozin → SGLT2 inhibitor) is mentioned **and not negated** ("other than metformin", "without heart failure") |
| Inclusion negation | "No history of stroke" | the patient has the condition the inclusion criterion rules out |
| Lab thresholds | "HbA1c 7.0–10.5%", "eGFR < 30", "LVEF ≤ 40%", "BMI > 45" | inclusion range not met, or exclusion threshold met |

Every rejection records the exact criterion text that triggered it, and every returned trial carries the two inclusion criteria most similar to the patient. Each result is therefore **grounded** in trial text, not generated.

## 3. Data

**Trials** (`reports/parse_summary.json`):

| Item | Count |
|---|---:|
| Studies from `query.cond = Type 2 Diabetes OR Heart Failure` (2 pages × 200) | 400 |
| With both inclusion and exclusion criteria parsed | 390 |
| Without any criteria text ("No eligibility criteria", single sentence) | 5 |
| Inclusion / exclusion criteria | 2,054 / 3,276 |
| Sex restriction: ALL / MALE / FEMALE | 377 / 15 / 8 |
| Minimum age stated / maximum age stated | 381 / 199 |
| Chunks indexed | 5,730 |

**Reproducibility.** Records on ClinicalTrials.gov change daily, and search results are ordered by relevance, so a fresh search returns a different set. `download_data.py --refresh` ran the search once and wrote `reports/trial_manifest.json` (tracked): the 400 NCT IDs and a SHA-256 for each study record. The default `download_data.py` fetches **exactly those 400 IDs** and verifies every record's checksum. Records that sponsors have updated since then are listed in `data/raw/verification.json`, and `--strict` turns any change into an error. At pinning, **400/400 records verified unchanged**.

**The parser** handles all the header formats found in this set: `Inclusion Criteria:`, `Key Exclusion Criteria:`, bulleted headers (`* INCLUSION CRITERIA`), inline headers (`Inclusion criteria were: …`), both sections on a single line, and unlabelled bullet lists followed by an exclusion section. It also strips ClinicalTrials.gov's markdown escapes (`\>`, `\~`).

## 4. Benchmark

[`benchmark/benchmark_pairs.json`](benchmark/benchmark_pairs.json) holds 30 hand-annotated pairs:
* **Trial selection:** trials were drawn at random (`random_state=2026`) from those with 2–10 inclusion and 3–16 exclusion criteria and a stated minimum age.
* **Eligible (20):** a synthetic patient vignette written to satisfy every inclusion criterion and no exclusion criterion of the target trial.
* **Conflict (10):** a vignette that fits the trial's topic but violates one explicit criterion:
  * insulin use ×2, a pacemaker (MR-unsafe implant), liraglutide, atrial fibrillation and pregnancy;
  * the trial's male-only sex limit;
  * HbA1c above 8.5%;
  * two "any diabetes medication" criteria that name no specific drug.

Each pair has a rationale quoting the criterion text. The rule engine was written before the benchmark, and **neither was changed after seeing the evaluation results**.

**Metrics**

| Metric | Definition |
|---|---|
| Recall@5 | Share of the 20 eligible pairs whose annotated trial ranks in the top 5 of all 400 trials |
| MRR | Mean reciprocal rank of the annotated trial (0 if the trial was filtered out) |
| **Exclusion-Conflict Precision** | Among annotated pairs a configuration places in its top 5, the share that are truly eligible |
| Conflict leakage@5 | Share of the 10 conflict pairs whose ineligible trial still appears in the top 5 (lower is better) |
| Guardrail flag precision / recall | Over all 30 pairs: rule-flagged ineligible vs annotated label (hybrid only) |

## 5. Results (real run; source: [`reports/rag_metrics.json`](reports/rag_metrics.json))

| Model | Configuration | Recall@5 | MRR | Exclusion-Conflict Precision | Conflict leakage@5 |
|---|---|---:|---:|---:|---:|
| all-MiniLM-L6-v2 | Dense (all criteria) | 0.40 | 0.322 | 0.67 (8/12) | 0.40 |
| | Dense (inclusion-only) | 0.40 | 0.305 | 0.62 (8/13) | 0.50 |
| | **Hybrid: dense + guardrails** | 0.25 | 0.252 | **0.83 (5/6)** | **0.10** |
| S-PubMedBert-MS-MARCO | Dense (all criteria) | 0.30 | 0.258 | 0.67 (6/9) | 0.30 |
| | Dense (inclusion-only) | 0.25 | 0.254 | 0.62 (5/8) | 0.30 |
| | **Hybrid: dense + guardrails** | 0.30 | 0.264 | **0.86 (6/7)** | **0.10** |

**Guardrail decisions** (30 pairs, the same for both models): flag precision **0.57** (8/14), flag recall **0.80** (8/10), with **6 false rejections** of eligible patients.

![Dense vs hybrid retrieval](reports/retrieval_comparison.png)

### Interpretation

* **The guardrails cut conflict leakage from 30–40% to 10%** and raise Exclusion-Conflict Precision from 0.67 to 0.83–0.86. Every rejection is traceable to a criterion string, for example `"Entry HbA1c >8.5%" → hba1c=9.4 meets exclusion 'gt 8.5'`.
* **The price is recall.** For MiniLM, Recall@5 drops from 0.40 to 0.25, because 6 eligible patients are wrongly rejected. Each false rejection shows a known weakness of keyword rules:

  | Pair | Criterion | Failure mode |
  |---|---|---|
  | E17 | "Beta-blocker / ivabradine / amiodarone therapy **is not** an exclusion criterion" | negation *after* the term |
  | E06 | "…ACS STEMI/NSTEMI **rather than** heart failure exacerbation" | negation cue not in the list |
  | E19 | "History of type 2 diabetes **for less than 1 year**" | temporal qualifier ignored |
  | E12 | "Heart failure **secondary to sepsis**"; alternative AMI pathway with LVEF ≤ 40% | qualifier ignored; OR-logic inclusion treated as AND |
  | E01, E08 | "Use of automated **insulin** delivery systems"; "short-term bolus **insulin** … is allowed" | drug class too broad, permission read as prohibition |

* **Two conflicts can't be expressed as term rules:** C07 "Currently taking *any medications used for the treatment of diabetes*" and C08 "*treatment with any anti-diabetic therapy*" name no drug. C08's trial still ranks #1 in every configuration. Catching these needs a medication-to-indication ontology or a language model that reads the criterion.
* **Retrieval itself is the main bottleneck.** Even the best dense configuration finds the single annotated trial in the top 5 for only 40% of eligible patients. The 400 trials include many near-identical type 2 diabetes drug studies, and a vignette written for one usually fits several others, which this single-gold-trial benchmark counts as misses. For 3 eligible patients per model (E02, E05, E07 with MiniLM; E02, E07, E18 with PubMedBERT), the trial never reaches the top-50 candidate pool, so no rule could recover it.
* **The domain-specific model isn't better here.** S-PubMedBert-MS-MARCO doesn't beat general MiniLM on dense retrieval (Recall@5 0.30 vs 0.40), although its hybrid recall holds up better (0.30).
* **Treat the numbers as directional.** With 30 pairs, a single pair moves a metric by 0.05–0.10, and Exclusion-Conflict Precision rests on only 6–13 top-5 pairs.

## 6. Repository layout

```
.
├── Dockerfile                  # download → parse → match/evaluate → pytest (CPU only)
├── requirements.txt            # pinned versions (CPU PyTorch)
├── README.md
├── benchmark/
│   └── benchmark_pairs.json    # 30 annotated patient-trial pairs with rationales
├── src/
│   ├── download_data.py        # ClinicalTrials.gov API v2: pin (--refresh) or reproduce + SHA-256 verify
│   ├── parse_trials.py         # inclusion/exclusion splitting, age/sex parsing → parquet
│   └── matcher.py              # embeddings + FAISS, guardrails, evaluation, chart, match() API
├── tests/
│   └── test_matcher.py         # 21 tests: parsing, age/sex, exclusion filtering, end-to-end grounding
├── reports/                    # tracked outputs of the real run
│   ├── rag_metrics.json        # all metrics + per-pair ranks for every model/configuration
│   ├── retrieval_comparison.png
│   ├── parse_summary.json
│   └── trial_manifest.json     # pinned NCT IDs + per-record SHA-256
└── data/                       # git-ignored; recreated by the scripts
    ├── raw/                    # API responses + verification.json
    ├── processed/              # trials_parsed.parquet, criteria.parquet, embeddings/
    └── hf_cache/               # downloaded embedding models
```

## 7. Running it

### Locally (Python 3.13, CPU)

```bash
python -m venv .venv && source .venv/bin/activate
```

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
```

```bash
pip install -r requirements.txt
```

```bash
python src/download_data.py
```

```bash
python src/parse_trials.py
```

```bash
python src/matcher.py
```

```bash
python -m pytest -v
```

The first `matcher.py` run embeds 5,730 chunks with both models, which takes about 2.5 minutes on 4 CPU cores. Embeddings are cached in `data/processed/embeddings/`. On macOS, install the default `torch==2.15.0` wheel instead of using the CPU index.

To see ranked matches with grounded snippets for one benchmark patient:

```bash
python src/matcher.py --demo-patient P13
```

### Docker

```bash
docker build -t clinical-trial-rag-matcher .
```

```bash
docker run --rm -v "$PWD/reports:/app/reports" clinical-trial-rag-matcher
```

The container fetches the pinned trials, verifies their checksums, parses them, runs retrieval and evaluation, then the tests. It exits non-zero on any failure. If Docker Hub rate-limits the base image, add `--build-arg BASE_IMAGE=mirror.gcr.io/library/python:3.13-slim`.

### Matching your own patient

```python
import sys; sys.path.insert(0, "src")
from matcher import Patient, TrialIndex, load_trials

index = TrialIndex(load_trials(), "minilm")
patient = Patient("demo", age=61, sex="MALE",
                  narrative="61-year-old man with type 2 diabetes on metformin, HbA1c 8.2%, eGFR 70",
                  conditions=["type 2 diabetes"], medications=["metformin"],
                  labs={"hba1c": 8.2, "egfr": 70})
for r in index.match(patient, k=5, mode="hybrid"):
    print(r["nct_id"], round(r["score"], 3), r["title"])
    for s in r["inclusion_snippets"]:
        print("   ✓", s["text"])
```

## 8. Tests

`pytest` runs 21 tests. All of them pass, both locally and in Docker.

1. **Parsing and age/sex constraints:**
   * exact inclusion/exclusion splitting on a reference text;
   * 5 header variants: bulleted, inline, "Key …", unlabelled inclusion list, and both sections on one line;
   * a criterion that mentions "inclusion" isn't mistaken for a header;
   * age-string parsing and structured-field extraction;
   * age below the minimum, above the maximum, or the wrong sex is rejected;
   * on the real data: ≥ 95% of trials have both sections, there are no header fragments, and age bounds are consistent.
2. **Exclusion conflicts beat semantic similarity:**
   * rule decisions cite the exact triggering criterion;
   * negated mentions don't fire;
   * on a synthetic index, the semantically closest trial (dense rank 1) is removed for a pregnant patient because of its pregnancy exclusion;
   * on the real index, the liraglutide patient's trial is dense rank 1 and is removed by the hybrid matcher.
3. **End-to-end:** for real benchmark patients, the hybrid query returns
   * at most 5 unique trials, ranked by descending score;
   * similarity scores that are finite and within [−1, 1];
   * no rule violations;
   * inclusion snippets that appear verbatim in the returned trial's criteria;
   * the annotated trial at rank 1.

## 9. Limitations

* The guardrails are keyword- and regex-based. They miss criteria that name no specific entity, ignore temporal and severity qualifiers, read OR-logic inclusion as AND, and only recognise negation cues *before* a term (see the false-rejection table above).
* The benchmark is small (30 pairs), was written by a single annotator, and has one gold trial per eligible patient. The vignettes and the rule engine were authored by the same developer. The rules were frozen before the evaluation, but independent annotation would be stronger.
* Patient profiles are structured by hand. Real use would need extraction from EHR data (for example FHIR `Condition`, `MedicationRequest` and `Observation` resources).
* The trial set includes completed and terminated studies, because the given query doesn't filter by recruitment status. Adding `filter.overallStatus=RECRUITING` would make it a recruitment tool.

## Data & model licences

* **ClinicalTrials.gov** data are provided by the U.S. National Library of Medicine; see the [ClinicalTrials.gov terms](https://clinicaltrials.gov/about-site/terms-conditions).
* **`sentence-transformers/all-MiniLM-L6-v2`** (revision `1110a243`): Apache-2.0.
* **`pritamdeka/S-PubMedBert-MS-MARCO`** (revision `96786c70`): **CC BY-NC 2.0, non-commercial use only**.

## License

The code in this repository is released under the [MIT License](LICENSE), Copyright (c) 2026 Nelly Eke Okoroafo. The MIT License covers the code only. The datasets and pretrained models it downloads remain under their own licences and terms of use, as listed above.
