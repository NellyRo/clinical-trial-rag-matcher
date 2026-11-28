"""Patient-to-trial matching: dense retrieval + deterministic eligibility guardrails.

Retrieval
---------
Every trial is split into chunks: a *header* chunk (title, conditions, keywords,
start of the brief summary) plus one chunk per inclusion criterion and one per
exclusion criterion. Chunks are embedded with a local sentence-embedding model
and stored in a FAISS inner-product index (cosine similarity on normalised
vectors). A trial's score is the mean of its 3 best-matching chunks.

Three configurations are compared:

* ``dense``          - naive RAG: all chunks, including exclusion criteria, count
                       as evidence. A patient who *has* an excluded condition is
                       pulled *towards* that trial.
* ``dense_sections`` - section-aware retrieval: only header and inclusion chunks
                       contribute to the score (no rules).
* ``hybrid``         - section-aware retrieval of a candidate pool (top 50), then
                       deterministic guardrails remove trials the patient is
                       ineligible for, keeping the semantic order of the rest.

Guardrails (``check_eligibility``)
-----------------------------------
1. Age within [minimumAge, maximumAge]; sex compatible with ``sex``.
2. Exclusion terms: a patient condition or medication (with synonyms and drug
   classes from ``CONCEPTS`` / ``DRUG_CLASSES``) is mentioned in an exclusion
   criterion, and the mention is not negated ("without", "other than",
   "except", "unless", ...).
3. Inclusion negations: an inclusion criterion requires the *absence* of a
   condition the patient has ("No history of stroke").
4. Numeric thresholds for HbA1c (%), eGFR (mL/min/1.73m2), LVEF (%) and BMI
   (kg/m2) in inclusion criteria (patient must satisfy) and exclusion criteria
   (patient must not satisfy).

Every rejection is grounded in the criterion text that triggered it.

Evaluation
----------
``benchmark/benchmark_pairs.json`` holds 30 hand-annotated patient-trial pairs:
20 *eligible* (the vignette meets the trial's criteria) and 10 *conflict*
(the vignette fits the trial's topic but violates an explicit exclusion
criterion, age or sex bound). Metrics:

* Recall@5 and MRR of the annotated trial for the 20 eligible pairs (rank in the
  full ranking of 400 trials; a filtered-out trial has reciprocal rank 0).
* Exclusion-Conflict Precision: among annotated pairs that a configuration places
  in its top 5, the share that are truly eligible.
* Conflict leakage@5: share of the 10 conflict pairs whose ineligible trial still
  appears in the top 5.
* Guardrail flag precision / recall over all 30 pairs (hybrid only).

Usage:
    python src/matcher.py                     # build indexes, evaluate, write reports
    python src/matcher.py --demo-patient P01  # print ranked matches for one vignette
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
REPORTS_DIR = REPO_ROOT / "reports"
BENCHMARK = REPO_ROOT / "benchmark" / "benchmark_pairs.json"
os.environ.setdefault("HF_HOME", str(REPO_ROOT / "data" / "hf_cache"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import faiss  # noqa: E402
import torch  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

MODELS = {
    "minilm": {"name": "sentence-transformers/all-MiniLM-L6-v2",
               "revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
               "label": "all-MiniLM-L6-v2"},
    "pubmedbert": {"name": "pritamdeka/S-PubMedBert-MS-MARCO",
                   "revision": "96786c7024f95c5aac7f2b9a18086c7b97b23036",
                   "label": "S-PubMedBert-MS-MARCO"},
}
CONFIGS = {"dense": "Dense (all criteria)",
           "dense_sections": "Dense (inclusion-only)",
           "hybrid": "Hybrid: dense + rule guardrails"}
TOP_CHUNKS = 3
CANDIDATE_POOL = 50
K = 5
SUMMARY_CHARS = 400
CHUNK_CHARS = 500

# Clinical concepts: key -> surface forms (lower case; matched on word boundaries).
CONCEPTS: dict[str, list[str]] = {
    "type 1 diabetes": ["type 1 diabetes", "type i diabetes", "t1dm", "t1d", "juvenile diabetes"],
    "type 2 diabetes": ["type 2 diabetes", "type ii diabetes", "t2dm", "t2d", "non-insulin-dependent diabetes"],
    "heart failure": ["heart failure", "cardiac failure", "hfref", "hfpef", "hfmref", "chf"],
    "pregnancy": ["pregnant", "pregnancy", "breastfeeding", "breast-feeding", "lactating", "nursing"],
    "dialysis": ["dialysis", "hemodialysis", "haemodialysis", "peritoneal dialysis", "end-stage renal",
                 "end stage renal", "esrd", "end-stage kidney", "end stage kidney", "eskd"],
    "chronic kidney disease": ["chronic kidney disease", "ckd", "renal insufficiency", "renal impairment"],
    "cancer": ["malignancy", "malignant", "cancer", "carcinoma", "neoplasm", "lymphoma", "leukemia"],
    "myocardial infarction": ["myocardial infarction", "heart attack", "acute coronary syndrome", "acs",
                              "stemi", "nstemi"],
    "stroke": ["stroke", "cerebrovascular accident", "transient ischemic attack", "tia"],
    "atrial fibrillation": ["atrial fibrillation", "atrial flutter", "afib"],
    "liver disease": ["cirrhosis", "hepatic impairment", "liver disease", "liver failure", "hepatitis"],
    "pancreatitis": ["pancreatitis"],
    "heart transplant": ["heart transplant", "cardiac transplant", "lvad", "ventricular assist device"],
    "dementia": ["dementia", "cognitive impairment", "alzheimer"],
    "diabetic ketoacidosis": ["ketoacidosis", "dka"],
    "bariatric surgery": ["bariatric", "gastric bypass", "sleeve gastrectomy", "gastric banding"],
    "medullary thyroid carcinoma": ["medullary thyroid", "multiple endocrine neoplasia", "men2", "men 2"],
    "proliferative retinopathy": ["proliferative retinopathy", "proliferative diabetic retinopathy",
                                  "macular edema", "maculopathy"],
    "severe hypoglycemia": ["severe hypoglycemia", "severe hypoglycaemia", "hypoglycemia unawareness",
                            "hypoglycaemia unawareness"],
    "copd": ["copd", "chronic obstructive pulmonary"],
    "substance abuse": ["alcohol abuse", "drug abuse", "substance abuse", "alcoholism", "alcohol dependence"],
    "hiv": ["hiv", "human immunodeficiency virus"],
    "cardiac surgery": ["coronary artery bypass", "cabg", "cardiac surgery", "valve replacement"],
    "pacemaker": ["pacemaker", "implantable cardioverter", "icd", "crt-d", "cardiac resynchronization"],
    "uncontrolled hypertension": ["uncontrolled hypertension", "severe hypertension"],
    "foot ulcer": ["foot ulcer", "diabetic foot", "amputation"],
    "depression": ["depression", "depressive disorder"],
}
DRUG_CLASSES: dict[str, list[str]] = {
    "insulin": ["insulin", "glargine", "detemir", "degludec", "lispro", "aspart", "glulisine", "nph"],
    "metformin": ["metformin", "biguanide"],
    "sglt2 inhibitor": ["sglt2", "sglt-2", "sglt 2", "gliflozin", "empagliflozin", "dapagliflozin",
                        "canagliflozin", "ertugliflozin", "sotagliflozin"],
    "glp-1 receptor agonist": ["glp-1", "glp1", "glp 1", "semaglutide", "liraglutide", "dulaglutide",
                               "exenatide", "lixisenatide", "tirzepatide"],
    "dpp-4 inhibitor": ["dpp-4", "dpp4", "dpp 4", "gliptin", "sitagliptin", "linagliptin", "saxagliptin",
                        "alogliptin", "vildagliptin"],
    "sulfonylurea": ["sulfonylurea", "sulphonylurea", "glimepiride", "glipizide", "glyburide",
                     "glibenclamide", "gliclazide"],
    "thiazolidinedione": ["thiazolidinedione", "tzd", "pioglitazone", "rosiglitazone"],
    "arni": ["sacubitril", "arni", "entresto", "neprilysin"],
    "beta blocker": ["beta-blocker", "beta blocker", "metoprolol", "carvedilol", "bisoprolol", "nebivolol"],
    "mra": ["spironolactone", "eplerenone", "finerenone", "mineralocorticoid receptor antagonist"],
    "loop diuretic": ["loop diuretic", "furosemide", "torsemide", "bumetanide"],
    "anticoagulant": ["anticoagulant", "anticoagulation", "warfarin", "apixaban", "rivaroxaban",
                      "dabigatran", "edoxaban"],
    "corticosteroid": ["corticosteroid", "glucocorticoid", "prednisone", "prednisolone",
                       "systemic steroid"],
    "statin": ["statin", "atorvastatin", "rosuvastatin", "simvastatin", "pravastatin"],
}
NEGATION_CUES = re.compile(
    r"\b(?:no|not|without|other than|except|excluding|unless|absence of|free of|never|none|"
    r"apart from|besides|negative for)\b[^.;:]{0,60}$", re.I)
LABS = {
    "hba1c": r"(?:hba1c|hb\s?a1c|a1c|glycated ha?emoglobin|glycosylated ha?emoglobin|ha?emoglobin a1c)",
    "egfr": r"(?:egfr|e-gfr|estimated glomerular filtration rate|glomerular filtration rate|gfr)",
    "lvef": r"(?:lvef|left ventricular ejection fraction|ejection fraction|\bef\b)",
    "bmi": r"(?:bmi|body mass index)",
}
LAB_PLAUSIBLE = {"hba1c": (3, 20), "egfr": (5, 200), "lvef": (5, 90), "bmi": (12, 80)}
NUM = r"(\d+(?:\.\d+)?)"
OPS = [
    (rf"(?:between|from)\s*{NUM}\s*%?\s*(?:and|to|-|–)\s*{NUM}", "range"),
    (rf"{NUM}\s*%?\s*(?:-|–|to)\s*{NUM}", "range"),
    (rf"(?:≥|>=|=>|greater than or equal to|at least|of at least|≥ =|no less than|minimum of)\s*{NUM}", "ge"),
    (rf"(?:≤|<=|=<|less than or equal to|at most|up to|no more than|maximum of)\s*{NUM}", "le"),
    (rf"(?:>|greater than|more than|above|over|exceeding|higher than)\s*{NUM}", "gt"),
    (rf"(?:<|less than|below|under|lower than)\s*{NUM}", "lt"),
]

warnings.filterwarnings("ignore", category=FutureWarning)
log = logging.getLogger("matcher")

# Categorical slots 1-3 of the validated reference palette.
COLORS = ["#257de0", "#f47230", "#00b894"]
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


# --------------------------------------------------------------------------- #
# Patient profile
# --------------------------------------------------------------------------- #
@dataclass
class Patient:
    patient_id: str
    age: float
    sex: str                      # "MALE" | "FEMALE"
    narrative: str                # free-text vignette used as the retrieval query
    conditions: list[str] = field(default_factory=list)   # keys of CONCEPTS or free text
    medications: list[str] = field(default_factory=list)  # drug names
    labs: dict[str, float] = field(default_factory=dict)  # hba1c, egfr, lvef, bmi

    @classmethod
    def from_dict(cls, d: dict) -> "Patient":
        return cls(patient_id=d["patient_id"], age=float(d["age"]), sex=d["sex"].upper(),
                   narrative=d["narrative"], conditions=list(d.get("conditions", [])),
                   medications=list(d.get("medications", [])), labs=dict(d.get("labs", {})))

    def surface_terms(self) -> dict[str, list[str]]:
        """Fact label -> surface forms to look for in criteria text."""
        terms: dict[str, list[str]] = {}
        for c in self.conditions:
            terms[f"condition: {c}"] = CONCEPTS.get(c.lower(), [c.lower()])
        for m in self.medications:
            ml = m.lower()
            classes = [k for k, forms in DRUG_CLASSES.items() if any(_has(ml, f) for f in forms)]
            forms = {ml}
            for k in classes:
                forms.update(DRUG_CLASSES[k])
            terms[f"medication: {m}"] = sorted(forms)
        return terms


def _has(text: str, term: str) -> bool:
    return re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", text) is not None


def find_mention(text: str, forms: list[str]) -> tuple[str, bool] | None:
    """First mention of any form in text -> (form, negated)."""
    tl = text.lower()
    best = None
    for f in forms:
        for m in re.finditer(rf"(?<![a-z0-9]){re.escape(f)}(?![a-z0-9])", tl):
            if best is None or m.start() < best[1]:
                best = (f, m.start())
            break
    if best is None:
        return None
    form, start = best
    return form, NEGATION_CUES.search(tl[:start]) is not None


# --------------------------------------------------------------------------- #
# Numeric thresholds
# --------------------------------------------------------------------------- #
def numeric_constraints(text: str) -> list[tuple[str, str, float, float | None]]:
    """Extract (lab, op, a, b) constraints, e.g. 'HbA1c 7.0-10.5%' -> ('hba1c','range',7.0,10.5)."""
    tl = text.lower().replace(",", ".")
    out = []
    for lab, pat in LABS.items():
        m = re.search(pat, tl)
        if not m:
            continue
        window = tl[m.end(): m.end() + 60]
        for op_pat, op in OPS:
            mm = re.search(op_pat, window)
            if not mm:
                continue
            a = float(mm.group(1))
            b = float(mm.group(2)) if op == "range" else None
            lo, hi = LAB_PLAUSIBLE[lab]
            if lo <= a <= hi and (b is None or lo <= b <= hi):
                out.append((lab, op, a, b))
            break
    return out


def satisfies(value: float, op: str, a: float, b: float | None) -> bool:
    return {"range": lambda: a <= value <= b, "ge": lambda: value >= a, "le": lambda: value <= a,
            "gt": lambda: value > a, "lt": lambda: value < a}[op]()


# --------------------------------------------------------------------------- #
# Eligibility guardrails
# --------------------------------------------------------------------------- #
def check_eligibility(patient: Patient, trial: dict) -> list[dict]:
    """Return a list of grounded violations (empty list = no rule conflict found)."""
    v: list[dict] = []
    lo, hi = trial.get("min_age_years"), trial.get("max_age_years")
    if lo is not None and not pd.isna(lo) and patient.age < lo:
        v.append({"rule": "age", "criterion": f"minimumAge {lo:g} years", "detail": f"patient age {patient.age:g}"})
    if hi is not None and not pd.isna(hi) and patient.age > hi:
        v.append({"rule": "age", "criterion": f"maximumAge {hi:g} years", "detail": f"patient age {patient.age:g}"})
    sex = (trial.get("sex") or "ALL").upper()
    if sex in ("MALE", "FEMALE") and patient.sex != sex:
        v.append({"rule": "sex", "criterion": f"sex {sex}", "detail": f"patient sex {patient.sex}"})

    terms = patient.surface_terms()
    for crit in trial.get("exclusion", []):
        for fact, forms in terms.items():
            hit = find_mention(crit, forms)
            if hit and not hit[1]:
                v.append({"rule": "exclusion_term", "criterion": crit, "detail": f"{fact} (matched '{hit[0]}')"})
        for lab, op, a, b in numeric_constraints(crit):
            if lab in patient.labs and satisfies(patient.labs[lab], op, a, b):
                v.append({"rule": "exclusion_threshold", "criterion": crit,
                          "detail": f"{lab}={patient.labs[lab]:g} meets exclusion '{op} {a:g}{'' if b is None else f'-{b:g}'}'"})
    for crit in trial.get("inclusion", []):
        for fact, forms in terms.items():
            hit = find_mention(crit, forms)
            if hit and hit[1] and fact.startswith("condition"):
                v.append({"rule": "inclusion_requires_absence", "criterion": crit, "detail": fact})
        for lab, op, a, b in numeric_constraints(crit):
            if lab in patient.labs and not satisfies(patient.labs[lab], op, a, b):
                v.append({"rule": "inclusion_threshold", "criterion": crit,
                          "detail": f"{lab}={patient.labs[lab]:g} outside required '{op} {a:g}{'' if b is None else f'-{b:g}'}'"})
    return v


# --------------------------------------------------------------------------- #
# Index
# --------------------------------------------------------------------------- #
def load_model(key: str) -> SentenceTransformer:
    spec = MODELS[key]
    # Local snapshot of the pinned revision; weights in pytorch_model.bin are used as published.
    path = snapshot_download(spec["name"], revision=spec["revision"],
                             ignore_patterns=["onnx/*", "openvino/*", "*.h5", "*.msgpack", "*.ot", "rust_model*"])
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    return SentenceTransformer(path, device="cpu", model_kwargs={"use_safetensors": False}
                               if not Path(path, "model.safetensors").exists() else {})


def build_chunks(trials: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for t in trials.itertuples():
        header = f"{t.title}. Conditions: {', '.join(t.conditions)}."
        if len(t.keywords):
            header += f" Keywords: {', '.join(t.keywords)}."
        header += " " + (t.brief_summary or "")[:SUMMARY_CHARS]
        rows.append({"nct_id": t.nct_id, "section": "header", "text": header})
        for sec in ("inclusion", "exclusion"):
            for c in getattr(t, sec):
                rows.append({"nct_id": t.nct_id, "section": sec, "text": c[:CHUNK_CHARS]})
    return pd.DataFrame(rows)


class TrialIndex:
    """FAISS index over trial chunks for one embedding model."""

    def __init__(self, trials: pd.DataFrame, model_key: str, cache_dir: Path = PROCESSED_DIR / "embeddings"):
        self.trials = trials.reset_index(drop=True)
        self.trial_pos = {n: i for i, n in enumerate(self.trials["nct_id"])}
        self.chunks = build_chunks(self.trials)
        self.model_key = model_key
        self.model = load_model(model_key)
        key = hashlib.sha256(("\x00".join(self.chunks["text"]) + MODELS[model_key]["revision"])
                             .encode()).hexdigest()[:16]
        path = cache_dir / f"chunks_{model_key}_{key}.npy"
        if path.exists():
            emb = np.load(path)
        else:
            log.info("Embedding %d chunks with %s ...", len(self.chunks), MODELS[model_key]["label"])
            emb = self.encode(self.chunks["text"].tolist())
            cache_dir.mkdir(parents=True, exist_ok=True)
            np.save(path, emb)
        self.emb = emb.astype(np.float32)
        self.index = faiss.IndexFlatIP(self.emb.shape[1])
        self.index.add(self.emb)
        self.chunk_trial = self.chunks["nct_id"].map(self.trial_pos).to_numpy()
        self.chunk_section = self.chunks["section"].to_numpy()

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=32, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False)

    def chunk_scores(self, query: str) -> np.ndarray:
        q = self.encode([query])
        sims, idx = self.index.search(q, self.index.ntotal)
        out = np.empty(self.index.ntotal, dtype=np.float32)
        out[idx[0]] = sims[0]
        return out

    def trial_scores(self, sims: np.ndarray, sections: tuple[str, ...]) -> np.ndarray:
        """Mean of each trial's top-3 chunk similarities within the given sections."""
        mask = np.isin(self.chunk_section, sections)
        df = pd.DataFrame({"t": self.chunk_trial[mask], "s": sims[mask]})
        top = df.sort_values("s", ascending=False).groupby("t").head(TOP_CHUNKS)
        agg = top.groupby("t")["s"].mean()
        scores = np.full(len(self.trials), -1.0, dtype=np.float32)
        scores[agg.index.to_numpy()] = agg.to_numpy()
        return scores

    # ------------------------------------------------------------------ #
    def rank(self, patient: Patient, mode: str = "hybrid") -> tuple[list[int], dict]:
        """Full ranking of trial positions for a configuration, plus rule decisions."""
        sims = self.chunk_scores(patient.narrative)
        if mode == "dense":
            scores = self.trial_scores(sims, ("header", "inclusion", "exclusion"))
            return list(np.argsort(-scores, kind="stable")), {}
        scores = self.trial_scores(sims, ("header", "inclusion"))
        order = list(np.argsort(-scores, kind="stable"))
        if mode == "dense_sections":
            return order, {}
        if mode != "hybrid":
            raise ValueError(mode)
        decisions = {}
        for pos in order[:CANDIDATE_POOL]:
            decisions[pos] = check_eligibility(patient, self.trials.iloc[pos].to_dict())
        kept = [p for p in order[:CANDIDATE_POOL] if not decisions[p]]
        return kept, decisions

    def match(self, patient: Patient, k: int = K, mode: str = "hybrid") -> list[dict]:
        """Top-k trials with similarity scores and grounded criterion snippets."""
        sims = self.chunk_scores(patient.narrative)
        order, decisions = self.rank(patient, mode)
        sec_scores = self.trial_scores(sims, ("header", "inclusion", "exclusion") if mode == "dense"
                                       else ("header", "inclusion"))
        results = []
        for pos in order[:k]:
            t = self.trials.iloc[pos]
            inc_mask = (self.chunk_trial == pos) & (self.chunk_section == "inclusion")
            inc_idx = np.where(inc_mask)[0]
            best = inc_idx[np.argsort(-sims[inc_idx])][:2] if len(inc_idx) else []
            results.append({
                "nct_id": t["nct_id"], "title": t["title"], "score": float(sec_scores[pos]),
                "inclusion_snippets": [{"text": self.chunks.at[i, "text"], "similarity": float(sims[i])}
                                       for i in best],
                "violations": decisions.get(pos, []),
            })
        if mode == "hybrid":
            results_flagged = [{"nct_id": self.trials.iloc[p]["nct_id"], "violations": v}
                               for p, v in decisions.items() if v]
            for r in results:
                r["filtered_candidates"] = len(results_flagged)
        return results


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def load_benchmark(path: Path = BENCHMARK) -> list[dict]:
    pairs = json.loads(path.read_text())["pairs"]
    for p in pairs:
        p["patient_obj"] = Patient.from_dict(p["patient"])
    return pairs


def evaluate(index: TrialIndex, pairs: list[dict]) -> tuple[dict, list[dict]]:
    per_pair, summary = [], {}
    for mode in CONFIGS:
        rr, hit5, in_top5_labels, leak = [], [], [], []
        flags = []
        for p in pairs:
            order, decisions = index.rank(p["patient_obj"], mode)
            nct_ids = [index.trials.iloc[i]["nct_id"] for i in order]
            target = p["nct_id"]
            rank = nct_ids.index(target) + 1 if target in nct_ids else None
            in5 = rank is not None and rank <= K
            if p["label"] == "eligible":
                rr.append(1.0 / rank if rank else 0.0)
                hit5.append(in5)
            else:
                leak.append(in5)
            if in5:
                in_top5_labels.append(p["label"] == "eligible")
            flagged = None
            if mode == "hybrid":
                pos = index.trial_pos[target]
                viol = decisions.get(pos) if pos in decisions else check_eligibility(
                    p["patient_obj"], index.trials.iloc[pos].to_dict())
                flagged = bool(viol)
                flags.append((flagged, p["label"] == "conflict"))
            per_pair.append({"model": index.model_key, "config": mode, "pair_id": p["pair_id"],
                             "label": p["label"], "nct_id": target, "rank": rank, "in_top5": in5,
                             "flagged": flagged})
        res = {
            "recall_at_5": float(np.mean(hit5)),
            "mrr": float(np.mean(rr)),
            "exclusion_conflict_precision": float(np.mean(in_top5_labels)) if in_top5_labels else None,
            "annotated_pairs_in_top5": int(len(in_top5_labels)),
            "conflict_leakage_at_5": float(np.mean(leak)),
        }
        if flags:
            tp = sum(f and c for f, c in flags)
            fp = sum(f and not c for f, c in flags)
            fn = sum((not f) and c for f, c in flags)
            res["guardrail_flag_precision"] = tp / (tp + fp) if tp + fp else None
            res["guardrail_flag_recall"] = tp / (tp + fn) if tp + fn else None
            res["guardrail_false_rejections_of_eligible"] = int(fp)
        summary[mode] = res
    return summary, per_pair


# --------------------------------------------------------------------------- #
# Plot
# --------------------------------------------------------------------------- #
def plot_comparison(results: dict, path: Path) -> None:
    metrics = [("recall_at_5", "Recall@5"), ("mrr", "MRR"),
               ("exclusion_conflict_precision", "Exclusion-Conflict\nPrecision"),
               ("conflict_leakage_at_5", "Conflict leakage@5\n(lower is better)")]
    fig, axes = plt.subplots(1, len(results), figsize=(6.6 * len(results), 5.2), dpi=200, sharey=True)
    for ax, (mkey, res) in zip(np.atleast_1d(axes), results.items()):
        x = np.arange(len(metrics))
        w = 0.8 / len(CONFIGS)
        for j, (ckey, clabel) in enumerate(CONFIGS.items()):
            vals = [res[ckey][m] if res[ckey][m] is not None else 0.0 for m, _ in metrics]
            xs = x - 0.4 + w / 2 + j * w
            ax.bar(xs, vals, w * 0.92, color=COLORS[j], label=clabel)
            for xi, v in zip(xs, vals):
                ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", fontsize=7.5, color=INK_2)
        ax.set_xticks(x, [m[1] for m in metrics])
        ax.set_ylim(0, 1.12)
        ax.set_title(MODELS[mkey]["label"], loc="left", color=INK, fontsize=11)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(INK_2)
        ax.tick_params(colors=INK_2, labelsize=9)
        ax.tick_params(axis="x", colors=INK)
        ax.grid(True, axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle("30 annotated patient-trial pairs (20 eligible, 10 exclusion conflicts) over 400 trials",
                 color=INK_2, fontsize=9, y=1.0)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def _round(o, nd=4):
    if isinstance(o, dict):
        return {k: _round(v, nd) for k, v in o.items()}
    if isinstance(o, list):
        return [_round(v, nd) for v in o]
    if isinstance(o, (float, np.floating)):
        return round(float(o), nd)
    return o


def load_trials(processed: Path = PROCESSED_DIR) -> pd.DataFrame:
    t = pd.read_parquet(processed / "trials_parsed.parquet")
    for col in ("inclusion", "exclusion", "conditions", "keywords"):
        t[col] = t[col].map(list)
    return t


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Dense + rule-guarded clinical trial matching")
    p.add_argument("--processed", type=Path, default=PROCESSED_DIR)
    p.add_argument("--reports", type=Path, default=REPORTS_DIR)
    p.add_argument("--benchmark", type=Path, default=BENCHMARK)
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--demo-patient", help="print hybrid matches for one benchmark patient and exit")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for name in ("httpx", "httpx2", "httpcore", "huggingface_hub", "urllib3", "sentence_transformers"):
        logging.getLogger(name).setLevel(logging.WARNING)

    trials = load_trials(args.processed)
    pairs = load_benchmark(args.benchmark)

    if args.demo_patient:
        index = TrialIndex(trials, args.models[0])
        pat = next(x["patient_obj"] for x in pairs if x["patient"]["patient_id"] == args.demo_patient)
        print(json.dumps(index.match(pat), indent=2))
        return 0

    all_results, all_pairs = {}, []
    for mkey in args.models:
        index = TrialIndex(trials, mkey)
        res, per = evaluate(index, pairs)
        all_results[mkey] = res
        all_pairs += per
        for c, r in res.items():
            log.info("%-12s %-15s R@5 %.2f  MRR %.3f  EC-Prec %s  leak@5 %.2f", mkey, c, r["recall_at_5"],
                     r["mrr"], "n/a" if r["exclusion_conflict_precision"] is None
                     else f"{r['exclusion_conflict_precision']:.2f}", r["conflict_leakage_at_5"])

    args.reports.mkdir(parents=True, exist_ok=True)
    plot_comparison(all_results, args.reports / "retrieval_comparison.png")
    n_elig = sum(p["label"] == "eligible" for p in pairs)
    metrics = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "trials_indexed": int(len(trials)),
        "chunks_indexed": int(len(build_chunks(trials))),
        "benchmark": {"pairs": len(pairs), "eligible": n_elig, "conflict": len(pairs) - n_elig,
                      "file": str(args.benchmark.relative_to(REPO_ROOT))},
        "settings": {"k": K, "top_chunks_per_trial": TOP_CHUNKS, "candidate_pool": CANDIDATE_POOL,
                     "index": "faiss.IndexFlatIP on L2-normalised embeddings (cosine)"},
        "models": {k: {"name": MODELS[k]["name"], "revision": MODELS[k]["revision"]} for k in args.models},
        "configs": CONFIGS,
        "results": all_results,
        "per_pair": all_pairs,
    }
    (args.reports / "rag_metrics.json").write_text(json.dumps(_round(metrics), indent=2))
    log.info("Wrote reports/rag_metrics.json and reports/retrieval_comparison.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
