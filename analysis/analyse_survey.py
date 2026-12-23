"""Recompute group summaries with authorised access to the private export."""

from pathlib import Path
import argparse
import collections
import hashlib
import json
import statistics

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build" / "analysis"

LABELS = {
    "q3_object_selection_clarity": "Selected object was clear",
    "q4_object_answer_fit": "Answer related to object and question",
    "q6_handoff_understandability": "Transfer was understandable",
    "q7_final_agent_clarity": "Answering agent was clear",
    "q8_object_selection_easy": "Objects were easy to select",
    "q8_answer_fit": "Answers fitted objects and questions",
    "q8_agent_responsibility": "Agent responsibility was understandable",
    "q8_predictability": "Agent behaviour was predictable",
    "q8_guidance_helpful": "Guidance helped orientation",
    "q8_overall_ease": "Interaction was easy overall",
    "q9_error_explanation": "Unsuccessful actions were explained",
    "q13_multi_agent_help": "Several agents were helpful",
}


def numeric(v):
    return type(v) in (int, float)


def summarise(values):
    v = [x for x in values if numeric(x)]
    n = len(v)
    return {
        "n": n,
        "mean": statistics.mean(v),
        "sd": statistics.stdev(v) if n > 1 else 0,
        "median": statistics.median(v),
        "q1": float(np.quantile(v, 0.25)),
        "q3": float(np.quantile(v, 0.75)),
        "agree_n": sum(x >= 4 for x in v),
        "agree_pct": 100 * sum(x >= 4 for x in v) / n,
        "distribution": dict(sorted(collections.Counter(v).items())),
        "not_experienced": sum(x == "not_experienced" for x in values),
        "missing": sum(x is None or x == "" for x in values),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    raw = args.input.read_bytes()
    data = json.loads(raw.decode("utf-8-sig"))
    records = data["responses"]
    if len(records) != 65 or len({r["sessionId"] for r in records}) != len(records):
        raise ValueError("Expected 65 distinct study sessions.")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "input.sha256").write_text(
        hashlib.sha256(raw).hexdigest() + "\n", encoding="ascii"
    )
    if not all(r["status"] == "completed" for r in records):
        raise ValueError("Incomplete session")
    answers = [r["answers"] for r in records]
    result = {
        "n": len(records),
        "processing": "All completed records; no imputation; item-specific denominators; descriptive analysis.",
        "items": {},
        "categorical": {},
    }
    for key in LABELS:
        values = [a.get(key) for a in answers]
        if not all(
            (numeric(v) and v in range(1, 6))
            or (v == "not_experienced" and key.startswith(("q6_", "q7_", "q9_")))
            for v in values
        ):
            raise ValueError(f"Invalid rating for {key}")
        result["items"][key] = summarise(values)
    for key in [
        "profile_age_group",
        "profile_activity_field",
        "profile_ai_frequency",
        "q1_device",
        "q2_experience",
        "q5_handoff_observed",
        "q10_agent_selection_model",
    ]:
        result["categorical"][key] = dict(
            collections.Counter(a.get(key) for a in answers)
        )
    overall = [a["q11_overall_score"] for a in answers]
    if not all(type(v) is int and 0 <= v <= 10 for v in overall):
        raise ValueError("Invalid overall score")
    result["overall"] = {
        "mean": statistics.mean(overall),
        "sd": statistics.stdev(overall),
        "median": statistics.median(overall),
        "q1": float(np.quantile(overall, 0.25)),
        "q3": float(np.quantile(overall, 0.75)),
        "distribution": dict(sorted(collections.Counter(overall).items())),
    }
    result["cross_tabs"] = {}
    for group_key in ["q10_agent_selection_model", "q1_device"]:
        result["cross_tabs"][group_key] = {}
        for group in sorted(set(a[group_key] for a in answers)):
            subset = [a for a in answers if a[group_key] == group]
            result["cross_tabs"][group_key][group] = {
                "n": len(subset),
                "final_agent_agree": sum(
                    numeric(a["q7_final_agent_clarity"])
                    and a["q7_final_agent_clarity"] >= 4
                    for a in subset
                ),
                "handoff_agree": sum(
                    numeric(a["q6_handoff_understandability"])
                    and a["q6_handoff_understandability"] >= 4
                    for a in subset
                ),
                "object_and_topic": sum(
                    a["q10_agent_selection_model"] == "object_and_topic" for a in subset
                ),
                "overall_mean": statistics.mean(a["q11_overall_score"] for a in subset),
                "overall_median": statistics.median(
                    a["q11_overall_score"] for a in subset
                ),
            }
            result["cross_tabs"][group_key][group]["handoff_numeric_n"] = sum(
                numeric(a["q6_handoff_understandability"]) for a in subset
            )
            result["cross_tabs"][group_key][group]["clarity_numeric_n"] = sum(
                numeric(a["q7_final_agent_clarity"]) for a in subset
            )
            result["cross_tabs"][group_key][group]["transfer_observation"] = dict(
                collections.Counter(a["q5_handoff_observed"] for a in subset)
            )
            result["cross_tabs"][group_key][group]["selection_account"] = dict(
                collections.Counter(a["q10_agent_selection_model"] for a in subset)
            )
    paired = [
        a
        for a in answers
        if numeric(a["q6_handoff_understandability"])
        and numeric(a["q7_final_agent_clarity"])
    ]
    result["paired_ratings"] = {
        "n": len(paired),
        "counts": dict(
            collections.Counter(
                f"understandable_{a['q6_handoff_understandability'] >= 4}_clear_{a['q7_final_agent_clarity'] >= 4}"
                for a in paired
            )
        ),
    }
    result["paired_by_observation"] = {}
    for group in ["yes", "no", "unsure"]:
        subset = [a for a in answers if a["q5_handoff_observed"] == group]
        pair = [
            a
            for a in subset
            if numeric(a["q6_handoff_understandability"])
            and numeric(a["q7_final_agent_clarity"])
        ]
        result["paired_by_observation"][group] = {
            "respondents": len(subset),
            "numeric_n": len(pair),
            "counts": dict(
                collections.Counter(
                    f"T{int(a['q6_handoff_understandability'] >= 4)}A{int(a['q7_final_agent_clarity'] >= 4)}"
                    for a in pair
                )
            ),
            "only_agent_accounts": dict(
                collections.Counter(
                    a["q10_agent_selection_model"]
                    for a in pair
                    if a["q7_final_agent_clarity"] >= 4
                    and a["q6_handoff_understandability"] < 4
                )
            ),
            "numeric_overall_mean": statistics.mean(
                a["q11_overall_score"] for a in pair
            ),
        }
    result["paired_accounts_among_reported_transfers"] = {}
    for account in sorted(set(a["q10_agent_selection_model"] for a in answers)):
        subset = [
            a
            for a in paired
            if a["q5_handoff_observed"] == "yes"
            and a["q10_agent_selection_model"] == account
        ]
        result["paired_accounts_among_reported_transfers"][account] = {
            "n": len(subset),
            "counts": dict(
                collections.Counter(
                    f"T{int(a['q6_handoff_understandability'] >= 4)}A{int(a['q7_final_agent_clarity'] >= 4)}"
                    for a in subset
                )
            ),
        }
    result["unclear_by_observation"] = {}
    for group in ["yes", "unsure"]:
        subset = [
            a
            for a in answers
            if a["q5_handoff_observed"] == group
            and a["q10_agent_selection_model"] == "unclear"
        ]
        result["unclear_by_observation"][group] = {
            "n": len(subset),
            "overall_mean": statistics.mean(a["q11_overall_score"] for a in subset),
            "overall_median": statistics.median(a["q11_overall_score"] for a in subset),
        }
    result["free_text_nonempty"] = sum(
        bool(a.get("q12_improvement", "").strip()) for a in answers
    )
    (OUT / "survey_summary.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print("Wrote group summaries to build/analysis/survey_summary.json")


if __name__ == "__main__":
    main()
