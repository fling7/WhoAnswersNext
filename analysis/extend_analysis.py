"""Exploratory paired analyses and a descriptive index of the ten comments."""

from pathlib import Path
import argparse, collections, hashlib, json, math
import numpy as np
from scipy.stats import rankdata, spearmanr
from analyse_survey import ROOT, OUT

MEASURES = {
    "Ease": "q8_overall_ease",
    "Responsibility": "q8_agent_responsibility",
    "Guidance": "q8_guidance_helpful",
}


def wilson(k, n):
    z = 1.959963984540054
    centre = (k / n + z * z / (2 * n)) / (1 + z * z / n)
    half = (
        z * math.sqrt(k / n * (1 - k / n) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    )
    return [100 * (centre - half), 100 * (centre + half)]


def newcombe_difference(k1, n1, k2, n2):
    """Unpaired Newcombe interval combining Wilson bounds, without correction."""
    p1, p2 = 100 * k1 / n1, 100 * k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = p1 - p2
    return [
        d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2),
        d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    raw = args.input.read_bytes()
    if (
        not (OUT / "input.sha256").is_file()
        or hashlib.sha256(raw).hexdigest()
        != (OUT / "input.sha256").read_text(encoding="ascii").strip()
    ):
        raise ValueError("First run analyse_survey.py with the same input.")
    a = [r["answers"] for r in json.loads(raw.decode("utf-8-sig"))["responses"]]
    out = {
        "n": len(a),
        "method": "Exploratory paired description; Wilson 95% intervals for observed proportions.",
    }
    pairs = {}
    for label, key in MEASURES.items():
        pairs[label] = dict(
            collections.Counter(
                f"L{int(r[key]>=4)}V{int(r['q13_multi_agent_help']>=4)}" for r in a
            )
        )
    out["paired_with_multi_agent_value"] = pairs
    matrices = {
        label: [
            [
                sum(r[key] == i and r["q13_multi_agent_help"] == j for r in a)
                for j in range(1, 6)
            ]
            for i in range(1, 6)
        ]
        for label, key in MEASURES.items()
    }
    out["ease_by_value_1_to_5"] = matrices["Ease"]
    (OUT / "paired_counts.json").write_text(
        json.dumps(matrices, indent=2) + "\n", encoding="utf-8"
    )
    rng = np.random.default_rng(20261029)
    index = rng.integers(0, len(a), size=(20000, len(a)))
    value = np.array([r["q13_multi_agent_help"] for r in a])
    vr = rankdata(value[index], axis=1)
    vr -= vr.mean(axis=1, keepdims=True)
    associations = {}
    for label, key in MEASURES.items():
        local = np.array([r[key] for r in a])
        lr = rankdata(local[index], axis=1)
        lr -= lr.mean(axis=1, keepdims=True)
        correlations = (lr * vr).sum(1) / np.sqrt((lr * lr).sum(1) * (vr * vr).sum(1))
        assert np.all(np.isfinite(correlations))
        l = int(sum(local >= 4))
        v = int(sum(value >= 4))
        n = len(a)
        associations[label] = {
            "spearman": float(spearmanr(local, value).statistic),
            "paired_bootstrap95": np.quantile(correlations, [0.025, 0.975]).tolist(),
            "expected_independent_both_localonly_valueonly_neither": [
                l * v / n,
                l * (n - v) / n,
                (n - l) * v / n,
                (n - l) * (n - v) / n,
            ],
        }
    out["ordinal_associations"] = associations
    out["bootstrap"] = {
        "resamples": 20000,
        "seed": 20261029,
        "method": "Paired participant resampling; average ranks for ties recomputed in each sample; percentile interval.",
    }
    ease = np.array([r["q8_overall_ease"] for r in a])
    out["ease_value_category_comparison"] = {
        "higher": int(sum(ease > value)),
        "equal": int(sum(ease == value)),
        "lower": int(sum(ease < value)),
        "within_one_category": int(sum(abs(ease - value) <= 1)),
    }
    out["device_reports"] = {}
    for device in sorted(set(r["q1_device"] for r in a)):
        subset = [r for r in a if r["q1_device"] == device]
        counts = dict(collections.Counter(r["q5_handoff_observed"] for r in subset))
        n = len(subset)
        k = counts.get("yes", 0)
        out["device_reports"][device] = {
            "n": n,
            "reports": counts,
            "yes_percent": 100 * k / n,
            "wilson95_pct": wilson(k, n),
        }
    reporters = [r for r in a if r["q5_handoff_observed"] == "yes"]
    k_easy = sum(r["q8_overall_ease"] >= 4 for r in a)
    k_helpful = sum(r["q13_multi_agent_help"] >= 4 for r in a)
    proportions = {
        "transfer_report": (len(reporters), len(a)),
        "transfer_understood_if_reported": (
            sum(r["q6_handoff_understandability"] >= 4 for r in reporters),
            len(reporters),
        ),
        "speaker_clear_if_reported": (
            sum(r["q7_final_agent_clarity"] >= 4 for r in reporters),
            len(reporters),
        ),
        "easy": (k_easy, len(a)),
        "helpful": (k_helpful, len(a)),
        "easy_without_positive_helpfulness": (pairs["Ease"]["L1V0"], len(a)),
    }
    out["intervals"] = {
        label: {"k": k, "n": n, "wilson95_pct": wilson(k, n)}
        for label, (k, n) in proportions.items()
    }
    d1 = out["device_reports"]["desktop_laptop"]
    d2 = out["device_reports"]["tablet_smartphone"]
    out["device_difference"] = {
        "direction": "desktop/laptop minus tablet/smartphone",
        "difference_percentage_points": d1["yes_percent"] - d2["yes_percent"],
        "newcombe95_percentage_points": newcombe_difference(
            d1["reports"]["yes"], d1["n"], d2["reports"]["yes"], d2["n"]
        ),
        "method": "Post-hoc contrast; independent-proportions Newcombe interval from Wilson bounds without continuity correction; no causal interpretation.",
    }
    # The anonymous code index is separate from survey answers. Only group counts are exported.
    selected = [r for r in a if r.get("q12_improvement", "").strip()]
    comments = json.loads(
        (ROOT / "study/comment_codes.json").read_text(encoding="utf-8")
    )["combinations"]
    if len(selected) != sum(x["count"] for x in comments):
        raise ValueError("Comment count differs from the study.")
    out["comments"] = {
        "n": len(selected),
        "respondent_transfer_reports": dict(
            collections.Counter(r["q5_handoff_observed"] for r in selected)
        ),
        "category_counts": dict(
            collections.Counter(
                c for row in comments for c in row["codes"] for _ in range(row["count"])
            )
        ),
        "method": "Non-exclusive categories assigned with AI assistance. Each comment can count towards several categories.",
    }
    (OUT / "paired_analysis.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8"
    )
    print("Wrote paired counts and estimates to build/analysis")


if __name__ == "__main__":
    main()
