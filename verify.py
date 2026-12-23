"""Check the model and aggregate survey results without access to individual responses."""

from collections import Counter
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import median

from model.example import load, locate

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def rank_correlation(matrix):
    """Spearman's rho from cell counts. Tied ratings share the same mean rank."""

    def midranks(totals):
        return [sum(totals[:i]) + (n + 1) / 2 for i, n in enumerate(totals)]

    rows = [sum(row) for row in matrix]
    cols = [sum(col) for col in zip(*matrix)]
    x, y = midranks(rows), midranks(cols)
    centre = (sum(rows) + 1) / 2
    cov = sum(
        count * (x[i] - centre) * (y[j] - centre)
        for i, row in enumerate(matrix)
        for j, count in enumerate(row)
    )
    xx = sum(n * (rank - centre) ** 2 for rank, n in zip(x, rows))
    yy = sum(n * (rank - centre) ** 2 for rank, n in zip(y, cols))
    return cov / sqrt(xx * yy)


def check_model():
    data = load()
    agents = data["agents"]
    uses = data["capabilityUses"]
    check(len(agents) == 5 and len(uses) == 15, "Unexpected model size")
    check(sum(bool(u["targets"]) for u in uses) == 10, "Unexpected exhibit count")
    for use in uses:
        agent = use["provider"]
        exhibit = use["targets"].get("object")
        provider, _, endpoint = locate(data, agent, exhibit=exhibit)
        check(
            provider == agent and endpoint == "POST /chat",
            "Incorrect answering operation",
        )
        if exhibit:
            targets = use["targets"]
            check(
                targets["group"] in agents[agent]["groundedObjectGroup"],
                "Unknown group",
            )
            check(
                targets["region"] in agents[agent]["responsibleZone"], "Unknown region"
            )
    for agent, fields in agents.items():
        for other in fields["handoffTarget"]:
            check(locate(data, agent, proposal=other)[0] == other, "Transfer mismatch")
    check(
        locate(data, "welcome_host", exhibit="vintage_milk_truck")[0]
        == "heritage_educator",
        "Unexpected milk truck specialist",
    )
    print("5 agents, 10 selected exhibits and 5 questions without a selection checked.")


def check_results():
    summary = read("analysis/survey_summary.json")
    analysis = read("analysis/paired_analysis.json")
    items = summary["items"]
    n = summary["n"]
    check(n == analysis["n"] == 65, "Sample size")
    ids = {x["id"] for x in read("study/instrument.json")["items"]}
    for key, item in items.items():
        counts = item["distribution"]
        check(key in ids and sum(counts.values()) == item["n"], key)
        check(item["n"] + item["not_experienced"] + item["missing"] == n, key)
        check(sum(v for k, v in counts.items() if int(k) >= 4) == item["agree_n"], key)

    reports = summary["categorical"]["q5_handoff_observed"]
    observed = summary["paired_by_observation"]
    devices = Counter()
    for device in analysis["device_reports"].values():
        devices.update(device["reports"])
    check(devices == reports and sum(reports.values()) == n, "Transfer totals")
    for key, row in observed.items():
        check(sum(row["counts"].values()) == row["numeric_n"] <= reports[key], key)
    yes = observed["yes"]["counts"]
    check(
        yes["T1A1"] + yes["T0A1"]
        == analysis["intervals"]["speaker_clear_if_reported"]["k"],
        "Speaker clarity",
    )
    check(
        yes["T1A1"] + yes["T1A0"]
        == analysis["intervals"]["transfer_understood_if_reported"]["k"],
        "Understanding",
    )
    scores = summary["overall"]
    check(
        scores["median"]
        == median(
            [int(k) for k, v in scores["distribution"].items() for _ in range(v)]
        ),
        "Median",
    )
    print(
        f"{reports['yes']}/{n} reported a transfer. Of these, {yes['T1A1']} found the transfer understandable and the answering agent clear."
    )

    variables = {
        "Ease": "q8_overall_ease",
        "Responsibility": "q8_agent_responsibility",
        "Guidance": "q8_guidance_helpful",
    }
    matrices = read("analysis/paired_counts.json")
    check(matrices["Ease"] == analysis["ease_by_value_1_to_5"], "Ease table")
    for label, key in variables.items():
        matrix = matrices[label]
        for rows, item in [(matrix, key), (zip(*matrix), "q13_multi_agent_help")]:
            expected = items[item]["distribution"]
            check(
                [sum(row) for row in rows]
                == [expected.get(str(i), 0) for i in range(1, 6)],
                label,
            )
        rho = rank_correlation(matrix)
        check(
            isclose(
                rho, analysis["ordinal_associations"][label]["spearman"], abs_tol=1e-10
            ),
            label,
        )
        print(f"{label} and helpfulness: Spearman's rho = {rho:.2f}")

    groups = read("study/comment_codes.json")["combinations"]
    codes = Counter()
    for group in groups:
        for code in group["codes"]:
            codes[code] += group["count"]
    check(codes == analysis["comments"]["category_counts"], "Comment counts")
    check(
        sum(g["count"] for g in groups) == summary["free_text_nonempty"],
        "Total comments",
    )


if __name__ == "__main__":
    check_model()
    check_results()
    print("All checks passed.")
