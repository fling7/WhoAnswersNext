"""Follow the two exhibition examples offline using the published model subset."""

import argparse
import json
from pathlib import Path


def load():
    return json.loads(
        Path(__file__).with_name("exhibition.json").read_text(encoding="utf-8")
    )


def unique(matches, description):
    matches = list(matches)
    if len(matches) != 1:
        raise ValueError(f"Expected one {description}, found {len(matches)}")
    return matches[0]


def locate(model, addressed, exhibit=None, proposal=None):
    """Resolve the selected exhibit or validate a single proposed recipient.

    The example ends at the declared answering operation. There is no network call.
    """
    agents = model["agents"]
    uses = model["capabilityUses"]
    if addressed not in agents:
        raise ValueError(f"Unknown starting agent: {addressed}")
    permitted = agents[addressed]["handoffTarget"]
    provider = addressed
    reason = "Direct question without a selected exhibit"
    if exhibit is not None:
        if proposal is not None:
            raise ValueError(
                "A proposal is only used for a question without a selection"
            )
        # In this subset, the use records also carry the scene's group and region.
        contexts = [u["targets"] for u in uses if u["targets"].get("object") == exhibit]
        if not contexts or any(x != contexts[0] for x in contexts):
            raise ValueError(f"Missing or conflicting exhibit context: {exhibit}")
        for level, field in (
            ("object", "groundedAsset"),
            ("group", "groundedObjectGroup"),
            ("region", "responsibleZone"),
        ):
            key = contexts[0][level]
            candidates = [a for a, fields in agents.items() if key in fields[field]]
            if not candidates:
                continue
            if addressed not in candidates:
                provider = next((a for a in permitted if a in candidates), None)
                if provider is None:
                    raise ValueError(f"No permitted recipient at the {level} level")
            reason = f"Assigned by {level} ({key})"
            break
        else:
            raise ValueError(f"No assignment for {exhibit}")
    elif proposal is not None:
        if proposal not in agents or proposal not in permitted:
            raise ValueError(f"Transfer to {proposal} is unavailable")
        provider = proposal
        reason = "Permitted transfer proposed in this example"

    unique(
        (
            u
            for u in uses
            if u["provider"] == provider and u["targets"].get("object") == exhibit
        ),
        "answering use",
    )
    endpoint = model["runtimeBinding"]["runtimeAction"]["locator"]["value"]
    return provider, reason, endpoint


def main():
    data = load()
    agents = data["agents"]
    exhibits = [u["targets"]["object"] for u in data["capabilityUses"] if u["targets"]]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--agent", choices=agents, help="Agent the visitor addresses first"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--exhibit", choices=exhibits, help="Selected exhibit")
    group.add_argument(
        "--proposal", choices=agents, help="Proposed transfer without a selection"
    )
    args = parser.parse_args()
    if args.agent or args.exhibit or args.proposal:
        cases = [(args.agent or "welcome_host", args.exhibit, args.proposal)]
    else:
        cases = [
            ("cheese_expert", "oak_cheese_counter", None),
            ("welcome_host", None, "cheese_expert"),
        ]
    for start, exhibit, proposal in cases:
        try:
            target, why, endpoint = locate(data, start, exhibit, proposal)
        except ValueError as exc:
            parser.error(str(exc))
        first = agents[start]["displayName"]
        final = agents[target]["displayName"]
        route = f"{first} -> {final}" if start != target else f"{first} (direct)"
        print(route)
        print(f"  {why}")
        print(f"  {data['capability']} -> {endpoint}\n")


if __name__ == "__main__":
    main()
