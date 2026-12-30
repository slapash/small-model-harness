"""Offline replay for saturated w2 surgery, specialist-switching null, and Fieldkit 0/1,470 transfer."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def replay():
    surg = json.loads((ROOT / "surgery.json").read_text(encoding="utf-8"))
    sw = json.loads((ROOT.parents[1] / "history" / "switchboard.json").read_text(encoding="utf-8"))
    audit = json.loads((ROOT.parents[1] / "history" / "audit.json").read_text(encoding="utf-8"))

    # Verify all edited Switchboard adapter variants stayed saturated at 128/128
    saturated = {
        k: {"final": v["final"], "margin": round(v["margin"], 3)}
        for k, v in surg.items()
        if k in ("frozen", "17-full", "17-no_w2", "17-only_w2", "17-matched_other", "41-full", "41-no_w2", "41-only_w2", "41-matched_other")
    }
    for k, v in saturated.items():
        if k != "frozen":
            assert v["final"] == 128, (k, v)

    by_seed = {r["seed"]: r["totals"] for r in sw["runs"]}
    fk = audit["field"]
    return {
        "switchboard_128_surgery": saturated,
        "switchboard_1024_mismatched_specialist_seed17": by_seed[17]["wrong_bus"]["correct"],
        "switchboard_1024_mismatched_specialist_seed41": by_seed[41]["wrong_bus"]["correct"],
        "fieldkit_rules_grounded": fk["rules"]["grounded"],
        "fieldkit_rules_refused": fk["rules"]["refused"],
        "fieldkit_shared17_direct_malformed": fk["shared17.direct"]["malformed"],
        "fieldkit_shared17_direct_grounded": fk["shared17.direct"].get("grounded", 0),
        "fieldkit_shared41_direct_malformed": fk["shared41.direct"]["malformed"],
        "fieldkit_shared41_direct_grounded": fk["shared41.direct"].get("grounded", 0),
    }


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2, sort_keys=True))
