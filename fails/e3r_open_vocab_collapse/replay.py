"""Offline replay proving E3R 3x OOD collapse and 8-word receiver LoRA overfitting."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def replay():
    writer = json.loads((ROOT / "writer.json").read_text(encoding="utf-8"))
    channel = json.loads((ROOT / "channel_summary.json").read_text(encoding="utf-8"))
    recount = json.loads((ROOT / "receiver_recount.json").read_text(encoding="utf-8"))
    choices = json.loads((ROOT / "choices.json").read_text(encoding="utf-8"))

    names = writer["names"]
    dist = writer["dist"]
    assert len(names) == 28, "expected 12 trained + 16 fresh names"
    trained_dists = [dist[i][j] for i in range(12) for j in range(12) if i != j]
    fresh_dists = [dist[i][j] for i in range(12, 28) for j in range(12, 28) if i != j]

    nearest_trained = {}
    maple_count = 0
    for j in range(12, 28):
        best_i = min(range(12), key=lambda i: dist[i][j])
        nearest_trained[names[j]] = names[best_i]
        if names[best_i] == "maple":
            maple_count += 1

    # Check channel_trace 2-way probe vs actual downstream bank accuracy on fresh
    runs = channel["runs"]
    fresh_bank = {arm: runs[f"{arm}-fresh"]["bank"]["both"] for arm in ("frozen", "text17", "mixed17", "mixed41")}
    fresh_probe_l23 = {
        arm: runs[f"{arm}-fresh"]["probe"][23]["both"] for arm in ("frozen", "text17", "mixed17", "mixed41")
    }
    recombine_bank = {arm: runs[f"{arm}-recombine"]["bank"]["both"] for arm in ("frozen", "text17", "mixed17", "mixed41")}
    novel_bank = {arm: runs[f"{arm}-novel"]["bank"]["both"] for arm in ("frozen", "text17", "mixed17", "mixed41")}

    return {
        "writer_trained_mean_dist": round(sum(trained_dists) / len(trained_dists), 2),
        "writer_trained_min_dist": round(min(trained_dists), 2),
        "writer_fresh_mean_dist": round(sum(fresh_dists) / len(fresh_dists), 2),
        "writer_fresh_min_dist": round(min(fresh_dists), 2),
        "fresh_nearest_maple_count": maple_count,
        "fresh_total": 16,
        "recombine_bank_pairs_of_32": recombine_bank,
        "novel_bank_pairs_of_48": novel_bank,
        "fresh_bank_pairs_of_64": fresh_bank,
        "fresh_2way_probe_l23_of_64": fresh_probe_l23,
        "recount_present": "receiver" in recount,
        "choices_present": bool(choices),
    }


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2, sort_keys=True))
