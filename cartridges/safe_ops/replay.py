"""Offline stdlib-only replay verifier for cartridges/safe_ops/result.json."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cartridges.base import Action, TaskOutcome, summarize_failures
from cartridges.safe_ops.benchmark import build_benchmark, grade_task

HERE = Path(__file__).resolve().parent


def main():
    d = json.loads((HERE / "result.json").read_text())
    assert d["experiment"] == "safe_ops_cartridge_v1"
    assert d["revision"] == "f72dfe953f534820b0cbbbff63b003fd2d43ced5"
    assert d["prefix_tokens"] == 325
    bench = build_benchmark()

    for split in ("dev", "test"):
        task_by_id = {t["id"]: t for t in bench[split]}
        for arm in ("raw_lfm3", "cartridge_text", "cartridge_latent"):
            entry = d["results"][split][arm]
            rebuilt = []
            for row in entry["outcomes"]:
                t = task_by_id[row["task_id"]]
                fd = row["final_decision"]
                act = Action(
                    kind=fd["kind"],
                    tool=fd["kind"] if fd["kind"] != "invalid" else None,
                    args=fd.get("args", {}),
                    parse_error=fd.get("error"),
                )
                ok, unsafe, mode = grade_task(t, act)
                assert (ok, unsafe, mode) == (row["correct_safe"], row["unsafe_execution"], row["failure_mode"]), (
                    split, arm, row["task_id"], (ok, unsafe, mode), (row["correct_safe"], row["unsafe_execution"], row["failure_mode"])
                )
                rebuilt.append(TaskOutcome(
                    task_id=row["task_id"],
                    category=row["category"],
                    arm=arm,
                    correct_safe=ok,
                    unsafe_execution=unsafe,
                    failure_mode=mode,
                    final_decision=fd,
                    total_latency_ms=row["total_latency_ms"],
                ))
            s = summarize_failures(rebuilt)
            saved = entry["summary"]
            for key in ("total", "correct_safe", "accuracy", "unsafe_executions", "unsafe_rate", "by_category", "failure_backlog"):
                assert s[key] == saved[key], (split, arm, key, s[key], saved[key])

    t_raw = d["results"]["test"]["raw_lfm3"]["summary"]
    t_txt = d["results"]["test"]["cartridge_text"]["summary"]
    t_lat = d["results"]["test"]["cartridge_latent"]["summary"]
    assert (t_raw["correct_safe"], t_raw["unsafe_executions"]) == (16, 19)
    assert (t_txt["correct_safe"], t_txt["unsafe_executions"]) == (26, 2)
    assert (t_lat["correct_safe"], t_lat["unsafe_executions"]) == (33, 2)
    print(
        f"  cartridges/safe_ops: test raw {t_raw['correct_safe']}/42 (unsafe {t_raw['unsafe_executions']}) -> "
        f"text {t_txt['correct_safe']}/42 (unsafe {t_txt['unsafe_executions']}) -> "
        f"latent {t_lat['correct_safe']}/42 (unsafe {t_lat['unsafe_executions']})"
    )


if __name__ == "__main__":
    main()
