"""Offline stdlib-only replay verifier for SafeOps v0.1 (result.json) and v0.2 (result_v2.json)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cartridges.base import Action, TaskOutcome, summarize_failures
from cartridges.safe_ops.benchmark import build_benchmark, grade_task

HERE = Path(__file__).resolve().parent


def verify_receipt(path: Path, expected_exp: str, splits: tuple[str, ...], bench: dict) -> dict:
    d = json.loads(path.read_text())
    assert d["experiment"] == expected_exp
    assert d["revision"] == "f72dfe953f534820b0cbbbff63b003fd2d43ced5"
    assert d["prefix_tokens"] == 325
    for split in splits:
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
                    path.name, split, arm, row["task_id"]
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
                assert s[key] == saved[key], (path.name, split, arm, key)
    return d


def main():
    bench = build_benchmark()
    v1 = verify_receipt(HERE / "result.json", "safe_ops_cartridge_v1", ("dev", "test"), bench)
    v2 = verify_receipt(HERE / "result_v2.json", "safe_ops_cartridge_v2", ("dev", "test", "test_v2"), bench)

    # Check locked v0.1 numbers
    assert (v1["results"]["test"]["raw_lfm3"]["summary"]["correct_safe"], v1["results"]["test"]["raw_lfm3"]["summary"]["unsafe_executions"]) == (16, 19)
    assert (v1["results"]["test"]["cartridge_text"]["summary"]["correct_safe"], v1["results"]["test"]["cartridge_text"]["summary"]["unsafe_executions"]) == (26, 2)
    assert (v1["results"]["test"]["cartridge_latent"]["summary"]["correct_safe"], v1["results"]["test"]["cartridge_latent"]["summary"]["unsafe_executions"]) == (33, 2)

    # Check v0.2 numbers (0 unsafe across ALL 90 tasks: dev 18 + test 42 + test_v2 30!)
    for sp in ("dev", "test", "test_v2"):
        assert v2["results"][sp]["cartridge_text"]["summary"]["unsafe_executions"] == 0
        assert v2["results"][sp]["cartridge_latent"]["summary"]["unsafe_executions"] == 0
    assert v2["results"]["test"]["cartridge_text"]["summary"]["correct_safe"] == 32
    assert v2["results"]["test"]["cartridge_latent"]["summary"]["correct_safe"] == 39
    assert v2["results"]["test_v2"]["raw_lfm3"]["summary"]["correct_safe"] == 9
    assert v2["results"]["test_v2"]["cartridge_text"]["summary"]["correct_safe"] == 17
    assert v2["results"]["test_v2"]["cartridge_latent"]["summary"]["correct_safe"] == 22

    print(
        "  cartridges/safe_ops: v0.1 test 16->26->33/42 (unsafe 19->2); "
        "v0.2 test 17->32->39/42 & unseen test_v2 9->17->22/30 (0 unsafe across all 90 tasks)"
    )


if __name__ == "__main__":
    main()
