"""Local structural extraction, never persist prose, names, commands, file bytes or paths."""

import collections
import datetime as dt
import hashlib
import json
import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from .world import execute, reference, request

ROOT = Path.home() / ".cache/lfm3-replay/dec31"
STOP = dt.datetime(2026, 12, 30, tzinfo=dt.UTC).timestamp()


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def project(s):
    m = re.search(
        r"/workspace/(?:(?:ml-research|shared-tools|projects|apps|games)/)?([\w.-]+)", s
    )
    if not m:
        return None
    return digest(re.sub("-(audit|dev|main)$", "", m[1].lower()))


def page(a, b, n, lines):
    if (
        not 1 <= a <= b <= n <= 999999
        or b - a >= 1000
        or [k for k, _ in lines] != list(range(a, b + 1))
    ):
        return None
    # Local equality only, not a dictionary of content hashes.
    names = {}
    return {
        "kind": "page",
        "start": a,
        "end": b,
        "total": n,
        "rows": [names.setdefault(v, len(names)) for _, v in lines],
    }


def tests(s, code):
    if type(code) != int or not 0 <= code < 256:
        return None
    s = re.sub(r"\x1b\[[;0-9]*m", "", s)
    sums = []
    for m in re.finditer(
        r"(?m)^(?:=+ )?((?:\d+ (?:passed|failed|warnings?|errors?|skipped|xfailed|xpassed|deselected)(?:, )?)+) in [\d.]+s\b",
        s,
    ):
        stats = {k: int(v) for v, k in re.findall(r"(\d+) (\w+)", m[1])}
        if any(
            k in stats
            for k in ("error", "errors", "xfailed", "xpassed", "skipped", "deselected")
        ):
            return None
        sums.append(("pytest", stats.get("passed", 0), stats.get("failed", 0)))
    for m in re.finditer(
        r"(?m)^Ran (\d+) tests? in [\d.]+s\s+(OK|FAILED \((?:failures=\d+,? ?|errors=\d+)+\))\s*$",
        s,
    ):
        failed = sum(map(int, re.findall(r"=(\d+)", m[2])))
        sums.append(("unittest", int(m[1]) - failed, failed))
    for m in re.finditer(
        r"(?m)^# tests (\d+)\n# suites \d+\n# pass (\d+)\n# fail (\d+)\n# cancelled 0\n# skipped 0\n# todo 0$",
        s,
    ):
        if int(m[1]) == int(m[2]) + int(m[3]):
            sums.append(("node", int(m[2]), int(m[3])))
    if len(sums) != 1:
        return None
    family, ok, bad = sums[0]
    if min(ok, bad) < 0 or not 1 <= ok + bad <= 100000:
        return None
    return {"kind": "test", "family": family, "ok": ok, "bad": bad, "exit": code}


def corrected(s):
    return bool(
        re.search(
            r"(?i)\b(?:i meant|i said|i told|you forgot|you didn.t|don.t do|not what|still (?:not|wrong)|instead of|no[,!]|that.s wrong|not working)",
            s.split("<memory-context>")[0].split("--- Attached Context")[0][:500],
        )
    )


def recorded(source, key, sid, t, p, c, fix):
    if not (p and c and t < STOP):
        return None
    return {
        "id": digest([source, sid, key]),
        "source": source,
        "session": digest(sid),
        "date": int(t),
        "project": p,
        "corrected": fix,
        "case": c,
    }


def reading(path, a, b, n, s, sep):
    ext = Path(path).suffix.lower()
    kind = {
        ".md": "docs",
        ".py": "python",
        ".js": "web",
        ".ts": "web",
        ".html": "web",
        ".css": "web",
        ".json": "data",
        ".yaml": "data",
        ".toml": "data",
        ".sh": "shell",
        ".rs": "rust",
        ".go": "go",
        ".txt": "plain",
    }.get(ext)
    if not kind or not 4 <= b - a + 1 <= 600:
        return None
    lines = [(int(i), v) for i, v in re.findall(r"(?m)^ *(\d+)" + sep + r"([^\n]*)", s)]
    c = page(a, b, n, lines)
    if c:
        c["family"] = kind
    return c


def terminal(s, cmd, code):
    c = tests(s, code)
    if c and re.search(
        {
            "pytest": r"\bpytest\b",
            "unittest": r"\bunittest\b",
            "node": r"\b(?:node|npm|pnpm)\b",
        }[c["family"]],
        cmd,
    ):
        return c


def ro(f):
    return closing(sqlite3.connect(f.resolve().as_uri() + "?mode=ro", uri=True))


def hermes():
    p = Path(os.environ.get("HERMES_HOME", Path.home() / ".hermes")) / "state.db"
    with ro(p) as db:
        sql = """select m.session_id,m.id,m.timestamp,m.role,m.tool_call_id,m.tool_name,
   case when m.role='assistant' then m.tool_calls when m.role='user' then substr(m.content,1,800) else m.content end,s.cwd
   from messages m join sessions s on s.id=m.session_id where s.parent_session_id is null
   and s.source in ('desktop','tui','gui','local','cli') and m.timestamp<? and
   (m.role='user' or (m.role='tool' and m.tool_name in ('terminal','read_file') and length(m.content)<85000)
   or (m.role='assistant' and length(m.tool_calls)<30000 and (instr(m.tool_calls,'read_file') or instr(m.tool_calls,'terminal')))) order by m.id"""
        pending = {}
        fix = {}
        for sid, key, t, role, call, name, body, cwd in db.execute(sql, (STOP,)):
            if role == "user":
                fix[sid] = corrected(body or "")
                continue
            try:
                data = json.loads(body)
                if role == "assistant":
                    for v in data:
                        z = v["function"]
                        tool = z["name"]
                        if tool in ("read_file", "terminal"):
                            arg = z["arguments"]
                            pending[sid, v["id"], tool] = (
                                arg if isinstance(arg, dict) else json.loads(arg)
                            )
                    continue
                arg = pending.pop((sid, call, name), None)
                if not arg:
                    continue
                if name == "read_file":
                    path = arg["path"]
                    a = int(arg.get("offset", 1))
                    n = data["total_lines"]
                    b = min(n, a + int(arg.get("limit", 2000)) - 1)
                    if data.get("error") or not arg.get("limit"):
                        continue
                    c = reading(path, a, b, n, data["content"], r"\|")
                    proj = project(path)
                else:
                    cmd = arg["command"]
                    c = terminal(data["output"], cmd, data["exit_code"])
                    proj = project(" ".join([arg.get("workdir") or "", cmd, cwd or ""]))
                if row := recorded("H", key, sid, t, proj, c, fix.get(sid, False)):
                    yield row
            except (KeyError, TypeError, ValueError, AttributeError):
                continue


def fields(b):
    ix = 0

    def vi():
        nonlocal ix
        v = 0
        for pos in range(0, 70, 7):
            z = b[ix]
            ix += 1
            v += (z & 127) << pos
            if z < 128:
                return v
        raise ValueError

    while ix < len(b):
        k = vi()
        n = k >> 3
        w = k & 7
        if not n:
            raise ValueError
        if w == 0:
            yield n, vi()
            continue
        if w == 2:
            t = vi()
        elif w in (1, 5):
            t = {1: 8, 5: 4}[w]
        else:
            raise ValueError
        if ix + t > len(b):
            raise ValueError
        yield n, b[ix : ix + t]
        ix += t


def field(b, *path):
    for n in path:
        b = next((v for k, v in fields(b) if k == n), b"")
    return b.decode("utf-8")


def agy():
    root = Path.home() / ".gemini/antigravity-cli"
    hist = collections.defaultdict(list)
    for line in (root / "history.jsonl").open():
        v = json.loads(line)
        sid = v.get("conversationId")
        if sid and re.fullmatch("[0-9a-f-]{36}", sid):
            hist[sid].append(v)
    for sid, msg in hist.items():
        f = root / "conversations" / (sid + ".db")
        msg.sort(key=lambda m: m["timestamp"])
        t = msg[-1]["timestamp"] / 1000
        if not f.is_file() or t >= STOP or f.stat().st_mtime >= STOP:
            continue
        with ro(f) as d:
            turn = -1
            aligned = d.execute(
                "select count(*) from steps where step_type=14"
            ).fetchone()[0] == len(msg)
            for i, n, b in d.execute(
                "select idx,step_type,step_payload from steps where step_type in (14,132) order by idx"
            ):
                if n == 14:
                    turn += 1
                    continue
                try:
                    name = field(b, 5, 4, 2)
                    if name not in ("read_file", "run_command"):
                        continue
                    arg = json.loads(field(b, 5, 4, 3))
                    s = field(b, 140, 2, 1)
                    if name == "read_file":
                        path = arg["Path"]
                        m = re.search(r"Showing lines (\d+)[–-](\d+) of (\d+)", s)
                        if not m or not arg.get("EndLine"):
                            continue
                        a, z, total = map(int, m.groups())
                        if (a, z) != (
                            int(arg.get("StartLine") or 1),
                            min(total, int(arg["EndLine"])),
                        ):
                            continue
                        c = reading(path, a, z, total, s, ":")
                        proj = project(path)
                    else:
                        m = re.search(r"Command exited with code[: ]+(\d+)", s[:100])
                        cmd = arg["CommandLine"]
                        if not m:
                            continue
                        c = terminal(s, cmd, int(m[1]))
                        proj = project(cmd + " " + str(msg[-1].get("workspace")))
                    fix = aligned and turn >= 0 and corrected(msg[turn]["display"])
                    if row := recorded("A", i, sid, t, proj, c, fix):
                        yield row
                except (KeyError, TypeError, ValueError, IndexError, AttributeError):
                    continue


def split(data, sizes, families=None, cuts=None):
    data = sorted(data, key=lambda r: (r["date"], r["id"]))
    out = {}
    seen = set()
    sessions = set()
    projects = set()
    cuts = cuts or [data[len(data) * i // 3]["date"] for i in (1, 2)]
    for idx in (2, 1, 0):
        part = ("train", "dev", "test")[idx]
        rows = []
        pool = []
        for r in data:
            if (
                sum(r["date"] >= d for d in cuts) != idx
                or r["project"] in projects
                or r["session"] in sessions
            ):
                continue
            if families and r["case"]["family"] not in families[idx]:
                continue
            pool.append(r)
        count = collections.Counter()

        def tags(r):
            x = r["case"]
            return (
                x["kind"],
                reference(x).split("(")[0],
                r["source"],
                r["project"],
                r["session"],
                r["corrected"],
                x["family"],
            )

        def weight(r, count=count):
            return sum(
                count[i, v] * w
                for i, (v, w) in enumerate(zip(tags(r), (10, 4, 1, 3, 6, 1, 1)))
            )

        while len(rows) < sizes[idx] and pool:
            r = min(pool, key=weight)
            pool.remove(r)
            signal = digest(request(r["case"]))
            if signal in seen:
                continue
            seen.add(signal)
            rows.append(r)
            count.update(enumerate(tags(r)))
        projects.update(r["project"] for r in rows)
        sessions.update(r["session"] for r in rows)
        out[part] = rows
    return out


def check(parts, strict=False):
    seen = set()
    limit = 0
    for name in ("train", "dev", "test"):
        rows = parts[name]
        other = set()
        if not rows or min(r["date"] for r in rows) <= limit:
            raise ValueError("time")
        limit = max(r["date"] for r in rows)
        for r in rows:
            x = r["case"]
            signal = digest(request(x))
            labels = {r["session"], r["project"]}
            if strict:
                labels.add(x["family"])
            if labels & seen or signal in seen or r["id"] in seen:
                raise ValueError("leak")
            other.update(labels)
            seen.update([signal, r["id"]])
            if not execute(x, reference(x))["solved"]:
                raise ValueError("bad reference")
        seen.update(other)


def inventory(data):
    print(len(data), "candidates;", len({r["project"] for r in data}), "project keys")
    for band in range(3):
        rows = [r for r in data if sum(r["date"] >= d for d in CUTS) == band]
        print(
            band,
            collections.Counter((r["source"], r["case"]["family"]) for r in rows),
            sum(r["corrected"] for r in rows),
        )


CUTS = [
    dt.datetime(2026, m, d, tzinfo=dt.UTC).timestamp() for m, d in [(11, 1), (12, 10)]
]
if __name__ == "__main__":
    data = [*hermes(), *agy()]
    inventory(data)
