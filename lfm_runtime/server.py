"""Serialized loopback Chat Completions endpoint. No arbitrary tool execution."""

import argparse
import json
import re
import secrets
import time
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer

from .cartridge import ledger_spans, tool_request
from .engine import CONTEXT, Engine
from .ledger import CONTROLS


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_json(self, body, code=200):
        data = json.dumps(body, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_completion(self, stream, body):
        if not stream:
            return self.send_json(body)
        # A buffered SSE event preserves strict whole-generation tool parsing.
        choice = body.pop("choices")[0]
        usage = body.pop("usage")
        body["object"] = "chat.completion.chunk"
        message = choice["message"]
        for index, call in enumerate(message.get("tool_calls", [])):
            call["index"] = index
        events = [
            dict(body, choices=[{"index": 0, "delta": message, "finish_reason": None}]),
            dict(
                body,
                choices=[
                    {"index": 0, "delta": {}, "finish_reason": choice["finish_reason"]}
                ],
            ),
            dict(body, choices=[], usage=usage),
        ]
        data = (
            "".join("data: " + json.dumps(event) + "\n\n" for event in events)
            + "data: [DONE]\n\n"
        )
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(data.encode())))
        self.end_headers()
        self.wfile.write(data.encode())

    def fail(self, status, reason):
        self.send_json(
            {"error": {"type": "invalid_request_error", "message": reason}}, status
        )

    def do_GET(self):
        if self.path == "/health":
            return self.send_json(self.server.engine.identity)
        if self.path.endswith("/v1/models"):
            return self.send_json(
                {
                    "object": "list",
                    "data": [
                        {
                            "id": m,
                            "object": "model",
                            "owned_by": "local",
                            "context_length": CONTEXT,
                        }
                        for m in self.server.models
                    ],
                }
            )
        if self.path in self.server.trials:
            return self.send_json(self.server.trials[self.path]["calls"])
        self.fail(404, "unknown route")

    def do_POST(self):
        if (
            self.headers.get("Origin")
            or self.headers.get_content_type() != "application/json"
        ):
            return self.fail(403, "local JSON client only")
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 524288:
                raise ValueError("invalid request length")
            req = json.loads(self.rfile.read(length))
            if self.path == "/trial" and self.server.evaluate:
                donor = req.get("paired")
                if donor is not None:
                    ledger_spans(donor)
                key = "/trial/" + secrets.token_hex(16)
                self.server.trials[key] = {"calls": [], "paired": donor}
                return self.send_json({"path": key})
            route = re.fullmatch(
                r"(/trial/[0-9a-f]{32})?/v1/chat/completions", self.path
            )
            if not route:
                return self.fail(404, "unknown route")
            trial = self.server.trials[route[1]] if route[1] else None
            if trial and len(trial["calls"]) >= 2:
                return self.fail(400, "trial request budget exhausted")
            name = req["model"]
            if name not in self.server.models or (
                name in ("lfm3-wrong", "lfm3-ledger-wrong") and not trial
            ):
                raise ValueError("unknown model or missing trial")
            arm = name.removeprefix("lfm3-")
            tools = req.get("tools") or []
            if (
                arm != "agent"
                and tools
                and [t["function"]["name"] for t in tools] != ["list_artifacts"]
            ):
                raise ValueError("only list_artifacts is supported")
            limit = req.get("max_completion_tokens") or req.get("max_tokens", 256)
            if (
                not 1 <= limit <= 1024
                or req.get("temperature", 0) != 0
                or req.get("n", 1) != 1
            ):
                raise ValueError("one greedy sample, 1-1024 tokens")
            if req.get("stop") or req.get("tool_choice", "auto") != "auto":
                raise ValueError("requires auto tool choice without stop sequences")
            if trial:
                record = {
                    "index": len(trial["calls"]),
                    "messages": req["messages"],
                    "tools": tools,
                }
                trial["calls"].append(record)
            if arm == "agent":
                from .agency.router import respond

                message, audit = respond(
                    self.server.engine, req["messages"], tools, limit
                )
                text = message.get("content") or ""
                finish = (
                    "tool_calls"
                    if message.get("tool_calls")
                    else "stop"
                    if audit["eos"]
                    else "length"
                )
            else:
                text, audit = self.server.engine.generate(
                    req["messages"],
                    tools,
                    arm,
                    limit,
                    trial["paired"] if trial else None,
                )
                finish = "stop" if audit["eos"] else "length"
                message = {"role": "assistant", "content": text}
                if tools and audit["eos"] and tool_request(text):
                    finish = "tool_calls"
                    message = {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "type": "function",
                                "id": "call_1",
                                "function": {
                                    "name": "list_artifacts",
                                    "arguments": "{}",
                                },
                            }
                        ],
                    }
            audit["finish"] = finish
            if trial:
                record.update(raw=text, **audit)
            if arm == "agent":
                from .agency.control import log_usage
                audit.update(stream=bool(req.get("stream")),menu=len(tools))
                print(json.dumps(log_usage(audit)), flush=True)
            else:
                print(json.dumps(audit), flush=True)
            self.send_completion(
                req.get("stream"),
                {
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": name,
                    "id": "chatcmpl-" + secrets.token_hex(10),
                    "choices": [
                        {"index": 0, "message": message, "finish_reason": finish}
                    ],
                    "usage": {
                        "prompt_tokens": audit["prompt"],
                        "completion_tokens": audit["completion"],
                        "total_tokens": audit["prompt"] + audit["completion"],
                    },
                },
            )
        except (KeyError, ValueError, TypeError, IndexError, AttributeError) as ex:
            print("invalid request:", type(ex).__name__, flush=True)
            self.fail(400, "invalid request or misaligned input")
        except RuntimeError:
            traceback.print_exc()
            self.fail(500, "inference failed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot")
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="enable in-memory trial traces and controls",
    )
    parser.add_argument("--port", type=int, default=18743)
    args = parser.parse_args()
    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.evaluate = args.evaluate
        server.trials = {}
        server.models = [
            "lfm3-agent",
            "lfm3-stock",
            "lfm3-sum",
            "lfm3-ledger",
            "lfm3-decision-base",
            "lfm3-decision-guarded",
            "lfm3-decision-visible",
            "lfm3-decision-internal",
        ]
        if args.evaluate:
            server.models.extend(
                [
                    "lfm3-visible",
                    "lfm3-blank",
                    "lfm3-native",
                    "lfm3-wrong",
                    *("lfm3-" + arm for arm in CONTROLS),
                ]
            )
        server.engine = Engine(args.snapshot)
        print(json.dumps(server.engine.identity), flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
