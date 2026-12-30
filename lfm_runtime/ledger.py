"""Typed bundle measurements. No model, filesystem, output schema or policy."""

import re
from dataclasses import dataclass, replace

from .cartridge import IntegerSum

CONTROLS = ("ledger-visible", "ledger-native", "ledger-wrong", "ledger-blank")


def cap_span(text):
    """Return the user header's character bounds, not its numeric value."""
    if "byte cap:" not in text.lower():
        return None
    m = re.match(r"Byte cap: (0|[1-9][0-9]{0,17})\n", text)
    if not m or text.lower().count("byte cap:") != 1:
        raise ValueError("ambiguous byte cap")
    return m.span(1)


@dataclass(frozen=True)
class Facts:
    count: int
    total: int
    relation: str | None = None

    def fields(self):
        fields = [
            ("\nVerified file count: ", str(self.count)),
            ("\nVerified total bytes: ", str(self.total)),
        ]
        if self.relation is not None:
            fields.append(("\nTotal compared to cap:", " " + self.relation))
        return fields


def measure(rows, cap=None):
    add = IntegerSum()
    total = add(rows)
    if cap is None:
        return Facts(len(rows), total)
    bound = add([cap])
    return Facts(
        len(rows),
        total,
        "below" if total < bound else "above" if total > bound else "equal",
    )


def swap(facts):
    """Evaluation only: choose a counterfactual *fact*, never an answer."""
    if facts.relation is None:
        if facts.count < 2:
            raise ValueError("cannot merge rows")
        return replace(facts, count=facts.count - 1)
    return replace(facts, relation="below" if facts.relation == "above" else "above")
