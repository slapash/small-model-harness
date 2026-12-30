"""Plug-in cartridge framework for frozen small language models (LFM3-1.7B)."""
from .base import (
    Action,
    Cartridge,
    CartridgeSpec,
    FailureRecord,
    StepTrace,
    TaskOutcome,
    ToolResult,
    summarize_failures,
)

__all__ = [
    "Action",
    "Cartridge",
    "CartridgeSpec",
    "FailureRecord",
    "StepTrace",
    "TaskOutcome",
    "ToolResult",
    "summarize_failures",
]
