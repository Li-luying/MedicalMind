"""Keep textual tool protocol fragments out of generated messages and callbacks."""

import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass


@dataclass
class OutputStats:
    retries: int = 0
    recovered: int = 0


# Child tasks inherit the counter for the current turn, never another conversation.
output_stats: ContextVar[OutputStats | None] = ContextVar("output_stats", default=None)


@contextmanager
def track_output() -> Iterator[OutputStats]:
    stats = OutputStats()
    token = output_stats.set(stats)
    try:
        yield stats
    finally:
        output_stats.reset(token)


# Only native tool_calls are executable. A prose imitation may contain invented tool
# results, so do not resume emitting after a closing tag, even if it looks balanced.
_NAMES = (
    "calls",
    "invoke",
    "invokes",
    "parameter",
    "parameters",
    "function_call",
    "function_calls",
    "tool_call",
    "tool_calls",
    "function_result",
    "function_results",
    "tool_result",
    "tool_results",
    "result",
)
_PREFIXES = frozenset(word[:i] for word in _NAMES for i in range(len(word) + 1))
_TAG = re.compile(r"<\s*/?\s*([a-z_]+)(?=[\s/>])", re.IGNORECASE | re.ASCII)
_DSML = ("｜dsml｜", "|dsml|")


class ToolMarkupGuard:
    """Emit normal text immediately, retaining only a possible partial tag."""

    def __init__(self) -> None:
        self.blocked = False
        self._pending = ""

    def feed(self, text: str) -> str:
        if self.blocked:
            return ""
        data, self._pending = self._pending + text, ""
        start = data.find("<")
        while start != -1:
            tag = _TAG.match(data, start)
            if tag and tag[1].lower() in _NAMES:
                self.blocked = True
                return data[:start]
            # Bound lookahead even when a model emits many '<' characters.
            tail = (
                data[start + 1 : start + 98].lstrip().removeprefix("/").lstrip().lower()
            )
            if tail.startswith(_DSML):
                self.blocked = True
                return data[:start]
            if tail in _PREFIXES or any(s.startswith(tail) for s in _DSML):
                if len(data) - start > 96:
                    self.blocked = True
                else:
                    self._pending = data[start:]
                return data[:start]
            start = data.find("<", start + 1)
        return data

    def finish(self) -> str:
        """A lone comparison sign is valid. A truncated protocol prefix is not."""
        text, self._pending = self._pending, ""
        if len(text[1:].strip().removeprefix("/").strip()) >= 3:
            self.blocked = True
            return ""
        return text

    def complete(self, text: str | None) -> str | None:
        result = self.feed(text or "") + self.finish()
        if self.blocked:
            return None
        return result.strip() or None
