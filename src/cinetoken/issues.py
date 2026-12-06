"""One-line diagnostics. Every issue renders to ~15 tokens so agents can fix without prose."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field as dc_field


@dataclass
class Issue:
    code: str  # E001, W101, I201 ...
    msg: str
    row: int = 0  # 1-based shot row; 0 = document / meta level
    field: str = ""
    value: str | None = None
    hints: list[str] = dc_field(default_factory=list)

    @property
    def level(self) -> str:
        return self.code[0]

    def render(self) -> str:
        loc = f"r{self.row}" if self.row else "meta"
        if self.field:
            loc += f".{self.field}"
        val = f' "{self.value}"' if self.value is not None else ""
        hint = f" → {'|'.join(self.hints)}" if self.hints else ""
        return f"{self.code} {loc}{val} {self.msg}{hint}"


def has_errors(issues: list[Issue]) -> bool:
    return any(i.level == "E" for i in issues)
