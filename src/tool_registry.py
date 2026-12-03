from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class StrictArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class CalculateArgs(StrictArgs):
    operation: Literal["add", "subtract", "multiply", "divide"]
    a: float = Field(ge=-1_000_000, le=1_000_000)
    b: float = Field(ge=-1_000_000, le=1_000_000)


class ReadNoteArgs(StrictArgs):
    path: str = Field(min_length=1, max_length=120)
    max_chars: int = Field(ge=1, le=5000)


def calculate(args: CalculateArgs) -> dict[str, float]:
    if args.operation == "add":
        value = args.a + args.b
    elif args.operation == "subtract":
        value = args.a - args.b
    elif args.operation == "multiply":
        value = args.a * args.b
    else:
        if args.b == 0:
            raise ValueError("division_by_zero")
        value = args.a / args.b

    if not math.isfinite(value):
        raise ArithmeticError("non_finite_result")
    return {"value": value}


class SecurityError(Exception):
    pass


DATA_ROOT = (Path(__file__).resolve().parent / "data").resolve()


def resolve_under(root: Path, relative: str) -> Path:
    root = root.resolve()
    supplied = Path(relative)
    if supplied.is_absolute():
        raise SecurityError("absolute_path")
    candidate = (root / supplied).resolve()
    if not candidate.is_relative_to(root):
        raise SecurityError("path_traversal")
    return candidate


def read_note(args: ReadNoteArgs) -> dict[str, Any]:
    path = resolve_under(DATA_ROOT, args.path)
    if path.suffix.lower() not in {".txt", ".md"}:
        raise SecurityError("extension_not_allowed")
    if not path.is_file():
        raise FileNotFoundError(path.name)

    with path.open("r", encoding="utf-8", errors="replace") as file:
        sample = file.read(args.max_chars + 1)
    return {
        "path": str(path.relative_to(DATA_ROOT)),
        "content": sample[:args.max_chars],
        "truncated": len(sample) > args.max_chars,
    }





@dataclass(frozen=True) 
class ToolSpec:
    name: str
    description: str
    args_model: type[StrictArgs] # CalculateArgs
    handler: Callable[[Any], dict[str, Any]] 



REGISTRY: dict[str, ToolSpec] = {
    "calculate": ToolSpec(
        name="calculate",
        description="Oblicz jedną z czterech operacji arytmetycznych na dwóch liczbach.",
        args_model=CalculateArgs,
        handler=calculate
    ),
    "read_note": ToolSpec(
        name="read_note",
        description="Czyta plik .txt lub .md z katalogu danych kursu.",
        args_model=ReadNoteArgs,
        handler=read_note
    ),
}


class ToolCall(StrictArgs):
    name: str = Field(min_length=1, max_length=80)
    arguments: dict[str, Any]


class ToolResult(BaseModel):
    ok: bool
    tool: str
    data: dict[str, Any] | None = None
    error_category: str | None = None
    public_message: str | None = None


def dispatch(raw_call: object) -> ToolResult:
    try:
        call = ToolCall.model_validate(raw_call)
    except ValidationError:
        return ToolResult(
            ok=False, tool="", error_category="validation",
            public_message="Wywołanie narzędzia ma niepoprawną strukturę.",
        )

    spec = REGISTRY.get(call.name)
    if spec is None:
        return ToolResult(
            ok=False, tool=call.name, error_category="security_blocked",
            public_message="Narzędzie nie jest dozwolone.",
        )
    try:
        args = spec.args_model.model_validate(call.arguments)
    except ValidationError:
        return ToolResult(
            ok=False, tool=call.name, error_category="validation",
            public_message="Argumenty narzędzia są niepoprawne.",
        )

    try:
        return ToolResult(ok=True, tool=call.name, data=spec.handler(args))
    except SecurityError:
        return ToolResult(
            ok=False, tool=call.name, error_category="security_blocked",
            public_message="Operacja została zablokowana.",
        )
    except Exception:
        return ToolResult(
            ok=False, tool=call.name, error_category="tool_error",
            public_message="Narzędzie nie wykonało operacji.",
        )
        