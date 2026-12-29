"""Optional: let Claude read the request instead of the offline rules.

Off by default. Turn on with:
    export TSPLAIN_PARSER=claude
    ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
    uv sync --extra llm        # or: pip install 'tsplain[llm]'

What is sent: the request text, the column names, the number of rows and the data
frequency. No data values ever leave the machine. Claude only fills in the outline;
the user still sees every value and confirms before anything runs, exactly as with
the offline parser.
"""
from __future__ import annotations

import json
import os

from . import registry
from .data import FREQ_LABELS, DataInfo
from .parser import ParsedRequest

DEFAULT_MODEL = "claude-opus-5-6"


def enabled() -> bool:
    return os.environ.get("TSPLAIN_PARSER", "").strip().lower() == "claude"


def _catalog() -> str:
    lines = []
    for spec in registry.MODELS:
        lines.append(f"- {spec.key}: {spec.name}. {spec.about} Series: {spec.min_series}"
                     f"{'+' if spec.max_series is None else ''}.")
        for p in spec.params:
            extra = f" choices={p.choices}" if p.choices else ""
            lines.append(f"    {p.name} ({p.kind}{extra}): {p.label}. {p.help}")
    return "\n".join(lines)


SYSTEM = """You turn an economist's plain-language request into settings for a time series tool.
Only fill in what the request actually says. Leave out any setting the person did not state or
clearly imply; the tool shows defaults for those and the person checks them. Never invent a model,
column or number. If the model is unclear, return "none" for model.
Map everyday words to column names only when the match is clear (e.g. "inflation" -> "infl").
Convert horizons in calendar units to steps of the data's frequency (e.g. "2 years" of quarterly data -> 8).
Write every setting value as text, e.g. "2", "auto", "true", "add".

Models and their settings:
{catalog}"""


def _schema(info: DataInfo) -> dict:
    return {
        "type": "object",
        "properties": {
            "model": {"type": "string", "enum": [*registry.REGISTRY.keys(), "none"]},
            "series": {"type": "array", "items": {"type": "string", "enum": list(info.numeric_columns) or ["none"]}},
            "settings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}, "value": {"type": "string"}},
                    "required": ["name", "value"],
                    "additionalProperties": False,
                },
            },
            "note": {"type": "string"},
        },
        "required": ["model", "series", "settings", "note"],
        "additionalProperties": False,
    }


def parse(text: str, info: DataInfo) -> ParsedRequest:
    import anthropic

    client = anthropic.Anthropic()
    freq = FREQ_LABELS.get(info.freq_family, "unknown")
    user = (
        f"Request: {text}\n\n"
        f"Data columns (numeric): {', '.join(info.numeric_columns)}\n"
        f"Rows: {info.n_rows}. Frequency: {freq}."
    )
    response = client.beta.messages.create(
        model=os.environ.get("TSPLAIN_CLAUDE_MODEL", DEFAULT_MODEL),
        max_tokens=4000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        system=SYSTEM.format(catalog=_catalog()),
        messages=[{"role": "user", "content": user}],
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": _schema(info)}},
    )
    if response.stop_reason != "end_turn":
        raise RuntimeError(f"no usable answer ({response.stop_reason})")
    raw = next(b.text for b in reversed(response.content) if b.type == "text")
    data = json.loads(raw)

    out = ParsedRequest(source="claude")
    model = data.get("model")
    if model and model != "none" and model in registry.REGISTRY:
        out.model, out.model_note = model, "chosen by Claude from your wording"
    else:
        out.notes.append("Claude couldn't tell which model you want. Set it with model=...")
    series = [s for s in data.get("series", []) if s in info.numeric_columns]
    if series:
        out.series, out.series_source, out.series_note = series, "claude", "matched by Claude"
    else:
        out.series_source, out.series_note = "needed", "say which column(s): " + ", ".join(info.numeric_columns)
    for item in data.get("settings", []):
        out.params[item["name"]] = (item["value"], "")
    if data.get("note"):
        out.notes.append(f"Claude: {data['note']}")
    return out
