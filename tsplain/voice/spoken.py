"""What gets said aloud, and how spoken changes are understood."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .. import parser, registry
from ..outline import Outline

SEASONAL_LETTERS = {"seasonal p": "sp", "seasonal d": "sd", "seasonal q": "sq", "capital p": "sp", "capital d": "sd",
                    "capital q": "sq", "big p": "sp", "big d": "sd", "big q": "sq"}
NAME_WORDS = {
    "forecast horizon": "horizon", "horizon": "horizon", "steps": "horizon", "steps ahead": "horizon",
    "confidence": "confidence", "confidence level": "confidence", "interval": "confidence", "interval level": "confidence",
    "ar order": "p", "ar": "p", "ma order": "q", "ma": "q", "differencing": "d", "difference order": "d",
    "lag": "lags", "lags": "lags", "number of lags": "lags", "rank": "rank", "cointegration rank": "rank",
    "season length": "s", "seasonal period": "s", "period": "s", "distribution": "dist", "error distribution": "dist",
    "model": "model", "series": "series", "columns": "series", "column": "series", "variables": "series",
    "frequency": "frequency", "missing values": "missing", "missing": "missing",
}
UNIT_WORDS = r"\s*(?:steps?|periods?|quarters?|months?|years?|days?|weeks?|percent|per cent|%|lags?)\.?$"


def _say_number(x) -> str:
    if isinstance(x, float) and x.is_integer():
        x = int(x)
    if isinstance(x, float):
        return f"{x:.3g}"
    return str(x)


def outline_speech(o: Outline) -> str:
    spec = o.spec
    if spec is None:
        return "I couldn't tell which model you want. Say, for example, ARIMA, VAR or GARCH."
    v = o.values()
    series = " and ".join(s.replace("_", " ") for s in (o.series.value or [])) or "no series yet"
    parts = [f"{spec.name.split(' (')[0]} on {series}."]
    if spec.key in {"arima", "sarima"}:
        parts.append(f"Order {v['p']}, {v['d']}, {v['q']}.")
    if spec.key == "sarima":
        parts.append(f"Seasonal order {v['sp']}, {v['sd']}, {v['sq']}, every {v['s']} periods.")
    if "lags" in v:
        parts.append(f"Lags {v['lags']}.")
    if "rank" in v:
        parts.append(f"Rank {v['rank']}.")
    if spec.key == "garch":
        parts.append(f"{v['vol']} {v['p']}, {v['q']} with {v['dist']} errors.")
    if "horizon" in v:
        parts.append(f"Horizon {v['horizon']} steps.")
    if "confidence" in v:
        parts.append(f"{_say_number(v['confidence'])} percent interval.")
    defaults = [spec.param(n).label.lower() for n, f in o.params.items() if f.source == "default"]
    if defaults:
        parts.append(f"{len(defaults)} settings are defaults, shown on screen.")
    problems = o.problems()
    if problems:
        parts.append("Before it can run: " + problems[0].split(". Options")[0].rstrip(".") + ".")
    else:
        parts.append("Say run to confirm, or change a setting.")
    return " ".join(parts)


def result_speech(result) -> str:
    fc = result.forecast
    names = [c for c in fc.columns if not c.endswith(("_lower", "_upper"))][:3]
    parts = ["Done."]
    for n in names:
        last = fc[n].iloc[-1]
        text = f"{n.replace('_', ' ')}: next {_say_number(round(float(fc[n].iloc[0]), 3))}, then {_say_number(round(float(last), 3))} at step {len(fc)}"
        if f"{n}_lower" in fc:
            text += f", between {_say_number(round(float(fc[n + '_lower'].iloc[-1]), 3))} and {_say_number(round(float(fc[n + '_upper'].iloc[-1]), 3))}"
        parts.append(text + ".")
    if result.warnings:
        parts.append(f"The model gave {len(result.warnings)} warning{'s' if len(result.warnings) > 1 else ''}, shown on screen.")
    if result.analysis is not None:
        parts.append(result.analysis.spoken())
    return " ".join(parts)


@dataclass
class Command:
    kind: str  # "run", "quit", "show", "set", "request", "unclear"
    heard: str
    edits: list[tuple[str, str]] = field(default_factory=list)
    message: str = ""


def _resolve_name(name: str, o: Outline) -> str | None:
    name = re.sub(r"^(?:the|a)\s+", "", name.strip().lower())
    if name in SEASONAL_LETTERS and o.spec and o.spec.key == "sarima":
        return SEASONAL_LETTERS[name]
    if name in NAME_WORDS:
        candidate = NAME_WORDS[name]
        if candidate in {"model", "series", "frequency", "missing"} or (o.spec and o.spec.param(candidate)):
            return candidate
    if o.spec:
        try:
            return o._param_name(name)
        except ValueError:
            return None
    return None


def _clean_value(name: str, value: str, o: Outline) -> str:
    value = value.strip().strip(".").strip()
    value = re.sub(r"(\d+)\s+point\s+(\d+)", r"\1.\2", value)
    if name == "series":
        cols, _, _ = parser.detect_series(value, o.info, None)
        return ",".join(cols) if cols else value.replace(" and ", ",")
    if name == "model":
        found, _ = parser.detect_model(value)
        return found or value
    value = re.sub(UNIT_WORDS, "", value).strip()
    if o.spec and (p := o.spec.param(name)) is not None and p.kind == "choice":
        low = value.lower()
        if any(str(c).lower() == low for c in p.choices or []):
            return value
        for choice, words in p.phrases.items():
            if low in [w.lower() for w in words]:
                return str(choice)
        for choice, words in p.phrases.items():
            if any(low in w.lower() or w.lower() in low for w in words):
                return str(choice)
    return value


def interpret(text: str, o: Outline) -> Command:
    heard = text.strip()
    low = parser._normalise(heard).strip().strip(".!?").strip()
    low = re.sub(r"(\d+)\s+point\s+(\d+)", r"\1.\2", low)
    if re.fullmatch(r"(?:ok(?:ay)?[, ]+)?(?:yes[, ]+)?(?:run(?: it)?|go(?: ahead)?|confirm|do it|start)(?: please)?", low):
        return Command("run", heard)
    if re.fullmatch(r"(?:quit|exit|stop|bye|goodbye)(?: please)?", low):
        return Command("quit", heard)
    if re.fullmatch(r"(?:show|read|repeat|say)(?: me)?(?: the)?(?: outline| it| that)?(?: again)?(?: please)?", low):
        return Command("show", heard)
    edits: list[tuple[str, str]] = []
    pieces = re.split(r",|;|\band (?=(?:set|change|make|use)\b)|\band then\b", low)
    for piece in pieces:
        piece = re.sub(r"^\s*(?:and\s+|please\s+|then\s+)?(?:set|change|make|use|put)?\s*", "", piece).strip()
        if not piece:
            continue
        mm = re.match(r"(?:the\s+)?model\s+(?:to\s+)?(?P<val>.+)$|(?:an?\s+)?(?P<val2>[a-z -]+?)\s+model$", piece)
        if mm and parser.detect_model(mm.group("val") or mm.group("val2") or "")[0]:
            edits.append(("model", parser.detect_model(mm.group("val") or mm.group("val2"))[0]))
            continue
        m = re.match(r"(?P<name>[a-z' ]+?)\s+(?:to|=|equal to|equals|as|at|is)\s+(?P<val>.+)$", piece)
        if not m:
            m = re.match(r"(?P<name>[a-z' ]+?)\s+(?P<val>-?\d+(?:\.\d+)?(?:\s*%| percent)?)$", piece)
        if not m:
            m = re.match(r"(?P<val>\d+(?:\.\d+)?)\s*(?:%|percent|per cent)\s*(?:interval|confidence)?$", piece)
            if m:
                edits.append(("confidence", m.group("val")))
                continue
            m = re.match(r"(?P<val>\d+)\s+(?:steps?|periods?|quarters?|months?|years?|days?)(?:\s+ahead)?$", piece)
            if m and o.spec and o.spec.param("horizon"):
                edits.append(("horizon", m.group("val")))
                continue
            edits = []
            break
        name = _resolve_name(m.group("name"), o)
        if name is None:
            edits = []
            break
        edits.append((name, _clean_value(name, m.group("val"), o)))
    if edits:
        return Command("set", heard, edits)
    model, _ = parser.detect_model(heard)
    if model is not None or len(low.split()) >= 4:
        return Command("request", heard)
    names = ", ".join(registry.REGISTRY)
    return Command("unclear", heard, message=f"I heard '{heard}' but couldn't match it to a setting. "
                                              f"Try 'set horizon to 12', or name a model ({names}).")
