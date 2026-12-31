"""Read a plain-language request into a model, series and settings. Works offline, no AI needed.

Examples it understands:
    forecast inflation for the next 8 quarters with ARIMA(2,1,1)
    VAR with 2 lags on inflation, interest rates and oil prices, 12 steps ahead
    seasonal arima (1,1,1)(0,1,1)[12] on co2 for 3 years
    GARCH(1,1) volatility of returns with student t errors for 10 days
    auto arima on unemployment, pick by BIC, 90% interval

Anything it can't read is left at a visible default or marked as needing input in the
outline; it never fills a gap silently. For freer wording, tsplain.llm_parser can ask
Claude instead (optional).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from . import registry
from .data import DataInfo

WORD_NUMBERS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "eighteen": 18, "twenty": 20, "twenty four": 24, "thirty": 30, "thirty six": 36,
    "forty": 40, "forty eight": 48, "fifty": 50, "sixty": 60, "a dozen": 12, "dozen": 12,
}

# (words a person says, fragments of column names that mean the same thing)
SYNONYMS: list[tuple[list[str], list[str]]] = [
    (["inflation", "cpi", "consumer price", "consumer prices", "price index"], ["infl", "inflation", "cpi", "dp"]),
    (["interest rate", "interest rates", "interest", "t-bill", "tbill", "treasury bill", "fed funds", "policy rate",
      "repo rate", "bond yield", "yield", "yields"], ["interest", "rate", "tbil", "fedfunds", "yield", "gs10", "ibo", "ide", "irl", "repo"]),
    (["gdp", "output", "income"], ["gdp", "lry", "output", "income"]),
    (["unemployment", "jobless"], ["unemp", "unrate", "jobless"]),
    (["oil", "fuel", "crude", "petrol", "energy price", "energy prices"], ["oil", "wti", "crude", "brent", "fuel", "coil"]),
    (["money", "money supply", "money demand", "m1", "m2"], ["m1", "m2", "money", "lrm"]),
    (["consumption", "spending"], ["cons"]),
    (["investment"], ["inv"]),
    (["exchange rate", "rupee", "dollar", "currency", "fx"], ["exin", "fx", "exchange", "rupee", "usd", "inr"]),
    (["returns", "return", "stock returns"], ["return", "ret"]),
    (["stock price", "closing price", "close", "index level"], ["close", "price"]),
    (["co2", "carbon"], ["co2"]),
    (["flow", "river", "volume"], ["volume", "flow"]),
]

UNIT_STEPS = {
    # (data frequency family, unit word) -> steps per unit
    ("M", "month"): 1, ("M", "quarter"): 3, ("M", "year"): 12,
    ("Q", "quarter"): 1, ("Q", "year"): 4,
    ("A", "year"): 1,
    ("W", "week"): 1, ("W", "year"): 52, ("W", "month"): 4,
    ("D", "day"): 1, ("D", "week"): 7, ("D", "month"): 30, ("D", "year"): 365,
    ("B", "day"): 1, ("B", "week"): 5, ("B", "month"): 21, ("B", "year"): 252,
    ("H", "hour"): 1, ("H", "day"): 24,
}


@dataclass
class ParsedRequest:
    model: str | None = None
    model_note: str = ""
    series: list[str] = field(default_factory=list)
    series_source: str = "request"
    series_note: str = ""
    params: dict[str, tuple[Any, str]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    source: str = "request"


_UNITS = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
for _t, _tv in (("twenty", 20), ("thirty", 30), ("forty", 40), ("fifty", 50), ("sixty", 60), ("seventy", 70),
                ("eighty", 80), ("ninety", 90)):
    WORD_NUMBERS.setdefault(_t, _tv)
    for _i, _u in enumerate(_UNITS, start=1):
        WORD_NUMBERS.setdefault(f"{_t} {_u}", _tv + _i)
        WORD_NUMBERS.setdefault(f"{_t}-{_u}", _tv + _i)
WORD_NUMBERS.update({"seventeen": 17, "nineteen": 19, "hundred": 100, "a hundred": 100, "one hundred": 100})


def _normalise(text: str) -> str:
    low = " " + text.lower().replace("’", "'") + " "
    for words, num in sorted(WORD_NUMBERS.items(), key=lambda kv: -len(kv[0])):
        low = re.sub(rf"(?<![a-z]){re.escape(words)}(?![a-z])", str(num), low)
    return low


def _find(phrase: str, text: str) -> re.Match | None:
    return re.search(rf"(?<![a-z0-9_]){re.escape(phrase)}(?![a-z0-9_])", text)


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------

def detect_model(text: str) -> tuple[str | None, str]:
    low = _normalise(text)
    # Two order tuples, e.g. (1,1,1)(0,1,1)[12] or x(0,1,1,12), mean seasonal ARIMA.
    if re.search(r"\(\s*\d+\s*,\s*\d+\s*,\s*\d+\s*\)\s*[x×]?\s*\(\s*\d+\s*,\s*\d+\s*,\s*\d+", low):
        return "sarima", "two (p,d,q) groups mean seasonal ARIMA"
    best: tuple[int, int, str, str] | None = None  # (-length, position, key, alias)
    for spec in registry.MODELS:
        for alias in {spec.key.replace("_", " "), spec.name.lower(), *spec.aliases}:
            m = _find(alias, low)
            if m:
                cand = (-len(alias), m.start(), spec.key, alias)
                if best is None or cand < best:
                    best = cand
    if best is None:
        return None, ""
    return best[2], f'you said "{best[3]}"'


# ---------------------------------------------------------------------------
# series
# ---------------------------------------------------------------------------

def detect_series(text: str, info: DataInfo, model_key: str | None) -> tuple[list[str], str, str]:
    """Return (columns, source, note)."""
    low = _normalise(text)
    cols = info.numeric_columns
    if not cols:
        return [], "needed", "the data has no numeric columns"
    found: list[tuple[int, str, str]] = []  # (position, column, how)
    # 1. Column names written out
    for c in cols:
        for form in {c.lower(), c.lower().replace("_", " ")}:
            m = _find(form, low)
            if m:
                found.append((m.start(), c, f'"{c}"'))
                break
    named = {c for _, c, _ in found}
    # 2. Everyday words mapped to column names
    for words, fragments in SYNONYMS:
        hits = [(m.start(), w) for w in words if (m := _find(w, low))]
        if not hits:
            continue
        pos, word = min(hits)
        if any(abs(pos - p) < len(word) + 2 for p, _, _ in found):
            continue  # this word already matched a column by name
        matches = []
        for frag in fragments:
            matches = [c for c in cols if frag in c.lower() and c not in named]
            if matches:
                break
        if matches:
            pick = matches[0]
            how = f'"{word}" read as {pick}' + (f" (also possible: {', '.join(matches[1:])})" if len(matches) > 1 else "")
            found.append((pos, pick, how))
            named.add(pick)
    found.sort()
    if re.search(r"\ball (?:the )?(?:columns|series|variables)\b", low) and not found:
        return list(cols), "request", "all numeric columns"
    if found:
        return [c for _, c, _ in found], "request", "; ".join(h for _, _, h in found)
    if len(cols) == 1:
        return list(cols), "detected", "the only numeric column"
    return [], "needed", "say which column(s): " + ", ".join(cols)


# ---------------------------------------------------------------------------
# settings
# ---------------------------------------------------------------------------

_NUM = r"(\d+(?:\.\d+)?)"
_TUPLE3 = r"\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)"


def detect_params(text: str, model_key: str, info: DataInfo) -> tuple[dict[str, tuple[Any, str]], list[str]]:
    spec = registry.get(model_key)
    low = _normalise(text)
    raw = " " + text.replace("’", "'") + " "
    out: dict[str, tuple[Any, str]] = {}
    notes: list[str] = []

    def put(name: str, value: Any, note: str) -> None:
        p = spec.param(name)
        if p is not None and name not in out:
            try:
                value = p.coerce(value)
            except ValueError:
                pass  # kept as said; the outline marks it as needing input
            out[name] = (value, note)

    # --- order tuples ---------------------------------------------------
    if model_key in {"arima", "sarima"}:
        m = re.search(r"(?:s?arima|sarimax)?\s*" + _TUPLE3, low)
        if m:
            for n, v in zip("pdq", m.groups()):
                put(n, int(v), f"from ({','.join(m.groups())})")
            rest = low[m.end():]
            s = re.match(r"\s*[x×]?\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*(?:,\s*(\d+))?\s*\)\s*(?:\[\s*(\d+)\s*\]|_\{?(\d+)\}?)?", rest)
            if s and model_key == "sarima":
                for n, v in zip(["sp", "sd", "sq"], s.groups()[:3]):
                    put(n, int(v), "from the seasonal (P,D,Q)")
                period = s.group(4) or s.group(5) or s.group(6)
                if period:
                    put("s", int(period), "from the seasonal order")
        m = re.search(r"(?:order\s*(?:of\s*)?\(?|(?<![a-z])s?arima\s+)\s*(\d+)[\s,]+(\d+)[\s,]+(\d+)(?![\d.])", low)
        if m:
            for n, v in zip("pdq", m.groups()):
                put(n, int(v), "from the order you gave")
        m = re.search(r"(?<![a-z])arma\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)", low)
        if m:
            put("p", int(m.group(1)), "from ARMA(p,q)")
            put("d", 0, "ARMA means no differencing")
            put("q", int(m.group(2)), "from ARMA(p,q)")
        m = re.search(r"(?<![a-z])ar\s*\(\s*(\d+)\s*\)", low)
        if m:
            put("p", int(m.group(1)), "from AR(p)")
            put("d", 0, "AR(p) means no differencing")
            put("q", 0, "AR(p) means no MA terms")
        m = re.search(r"(?<![a-z])ma\s*\(\s*(\d+)\s*\)", low)
        if m:
            put("q", int(m.group(1)), "from MA(q)")
    if model_key == "garch":
        m = re.search(r"(?:gjr|threshold)[- ]?garch\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)", low)
        if m:
            put("p", int(m.group(1)), "from GJR-GARCH(p,o,q)")
            put("o", int(m.group(2)), "from GJR-GARCH(p,o,q)")
            put("q", int(m.group(3)), "from GJR-GARCH(p,o,q)")
        m = re.search(r"garch\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)", low)
        if m:
            put("p", int(m.group(1)), "from GARCH(p,q)")
            put("q", int(m.group(2)), "from GARCH(p,q)")
    if model_key == "var":
        m = re.search(r"(?<![a-z])var\s*\(\s*(\d+)\s*\)", low)
        if m:
            put("lags", int(m.group(1)), "from VAR(p)")

    # --- seasonal P, D, Q written with capitals ------------------------
    if model_key == "sarima":
        for letter, name in (("P", "sp"), ("D", "sd"), ("Q", "sq")):
            m = re.search(rf"(?<![A-Za-z]){letter}\s*(?:=|:|of|is)\s*(\d+)", raw)
            if m:
                put(name, int(m.group(1)), f"you wrote {letter}={m.group(1)}")

    # --- name = value ----------------------------------------------------
    for p in spec.params:
        if p.kind in {"bool", "choice"}:
            continue  # set from phrases below, never from a nearby number
        names = [p.name.replace("_", " "), *p.aliases]
        for alias in sorted(set(names), key=len, reverse=True):
            if len(alias) == 1:
                source = raw if model_key == "sarima" else low  # p vs P matters for SARIMA
                pat = rf"(?<![A-Za-z0-9_]){re.escape(alias)}\s*(?:=|:|of|is)\s*{_NUM}"
                m = re.search(pat, source)
                if m:
                    put(p.name, m.group(1), f"you wrote {alias}={m.group(1)}")
                    break
                continue
            m = re.search(rf"(?<![a-z]){re.escape(alias)}\s*(?:=|:|of|is|equal to|equals|at)?\s*{_NUM}(?![\d.])(?!\s*%)", low)
            if m:
                put(p.name, m.group(1), f'you said "{m.group(0).strip()}"')
                break
            m = re.search(rf"{_NUM}\s+{re.escape(alias)}(?![a-z])", low)
            if m and alias not in {"period", "steps", "s"}:
                put(p.name, m.group(1), f'you said "{m.group(0).strip()}"')
                break
            if p.kind == "int_or_auto" and re.search(rf"(?:auto(?:matic)?|choose|pick|select)\w*\s+(?:the\s+)?{re.escape(alias)}", low):
                put(p.name, "auto", f'you asked to choose the {alias}')
                break
    # "N lags" for ARIMA means p
    if model_key in {"arima", "sarima"} and "p" not in out:
        m = re.search(r"(\d+)\s+lags?(?![a-z])", low)
        if m:
            put("p", int(m.group(1)), f'read "{m.group(0)}" as AR order p')

    # --- horizon --------------------------------------------------------
    if spec.param("horizon") is not None and "horizon" not in out:
        h = _horizon(low, info)
        if h:
            out["horizon"] = h

    # --- confidence -----------------------------------------------------
    if spec.param("confidence") is not None:
        m = re.search(r"(\d{2}(?:\.\d+)?)\s*(?:%|percent|per cent)", low)
        if m and 50 <= float(m.group(1)) < 100:
            put("confidence", float(m.group(1)), f"you said {m.group(0).strip()}")

    # --- choices and switches from phrases -------------------------------
    used: list[tuple[int, int]] = []
    phrase_list = []
    for p in spec.params:
        for value, words in p.phrases.items():
            for w in words:
                phrase_list.append((w, p, value))
    for w, p, value in sorted(phrase_list, key=lambda t: -len(t[0])):
        if p.name in out:
            continue
        m = _find(w, low)
        if m and not any(a < m.end() and m.start() < b for a, b in used):
            used.append((m.start(), m.end()))
            put(p.name, value, f'you said "{w}"')
    if model_key == "garch" and out.get("vol", (None,))[0] == "GJR-GARCH" and "o" not in out:
        notes.append("GJR-GARCH needs o of 1 or more; it is shown below for you to set.")
    return out, notes


def _horizon(low: str, info: DataInfo) -> tuple[int, str] | None:
    fam = info.freq_family
    unit_pat = r"(steps?|periods?|observations?|points?|months?|quarters?|years?|weeks?|days?|hours?)"
    patterns = [
        rf"(?:next|coming|following)\s+(\d+)\s+{unit_pat}",
        rf"(\d+)\s+(?:more\s+)?{unit_pat}(?:\s+ahead|\s+forward|\s+out)?",
        r"horizon\s*(?:of|=|:|is)?\s*(\d+)()",
        r"(\d+)\s*(?:-\s*)?(?:step|period)s?\s*(?:ahead|forecast)()",
        r"(\d+)\s+ahead()",
    ]
    for pat in patterns:
        for m in re.finditer(pat, low):
            n = int(m.group(1))
            unit = (m.group(2) or "step").rstrip("s")
            # "2 lags", "1 year of data" etc. aren't horizons
            after = low[m.end():m.end() + 12]
            if after.strip().startswith(("of data", "of history", "lag")):
                continue
            if unit in {"step", "period", "observation", "point"}:
                return n, f'you said "{m.group(0).strip()}"'
            per = UNIT_STEPS.get((fam, unit))
            if per:
                steps = n * per
                note = f'you said "{m.group(0).strip()}"'
                if per != 1:
                    note += f" = {steps} steps of this data"
                return steps, note
            if fam:
                return n, f'you said "{m.group(0).strip()}" but the data isn\'t {unit}ly; used {n} steps - check this'
            return n, f'you said "{m.group(0).strip()}"; used {n} steps'
    return None


def parse(text: str, info: DataInfo) -> ParsedRequest:
    out = ParsedRequest()
    key, note = detect_model(text)
    out.model, out.model_note = key, note
    if key is None:
        out.notes.append("I couldn't tell which model you want. Set it with model=..., e.g. model=arima.")
    out.series, out.series_source, out.series_note = detect_series(text, info, key)
    if key is not None:
        out.params, extra = detect_params(text, key, info)
        out.notes.extend(extra)
    return out
