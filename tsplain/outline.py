"""The outline: everything a run will use, shown to the user and editable before anything runs.

Rules from the spec:
  * Never run a model before the user confirms the outline.
  * Never silently guess: every value carries where it came from (your request, a default,
    detected from the data, typed by you), so defaults are always visible.
  * Numbers can always be typed, so speech or parsing errors can be corrected.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from . import registry
from .data import FREQ_LABELS, DataInfo, freq_family, inspect, read_table

SOURCE_LABELS = {
    "request": "from your request",
    "claude": "from your request (read by Claude)",
    "default": "default - check this",
    "detected": "detected from the data",
    "typed": "typed by you",
    "needed": "NEEDS YOUR INPUT",
}


@dataclass
class Field:
    value: Any
    source: str
    note: str = ""

    def describe(self) -> str:
        label = SOURCE_LABELS.get(self.source, self.source)
        return f"{label}{': ' + self.note if self.note else ''}"


@dataclass
class Outline:
    request: str
    data_path: Path
    info: DataInfo
    model: Field
    series: Field
    date_column: Field
    frequency: Field
    missing: Field
    params: dict[str, Field] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    confirmed: bool = False

    # ------------------------------------------------------------------
    # construction
    # ------------------------------------------------------------------
    @classmethod
    def create(cls, request: str, data_path: str | Path, parsed: "Any" = None) -> "Outline":
        """Build an outline from a request and a parse result (see tsplain.parser)."""
        info = inspect(data_path)
        o = cls(
            request=request,
            data_path=Path(data_path),
            info=info,
            model=Field(None, "needed", "say which model, e.g. ARIMA or VAR"),
            series=Field([], "needed", "say which column(s) to model"),
            date_column=Field(info.date_column, "detected" if info.date_column else "detected",
                              "" if info.date_column else "no date column found; rows are used in order"),
            frequency=Field(info.freq, "detected", info.freq_note),
            missing=Field("interpolate", "default",
                          "no missing values" if not info.missing else f"missing values found: {info.missing}"),
        )
        if parsed is not None:
            o._apply_parsed(parsed)
        return o

    def _context(self) -> dict:
        return {"freq_family": freq_family(self.frequency.value)}

    def _apply_parsed(self, parsed) -> None:
        src = getattr(parsed, "source", "request")
        if parsed.model:
            self.model = Field(parsed.model, src, parsed.model_note)
        if parsed.series:
            self.series = Field(parsed.series, src if parsed.series_source != "detected" else "detected", parsed.series_note)
        self._reset_params()
        spec = self.spec
        for name, (value, note) in parsed.params.items():
            p = spec.param(name) if spec else None
            if p is None:
                self.notes.append(f"Ignored '{name}' from the request: {self.spec_name} has no such setting.")
                continue
            try:
                self.params[name] = Field(p.coerce(value), src, note)
            except ValueError as exc:
                self.params[name] = Field(p.default_for(self._context()), "needed", f"couldn't use '{value}': {exc}")
        self.notes.extend(parsed.notes)

    @property
    def spec(self):
        return registry.REGISTRY.get(self.model.value) if self.model.value else None

    @property
    def spec_name(self) -> str:
        return self.spec.name if self.spec else "no model"

    def _reset_params(self, keep: dict[str, Field] | None = None) -> None:
        spec = self.spec
        old = keep if keep is not None else {}
        self.params = {}
        if spec is None:
            return
        ctx = self._context()
        for p in spec.params:
            kept = old.get(p.name)
            if kept is not None and kept.source in {"request", "claude", "typed"}:
                try:
                    self.params[p.name] = Field(p.coerce(kept.value), kept.source, kept.note)
                    continue
                except ValueError:
                    pass
            value = p.default_for(ctx)
            note = p.help
            if p.default_fn is not None and ctx.get("freq_family"):
                note = f"from {FREQ_LABELS.get(ctx['freq_family'])} data. {p.help}".strip()
            self.params[p.name] = Field(value, "default", note)

    # ------------------------------------------------------------------
    # editing
    # ------------------------------------------------------------------
    def set(self, name: str, raw: Any) -> str:
        """Change one value by name. Returns a short confirmation; raises ValueError if invalid."""
        key = name.strip()
        low = key.lower()
        self.confirmed = False
        if low == "model":
            spec = registry.find(str(raw)) or registry.REGISTRY.get(str(raw).strip().lower())
            if spec is None:
                raise ValueError(f"unknown model '{raw}'. Models: {', '.join(registry.REGISTRY)}")
            old = self.params
            self.model = Field(spec.key, "typed")
            self._reset_params(keep=old)
            return f"model = {spec.name}"
        if low in {"series", "columns", "column"}:
            names = [s.strip() for s in str(raw).replace(";", ",").split(",") if s.strip()]
            resolved = []
            for n in names:
                match = next((c for c in self.info.columns if c.lower() == n.lower()), None)
                if match is None:
                    raise ValueError(f"no column '{n}'. Columns: {', '.join(self.info.numeric_columns)}")
                resolved.append(match)
            self.series = Field(resolved, "typed")
            return f"series = {', '.join(resolved)}"
        if low in {"date", "date_column"}:
            if str(raw).lower() in {"none", ""}:
                self.date_column = Field(None, "typed", "rows used in order")
                self.frequency = Field(None, "typed")
                return "date column = none"
            match = next((c for c in self.info.columns if c.lower() == str(raw).lower()), None)
            if match is None:
                raise ValueError(f"no column '{raw}'")
            self.date_column = Field(match, "typed")
            return f"date column = {match}"
        if low in {"frequency", "freq"}:
            value = None if str(raw).lower() in {"none", ""} else str(raw).strip()
            if value is not None:
                try:
                    pd.tseries.frequencies.to_offset(value)
                except ValueError:
                    raise ValueError("frequency: use a pandas code like MS (monthly), QS (quarterly), YS (annual), W, D, B, or none") from None
            self.frequency = Field(value, "typed")
            self._refresh_defaults()
            return f"frequency = {value}"
        if low in {"missing", "missing_values"}:
            value = str(raw).strip().lower()
            if value not in {"interpolate", "drop"}:
                raise ValueError("missing: interpolate or drop")
            self.missing = Field(value, "typed")
            return f"missing = {value}"
        spec = self.spec
        if spec is None:
            raise ValueError("pick a model first, e.g. model=arima")
        pname = self._param_name(key)
        p = spec.param(pname)
        value = p.coerce(raw)
        self.params[pname] = Field(value, "typed")
        return f"{p.label} = {value}"

    def _param_name(self, key: str) -> str:
        spec = self.spec
        names = [p.name for p in spec.params]
        if key in names:
            return key
        # Seasonal orders are written P, D, Q by economists.
        if spec.key == "sarima" and key in {"P", "D", "Q"}:
            return {"P": "sp", "D": "sd", "Q": "sq"}[key]
        low = key.lower().replace("-", " ").replace("_", " ")
        for p in spec.params:
            if low == p.name.replace("_", " ") or low == p.label.lower() or low in p.aliases:
                return p.name
        raise ValueError(f"{spec.name} has no setting '{key}'. Settings: {', '.join(names)}")

    def _refresh_defaults(self) -> None:
        spec = self.spec
        if spec is None:
            return
        ctx = self._context()
        for p in spec.params:
            f = self.params.get(p.name)
            if p.default_fn is not None and f is not None and f.source == "default":
                self.params[p.name] = Field(p.default_for(ctx), "default", f.note)

    def confirm(self) -> None:
        problems = self.problems()
        if problems:
            raise ValueError("can't confirm yet:\n  - " + "\n  - ".join(problems))
        self.confirmed = True

    # ------------------------------------------------------------------
    # checks
    # ------------------------------------------------------------------
    def values(self) -> dict[str, Any]:
        return {k: f.value for k, f in self.params.items()}

    def problems(self) -> list[str]:
        out = []
        spec = self.spec
        if spec is None:
            out.append("Pick a model, e.g. model=arima. Options: " + ", ".join(registry.REGISTRY))
            return out
        cols = self.series.value or []
        if not cols:
            out.append(f"Pick the column(s) to model, e.g. series={','.join(self.info.numeric_columns[:2])}")
        for c in cols:
            if c not in self.info.numeric_columns:
                out.append(f"Column '{c}' isn't numeric or isn't in the data.")
        if cols and len(cols) < spec.min_series:
            out.append(f"{spec.name} needs at least {spec.min_series} series; you have {len(cols)}.")
        if spec.max_series is not None and len(cols) > spec.max_series:
            out.append(f"{spec.name} takes {spec.max_series} series; you have {len(cols)} ({', '.join(cols)}). "
                       "Pick one with series=..., or use VAR for several.")
        missing_pkgs = spec.missing_packages()
        if missing_pkgs:
            out.append(f"{spec.name} needs {', '.join(missing_pkgs.values())}: run `tsplain install {spec.key}`.")
        for name, f in self.params.items():
            if f.source == "needed":
                out.append(f"{spec.param(name).label}: {f.note or 'needs a value'}")
        v = self.values()
        if spec.key == "garch" and v.get("vol") == "GJR-GARCH" and v.get("o", 0) < 1:
            out.append("GJR-GARCH needs the asymmetry order o of 1 or more (type o=1).")
        uses_season = (spec.key in {"sarima"}) or (spec.key == "ets" and v.get("seasonal") != "none") \
            or (spec.key == "theta" and v.get("deseasonalize")) or (spec.key == "ucm" and v.get("seasonal"))
        if uses_season and v.get("s") and v["s"] * 2 > self.info.n_rows:
            out.append(f"Seasonal period {v['s']} is too long for {self.info.n_rows} rows.")
        if cols and not out:
            try:
                df = read_table(self.data_path)
                if spec.key == "ets" and "mul" in {v.get("error"), v.get("trend"), v.get("seasonal")} and (df[cols[0]] <= 0).any():
                    out.append("Multiplicative ETS needs all values above zero; use add instead.")
                if spec.key == "garch" and v.get("returns") == "log difference" and (df[cols[0]] <= 0).any():
                    out.append("Log returns need all values above zero.")
            except Exception:  # data problems surface at run time with a clear message
                pass
        if v.get("horizon") is not None and self.info.n_rows < 10:
            out.append("The data has fewer than 10 rows; that's too short to model.")
        return out

    # ------------------------------------------------------------------
    # display
    # ------------------------------------------------------------------
    def render(self) -> str:
        spec = self.spec
        freq = self.frequency.value
        lines = ["OUTLINE - nothing runs until you confirm", ""]
        lines.append(f"  Data        {self.info.describe()}")
        lines.append(f"  Date        {self.date_column.value or 'none'}  ({self.date_column.describe()})")
        lines.append(f"  Frequency   {freq or 'none'} {('= ' + FREQ_LABELS.get(freq_family(freq), '')) if freq else ''}  ({self.frequency.describe()})")
        series = ", ".join(self.series.value) if self.series.value else "?"
        lines.append(f"  Series      {series}  ({self.series.describe()})")
        lines.append(f"  Missing     {self.missing.value}  ({self.missing.describe()})")
        lines.append(f"  Model       {spec.name if spec else '?'}  ({self.model.describe()})")
        if spec:
            lines.append(f"  Language    {spec.pick_language()[1]}")
            lines.append("  Settings")
            width = max(len(p.label) for p in spec.params)
            for p in spec.params:
                f = self.params[p.name]
                lines.append(f"    {p.name:<13} {p.label:<{width}}  {str(f.value):<10} {f.describe()}")
        if self.notes:
            lines.append("")
            lines.extend(f"  Note: {n}" for n in self.notes)
        problems = self.problems()
        lines.append("")
        if problems:
            lines.append("  Before this can run:")
            lines.extend(f"    - {p}" for p in problems)
        else:
            lines.append("  Ready. Change anything with name=value (e.g. horizon=24), or type run to confirm.")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        spec = self.spec
        return {
            "request": self.request,
            "data": str(self.data_path),
            "date_column": self.date_column.value,
            "frequency": self.frequency.value,
            "series": self.series.value,
            "missing": self.missing.value,
            "model": self.model.value,
            "language": spec.pick_language()[0] if spec else None,
            "params": {k: {"value": f.value, "source": f.source} for k, f in self.params.items()},
            "confirmed": self.confirmed,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, default=str)
