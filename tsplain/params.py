"""Parameter definitions: what a model accepts, its default, and how typed text is checked."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class ParamSpec:
    name: str
    label: str
    kind: str  # "int", "float", "choice", "bool", "int_or_auto"
    default: Any = None
    help: str = ""
    minimum: float | None = None
    maximum: float | None = None
    choices: list[Any] | None = None
    # Phrases in a request that set this parameter to a value, e.g. {"t": ["student t", "t distribution"]}
    phrases: dict[Any, list[str]] = field(default_factory=dict)
    # Other words a user may use for the parameter name itself ("lags" for "p").
    aliases: list[str] = field(default_factory=list)
    # Default that depends on the data (e.g. seasonal period from frequency): fn(context) -> value
    default_fn: Callable[[dict], Any] | None = None
    required: bool = False

    def coerce(self, raw: Any) -> Any:
        """Turn typed or spoken text into a valid value, or raise ValueError with a plain message."""
        if isinstance(raw, str):
            text = raw.strip()
        else:
            text = raw
        if self.kind == "bool":
            if isinstance(text, bool):
                return text
            low = str(text).lower()
            if low in {"1", "true", "yes", "y", "on"}:
                return True
            if low in {"0", "false", "no", "n", "off"}:
                return False
            raise ValueError(f"{self.label}: type yes or no")
        if self.kind == "choice":
            for choice in self.choices or []:
                if str(choice).lower() == str(text).lower():
                    return choice
            for value, words in self.phrases.items():
                if str(text).lower() in [w.lower() for w in words]:
                    return value
            raise ValueError(f"{self.label}: pick one of {', '.join(map(str, self.choices or []))}")
        if self.kind == "int_or_auto" and str(text).lower() == "auto":
            return "auto"
        if self.kind in {"int", "int_or_auto"}:
            try:
                as_float = float(text)
            except (TypeError, ValueError):
                extra = " or 'auto'" if self.kind == "int_or_auto" else ""
                raise ValueError(f"{self.label}: type a whole number{extra}") from None
            if not as_float.is_integer():
                raise ValueError(f"{self.label}: type a whole number")
            value: Any = int(as_float)
        elif self.kind == "float":
            try:
                value = float(str(text).rstrip("%"))
            except (TypeError, ValueError):
                raise ValueError(f"{self.label}: type a number") from None
        else:
            raise ValueError(f"unknown parameter kind {self.kind}")
        if self.minimum is not None and value < self.minimum:
            raise ValueError(f"{self.label}: must be at least {self.minimum:g}")
        if self.maximum is not None and value > self.maximum:
            raise ValueError(f"{self.label}: must be at most {self.maximum:g}")
        return value

    def default_for(self, context: dict) -> Any:
        if self.default_fn is not None:
            return self.default_fn(context)
        return self.default


# ---------------------------------------------------------------------------
# Shared parameters used by several models
# ---------------------------------------------------------------------------

def _default_horizon(ctx: dict) -> int:
    return {"M": 12, "Q": 4, "A": 5, "W": 13, "D": 30, "B": 22, "H": 24}.get(ctx.get("freq_family"), 10)


def _default_season(ctx: dict) -> int:
    return {"M": 12, "Q": 4, "W": 52, "D": 7, "B": 5, "H": 24}.get(ctx.get("freq_family"), 12)


def horizon() -> ParamSpec:
    return ParamSpec(
        "horizon", "Forecast horizon (steps)", "int", help="How many periods ahead to forecast.",
        minimum=1, maximum=10000, default_fn=_default_horizon,
        aliases=["horizon", "steps", "steps ahead", "periods ahead"],
    )


def confidence() -> ParamSpec:
    return ParamSpec(
        "confidence", "Interval level (%)", "float", default=95.0, minimum=50, maximum=99.9,
        help="Width of the forecast interval.", aliases=["confidence", "interval", "ci"],
    )


def seasonal_period() -> ParamSpec:
    return ParamSpec(
        "s", "Seasonal period", "int", minimum=2, maximum=400, default_fn=_default_season,
        help="Periods per season, e.g. 12 for monthly data with a yearly pattern.",
        aliases=["seasonal period", "season length", "period", "seasonality of", "s"],
    )
