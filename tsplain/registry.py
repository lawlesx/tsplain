"""The model registry: every model tsplain can run, its parameters, and which library runs it.

To add a model, write a body function in tsplain/models/ and add a ModelSpec here.
The body function returns (imports, code). The code receives the selected data as
`y` (one series) or `Y` (several series) plus every parameter as an UPPERCASE
constant, and must define:

    model     the fitted results object (saved to the cache)
    forecast  DataFrame: one column per series, plus <name>_lower / <name>_upper when there is an interval
    history   DataFrame of the series as fitted, for the chart
    summary   text summary shown to the user
"""
from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from typing import Callable

from .models import multivariate, univariate, volatility
from .params import ParamSpec


@dataclass
class ModelSpec:
    key: str
    name: str
    about: str
    aliases: list[str]
    min_series: int
    max_series: int | None
    params: list[ParamSpec]
    body: Callable
    library: str
    # import name -> pip package, for "is it installed?" and `tsplain install`
    packages: dict[str, str] = field(default_factory=dict)
    # Languages that can run this model, in order of preference. Version 1 runs
    # Python only; R and Stata backends are planned (spec, version 3).
    languages: list[str] = field(default_factory=lambda: ["python"])
    example: str = ""

    def param(self, name: str) -> ParamSpec | None:
        for p in self.params:
            if p.name == name:
                return p
        return None

    def missing_packages(self) -> dict[str, str]:
        return {imp: pip for imp, pip in self.packages.items() if importlib.util.find_spec(imp) is None}

    def pick_language(self) -> tuple[str, str]:
        """Return (language, reason). Picks the first language whose libraries are installed."""
        for lang in self.languages:
            if lang == "python":
                missing = self.missing_packages()
                if not missing:
                    return "python", f"Python ({self.library})"
                return "python", f"Python ({self.library}) - not installed yet: pip install {' '.join(missing.values())}"
        return self.languages[0], self.languages[0]


MODELS: list[ModelSpec] = [
    ModelSpec(
        "arima", "ARIMA", "Forecasts one series from its own past values and past errors.",
        ["arima", "box jenkins", "box-jenkins", "autoregressive integrated moving average", "ar model", "ma model", "arma"],
        1, 1, univariate.ARIMA_PARAMS, univariate.arima_body, "statsmodels", {"statsmodels": "statsmodels"},
        example="forecast infl with ARIMA(1,0,1) for 8 quarters",
    ),
    ModelSpec(
        "sarima", "Seasonal ARIMA (SARIMA)", "ARIMA plus a repeating seasonal pattern, e.g. monthly data with a yearly cycle.",
        ["sarima", "seasonal arima", "sarimax", "seasonal box jenkins"],
        1, 1, univariate.SARIMA_PARAMS, univariate.sarima_body, "statsmodels", {"statsmodels": "statsmodels"},
        example="seasonal arima (1,1,1)(0,1,1)[12] on co2 for 36 months",
    ),
    ModelSpec(
        "auto_arima", "Auto ARIMA (order search)", "Tries many ARIMA orders and keeps the one with the lowest AIC or BIC.",
        ["auto arima", "auto-arima", "autoarima", "best arima", "choose the order", "pick the order", "select the order", "automatic arima"],
        1, 1, univariate.AUTO_ARIMA_PARAMS, univariate.auto_arima_body, "statsmodels", {"statsmodels": "statsmodels"},
        example="auto arima on inflation_yoy, forecast 24 months",
    ),
    ModelSpec(
        "ets", "Exponential smoothing (ETS / Holt-Winters)", "Smooths level, trend and seasonality; strong simple benchmark.",
        ["ets", "exponential smoothing", "holt winters", "holt-winters", "holt", "error trend seasonal", "simple smoothing"],
        1, 1, univariate.ETS_PARAMS, univariate.ets_body, "statsmodels", {"statsmodels": "statsmodels"},
        example="exponential smoothing on oil_price with damped additive trend, 12 months",
    ),
    ModelSpec(
        "theta", "Theta method", "A simple, robust forecasting method that does well in forecasting competitions.",
        ["theta"], 1, 1, univariate.THETA_PARAMS, univariate.theta_body, "statsmodels", {"statsmodels": "statsmodels"},
        example="theta forecast of co2 for 24 months",
    ),
    ModelSpec(
        "ucm", "Unobserved components (structural model)", "Splits a series into level, trend and seasonal parts that drift over time.",
        ["unobserved components", "ucm", "structural time series", "local level", "local linear trend", "state space trend", "kalman"],
        1, 1, univariate.UCM_PARAMS, univariate.ucm_body, "statsmodels", {"statsmodels": "statsmodels"},
        example="local level unobserved components model on volume, 10 years",
    ),
    ModelSpec(
        "var", "Vector autoregression (VAR)", "Forecasts several series that influence each other.",
        ["var", "vector autoregression", "vector auto regression", "vector autoregressive"],
        2, None, multivariate.VAR_PARAMS, multivariate.var_body, "statsmodels", {"statsmodels": "statsmodels"},
        example="VAR with 2 lags on inflation, interest_rate and oil_price, 8 steps ahead",
    ),
    ModelSpec(
        "vecm", "Vector error correction (VECM)", "A VAR for series that share a long-run relationship (cointegration).",
        ["vecm", "vector error correction", "error correction", "cointegration", "cointegrated", "johansen"],
        2, None, multivariate.VECM_PARAMS, multivariate.vecm_body, "statsmodels", {"statsmodels": "statsmodels"},
        example="VECM on lrm, lry, ibo and ide with 1 lag, rank auto, 8 steps",
    ),
    ModelSpec(
        "garch", "GARCH volatility", "Models and forecasts how volatile a series is (risk), e.g. daily returns.",
        ["garch", "egarch", "gjr", "arch model", "volatility", "conditional variance", "conditional heteroskedasticity"],
        1, 1, volatility.GARCH_PARAMS, volatility.garch_body, "arch", {"arch": "arch"},
        example="GARCH(1,1) volatility of return_pct with student t errors for 10 days",
    ),
]

REGISTRY: dict[str, ModelSpec] = {m.key: m for m in MODELS}


def get(key: str) -> ModelSpec:
    try:
        return REGISTRY[key]
    except KeyError:
        raise KeyError(f"unknown model '{key}'. Models: {', '.join(REGISTRY)}") from None


def find(text: str) -> ModelSpec | None:
    """Find a model by key, name or alias (exact, case-insensitive)."""
    low = text.strip().lower()
    for m in MODELS:
        if low in {m.key, m.name.lower(), *m.aliases}:
            return m
    return None
