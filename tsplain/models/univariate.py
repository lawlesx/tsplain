"""Single-series models: ARIMA, SARIMA, auto ARIMA, ETS, Theta, unobserved components."""
from __future__ import annotations

from textwrap import dedent

from ..params import ParamSpec, confidence, horizon, seasonal_period

# Shared tail for statsmodels results that have get_forecast().
_FORECAST_TAIL = dedent(
    """
    fc = model.get_forecast(steps=HORIZON)
    ci = fc.conf_int(alpha=ALPHA)
    name = y.name
    forecast = pd.DataFrame(
        {name: fc.predicted_mean.values, name + "_lower": ci.iloc[:, 0].values, name + "_upper": ci.iloc[:, 1].values},
        index=future_index(y.index, HORIZON),
    )
    history = y.to_frame()
    """
)


def _order(letter: str, label: str, default: int, maximum: int = 10) -> ParamSpec:
    return ParamSpec(letter, label, "int", default=default, minimum=0, maximum=maximum)


TREND = ParamSpec(
    "trend", "Trend term", "choice", default="auto", choices=["auto", "n", "c", "t", "ct"],
    help="auto: constant when d=0, none otherwise. n none, c constant, t linear, ct both.",
    phrases={"c": ["with a constant", "with constant", "with intercept"], "n": ["no constant", "without constant"],
             "ct": ["constant and trend", "with drift and trend"], "t": ["linear trend term"]},
)

ARIMA_PARAMS = [
    _order("p", "AR order p", 1),
    _order("d", "Differencing d", 1, 2),
    _order("q", "MA order q", 1),
    TREND,
    horizon(),
    confidence(),
]


def arima_body(o) -> tuple[list[str], str]:
    imports = ["from statsmodels.tsa.arima.model import ARIMA"]
    body = dedent(
        """
        model = ARIMA(y, order=(P, D, Q), trend=None if TREND == "auto" else TREND).fit()
        """
    ) + _FORECAST_TAIL + 'summary = str(model.summary())\n'
    return imports, body


SARIMA_PARAMS = [
    _order("p", "AR order p", 1),
    _order("d", "Differencing d", 1, 2),
    _order("q", "MA order q", 1),
    _order("sp", "Seasonal AR order P", 0, 4),
    _order("sd", "Seasonal differencing D", 1, 2),
    _order("sq", "Seasonal MA order Q", 1, 4),
    seasonal_period(),
    TREND,
    horizon(),
    confidence(),
]


def sarima_body(o) -> tuple[list[str], str]:
    imports = ["from statsmodels.tsa.statespace.sarimax import SARIMAX"]
    body = dedent(
        """
        model = SARIMAX(
            y, order=(P, D, Q), seasonal_order=(SP, SD, SQ, S),
            trend=None if TREND == "auto" else TREND,
        ).fit(disp=False)
        """
    ) + _FORECAST_TAIL + 'summary = str(model.summary())\n'
    return imports, body


AUTO_ARIMA_PARAMS = [
    ParamSpec("max_p", "Largest AR order to try", "int", default=3, minimum=0, maximum=8, aliases=["max p"]),
    ParamSpec("d", "Differencing d", "int_or_auto", default="auto", minimum=0, maximum=2,
              help="auto: difference until the ADF test rejects a unit root at 5% (at most twice)."),
    ParamSpec("max_q", "Largest MA order to try", "int", default=3, minimum=0, maximum=8, aliases=["max q"]),
    ParamSpec("criterion", "Pick by", "choice", default="aic", choices=["aic", "bic"],
              phrases={"aic": ["aic", "akaike"], "bic": ["bic", "schwarz", "bayesian information"]}),
    horizon(),
    confidence(),
]


def auto_arima_body(o) -> tuple[list[str], str]:
    imports = [
        "import itertools",
        "import warnings",
        "from statsmodels.tsa.arima.model import ARIMA",
        "from statsmodels.tsa.stattools import adfuller",
    ]
    body = dedent(
        """
        # 1. Differencing: test for a unit root unless d was given.
        if D == "auto":
            d, x = 0, y.copy()
            while d < 2 and adfuller(x.dropna(), autolag="AIC")[1] > 0.05:
                x, d = x.diff(), d + 1
        else:
            d = D

        # 2. Try every (p, q) up to the limits and keep the lowest information criterion.
        tried = []
        for p, q in itertools.product(range(MAX_P + 1), range(MAX_Q + 1)):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = ARIMA(y, order=(p, d, q)).fit()
                tried.append((getattr(res, CRITERION), p, q, res))
            except Exception:  # some orders fail to estimate; skip them
                continue
        if not tried:
            raise RuntimeError("no ARIMA order could be estimated on this series")
        tried.sort(key=lambda t: t[0])
        score, p, q, model = tried[0]
        """
    ) + _FORECAST_TAIL + dedent(
        """
        table = "\\n".join(f"  ARIMA({tp},{d},{tq})  {CRITERION.upper()} = {ts:.2f}" for ts, tp, tq, _ in tried[:5])
        summary = (
            f"Chosen order: ARIMA({p},{d},{q}) by lowest {CRITERION.upper()} out of {len(tried)} tried.\\n"
            f"Best five:\\n{table}\\n\\n" + str(model.summary())
        )
        """
    )
    return imports, body


ETS_PARAMS = [
    ParamSpec("error", "Error", "choice", default="add", choices=["add", "mul"],
              phrases={"mul": ["multiplicative error", "multiplicative errors"], "add": ["additive error", "additive errors"]}),
    ParamSpec("trend", "Trend", "choice", default="none", choices=["none", "add", "mul"],
              phrases={"add": ["additive trend", "linear trend", "with trend", "with a trend", "holt"],
                       "mul": ["multiplicative trend", "exponential trend"], "none": ["no trend", "without trend"]}),
    ParamSpec("damped", "Damped trend", "bool", default=False, phrases={True: ["damped", "damping"]}),
    ParamSpec("seasonal", "Seasonality", "choice", default="none", choices=["none", "add", "mul"],
              phrases={"add": ["additive season", "additive seasonality", "holt winters", "holt-winters", "seasonal"],
                       "mul": ["multiplicative season", "multiplicative seasonality"],
                       "none": ["no season", "non seasonal", "non-seasonal", "without season"]}),
    seasonal_period(),
    horizon(),
    confidence(),
]


def ets_body(o) -> tuple[list[str], str]:
    imports = ["from statsmodels.tsa.exponential_smoothing.ets import ETSModel"]
    body = dedent(
        """
        model = ETSModel(
            y,
            error=ERROR,
            trend=None if TREND == "none" else TREND,
            damped_trend=DAMPED and TREND != "none",
            seasonal=None if SEASONAL == "none" else SEASONAL,
            seasonal_periods=S if SEASONAL != "none" else None,
        ).fit(disp=False)
        pred = model.get_prediction(start=len(y), end=len(y) + HORIZON - 1).summary_frame(alpha=ALPHA)
        name = y.name
        forecast = pd.DataFrame(
            {name: pred["mean"].values, name + "_lower": pred["pi_lower"].values, name + "_upper": pred["pi_upper"].values},
            index=future_index(y.index, HORIZON),
        )
        history = y.to_frame()
        summary = str(model.summary())
        """
    )
    return imports, body


THETA_PARAMS = [
    ParamSpec("deseasonalize", "Remove seasonality first", "bool", default=False,
              phrases={True: ["deseasonalize", "deseasonalise", "seasonal", "remove seasonality"], False: ["no season", "non seasonal"]}),
    seasonal_period(),
    horizon(),
    confidence(),
]


def theta_body(o) -> tuple[list[str], str]:
    imports = ["from statsmodels.tsa.forecasting.theta import ThetaModel"]
    body = dedent(
        """
        model = ThetaModel(y, period=S if DESEASONALIZE else None, deseasonalize=DESEASONALIZE).fit()
        mean = model.forecast(HORIZON)
        band = model.prediction_intervals(HORIZON, alpha=ALPHA)
        name = y.name
        forecast = pd.DataFrame(
            {name: mean.values, name + "_lower": band["lower"].values, name + "_upper": band["upper"].values},
            index=future_index(y.index, HORIZON),
        )
        history = y.to_frame()
        summary = str(model.summary())
        """
    )
    return imports, body


UCM_PARAMS = [
    ParamSpec("level", "Components", "choice", default="local level",
              choices=["local level", "local linear trend", "smooth trend", "random walk with drift", "random walk"],
              phrases={"local linear trend": ["local linear trend", "linear trend"], "smooth trend": ["smooth trend"],
                       "random walk with drift": ["random walk with drift", "drift"], "local level": ["local level"]}),
    ParamSpec("seasonal", "Add a seasonal component", "bool", default=False, phrases={True: ["seasonal", "with season"]}),
    seasonal_period(),
    horizon(),
    confidence(),
]

_UCM_SPEC = {"local level": "llevel", "local linear trend": "lltrend", "smooth trend": "strend",
             "random walk with drift": "rwdrift", "random walk": "rwalk"}


def ucm_body(o) -> tuple[list[str], str]:
    imports = ["from statsmodels.tsa.statespace.structural import UnobservedComponents"]
    body = dedent(
        f"""
        SPEC_CODES = {_UCM_SPEC!r}
        model = UnobservedComponents(y, level=SPEC_CODES[LEVEL], seasonal=S if SEASONAL else None).fit(disp=False)
        """
    ) + _FORECAST_TAIL + 'summary = str(model.summary())\n'
    return imports, body
