"""Several related series: VAR and VECM."""
from __future__ import annotations

from textwrap import dedent

from ..params import ParamSpec, confidence, horizon

_INTERVAL_FRAME = dedent(
    """
    cols = {}
    for i, name in enumerate(fit_data.columns):
        cols[name] = mean[:, i]
        cols[name + "_lower"] = lower[:, i]
        cols[name + "_upper"] = upper[:, i]
    forecast = pd.DataFrame(cols, index=future_index(fit_data.index, HORIZON))
    history = fit_data
    """
)

VAR_PARAMS = [
    ParamSpec("lags", "Lags", "int_or_auto", default="auto", minimum=1, maximum=24,
              help="Number of lags, or auto to pick by the criterion below.",
              aliases=["lags", "lag", "lag order", "lag length"]),
    ParamSpec("max_lags", "Largest lag to try (auto)", "int", default=8, minimum=1, maximum=24, aliases=["max lags", "maximum lags"]),
    ParamSpec("criterion", "Pick lags by", "choice", default="aic", choices=["aic", "bic", "hqic", "fpe"],
              phrases={"aic": ["aic", "akaike"], "bic": ["bic", "schwarz"], "hqic": ["hqic", "hannan"], "fpe": ["fpe", "final prediction error"]}),
    ParamSpec("difference", "Model first differences", "bool", default=False,
              help="Yes models period-to-period changes, which helps when the series trend. Forecasts are then changes too.",
              phrases={True: ["in differences", "first differences", "differenced", "difference the series", "in changes"]}),
    ParamSpec("trend", "Deterministic terms", "choice", default="c", choices=["n", "c", "ct", "ctt"],
              help="n none, c constant, ct constant and trend, ctt adds quadratic trend.",
              phrases={"ct": ["with trend", "constant and trend"], "n": ["no constant", "without constant"]}),
    horizon(),
    confidence(),
]


def var_body(o) -> tuple[list[str], str]:
    imports = ["from statsmodels.tsa.api import VAR"]
    body = dedent(
        """
        fit_data = Y.diff().dropna().add_prefix("d_") if DIFFERENCE else Y
        var = VAR(fit_data)
        note = ""
        if LAGS == "auto":
            model = var.fit(maxlags=MAX_LAGS, ic=CRITERION, trend=TREND)
            note = f"Lags chosen by {CRITERION.upper()}: {model.k_ar} (tried up to {MAX_LAGS}).\\n"
            if model.k_ar == 0:
                model = var.fit(1, trend=TREND)
                note += "The criterion chose 0 lags, so 1 lag was used instead; set lags yourself to override.\\n"
        else:
            model = var.fit(LAGS, trend=TREND)
        k = model.k_ar
        mean, lower, upper = model.forecast_interval(fit_data.values[-k:], steps=HORIZON, alpha=ALPHA)
        """
    ) + _INTERVAL_FRAME + dedent(
        """
        stable = "yes" if model.is_stable() else "NO (roots on or outside the unit circle; forecasts may explode)"
        summary = note + f"Stable: {stable}\\n" + str(model.summary())
        """
    )
    return imports, body


VECM_PARAMS = [
    ParamSpec("lags", "Lags in differences", "int", default=1, minimum=0, maximum=12,
              aliases=["lags", "lag", "lag order", "k_ar_diff"]),
    ParamSpec("rank", "Cointegration rank", "int_or_auto", default="auto", minimum=1, maximum=10,
              help="auto: Johansen trace test at 5%.", aliases=["rank", "cointegration rank", "coint rank"]),
    ParamSpec("deterministic", "Deterministic terms", "choice", default="ci", choices=["n", "co", "ci", "lo", "li"],
              help="n none; co constant outside; ci constant inside the cointegration relation; lo/li add a linear trend.",
              phrases={"co": ["constant outside"], "ci": ["constant inside", "restricted constant"], "li": ["trend inside", "restricted trend"]}),
    horizon(),
    confidence(),
]


def vecm_body(o) -> tuple[list[str], str]:
    imports = ["from statsmodels.tsa.vector_ar.vecm import VECM, select_coint_rank"]
    body = dedent(
        """
        DET_ORDER = {"n": -1, "co": 0, "ci": 0, "lo": 1, "li": 1}[DETERMINISTIC]
        note = ""
        if RANK == "auto":
            test = select_coint_rank(Y, det_order=DET_ORDER, k_ar_diff=LAGS, method="trace", signif=0.05)
            rank = test.rank
            note = f"Cointegration rank from the Johansen trace test at 5%: {rank}\\n{test.summary()}\\n\\n"
            if rank == 0:
                raise RuntimeError(
                    "The trace test found no cointegration (rank 0). A VAR in first differences fits this data "
                    "better, or set the rank to 1 or more to force a VECM."
                )
            if rank >= Y.shape[1]:
                rank = Y.shape[1] - 1
                note += f"Full rank suggests the series are stationary; rank capped at {rank}.\\n"
        else:
            rank = RANK
        model = VECM(Y, k_ar_diff=LAGS, coint_rank=rank, deterministic=DETERMINISTIC).fit()
        mean, lower, upper = model.predict(steps=HORIZON, alpha=ALPHA)
        fit_data = Y
        """
    ) + _INTERVAL_FRAME + 'summary = note + str(model.summary())\n'
    return imports, body
