"""Volatility models from the arch package: GARCH, GJR-GARCH, EGARCH."""
from __future__ import annotations

from textwrap import dedent

from ..params import ParamSpec, horizon

GARCH_PARAMS = [
    ParamSpec("returns", "Turn the series into returns", "choice", default="none",
              choices=["none", "percent change", "log difference"],
              help="none if the column is already returns; otherwise percent change or 100 x log difference.",
              phrases={"percent change": ["percent change", "pct change", "simple returns", "of prices", "from prices"],
                       "log difference": ["log returns", "log difference", "log-returns"]}),
    ParamSpec("vol", "Volatility model", "choice", default="GARCH", choices=["GARCH", "GJR-GARCH", "EGARCH"],
              phrases={"GJR-GARCH": ["gjr", "threshold garch", "tgarch", "asymmetric garch"], "EGARCH": ["egarch", "exponential garch"]}),
    ParamSpec("p", "ARCH order p", "int", default=1, minimum=1, maximum=5),
    ParamSpec("o", "Asymmetry order o", "int", default=0, minimum=0, maximum=5, help="Needed (1 or more) for GJR-GARCH."),
    ParamSpec("q", "GARCH order q", "int", default=1, minimum=0, maximum=5),
    ParamSpec("mean", "Mean model", "choice", default="Constant", choices=["Constant", "Zero", "AR"],
              phrases={"Zero": ["zero mean"], "AR": ["ar mean", "autoregressive mean"], "Constant": ["constant mean"]}),
    ParamSpec("ar_lags", "AR lags in the mean (if AR)", "int", default=1, minimum=1, maximum=10),
    ParamSpec("dist", "Error distribution", "choice", default="normal", choices=["normal", "t", "skewt", "ged"],
              phrases={"t": ["student t", "student's t", "t distribution", "t errors", "t-distributed", "fat tails"],
                       "skewt": ["skewed t errors", "skewed t distribution", "skewed student t", "skewed t", "skew t", "skew-t", "skewt"], "ged": ["ged", "generalized error"],
                       "normal": ["normal errors", "gaussian"]}),
    horizon(),
]


def garch_body(o) -> tuple[list[str], str]:
    imports = ["from arch import arch_model"]
    body = dedent(
        """
        if RETURNS == "percent change":
            r = 100 * y.pct_change().dropna()
        elif RETURNS == "log difference":
            r = 100 * np.log(y).diff().dropna()
        else:
            r = y.dropna()
        am = arch_model(
            r,
            mean="ARX" if MEAN == "AR" else MEAN,
            lags=AR_LAGS if MEAN == "AR" else 0,
            vol="EGARCH" if VOL == "EGARCH" else "GARCH",
            p=P, o=O, q=Q, dist=DIST, rescale=False,
        )
        model = am.fit(disp="off")
        f = model.forecast(horizon=HORIZON, reindex=False)
        name = y.name + "_volatility"
        forecast = pd.DataFrame({name: np.sqrt(f.variance.values[-1])}, index=future_index(r.index, HORIZON))
        history = model.conditional_volatility.rename(name).to_frame()
        summary = (
            "Forecast is the conditional standard deviation (volatility) of the returns, in the same units.\\n\\n"
            + str(model.summary())
        )
        """
    )
    return imports, body
