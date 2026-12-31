"""A short plain-language note after each run: why this model suits the request and data,
how well it fits, and what might fit better.

These are quick standard checks (Ljung-Box, ARCH-LM, ADF, VAR whiteness and stability,
GARCH persistence), not a full diagnosis and not an automatic model choice. Any check
that can't run on a given model is skipped; the note never stops a run.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

SEASON = {"M": 12, "Q": 4, "W": 52, "D": 7, "B": 5, "H": 24}

WHY = {
    "arima": "ARIMA models one series from its own past values and past errors. It suits a series without a strong repeating seasonal pattern.",
    "sarima": "Seasonal ARIMA adds terms for a pattern that repeats every season, so it suits monthly or quarterly data with a yearly cycle.",
    "auto_arima": "Auto ARIMA tried several orders and kept the one with the best information criterion, so the order comes from the data rather than a guess.",
    "ets": "Exponential smoothing weights recent observations most. It is a strong, simple benchmark for level, trend and seasonality.",
    "theta": "The Theta method is a simple, robust benchmark that often forecasts as well as more complex models.",
    "ucm": "An unobserved components model splits the series into a level (and trend or season) that drift over time, which handles slow structural change.",
    "var": "A VAR lets each series depend on the past of all the others, so it captures how they move together, such as rates responding to inflation.",
    "vecm": "A VECM is a VAR for series that share a long-run relationship (cointegration): they can drift apart in the short run but are pulled back together.",
    "garch": "GARCH models how volatility clusters: calm and turbulent spells. It forecasts risk rather than the level of the series.",
}


@dataclass
class Analysis:
    why: str
    fit: list[str] = field(default_factory=list)
    checks: list[tuple[bool, str]] = field(default_factory=list)  # (looks fine, text)
    better: list[str] = field(default_factory=list)

    def text(self) -> str:
        lines = ["QUICK ANALYSIS (standard checks, not a full diagnosis)", "", f"Why this model: {self.why}"]
        if self.fit:
            lines.append("How well it fits: " + "; ".join(self.fit) + ".")
        if self.checks:
            lines.append("Checks:")
            lines.extend(f"  {'ok   ' if ok else 'watch'}  {t}" for ok, t in self.checks)
        if self.better:
            lines.append("What might fit better:")
            lines.extend(f"  - {b}" for b in self.better)
        else:
            lines.append("What might fit better: nothing obvious from these checks.")
        return "\n".join(lines)

    def spoken(self) -> str:
        concerns = [t for ok, t in self.checks if not ok]
        parts = [self.why.split(".")[0] + "."]
        if concerns:
            parts.append(f"{len(concerns)} check{'s' if len(concerns) > 1 else ''} to look at. {concerns[0].split('(')[0].strip()}.")
        else:
            parts.append("The standard checks look fine.")
        if self.better:
            parts.append("What might fit better: " + self.better[0].split(".")[0] + ".")
        return " ".join(parts)


def _p(x: float) -> str:
    return "p < 0.001" if x < 0.001 else f"p = {x:.3f}"


def _ljung_box(resid: pd.Series, lag: int) -> float:
    from statsmodels.stats.diagnostic import acorr_ljungbox

    return float(acorr_ljungbox(resid, lags=[lag], return_df=True)["lb_pvalue"].iloc[0])


def _arch_lm(resid: pd.Series, lags: int = 4) -> float:
    from statsmodels.stats.diagnostic import het_arch

    return float(het_arch(resid, nlags=lags)[1])


def _adf(series: pd.Series) -> float:
    from statsmodels.tsa.stattools import adfuller

    return float(adfuller(series.dropna(), autolag="AIC")[1])


def _season_spike(resid: pd.Series, s: int) -> float | None:
    """Autocorrelation of residuals at the seasonal lag, if it stands out."""
    from statsmodels.tsa.stattools import acf

    if s < 2 or len(resid) < 3 * s:
        return None
    r = acf(resid, nlags=s, fft=True)[s]
    return float(r) if abs(r) > 2.5 / math.sqrt(len(resid)) else None


def _resid(model) -> pd.Series | None:
    r = getattr(model, "resid", None)
    if r is None:
        return None
    r = pd.Series(np.asarray(r).ravel()).replace([np.inf, -np.inf], np.nan).dropna()
    return r if len(r) > 10 else None


def _safe(fn):
    try:
        fn()
    except Exception:  # a check that can't run on this model is skipped
        pass


def _univariate(a: Analysis, key: str, v: dict, model, y: pd.Series, fam: str | None) -> None:
    resid = _resid(model)
    # ARIMA-family residuals include a burn-in where the first values are large; drop them.
    if resid is not None:
        # State-space fits (ARIMA family, UCM) start with a burn-in where the errors are not
        # comparable, e.g. the first value after differencing; leave those out of the checks.
        order = getattr(getattr(model, "model", None), "order", None) or (0, 0, 0)
        seasonal = getattr(getattr(model, "model", None), "seasonal_order", None) or (0, 0, 0, 0)
        skip = max(int(getattr(model, "loglikelihood_burn", 0) or 0), int(order[1]) + int(seasonal[1]) * int(seasonal[3]))
        resid = resid.iloc[skip:]
    s = v.get("s") if key == "sarima" else SEASON.get(fam or "", 0)
    seasonal_model = key == "sarima" or (key == "ets" and v.get("seasonal") not in (None, "none")) \
        or (key == "theta" and v.get("deseasonalize")) or (key == "ucm" and v.get("seasonal"))

    def fit_numbers():
        aic, bic = getattr(model, "aic", None), getattr(model, "bic", None)
        if aic is not None and np.isfinite(aic):
            a.fit.append(f"AIC {aic:.1f}, BIC {bic:.1f} (lower is better; compare only on the same data)")
        if resid is not None:
            a.fit.append(f"typical in-sample error {math.sqrt(float((resid ** 2).mean())):.4g} (RMSE, in the series' units)")

    def autocorr():
        if resid is None:
            return
        lag = max(2, min(10, len(resid) // 5))
        p = _ljung_box(resid, lag)
        if p >= 0.05:
            a.checks.append((True, f"Errors look like random noise (Ljung-Box {_p(p)}, lag {lag})."))
        else:
            a.checks.append((False, f"Errors still have a pattern over time (Ljung-Box {_p(p)}, lag {lag})."))
            if key in {"arima", "sarima"}:
                a.better.append("More AR or MA terms. Auto ARIMA can search the order for you.")
            elif key == "auto_arima":
                a.better.append("A wider search (max p and max q of 4 or 5), or a seasonal ARIMA if the data has a seasonal cycle.")
            elif key == "ets":
                a.better.append("An ARIMA or auto ARIMA model, which captures short-run dependence that smoothing misses.")
            elif key in {"theta", "ucm"}:
                a.better.append("An ARIMA or auto ARIMA model, which captures short-run dependence this model leaves out.")

    def seasonality():
        if resid is None or seasonal_model or not s:
            return
        spike = _season_spike(resid, int(s))
        if spike is not None:
            a.checks.append((False, f"Errors repeat every {s} periods (autocorrelation {spike:.2f} at lag {s})."))
            a.better.append(f"A seasonal model: seasonal ARIMA with s={s}, or exponential smoothing with seasonality.")

    def stationarity():
        if key != "arima":
            return
        d = int(v.get("d") or 0)
        p_level = _adf(y)
        if d == 0 and p_level > 0.05:
            a.checks.append((False, f"The series looks non-stationary (ADF {_p(p_level)}) but d = 0."))
            a.better.append("ARIMA with d = 1, so the model works on changes rather than levels.")
        elif d == 0:
            a.checks.append((True, f"The series looks stationary (ADF {_p(p_level)}), so d = 0 fits."))
        elif p_level < 0.05:
            a.checks.append((False, f"The series may already be stationary (ADF {_p(p_level)}), so d = {d} could over-difference."))
            a.better.append("The same ARIMA with d = 0 (and a constant), to compare.")
        else:
            a.checks.append((True, f"Differencing fits: the levels look non-stationary (ADF {_p(p_level)}), so d = {d} is reasonable."))

    def volatility():
        if resid is None or len(resid) < 30:
            return
        p = _arch_lm(resid)
        if p < 0.05:
            a.checks.append((False, f"The size of the errors changes over time (ARCH-LM {_p(p)}), so intervals may be too narrow in turbulent spells."))
            a.better.append("A GARCH model on the changes or returns, if the risk itself matters.")

    for fn in (fit_numbers, autocorr, seasonality, stationarity, volatility):
        _safe(fn)


def _var(a: Analysis, v: dict, model, Y: pd.DataFrame) -> None:
    def fit_numbers():
        a.fit.append(f"{model.k_ar} lag(s), AIC {model.aic:.2f}, BIC {model.bic:.2f}")

    def stable():
        if model.is_stable():
            a.checks.append((True, "The system is stable, so forecasts settle down rather than explode."))
        else:
            a.checks.append((False, "The system is not stable (a root is on or outside the unit circle)."))
            a.better.append("Model first differences (difference = yes), or a VECM if the series move together in the long run.")

    def whiteness():
        res = model.test_whiteness(nlags=max(model.k_ar + 2, 6))
        if res.pvalue >= 0.05:
            a.checks.append((True, f"Errors look like noise across all series (Portmanteau {_p(res.pvalue)})."))
        else:
            a.checks.append((False, f"Errors still have a pattern (Portmanteau {_p(res.pvalue)})."))
            if v.get("lags") == "auto":
                a.better.append(f"More lags than the {str(v.get('criterion', 'aic')).upper()} pick of {model.k_ar} (e.g. lags = {model.k_ar + 1}), or the AIC, which tends to choose more.")
            else:
                a.better.append("More lags, or let the criterion choose them (lags = auto).")

    def levels():
        if v.get("difference"):
            return
        nonstat = [c for c in Y.columns if _adf(Y[c]) > 0.05]
        if not nonstat:
            a.checks.append((True, "Each series looks stationary (ADF), which a VAR in levels assumes."))
            return
        a.checks.append((False, f"Non-stationary in levels (ADF p > 0.05): {', '.join(nonstat)}."))
        if len(nonstat) >= 2:
            from statsmodels.tsa.vector_ar.vecm import select_coint_rank

            rank = select_coint_rank(Y[nonstat], det_order=0, k_ar_diff=1, method="trace", signif=0.05).rank
            if rank > 0:
                a.better.append(f"A VECM: the trace test finds {rank} long-run relationship(s) among {', '.join(nonstat)}.")
                return
        a.better.append("The same VAR on first differences (difference = yes).")

    for fn in (fit_numbers, stable, whiteness, levels):
        _safe(fn)


def _vecm(a: Analysis, model) -> None:
    def rank():
        a.fit.append(f"cointegration rank {model.coint_rank}, {model.k_ar} lag(s) in levels")

    def whiteness():
        res = model.test_whiteness(nlags=max(model.k_ar + 3, 6))
        if res.pvalue >= 0.05:
            a.checks.append((True, f"Errors look like noise across all series (Portmanteau {_p(res.pvalue)})."))
        else:
            a.checks.append((False, f"Errors still have a pattern (Portmanteau {_p(res.pvalue)})."))
            a.better.append("More lags in differences.")

    for fn in (rank, whiteness):
        _safe(fn)


def _garch(a: Analysis, v: dict, model) -> None:
    params = model.params
    std = pd.Series(np.asarray(model.std_resid)).dropna()

    def fit_numbers():
        a.fit.append(f"AIC {model.aic:.1f}, BIC {model.bic:.1f}")
        alpha = sum(params[k] for k in params.index if k.startswith("alpha"))
        beta = sum(params[k] for k in params.index if k.startswith("beta"))
        gamma = sum(params[k] for k in params.index if k.startswith("gamma"))
        persistence = alpha + beta + gamma / 2
        if v.get("vol") != "EGARCH":
            if persistence > 0.98:
                a.checks.append((False, f"Volatility is very persistent (alpha + beta = {persistence:.3f}): shocks fade very slowly."))
            else:
                a.checks.append((True, f"Volatility persistence is {persistence:.3f}: shocks fade over time."))

    def remaining():
        p = _ljung_box(std ** 2, 10)
        if p >= 0.05:
            a.checks.append((True, f"No volatility clustering left in the errors (Ljung-Box on squares {_p(p)})."))
        else:
            a.checks.append((False, f"Some volatility clustering remains (Ljung-Box on squares {_p(p)})."))
            a.better.append("Higher GARCH orders (p or q of 2).")

    def tails():
        kurt = float(std.kurt())
        if v.get("dist") == "normal" and kurt > 1:
            a.checks.append((False, f"Errors have fatter tails than normal (excess kurtosis {kurt:.1f})."))
            a.better.append("Student t errors (dist = t), which allow for more extreme days.")

    def asymmetry():
        if v.get("vol") != "GARCH" or v.get("o", 0):
            return
        r = std.values
        neg = (r[:-1] < 0).astype(float)
        nxt = r[1:] ** 2
        corr = float(np.corrcoef(neg, nxt)[0, 1])
        if corr > 0.05:
            a.checks.append((False, f"Bad days are followed by more volatility than good days (correlation {corr:.2f})."))
            a.better.append("GJR-GARCH (vol = GJR-GARCH, o = 1), which lets falls raise volatility more than rises.")

    for fn in (fit_numbers, remaining, tails, asymmetry):
        _safe(fn)


def analyse(o, namespace: dict) -> Analysis:
    spec = o.spec
    key = spec.key
    v = o.values()
    a = Analysis(WHY.get(key, spec.about))
    model = namespace.get("model")
    fam = None
    try:
        from .data import freq_family

        fam = freq_family(o.frequency.value)
    except Exception:
        pass
    if key in {"var"}:
        _var(a, v, model, namespace["Y"])
    elif key == "vecm":
        _vecm(a, model)
    elif key == "garch":
        _garch(a, v, model)
    else:
        _univariate(a, key, v, model, namespace["y"], fam)
    # de-duplicate suggestions, keep order
    a.better = list(dict.fromkeys(a.better))
    return a
