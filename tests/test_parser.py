import pytest

from tsplain import datasets, parser
from tsplain.data import inspect


def info(name):
    return inspect(datasets.sample_path(name))


@pytest.mark.parametrize("text,model", [
    ("forecast inflation with ARIMA(2,1,1)", "arima"),
    ("seasonal arima on co2", "sarima"),
    ("arima (1,1,1)(0,1,1)[12] on co2", "sarima"),
    ("auto arima on unemployment", "auto_arima"),
    ("VAR with 2 lags", "var"),
    ("vector autoregression on rates", "var"),
    ("VECM with rank 1", "vecm"),
    ("test for cointegration and fit an error correction model", "vecm"),
    ("GARCH(1,1) on returns", "garch"),
    ("forecast volatility of returns", "garch"),
    ("holt winters on co2", "ets"),
    ("theta forecast", "theta"),
    ("local linear trend model", "ucm"),
    ("forecast something please", None),
])
def test_model_detection(text, model):
    assert parser.detect_model(text)[0] == model


def test_arima_orders_and_horizon():
    p = parser.parse("forecast inflation for the next 8 quarters with ARIMA(2,1,1), 90% interval", info("us_macro_quarterly"))
    assert p.model == "arima"
    assert p.series == ["infl"]
    assert {k: v[0] for k, v in p.params.items()} == {"p": 2, "d": 1, "q": 1, "horizon": 8, "confidence": 90.0}


def test_years_convert_to_steps():
    p = parser.parse("seasonal arima (1,1,1)(0,1,1)[12] on co2 for 3 years", info("co2_monthly"))
    vals = {k: v[0] for k, v in p.params.items()}
    assert vals["horizon"] == 36
    assert (vals["sp"], vals["sd"], vals["sq"], vals["s"]) == (0, 1, 1, 12)


def test_word_numbers_for_voice():
    p = parser.parse("arima with p equals two d of one q of zero for twelve months", info("us_core_cpi_monthly"))
    vals = {k: v[0] for k, v in p.params.items()}
    assert vals["horizon"] == 12


def test_var_series_from_everyday_words():
    p = parser.parse("VAR with 2 lags on inflation, interest rates and fuel prices, 12 steps ahead",
                     info("us_inflation_rates_oil_quarterly"))
    assert p.series == ["inflation", "interest_rate", "oil_price"]
    assert p.params["lags"][0] == "2" or p.params["lags"][0] == 2
    assert p.params["horizon"][0] == 12


def test_garch_phrases():
    p = parser.parse("GJR-GARCH(1,1,1) on return_pct with skewed t errors, 5 days", info("sp500_daily"))
    vals = {k: v[0] for k, v in p.params.items()}
    assert p.model == "garch"
    assert vals["vol"] == "GJR-GARCH"
    assert (vals["p"], vals["o"], vals["q"]) == (1, 1, 1)
    assert vals["dist"] == "skewt"


def test_ets_phrases():
    p = parser.parse("exponential smoothing with damped additive trend and multiplicative seasonality", info("co2_monthly"))
    vals = {k: v[0] for k, v in p.params.items()}
    assert vals["trend"] == "add" and vals["damped"] is True and vals["seasonal"] == "mul"


def test_unclear_series_is_flagged_not_guessed():
    p = parser.parse("arima please", info("us_macro_quarterly"))
    assert p.series == [] and p.series_source == "needed"


def test_single_column_is_detected():
    p = parser.parse("arima", info("nile_annual"))
    assert p.series == ["volume"] and p.series_source == "detected"


def test_spoken_order_without_brackets():
    p = parser.parse("ARIMA two zero one on infl for ten quarters", info("us_macro_quarterly"))
    vals = {k: v[0] for k, v in p.params.items()}
    assert (vals["p"], vals["d"], vals["q"], vals["horizon"]) == (2, 0, 1, 10)
