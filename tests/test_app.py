from pathlib import Path

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")

APP = str(Path(__file__).resolve().parents[1] / "tsplain" / "app.py")


def test_app_request_to_forecast():
    at = st_testing.AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception
    at.sidebar.selectbox(key="sample_name").set_value("us_macro_quarterly").run()
    at.text_input(key="request").set_value("ARIMA(1,0,1) on infl for 4 quarters").run()
    at.button[0].click().run()  # Make the outline
    assert not at.exception
    assert not at.warning, [w.value for w in at.warning]
    run_button = [b for b in at.button if b.label == "Confirm and run"][0]
    run_button.click().run()
    assert not at.exception
    assert not at.error, [e.value for e in at.error]
    assert any("Forecast" == s.value for s in at.subheader)
