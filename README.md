# tsplain: time series models from a plain-language request

Say or type what you want ("forecast inflation for 8 quarters with ARIMA(2,1,1)"), check the
outline it builds, change any number by typing it (or saying it), confirm, and get a forecast chart,
the model summary, a short plain-language analysis of the fit, and the exact Python code that ran.

Built from the spec *Plain-language time series modelling tool*. Version 1 (typed requests,
ARIMA, outline with editable numbers, forecast chart), version 2 (VAR for several series) and
version 4 (voice) are done, plus more models. R/Stata (version 3) is next; see [Roadmap](#roadmap).

```
$ tsplain ask "forecast inflation for the next 8 quarters with ARIMA(2,1,1)" --data sample:us_macro_quarterly

OUTLINE - nothing runs until you confirm

  Data        us_macro_quarterly.csv: 203 rows, quarterly, 1959-01-01 to 2009-07-01
  Date        date  (detected from the data)
  Frequency   QS-OCT = quarterly  (detected from the data)
  Series      infl  (from your request: "inflation" read as infl)
  Missing     interpolate  (default - check this: no missing values)
  Model       ARIMA  (from your request: you said "arima")
  Language    Python (statsmodels)
  Settings
    p             AR order p                2          from your request: from (2,1,1)
    d             Differencing d            1          from your request: from (2,1,1)
    q             MA order q                1          from your request: from (2,1,1)
    trend         Trend term                auto       default - check this
    horizon       Forecast horizon (steps)  8          from your request: you said "next 8 quarters"
    confidence    Interval level (%)        95.0       default - check this

  Ready. Change anything with name=value (e.g. horizon=24), or type run to confirm.

tsplain> confidence=90
tsplain> run
```

## Setup

Uses [uv](https://docs.astral.sh/uv/) (install: `curl -LsSf https://astral.sh/uv/install.sh | sh`, or
`pip install uv`). `uv.lock` pins every package version, so everyone gets the same versions.
Python 3.12 is pinned in `.python-version`; uv downloads it if you don't have it.

```bash
git clone tsplain.bundle tsplain && cd tsplain     # or clone from GitHub once it's there
uv sync --all-extras            # everything: models, GARCH, the app, voice, Claude reader, tests
uv run pytest                   # 89 tests, about 15 seconds
uv run tsplain ask "forecast infl with ARIMA(1,0,1) for 8 quarters" --data sample:us_macro_quarterly
```

Smaller installs: `uv sync` gives the core models (ARIMA, SARIMA, ETS, Theta, UCM, VAR, VECM) plus
pytest; add extras as needed, e.g. `uv sync --extra garch --extra ui --extra voice`. Extras:
`garch`, `ui`, `voice`, `llm`, `excel`, `kaggle`, `all`. Note that `uv sync` removes extras you leave out,
so keep the same flags (or `--all-extras`).

Every command below works as `uv run tsplain ...`, or plain `tsplain ...` after
`source .venv/bin/activate` (Windows: `.venv\Scripts\activate`).

Without uv, plain pip still works: `python -m venv .venv`, activate it, then
`pip install -e ".[all]"` (pip ignores `uv.lock`, so versions may differ).

Updating packages later: `uv lock --upgrade` then `uv sync --all-extras`. Adding one:
`uv add <package>` (or `uv add --optional voice <package>` for an extra).

## Using it

### Command line

```bash
tsplain ask "<request>" --data <source>          # outline, edit, confirm, run
tsplain ask "<request>" --data <source> --set horizon=24 --yes   # scripted: confirm and run
tsplain models                                    # what can run, and what each needs
tsplain datasets                                  # samples, FRED presets, downloads
tsplain fetch fred:CPIAUCSL,FEDFUNDS              # download, cache and describe data
tsplain install garch                             # install a model's library (asks first); with uv, uv sync --extra garch is better
tsplain cache [--clear]                           # see or clear saved fits and runs
tsplain ask --listen --data <source> --speak      # speak the request, hear the outline and results
tsplain voice                                     # check the voice setup
tsplain ui                                        # the point-and-click app
```

At the `tsplain>` prompt: `name=value` changes a setting (several with `;`, e.g. `p=2; q=0`),
`run` confirms and runs, `code` shows the code that would run, `show` reprints the outline,
`voice` (or `v`) lets you speak a change, `q` quits. Anything else is read as a new request on the
same data. After a run you can change settings and `run` again.

### The app

```bash
tsplain ui        # opens http://localhost:8501
```

Pick a sample, upload a CSV/Excel file, download FRED series or give a path; type the request;
check and edit the outline (numbers are always typed boxes); then **Confirm and run**. The app shows
the chart, forecast table, model summary and the exact code, with downloads.

### Voice

Speak a request or a change, and hear the outline, results and analysis read back.

```bash
tsplain ask --listen --data sample:us_macro_quarterly --speak    # speak the request
tsplain ask --audio request.m4a --data mydata.csv                # or use a recording
tsplain voice                                                    # what's installed and which services are used
tsplain voice --say "Testing the voice"                          # try the voice
```

At the `tsplain>` prompt, type `voice` and say things like "set the horizon to twelve",
"change p to 2 and q to zero", "ninety percent interval", "use a VAR model", "show the outline
again" or a whole new request. Spoken numbers become digits, common mishearings of model names
("a rima", "gar ch") are fixed, and what was heard is printed before it is used. A spoken "run" is
checked once with Enter, because speech can be misheard. Every number can still be typed over.
In the app, use the microphone boxes under the request and under the outline, and the
**Read aloud** switch in the sidebar.

| | Offline (default) | ElevenLabs |
|---|---|---|
| Speech to text | Whisper via faster-whisper. The model (`small.en`, about 250 MB) downloads once into `~/.tsplain/models/whisper`, then works without internet. | Scribe (`scribe_v2`). The recording is sent to ElevenLabs. |
| Text to speech | Your computer's voice (pyttsx3, or `say` on macOS, espeak on Linux, SAPI on Windows). | ElevenLabs voices. The spoken text is sent to ElevenLabs. Audio is cached in `~/.tsplain/voice`, so a sentence is paid for once. |

To use ElevenLabs, create an API key in your ElevenLabs account (Profile > API keys) and:

```bash
export ELEVENLABS_API_KEY=...          # both directions switch to ElevenLabs when this is set
export TSPLAIN_STT=whisper             # optional: keep speech-to-text offline, use ElevenLabs only for speaking
export ELEVENLABS_VOICE_ID=...         # optional: any voice from your ElevenLabs voice library
export ELEVENLABS_KEYTERMS=1           # optional: bias recognition towards model and column names (ElevenLabs charges ~20% more)
```

Other settings: `TSPLAIN_TTS=system|elevenlabs|off`, `TSPLAIN_WHISPER_MODEL` (e.g. `base.en` for a
faster, smaller model, `medium.en` for better accuracy), `ELEVENLABS_STT_MODEL`,
`ELEVENLABS_TTS_MODEL` (default `eleven_multilingual_v2`). Recording needs a microphone and
PortAudio (on Linux: `sudo apt install libportaudio2`).

### Data sources

`--data` takes one string:

| Source | Example | Notes |
|---|---|---|
| Your file | `--data ~/data/cpi.csv` | CSV, TSV, Excel (`uv sync --extra excel`), Parquet. Date column and frequency are detected. |
| Bundled sample | `--data sample:us_macro_quarterly` | 9 samples, no network needed. `tsplain datasets` lists them with a request to try. |
| FRED | `--data fred:CPIAUCSL,FEDFUNDS,MCOILWTICO` | No API key. Several IDs are merged on date and averaged to the coarsest frequency. Presets like `fred:india_cpi`, `fred:inr_usd`. |
| Kaggle | `--data kaggle:owner/dataset/file.csv` | Needs the kaggle CLI (`uv sync --extra kaggle`) and your token in `~/.kaggle/kaggle.json`. |

Downloads are saved in `~/.tsplain/datasets/` with a `.source.json` note (URL, date fetched) and
reused; add `--refresh` to download again. For RBI and MOSPI data, download the Excel/CSV from
their sites and pass the path. Sample sources are in `tsplain/data/SOURCES.md`.

## Requests it understands

The offline reader handles common wording, word numbers ("twelve months") and calendar horizons
("3 years" of monthly data = 36 steps). Anything it can't read stays at a visible default or is
marked **NEEDS YOUR INPUT**; it never fills a gap silently.

| Request | Sample |
|---|---|
| `forecast infl with ARIMA(1,0,1) for 8 quarters` | us_macro_quarterly |
| `VAR with 2 lags on inflation, interest rates and oil prices, 12 steps ahead` | us_inflation_rates_oil_quarterly |
| `VAR on inflation and interest_rate, choose lags by AIC, 8 quarters` | germany_rates_inflation_quarterly |
| `VECM on lrm, lry, ibo and ide with 1 lag, rank auto, 8 steps` | danish_money_quarterly |
| `seasonal arima (1,1,1)(0,1,1)[12] on co2 for 3 years` | co2_monthly |
| `auto arima on inflation_yoy, pick by BIC, 90% interval, 24 months` | us_core_cpi_monthly |
| `exponential smoothing on oil_price with damped additive trend, 12 months` | wti_oil_monthly |
| `theta forecast of co2 for 24 months, deseasonalize` | co2_monthly |
| `local level unobserved components model on volume, 10 years` | nile_annual |
| `GARCH(1,1) volatility of return_pct with student t errors for 10 days` | sp500_daily |
| `GJR-GARCH(1,1,1) on return_pct with skewed t errors, 5 days` | sp500_daily |

## Models

| Key | Model | Library | Settings |
|---|---|---|---|
| `arima` | ARIMA | statsmodels | p, d, q, trend |
| `sarima` | Seasonal ARIMA | statsmodels | p, d, q, P, D, Q, s, trend |
| `auto_arima` | ARIMA order search | statsmodels | max p, d (or ADF-chosen), max q, AIC/BIC |
| `ets` | Exponential smoothing / Holt-Winters | statsmodels | error, trend, damped, seasonal, s |
| `theta` | Theta method | statsmodels | deseasonalize, s |
| `ucm` | Unobserved components | statsmodels | local level / linear trend / ..., seasonal |
| `var` | VAR | statsmodels | lags (or chosen by AIC/BIC/HQIC/FPE), differencing, trend |
| `vecm` | VECM | statsmodels | lags, rank (or Johansen trace test), deterministic terms |
| `garch` | GARCH / GJR-GARCH / EGARCH | arch | returns transform, p, o, q, mean, distribution |

All models also take `horizon` and (except GARCH) `confidence`. Every value shows where it came
from: your request, a default, the data, or what you typed.

## What a run produces

Each run gets a folder in `~/.tsplain/runs/<time>-<model>/` (or `--out DIR`):

- `chart.png`: recent history, forecast and interval band, one panel per series
- `forecast.csv`: point forecast plus `_lower` / `_upper` columns
- `summary.txt`: the library's model summary (plus chosen order/lags/rank where it chose them)
- `analysis.txt`: the quick analysis described above
- `code.py`: **the exact code that ran**. tsplain executes this text; it runs on its own with
  `python code.py`, so results can be checked against your uncle's own runs
- `outline.json`: every setting and where it came from

## Quick analysis

After each run, a short note explains the result in plain words. It is printed after the model
summary, shown in the app, saved as `analysis.txt` and read aloud when `--speak` is on.

```
QUICK ANALYSIS (standard checks, not a full diagnosis)

Why this model: ARIMA models one series from its own past values and past errors. It suits a series
without a strong repeating seasonal pattern.
How well it fits: AIC 1244.6, BIC 1257.4 (lower is better; compare only on the same data); typical
in-sample error 0.7874 (RMSE, in the series' units).
Checks:
  watch  Errors still have a pattern over time (Ljung-Box p < 0.001, lag 10).
  watch  Errors repeat every 12 periods (autocorrelation 0.60 at lag 12).
  ok     Differencing fits: the levels look non-stationary (ADF p = 0.999), so d = 1 is reasonable.
What might fit better:
  - More AR or MA terms. Auto ARIMA can search the order for you.
  - A seasonal model: seasonal ARIMA with s=12, or exponential smoothing with seasonality.
```

| Model | Checks |
|---|---|
| ARIMA, SARIMA, auto ARIMA, ETS, UCM | AIC/BIC, in-sample RMSE, Ljung-Box on errors, leftover seasonality at the seasonal lag, ARCH-LM (changing variance), and for ARIMA an ADF test against the chosen d |
| Theta | why it fits (the Theta results don't expose residuals for further checks) |
| VAR | stability, Portmanteau whiteness, ADF on each series, and a Johansen test that points to a VECM when non-stationary series move together |
| VECM | rank and lags, Portmanteau whiteness |
| GARCH | persistence, leftover clustering (Ljung-Box on squared standardised errors), fat tails vs normal errors, and whether falls raise volatility more than rises |

It suggests, it never switches the model by itself. A check that can't run on a model is skipped,
and the note never stops a run. The checks live in `tsplain/analysis.py`, easy to extend with
your uncle's own rules of thumb.

## Caching

- **Fitted models**: stored in `~/.tsplain/fits/<key>/` (`model.pkl` is the fitted statsmodels/arch
  results object; load it with `pickle`). The key is a hash of the code, the data file and the
  library versions, so the same request on the same data loads instantly and anything that
  changes the result refits. `--no-cache` forces a refit.
- **Data**: FRED and Kaggle downloads are kept until `--refresh`.
- **Voice**: the Whisper model is downloaded once into `~/.tsplain/models/whisper`; ElevenLabs
  speech is cached in `~/.tsplain/voice`.
- **Libraries**: each model declares the package it needs. `tsplain models` shows what's missing;
  `tsplain install <model>` installs it after asking.
- Move everything with `TSPLAIN_HOME=/some/folder`.

## Optional: let Claude read the request

The offline reader is the default and needs no network. For freer wording:

```bash
uv sync --extra llm             # already included in --all-extras
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
export TSPLAIN_PARSER=claude      # or pass --parser claude
```

Only the request text, column names, row count and frequency are sent; no data values. Claude
only fills in the outline, which you still check and confirm. It uses `claude-opus-5-6` (change
with `TSPLAIN_CLAUDE_MODEL`), which needs 30-day data retention on your API account; server-side
fallback is on for refusals. If the call fails, tsplain falls back to the offline reader and says so.

## How it fits together

```
request ──> parser.py (rules) or llm_parser.py (Claude, optional)
              │
              ▼
          outline.py   every value + where it came from; edits validated; confirm() required
              │
              ▼
          codegen.py   one standalone script from the outline
              │
              ▼
          runner.py    exec that script (or load from cache) ──> chart.py, analysis.py, run folder
```

Voice wraps the same flow: `voice/stt.py` turns audio into text before the parser, `voice/spoken.py`
turns spoken changes into `name=value` edits and writes what is read back, `voice/tts.py` speaks it.

- `registry.py` lists the models; `models/` holds each model's code template.
- `params.py` defines settings: type, limits, defaults, and the phrases that set them.
- `datasets.py` resolves `sample:`, `fred:`, `kaggle:` and file paths; `data.py` detects dates and frequency.

### Adding a model

1. Write a body function in `tsplain/models/` that returns `(imports, code)`. The code gets `y`
   (one series) or `Y` (several), every setting as an UPPERCASE constant, `ALPHA` and
   `future_index()`, and must set `model`, `forecast`, `history`, `summary`.
2. Add a `ModelSpec` to `MODELS` in `registry.py` with aliases (words that pick it), settings and
   the package it needs (and add that package to an extra in `pyproject.toml`, then `uv lock`).
3. Add a row to `CASES` in `tests/test_models.py`.

## Roadmap

From the spec's build order, and choices made where the spec was silent:

- [x] **Version 1**: typed request, Python, ARIMA, outline with editable numbers, forecast chart
- [x] **Version 2**: VAR for several series (also VECM)
- [x] Extra models: SARIMA, auto ARIMA, ETS, Theta, UCM, GARCH family
- [ ] **Version 3**: R and Stata backends. The registry already has a `languages` list per model
      and `pick_language()`; an R backend would generate an R script and run it with `Rscript`
      (e.g. `forecast::auto.arima`, `vars`, `urca`, `rugarch`). Stata needs a licence (open question).
- [x] **Version 4**: voice, with offline Whisper by default and ElevenLabs as an option
- [x] Quick analysis after each run (why this model, fit checks, what might fit better)
- [ ] Automatic model suggestion when no model is named, and a bake-off of several models on a
      hold-out period (offered; held back for now)
- [ ] Pretrained forecasting models (e.g. Chronos, TimesFM) downloaded once into
      `~/.tsplain/models` and reused. Not built yet; needs PyTorch.
- [ ] Deeper diagnostics: residual plots, impulse responses and Granger causality for VAR.

Choices made where the spec was silent: it runs locally (CLI plus a local Streamlit app), so data
stays on the machine; the request reader and voice work offline, with Claude and ElevenLabs as
opt-ins; defaults are shown and labelled rather than asked one by one.

Not tested from the build machine, because it couldn't reach these services: live FRED and Kaggle
downloads, the Claude reader, ElevenLabs, the Whisper model download, and a real microphone and
speaker. Each is covered by tests with stand-in responses; try them once on your machine.

Open questions still in the spec: which workflow the uncle runs most, web or desktop and whether
his data can leave his machine, which speech and language services are acceptable, and whether a
Stata licence is available.
