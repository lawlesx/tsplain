# Where the sample data comes from

All samples are rebuilt offline by `python scripts/build_samples.py` from datasets that ship
inside the statsmodels and arch packages. They are for testing and demos; for real work,
use your own file or `fred:<ID>`.

| Sample | Original source |
|---|---|
| us_macro_quarterly | statsmodels `macrodata`: US Bureau of Economic Analysis, Bureau of Labor Statistics and Federal Reserve series, 1959-2009 |
| us_core_cpi_monthly | arch `core_cpi`: FRED series CPILFESL (US BLS core CPI); year-on-year inflation computed here |
| wti_oil_monthly | arch `wti`: FRED series DCOILWTICO (US EIA), averaged to months here |
| us_inflation_rates_oil_quarterly | inflation and T-bill rate from `macrodata`, joined with quarterly averages of the WTI series |
| sp500_daily | arch `sp500`: S&P 500 adjusted close; percent returns computed here |
| co2_monthly | statsmodels `co2`: Mauna Loa CO2 (Scripps / NOAA), weekly averaged to months here |
| germany_rates_inflation_quarterly | statsmodels `interest_inflation`: Lutkepohl (2005), German inflation and interest rate |
| danish_money_quarterly | statsmodels `danish_data`: Johansen and Juselius (1990), Danish money demand |
| nile_annual | statsmodels `nile`: annual Nile flow at Aswan, 1871-1970 (Durbin and Koopman) |

For India: RBI's Database on Indian Economy (dbie.rbi.org.in) and MOSPI (mospi.gov.in) publish
CPI, WPI, IIP, GDP and policy rates as downloadable Excel/CSV files. Download a file there and
pass its path with `--data`. Some Indian series are also on FRED (see `tsplain datasets`).
