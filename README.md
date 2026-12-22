# Research window and allocation update

Stop app.py with Ctrl+C. Back up app.py and dashboard.html, then replace them
with the updated files. Keep config.json, stocks.json, data/ and .venv.
Restart app.py. No retraining is required.

The dashboard Research window selector controls return, volatility, drawdown,
relative historical scores, research notes, the monthly review and suggested
allocation. All stored sessions uses the common price history retained in SQLite.
Fixed windows require one more close than the session count. Unavailable windows
show no score until sufficient history exists. The separate return-window display
remains available for comparison.

The suggested split defaults to no concentration cap. Enable the cap checkbox to
use the configured monthly cap. Choose Highest score only to assign the available
contribution to one eligible stock. This selects the relative leader even when
absolute returns are negative. Concentration still contributes to the research
score. The separate monthly review retains its configured cap. Existing saved
verdicts and ML models are unchanged.

---

# Market-aware investment split

The Suggested investment split panel defaults to market-aware mode. It allocates
new contributions in proportion to the existing monthly research scores, using
available historical risk and return, valuation, news, financial health and
tracked concentration. Optional factors are excluded when coverage is incomplete.
Each purchase is conservatively capped using tracked holdings and the configured
monthly concentration cap. Any unused budget remains cash. The cash reserve is
user-controlled. Existing positions may remain above the cap.

The saved USD/INR rate is used when available; enter a rate to override it.
ML forecasts remain experimental and do not affect the split. Suggestions are
heuristic, based on stored data, and exclude fees, taxes and untracked assets.
The historical-score and equal-split scenarios remain available.

Stop and restart app.py after updating. Keep config.json, stocks.json, data/ and
.venv. No retraining is required.

---

# Prediction performance dashboard update

Stop app.py with Ctrl+C. Back up app.py, dashboard.html, ml_research.py and data/.
Replace the three application files with the versions in this update. Keep
config.json, stocks.json, data/ and .venv. No retraining is required to see saved forecasts.
Restart with `python app.py` and open the dashboard. The new Prediction performance
section appears below ML research signals. The API is `/v1/ml-performance`.

The dashboard shows matured and pending forecasts, per-stock error and direction
accuracy, a zero-excess-return baseline, and non-overlapping top-pick comparisons
against SPY and equal weight. Results are close-to-close and exclude costs, taxes
and currency effects. The current configured ML horizon is used. The latest 120
forecast rows are displayed, with summaries covering all saved rows at that horizon.

New forecasts record capture time and model version. Earlier records lack capture
timestamps and are included in descriptive summaries with that limitation. New
outcomes store stock and SPY returns at settlement. ML settlement occurs on ML
refresh, normally every seven days. Empirical ranges appear after at least eight
non-overlapping timestamped windows and 20 matured observations per model.
These ranges are exploratory and have no guaranteed coverage.

Monthly review history uses the first saved verdict per calendar month for the
current watchlist. It records suggestions, not actual trades. Forecasts may overlap,
and small samples and changing watchlists limit conclusions.

---

# Local ML research upgrade

Stop app.py with Ctrl+C before replacing files. Back up app.py, dashboard.html,
requirements.txt and data/ first. Copy app.py, dashboard.html, ml_research.py and
requirements.txt into D:\InvestmentAI\Multi. Keep your existing config.json,
stocks.json, data/ and .venv. README.md is optional documentation.

In PowerShell, from D:\InvestmentAI\Multi, run

```powershell
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe app.py --ml-train
& .\.venv\Scripts\python.exe app.py
```

Open http://127.0.0.1:8765/dashboard and find ML research signals. Keep your
existing API environment variables for the other dashboard features. The first
ML command downloads about seven years of daily adjusted prices for the built-in
research universe and SPY using Yahoo Finance. It needs internet access, may take
several minutes or longer, and prints progress. Provider limits or failed tickers
can affect coverage. Re-run --ml-train to retry. No brokerage orders are placed.

After a successful bootstrap the service refreshes and retrains every seven days
while it is running. It fetches overlapping recent prices incrementally and stores
ML data in the existing data/learning.sqlite3 under separate tables. You can run
--ml-train manually to refresh sooner. The main dashboard and its monthly review
score remain unchanged. The local models do not use Ollama, news, fundamentals or
macro data as inputs in this first version. Ollama continues serving the existing
features when enabled.

Optional config.json settings can be added as another top-level property

```json
"ml_research": {
  "history_years": 7,
  "horizon_sessions": 30,
  "refresh_days": 7,
  "min_symbols": 20,
  "boosting": true,
  "auto_refresh": true
}
```

You may also set `universe` to an array of ticker strings to replace the built-in
research list. Your tracked stocks are always added. SPY is downloaded as the
benchmark. Set `auto_refresh` to false to stop scheduled ML runs. Keep at least
24 monthly training dates and enough eligible stocks for your chosen settings.
Changing the history length does not automatically remove stored older prices.

The models are standardized ridge regression and gradient boosting with shallow
stumps, implemented in NumPy. They estimate the stock's return minus SPY over the
next horizon. Historical validation uses expanding chronological folds and removes
training labels that reach the test period. It reports mean absolute error against
a zero-excess forecast, cross-sectional rank correlation and the average gross
return difference between the top 20% and equal-weight research universe. Windows
can overlap, and the top-group comparison excludes costs and is not a tradable
portfolio backtest. Saved forecasts are evaluated once their horizon matures.

The built-in universe is a present-day list and has survivorship bias. Yahoo data
can be revised. Historical fundamentals and news are not included. Results can
be unstable and do not establish future profitability. The existing rule-based
research and monthly plan remain independent of ML. The API report is available
at http://127.0.0.1:8765/v1/ml-research.

---

# Financial research dashboard

## Upgrade

Stop app.py with Ctrl+C. Back up app.py, dashboard.html and your data folder.
Replace only app.py and dashboard.html from the update ZIP. Keep config.json,
stocks.json, data and the existing Python environment. SQLite creates the new
valuation_history table automatically.

## Start in PowerShell

    cd D:\InvestmentAI\Multi
    $env:FINNHUB_API_KEY = "your-existing-key"
    $env:SEC_USER_AGENT = "StockResearch your-contact-email@example.com"
    $env:MASSIVE_API_KEY = "your-existing-massive-key"
    # Optional, for US economic indicators
    $env:FRED_API_KEY = "your-fred-key"
    & "D:\InvestmentAI\Multi\.venv\Scripts\python.exe" app.py

Use your actual contact email for SEC. FRED keys are available at
https://fred.stlouisfed.org/docs/api/api_key.html . Omit the FRED variable if
you do not want macro data. Set environment variables in the same shell as
the app. Open http://127.0.0.1:8765/dashboard.

## Financial facts

SEC Company Facts supplies annual US-GAAP USD data. The dashboard displays
revenue growth, operating margin, free cash flow, diluted EPS growth,
return on equity and long-term debt where supported tags exist. Annual
metrics are matched by fiscal year and filing date. Missing facts remain
unavailable. Company-specific tags and non-USD reporting may be unsupported.

The financial score averages three bounded measures. Revenue growth is
scaled from -20% to 30%, operating margin from -10% to 40%, and free cash
flow margin from -10% to 35%. Values outside the ranges are clipped.
These are heuristic scales and can favor certain industries. The feature
is included only when all tracked stocks have the required facts.

With fundamentals available, base weights are concentration 25%, history
20%, valuation 20%, news 15% and fundamentals 20%. Missing optional
features are removed and weights rescaled. Without fundamentals, the
previous base weights remain 30%, 25%, 25% and 20%. Existing adaptive
multipliers remain bounded and require eight non-overlapping 30-session
windows per feature.

## Valuation history

Trailing P/E observations are saved as collected. Once every stock has at
least 20 observations, valuation blends relative watchlist P/E with each
stock's own observed P/E range. No historical P/E is fabricated. P/E
comparisons across industries can be misleading.

## Evaluation and risk

Walk-forward results use saved verdicts and subsequent 7-, 30- and
90-session price returns. Each horizon uses non-overlapping windows.
The report compares the candidate, equal-weight watchlist and historical
leader. The illustrative round-trip cost defaults to 20 basis points for
both candidate and equal-weight benchmark. Change research_cost_bps in
config.json to adjust it. Taxes, FX and actual trading costs are excluded.
Prior snapshots remain usable, but new features cannot be evaluated before
they were collected. Small samples are unreliable.

Portfolio risk shows correlations, volatility and drawdown using current
holdings weights applied daily to historical returns. This assumes daily
rebalancing and excludes dividends. It is descriptive and does not change
the monthly score.

## Economic context

FRED provides the federal funds rate, 10-year Treasury yield, CPI and
unemployment. These appear as context only. FRED observations can be revised;
this version does not use ALFRED vintages for historical testing.

## Diagnostics

- /v1/research provides fundamentals, valuation observations, risk, macro and evaluation.
- /v1/status reports collection errors.
- /v1/learning shows saved verdicts and feedback.
- /v1/sources shows news provider status.

Optional settings include enable_fundamentals, enable_macro and
research_cost_bps. The local Ollama model remains optional for news.
No orders are placed. Scores are research heuristics and cannot guarantee
future returns.

## Historical price validation

The Price strategy backtest panel evaluates the dashboard's price-ranking
rule on earlier adjusted closes. It compares the selected stock with an
equal-weight watchlist and SPY over non-overlapping 7-, 30- and 90-session
periods. The signal uses closes through the decision date and enters at the
next close. The test uses today's tracked symbols and has selection bias.
It does not reconstruct historical news, valuation, holdings or fundamentals,
and it does not change recommendation weights.

Validation refreshes weekly by default. To refresh immediately, stop the app
and run `python app.py --validate-history` or `InvestmentAI.exe --validate-history`.
The first run may download several years of prices for the tracked stocks
and SPY. Network failures are displayed in the panel.

Optional config.json settings:

```json
"historical_validation": {
  "enabled": true,
  "history_years": 7,
  "lookback_sessions": 60,
  "refresh_days": 7
}
```

## Windows executable settings

The build creates editable config.json and stocks.json beside InvestmentAI.exe.
The executable reads each sidecar when present. If a sidecar is absent, it
uses the copy in %LOCALAPPDATA%\InvestmentAI. Restart the app after edits.
The database remains in %LOCALAPPDATA%\InvestmentAI\data. Existing sidecars
are preserved when rebuilding into the same output folder. If you previously
edited the AppData copies, copy them beside the executable before launching
to keep those settings.
