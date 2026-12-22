"""Price-only, chronological validation of the dashboard's historical rank."""
from datetime import datetime, timedelta, timezone
import math

import numpy as np
import pandas as pd
import ml_research

VERSION = "price-rank-v1"
HORIZONS = (7, 30, 90)


def options(settings):
    cfg = settings.get("historical_validation", {})
    result = {"enabled": True, "history_years": 7, "lookback_sessions": 60, "refresh_days": 7}
    result.update({k: cfg[k] for k in result if k in cfg})
    if type(result["enabled"]) is not bool:
        raise ValueError("historical_validation.enabled must be boolean")
    for key, low, high in (("history_years", 2, 20), ("lookback_sessions", 20, 252),
                           ("refresh_days", 1, 90)):
        if type(result[key]) is not int or not low <= result[key] <= high:
            raise ValueError(f"historical_validation.{key} must be {low} to {high}")
    cost = settings.get("research_cost_bps", 20)
    if isinstance(cost, bool) or not isinstance(cost, (int, float)) or not math.isfinite(cost) or cost < 0:
        raise ValueError("research_cost_bps must be nonnegative")
    result["cost_bps"] = cost
    return result


def prices_from_store(store, symbols):
    ml_research.schema(store)
    prices = {}
    with store.connect() as db:
        for symbol in symbols:
            rows = db.execute("SELECT day,close FROM ml_prices WHERE symbol=? ORDER BY day", (symbol,)).fetchall()
            prices[symbol] = {day: close for day, close in rows
                              if close is not None and math.isfinite(close) and close > 0}
    return prices


def price_ranks(frame):
    """Same return, volatility and drawdown percentiles as the dashboard."""
    returns = frame.iloc[-1] / frame.iloc[0] - 1
    volatility = frame.pct_change().iloc[1:].std()
    drawdown = (frame / frame.cummax() - 1).min()
    score = 0.40 * returns.rank(pct=True) + 0.35 * (-volatility).rank(pct=True) + 0.25 * drawdown.rank(pct=True)
    return score, returns, -volatility, drawdown


def summarize(samples):
    if not samples:
        return {"windows": 0}
    names = ("price_rank", "momentum", "low_volatility", "small_drawdown", "equal_weight", "spy")
    result = {"windows": len(samples), "strategies": {}}
    for name in names:
        returns = np.array([s["returns_pct"][name] for s in samples], dtype=float)
        equal = np.array([s["returns_pct"]["equal_weight"] for s in samples])
        spy = np.array([s["returns_pct"]["spy"] for s in samples])
        equity = np.r_[1.0, np.cumprod(1 + returns / 100)]
        drawdown = float((equity / np.maximum.accumulate(equity) - 1).min() * 100)
        result["strategies"][name] = {
            "mean_net_pct": float(returns.mean()), "excess_equal_pp": float((returns - equal).mean()),
            "excess_spy_pp": float((returns - spy).mean()),
            "win_vs_equal_pct": float((returns > equal + 1e-9).mean() * 100),
            "win_vs_spy_pct": float((returns > spy + 1e-9).mean() * 100),
            "window_end_drawdown_pct": drawdown}
    return result


def evaluate(prices, tracked, cfg):
    if len(tracked) < 2 or "SPY" in tracked:
        return {"status": "insufficient", "detail": "At least two tracked stocks excluding SPY are required."}
    days = sorted(prices.get("SPY", {}))
    if not days:
        return {"status": "insufficient", "detail": "SPY adjusted price history is missing."}
    frame = pd.DataFrame({s: [prices.get(s, {}).get(d, np.nan) for d in days] for s in tracked}, index=days)
    spy = np.array([prices["SPY"][d] for d in days])
    lookback = cfg["lookback_sessions"]
    horizons = {}
    for horizon in HORIZONS:
        samples, skipped = [], 0
        # The signal uses data through decision day. Enter at the next close.
        # The next decision is at the previous exit, so holding periods do not overlap.
        for decision in range(lookback, len(days) - horizon - 1, horizon + 1):
            entry, end = decision + 1, decision + 1 + horizon
            history = frame.iloc[decision - lookback:decision + 1]
            holding = frame.iloc[entry:end + 1]
            if history.isna().any().any() or holding.isna().any().any():
                skipped += 1
                continue
            score, momentum, lowvol, draw = price_ranks(history)
            def leader(values):
                return sorted(tracked, key=lambda s: (-float(values[s]), s))[0]
            picks = {"price_rank": leader(score), "momentum": leader(momentum),
                     "low_volatility": leader(lowvol), "small_drawdown": leader(draw)}
            asset_returns = (frame.iloc[end] / frame.iloc[entry] - 1) * 100
            cost = cfg["cost_bps"] / 100
            net = {k: float(asset_returns[s] - cost) for k, s in picks.items()}
            net["equal_weight"] = float(asset_returns.mean() - cost)
            net["spy"] = float((spy[end] / spy[entry] - 1) * 100 - cost)
            samples.append({"decision_day": days[decision], "entry_day": days[entry],
                            "end_day": days[end], "candidate": picks["price_rank"], "returns_pct": net})
        horizons[str(horizon)] = {**summarize(samples), "skipped_windows": skipped,
                                  "recent": list(reversed(samples[-8:]))}
    return {"status": "available" if any(v["windows"] for v in horizons.values()) else "insufficient",
            "first_spy_day": days[0], "last_spy_day": days[-1], "tracked": tracked,
            "lookback_sessions": lookback, "cost_bps": cfg["cost_bps"], "horizons": horizons,
            "detail": "Price-only shadow test using today's tracked list. News, valuation, fundamentals and holdings are not backtested.",
            "limitations": "Present-day watchlist introduces selection bias. Signals enter at the next close. "
                           "Adjusted prices are a total-return proxy. Equal costs are deducted per window; "
                           "drawdown uses window-end values only. No automatic weight changes."}


def refresh(store, settings, tracked, force=False, fetch=None):
    cfg = options(settings)
    if not cfg["enabled"] and not force:
        return
    previous = store.report("historical_validation")
    current = datetime.now(timezone.utc)
    fingerprint = {"version": VERSION, "tracked": sorted(set(tracked)), "options": cfg}
    if previous and not force:
        data = previous["data"]
        if data.get("fingerprint") == fingerprint:
            attempted = datetime.fromisoformat(data["attempted_at"])
            wait = 1 if data.get("download_failures") else cfg["refresh_days"]
            if current - attempted < timedelta(days=wait):
                return
    symbols = list(dict.fromkeys(["SPY"] + list(tracked)))
    ml_research.schema(store)
    failures = ml_research.download(store, symbols, cfg["history_years"], fetch)
    report = evaluate(prices_from_store(store, symbols), list(tracked), cfg)
    report.update(fingerprint=fingerprint, attempted_at=current.isoformat(), download_failures=failures)
    store.save_report("historical_validation", report)


def dashboard(store, settings, tracked):
    cfg = options(settings)
    if not cfg["enabled"]:
        return {"status": "disabled"}
    report = store.report("historical_validation")
    if not report:
        return {"status": "pending", "detail": "Waiting for the first historical validation cycle."}
    data = report["data"]
    expected = {"version": VERSION, "tracked": sorted(set(tracked)), "options": cfg}
    if data.get("fingerprint") != expected:
        return {"status": "pending", "detail": "Settings changed. Waiting for a new validation cycle."}
    return data
