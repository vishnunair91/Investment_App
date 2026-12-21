"""CPU-only, price-based research model. All outputs are advisory and cached."""
from datetime import datetime, timedelta, timezone
import json
import math

import numpy as np
import pandas as pd

# Illustrative, present-day universe. Historical membership is not reconstructed.
DEFAULT_UNIVERSE = '''AAPL MSFT NVDA GOOGL AMZN META BRK-B JPM BAC WFC GS MS V MA AXP
JNJ UNH LLY MRK ABBV PFE TMO ABT XOM CVX COP SLB CAT GE HON UPS UNP DE RTX LMT
WMT COST HD LOW MCD SBUX NKE PG KO PEP CL DIS NFLX CMCSA ORCL CRM ADBE AMD INTC
AVGO QCOM TXN AMAT MU IBM CSCO NEE DUK SO LIN APD FCX PLD AMT'''.split()
FEATURES = ['mom21', 'mom63', 'mom126', 'vol21', 'vol63', 'draw63',
            'relative21', 'relative63', 'volume_ratio']
VERSION = 'price-v1'


def now():
    return datetime.now(timezone.utc)


def options(settings):
    cfg = settings.get('ml_research', {})
    universe = cfg.get('universe', DEFAULT_UNIVERSE)
    if not isinstance(universe, list) or not universe:
        raise ValueError('ml_research.universe must be a nonempty ticker list')
    symbols = list(dict.fromkeys(str(s).strip().upper() for s in universe))
    if any(not s or any(c not in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-' for c in s)
           or s in ('.', '..') for s in symbols):
        raise ValueError('Invalid ML universe ticker')
    result = {'universe': symbols, 'history_years': 7, 'horizon_sessions': 30,
              'refresh_days': 7, 'min_symbols': 20, 'boosting': True, 'auto_refresh': True}
    result.update({k: cfg[k] for k in result if k in cfg and k != 'universe'})
    for key, lo, hi in [('history_years', 2, 20), ('horizon_sessions', 5, 126),
                        ('refresh_days', 1, 90), ('min_symbols', 5, 1000)]:
        if type(result[key]) is not int or not lo <= result[key] <= hi:
            raise ValueError(f'ml_research.{key} must be an integer from {lo} to {hi}')
    for key in ('boosting', 'auto_refresh'):
        if type(result[key]) is not bool:
            raise ValueError(f'ml_research.{key} must be boolean')
    return result


def schema(store):
    with store.connect() as db:
        db.executescript('''
        CREATE TABLE IF NOT EXISTS ml_prices (
          symbol TEXT, day TEXT, close REAL, volume REAL, PRIMARY KEY(symbol,day));
        CREATE TABLE IF NOT EXISTS ml_predictions (
          as_of TEXT, symbol TEXT, model TEXT, horizon INTEGER, prediction REAL,
          actual REAL, PRIMARY KEY(as_of,symbol,model,horizon));
        CREATE TABLE IF NOT EXISTS ml_forecast_meta (
          as_of TEXT, symbol TEXT, model TEXT, horizon INTEGER, captured_at TEXT,
          version TEXT, PRIMARY KEY(as_of,symbol,model,horizon));
        CREATE TABLE IF NOT EXISTS ml_outcome_detail (
          as_of TEXT, symbol TEXT, model TEXT, horizon INTEGER, end_day TEXT,
          stock_return REAL, spy_return REAL, PRIMARY KEY(as_of,symbol,model,horizon));
        ''')


def download(store, symbols, years, fetch=None):
    if fetch is None:
        import yfinance as yf
        def fetch(symbol, start, end):
            return yf.Ticker(symbol).history(start=start, end=end, auto_adjust=True,
                                              interval='1d', raise_errors=True)
    today = now().date()
    # Exclude today's potentially incomplete bar.
    end = today.isoformat()
    failures = {}
    for index, symbol in enumerate(symbols, 1):
        print(f'ML prices {index}/{len(symbols)}: {symbol}', flush=True)
        try:
            with store.connect() as db:
                last = db.execute('SELECT MAX(day) FROM ml_prices WHERE symbol=?', (symbol,)).fetchone()[0]
            start = (datetime.fromisoformat(last).date() - timedelta(days=14) if last
                     else today - timedelta(days=math.ceil(years * 365.25))).isoformat()
            frame = fetch(symbol, start, end)
            if frame is None or frame.empty:
                raise ValueError('No daily prices returned')
            rows = []
            for stamp, row in frame.iterrows():
                day = stamp.date().isoformat()
                close, volume = float(row['Close']), float(row['Volume'])
                if start <= day < end and math.isfinite(close) and close > 0 and math.isfinite(volume) and volume >= 0:
                    rows.append((symbol, day, close, volume))
            if not rows:
                raise ValueError('No completed daily prices returned')
            with store.connect() as db:
                # Adjust older prices to the provider's current split/dividend basis.
                # Use the latest overlapping observation as the adjustment anchor.
                if last:
                    for _, day, close, _ in reversed(rows):
                        old = db.execute('SELECT close FROM ml_prices WHERE symbol=? AND day=?', (symbol, day)).fetchone()
                        if old and old[0] > 0:
                            ratio = close / old[0]
                            db.execute('UPDATE ml_prices SET close=close*? WHERE symbol=? AND day<?', (ratio, symbol, start))
                            break
                db.executemany('INSERT OR REPLACE INTO ml_prices VALUES (?,?,?,?)', rows)
        except Exception as exc:
            failures[symbol] = str(exc)[:200]
    return failures


def load_prices(store, symbols):
    with store.connect() as db:
        rows = db.execute('SELECT symbol,day,close,volume FROM ml_prices ORDER BY day').fetchall()
    result = {s: [] for s in symbols}
    for symbol, day, close, volume in rows:
        if symbol in result:
            result[symbol].append((day, close, volume))
    return result


def dataset(prices, universe, horizon):
    def series(symbol, index):
        rows = prices.get(symbol, [])
        frame = pd.DataFrame(rows, columns=['day', 'close', 'volume']).set_index('day')
        return frame.reindex(index)
    bench_rows = prices.get('SPY', [])
    if len(bench_rows) < 160 + horizon:
        raise ValueError('Not enough SPY history for training')
    dates = pd.Index([r[0] for r in bench_rows])
    bench = pd.Series([r[1] for r in bench_rows], index=dates, dtype=float)
    monthly = set(pd.Series(dates, index=dates).groupby(dates.str[:7]).last())
    training, latest = [], []
    for symbol in universe:
        frame = series(symbol, dates)
        close = frame['close'].astype(float)
        volume = frame['volume'].astype(float)
        ret = close.pct_change(fill_method=None)
        features = pd.DataFrame({
            'mom21': close / close.shift(21) - 1,
            'mom63': close / close.shift(63) - 1,
            'mom126': close / close.shift(126) - 1,
            'vol21': ret.rolling(21).std(), 'vol63': ret.rolling(63).std(),
            'draw63': close / close.rolling(63).max() - 1,
            'relative21': close / close.shift(21) - bench / bench.shift(21),
            'relative63': close / close.shift(63) - bench / bench.shift(63),
            'volume_ratio': volume / volume.rolling(21).mean() - 1})
        target = (close.shift(-horizon) / close - bench.shift(-horizon) / bench)
        end_dates = pd.Series(dates, index=dates).shift(-horizon)
        features = features.replace([np.inf, -np.inf], np.nan)
        for day in dates:
            if day not in monthly and day != dates[-1]:
                continue
            values = features.loc[day]
            if values.isna().any():
                continue
            row = {'day': day, 'symbol': symbol, **values.to_dict()}
            if day == dates[-1]:
                latest.append(row)
            if day in monthly and pd.notna(target.loc[day]) and pd.notna(end_dates.loc[day]):
                training.append({**row, 'target': float(target.loc[day]), 'end': end_dates.loc[day]})
    return pd.DataFrame(training), pd.DataFrame(latest), dates


def fit_predict(name, x, y, future):
    """Small NumPy models. All preprocessing is fitted on training rows only."""
    x, y, future = np.asarray(x, float), np.asarray(y, float), np.asarray(future, float)
    if name == 'ridge':
        mean, scale = x.mean(axis=0), x.std(axis=0)
        scale[scale == 0] = 1
        z, f = (x - mean) / scale, (future - mean) / scale
        center = y.mean()
        coef = np.linalg.solve(z.T @ z + 10 * np.eye(z.shape[1]), z.T @ (y - center))
        return center + f @ coef
    # Gradient boosting with depth-one regression trees and squared-error loss.
    splits = []
    for j in range(x.shape[1]):
        for threshold in np.unique(np.quantile(x[:, j], np.linspace(.05, .95, 19))):
            mask = x[:, j] <= threshold
            if mask.any() and (~mask).any():
                splits.append((j, threshold, mask))
    fitted = np.full(len(y), y.mean())
    predicted = np.full(len(future), y.mean())
    for _ in range(100):
        residual = y - fitted
        best, gain = None, -np.inf
        for j, threshold, mask in splits:
            left, right = residual[mask].mean(), residual[~mask].mean()
            score = mask.sum() * left**2 + (~mask).sum() * right**2
            if score > gain:
                best, gain = (j, threshold, mask, left, right), score
        if best is None:
            break
        j, threshold, mask, left, right = best
        fitted += .05 * np.where(mask, left, right)
        predicted += .05 * np.where(future[:, j] <= threshold, left, right)
    return predicted


def fit_models(train, latest, cfg):
    names = ['ridge', 'boosting'] if cfg['boosting'] else ['ridge']
    if train.empty or latest.empty or train['symbol'].nunique() < cfg['min_symbols']:
        raise ValueError('Insufficient eligible symbols or historical training rows')
    dates = sorted(train['day'].unique())
    if len(dates) < 24:
        raise ValueError('At least 24 monthly training dates are required')
    results, predictions = {}, {}
    folds = np.array_split(dates[int(len(dates) * .6):], 3)
    for name in names:
        tested = []
        for fold in folds:
            if not len(fold):
                continue
            # Purge labels reaching into the test period.
            a = train[(train['day'] < fold[0]) & (train['end'] < fold[0])]
            b = train[train['day'].isin(fold)].copy()
            if len(a) < 50 or b.empty:
                continue
            b['pred'] = fit_predict(name, a[FEATURES], a['target'], b[FEATURES])
            tested.append(b[['day', 'target', 'pred']])
        if not tested:
            raise ValueError('No valid chronological evaluation folds')
        test = pd.concat(tested, ignore_index=True)
        correlations, top_excess = [], []
        for _, group in test.groupby('day'):
            if len(group) >= 5:
                corr = group['pred'].rank().corr(group['target'].rank())
                if pd.notna(corr):
                    correlations.append(float(corr))
                top = group.nlargest(max(1, math.ceil(len(group) * .2)), 'pred')
                top_excess.append(float(top['target'].mean() - group['target'].mean()))
        results[name] = {'test_rows': len(test), 'test_dates': int(test['day'].nunique()),
            'mae_pct_points': float((test['pred'] - test['target']).abs().mean() * 100),
            'zero_mae_pct_points': float(test['target'].abs().mean() * 100),
            'mean_rank_correlation': float(np.mean(correlations)) if correlations else None,
            'top_quintile_vs_equal_weight_pct_points': float(np.mean(top_excess) * 100) if top_excess else None}
        predictions[name] = fit_predict(name, train[FEATURES], train['target'], latest[FEATURES])
    return results, predictions


def settle(store, prices, dates):
    lookup = {s: dict((r[0], r[1]) for r in rows) for s, rows in prices.items()}
    bench = lookup.get('SPY', {})
    positions = {day: i for i, day in enumerate(dates)}
    with store.connect() as db:
        pending = db.execute('SELECT as_of,symbol,model,horizon FROM ml_predictions WHERE actual IS NULL').fetchall()
        for day, symbol, model, horizon in pending:
            i = positions.get(day)
            if i is None or i + horizon >= len(dates):
                continue
            end = dates[i + horizon]
            stock = lookup.get(symbol, {})
            if all(d in series and series[d] > 0 for series in (stock, bench) for d in (day, end)):
                actual = stock[end] / stock[day] - bench[end] / bench[day]
                db.execute('UPDATE ml_predictions SET actual=? WHERE as_of=? AND symbol=? AND model=? AND horizon=?',
                           (actual, day, symbol, model, horizon))
                db.execute('INSERT OR IGNORE INTO ml_outcome_detail VALUES (?,?,?,?,?,?,?)',
                           (day, symbol, model, horizon, end, stock[end]/stock[day]-1, bench[end]/bench[day]-1))


def run(store, settings, tracked, fetch=None):
    schema(store)
    cfg = options(settings)
    universe = list(dict.fromkeys(cfg['universe'] + list(tracked)))
    symbols = list(dict.fromkeys(['SPY'] + universe))
    failures = download(store, symbols, cfg['history_years'], fetch)
    prices = load_prices(store, symbols)
    train, latest, dates = dataset(prices, universe, cfg['horizon_sessions'])
    if (now().date() - datetime.fromisoformat(dates[-1]).date()).days > 7:
        raise ValueError('SPY prices are stale; check the price download')
    metrics, predictions = fit_models(train, latest, cfg)
    settle(store, prices, dates)
    current = []
    for i, row in latest.reset_index(drop=True).iterrows():
        if row['symbol'] not in tracked:
            continue
        for name, values in predictions.items():
            prediction = float(values[i])
            with store.connect() as db:
                key = (row['day'], row['symbol'], name, cfg['horizon_sessions'])
                inserted = db.execute('INSERT OR IGNORE INTO ml_predictions VALUES (?,?,?,?,?,NULL)',
                                      (*key, prediction)).rowcount
                if inserted:
                    db.execute('INSERT OR IGNORE INTO ml_forecast_meta VALUES (?,?,?,?,?,?)',
                               (*key, now().isoformat(), VERSION))
                # Repeated training on the same price date must show the saved forecast.
                prediction = db.execute('SELECT prediction FROM ml_predictions WHERE as_of=? AND symbol=? AND model=? AND horizon=?', key).fetchone()[0]
            current.append({'symbol': row['symbol'], 'model': name, 'excess_return_pct': prediction * 100})
    with store.connect() as db:
        evaluated = db.execute('SELECT model,COUNT(*),AVG(ABS(prediction-actual)) FROM ml_predictions '
                               'WHERE actual IS NOT NULL AND horizon=? GROUP BY model', (cfg['horizon_sessions'],)).fetchall()
    report = {'status': 'ready', 'version': VERSION, 'trained_at': now().isoformat(),
              'as_of': dates[-1], 'horizon_sessions': cfg['horizon_sessions'],
              'training_symbols': int(train['symbol'].nunique()), 'training_rows': len(train),
              'training_start': str(train['day'].min()), 'training_end': str(train['day'].max()),
              'validation': metrics, 'predictions': current, 'download_failures': failures,
              'missing_tracked': sorted(set(tracked) - {p['symbol'] for p in current}),
              'live_evaluation': {r[0]: {'count': r[1], 'mae_pct_points': r[2] * 100} for r in evaluated}}
    store.save_report('ml_research', report)
    return report


def refresh_if_due(store, settings, tracked):
    # The first explicit --ml-train enables scheduled refreshes.
    state = store.report('ml_schedule')
    if not state:
        return
    cfg = options(settings)
    if not cfg['auto_refresh']:
        return
    last = datetime.fromisoformat(state['data']['attempted_at'])
    days = 1 if state['data'].get('failed') else cfg['refresh_days']
    if now() - last < timedelta(days=days):
        return
    scheduled_run(store, settings, tracked)


def scheduled_run(store, settings, tracked, fetch=None):
    try:
        report = run(store, settings, tracked, fetch)
    except Exception as exc:
        store.save_report('ml_schedule', {'attempted_at': now().isoformat(), 'failed': True, 'error': str(exc)[:300]})
        raise
    store.save_report('ml_schedule', {'attempted_at': now().isoformat(), 'failed': False})
    return report


def performance_dashboard(store, settings):
    """Summarize recorded forecasts without generating historical predictions."""
    schema(store)
    horizon = options(settings)['horizon_sessions']
    with store.connect() as db:
        rows = db.execute('''SELECT p.*, m.captured_at, m.version, d.end_day,
            d.stock_return, d.spy_return FROM ml_predictions p
            LEFT JOIN ml_forecast_meta m USING(as_of,symbol,model,horizon)
            LEFT JOIN ml_outcome_detail d USING(as_of,symbol,model,horizon)
            WHERE p.horizon=? ORDER BY p.as_of,p.symbol,p.model''', (horizon,)).fetchall()
        dates = [r[0] for r in db.execute("SELECT day FROM ml_prices WHERE symbol='SPY' ORDER BY day")]
    positions = {day: i for i, day in enumerate(dates)}
    records = []
    for r in rows:
        day, symbol, model, h, prediction, actual = (r[k] for k in
            ('as_of','symbol','model','horizon','prediction','actual'))
        pos = positions.get(day)
        end = r['end_day'] or (dates[pos+h] if pos is not None and pos+h < len(dates) else None)
        remaining = max(0, h - (len(dates)-1-pos)) if pos is not None else None
        records.append({'as_of': day, 'symbol': symbol, 'model': model, 'horizon': h,
            'prediction_pp': prediction*100, 'actual_pp': actual*100 if actual is not None else None,
            'error_pp': abs(prediction-actual)*100 if actual is not None else None,
            'stock_return_pct': r['stock_return']*100 if r['stock_return'] is not None else None,
            'spy_return_pct': r['spy_return']*100 if r['spy_return'] is not None else None,
            'end_day': end, 'sessions_remaining': remaining if actual is None else 0,
            'captured_at': r['captured_at'], 'version': r['version'],
            'status': 'matured' if actual is not None else ('awaiting refresh' if remaining == 0 else 'pending')})

    def summarize(group):
        done = [r for r in group if r['actual_pp'] is not None]
        directed = [r for r in done if r['prediction_pp'] != 0 and r['actual_pp'] != 0]
        return {'matured': len(done), 'pending': len(group)-len(done),
            'mae_pp': float(np.mean([r['error_pp'] for r in done])) if done else None,
            'zero_mae_pp': float(np.mean([abs(r['actual_pp']) for r in done])) if done else None,
            'direction_hit_pct': 100*sum(r['prediction_pp']*r['actual_pp'] > 0 for r in directed)/len(directed) if directed else None,
            'direction_count': len(directed), 'legacy_count': sum(not r['captured_at'] for r in group)}

    grouped = {}
    for row in records:
        grouped.setdefault((row['symbol'], row['model']), []).append(row)
    summaries = [{'symbol': s, 'model': m, **summarize(g)} for (s,m),g in sorted(grouped.items())]
    # Compare top pick with equal weight and SPY on matching, non-overlapping windows.
    benchmarks = []
    for model in sorted({r['model'] for r in records}):
        by_day = {}
        for r in records:
            if r['model'] == model:
                by_day.setdefault(r['as_of'], []).append(r)
        last_end, picks = '', []
        for day, group in sorted(by_day.items()):
            if day < last_end or len(group) < 2 or any(r['actual_pp'] is None or not r['end_day'] for r in group):
                continue
            top = max(group, key=lambda r: (r['prediction_pp'], r['symbol']))
            picks.append((top['actual_pp'], float(np.mean([r['actual_pp'] for r in group]))))
            last_end = max(r['end_day'] for r in group)
        benchmarks.append({'model': model, 'windows': len(picks),
            'top_vs_spy_pp': float(np.mean([p[0] for p in picks])) if picks else None,
            'equal_vs_spy_pp': float(np.mean([p[1] for p in picks])) if picks else None,
            'top_vs_equal_pp': float(np.mean([p[0]-p[1] for p in picks])) if picks else None})

    # Empirical residual bands use only timestamped, matured forecasts and distinct
    # non-overlapping windows. They are exploratory, with no guaranteed coverage.
    bands = {}
    for model in sorted({r['model'] for r in records}):
        by_day = {}
        for r in records:
            if (r['model'] == model and r['actual_pp'] is not None and r['captured_at']
                    and r['version'] == VERSION and r['end_day']):
                by_day.setdefault(r['as_of'], []).append(r)
        last_end, residuals, windows = '', [], 0
        for day, group in sorted(by_day.items()):
            if day < last_end:
                continue
            residuals.extend(r['actual_pp']-r['prediction_pp'] for r in group)
            windows += 1
            last_end = max(r['end_day'] for r in group)
        bands[model] = {'windows': windows, 'observations': len(residuals),
            'residual_p10_pp': float(np.quantile(residuals,.1)) if windows >= 8 and len(residuals) >= 20 else None,
            'residual_p90_pp': float(np.quantile(residuals,.9)) if windows >= 8 and len(residuals) >= 20 else None}
    return {'horizon': horizon, 'summaries': summaries, 'benchmarks': benchmarks,
            'bands': bands, 'records': list(reversed(records))[:120], 'total': len(records)}
