#!/usr/bin/env python3
"""Build user_historical_info.csv with strictly pre-open (< 09:15 IST on date D) features.

  python prepare_user_historical_info.py --dates data/all_dates.txt --names data/n50_names.txt \
                                         --out user_historical_info.csv

Strictly zero look-ahead guarantees for row (date=D, name=S):
  1. NSE stocks, ^NSEI, ^INDIAVIX daily bars: strictly bar_date < D.
  2. US daily indices (^GSPC, ^IXIC, ^VIX): strictly us_date < D (~01:30-02:30 IST on D).
  3. FX/Commodity daily bars (BZ=F, INR=X): strictly bar_date < D.
  4. Hourly (1h) Asian & Global Futures bars (ES=F, NQ=F, ^N225, ^HSI, BZ=F, INR=X):
     strictly bar_start_utc <= D 02:45 UTC (meaning bar_end_ist <= D 09:15 IST!).
  5. Corporate Earnings schedule flags: derived solely from announcement timestamps
     (post-close D-1..09:15 IST on D, or scheduled same-day announcement).
All rolling/EWM/Hawkes/CUSUM/Hurst indicators are strictly backward-looking.
"""
import argparse
import datetime
import math
import warnings

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings('ignore')

MACRO_SYMS = {
    '^NSEI': 'nsei',
    '^INDIAVIX': 'ivix',
    '^GSPC': 'spx',
    '^IXIC': 'ndx',
    '^VIX': 'usvix',
    'BZ=F': 'brent',
    'INR=X': 'usdinr',
}

HOURLY_PREOPEN_SYMS = {
    'ES=F': 'es',
    'NQ=F': 'nq',
    '^N225': 'n225',
    '^HSI': 'hsi',
    'BZ=F': 'brent',
    'INR=X': 'inr',
}


def hawkes_series(arr: np.ndarray, kappa: float) -> np.ndarray:
    """Self-exciting exponential decay intensity over a strictly causal 1D series."""
    alpha = math.exp(-kappa)
    out = np.zeros(len(arr), dtype=float)
    for i, val in enumerate(arr):
        v = 0.0 if not math.isfinite(val) else float(val)
        out[i] = v if i == 0 else out[i - 1] * alpha + v
    return out * kappa


def rolling_hurst(ret: np.ndarray, window: int = 40) -> np.ndarray:
    """Causal R/S Hurst exponent over trailing `window` daily log-returns."""
    out = np.full(len(ret), 0.5, dtype=float)
    scales = (8, 16, 32)
    log_scales = np.log(scales)
    for i in range(window, len(ret)):
        seg = ret[i - window + 1 : i + 1]
        if np.isnan(seg).any():
            continue
        rs_vals = []
        valid = True
        for sc in scales:
            chunks = len(seg) // sc
            rs_chunk = []
            for k in range(chunks):
                sub = seg[k * sc : (k + 1) * sc]
                dev = np.cumsum(sub - sub.mean())
                r = dev.max() - dev.min()
                s = sub.std(ddof=1)
                if s > 1e-9 and r > 0:
                    rs_chunk.append(r / s)
            if not rs_chunk:
                valid = False
                break
            rs_vals.append(math.log(float(np.mean(rs_chunk))))
        if valid and len(rs_vals) == len(scales):
            slope = float(np.polyfit(log_scales, rs_vals, 1)[0])
            out[i] = float(np.clip(slope, 0.1, 0.9))
    return out


def compute_adx(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    """Strictly causal Average Directional Index (ADX)."""
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    plus_di = 100.0 * pd.Series(plus_dm, index=high.index).ewm(alpha=1.0 / window, adjust=False).mean() / atr.replace(0, np.nan)
    minus_di = 100.0 * pd.Series(minus_dm, index=high.index).ewm(alpha=1.0 / window, adjust=False).mean() / atr.replace(0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()


def compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Strictly causal Wilder RSI."""
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def compute_stock_indicators(df: pd.DataFrame, nsei_ret: pd.Series, spx_ret: pd.Series) -> pd.DataFrame:
    """Compute strictly causal daily indicators on one stock's OHLCV history."""
    df = df.sort_index().copy()
    o, h, l, c, v = df['Open'], df['High'], df['Low'], df['Close'], df['Volume']
    pc = c.shift(1)
    log_ret = np.log(c / pc.replace(0, np.nan))
    ret = c.pct_change()

    max_move = pd.concat([(h - pc).abs(), (pc - l).abs()], axis=1).max(axis=1) / pc.replace(0, np.nan)
    hl_range = (h - l) / c.replace(0, np.nan)
    max_move = max_move.fillna(hl_range)

    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1) / c.replace(0, np.nan)
    atr_5 = tr.ewm(span=5, adjust=False, min_periods=2).mean()
    atr_14 = tr.ewm(span=14, adjust=False, min_periods=5).mean()
    atr_30 = tr.ewm(span=30, adjust=False, min_periods=10).mean()

    log_hl = np.log((h / l.replace(0, np.nan)).clip(lower=1.0))
    log_co = np.log((c / o.replace(0, np.nan)).clip(lower=1e-6))
    park_sq = (log_hl ** 2) / (4.0 * math.log(2.0))
    gk_sq = 0.5 * (log_hl ** 2) - (2.0 * math.log(2.0) - 1.0) * (log_co ** 2)

    range_ema5 = max_move.ewm(span=5, adjust=False, min_periods=1).mean()
    range_ema15 = max_move.ewm(span=15, adjust=False, min_periods=1).mean()
    moved_ind = (max_move > 0.02).astype(float)

    roll_mu = log_ret.rolling(30, min_periods=10).mean()
    roll_sd = log_ret.rolling(30, min_periods=10).std().replace(0, np.nan)
    z_ret = ((log_ret - roll_mu) / roll_sd).fillna(0.0).to_numpy()
    cusum_pos = np.zeros(len(z_ret))
    cusum_neg = np.zeros(len(z_ret))
    for i in range(1, len(z_ret)):
        cusum_pos[i] = max(0.0, cusum_pos[i - 1] + z_ret[i] - 0.5)
        cusum_neg[i] = max(0.0, cusum_neg[i - 1] - z_ret[i] - 0.5)
    cusum_max = np.maximum(cusum_pos, cusum_neg)

    nsei_aligned = nsei_ret.reindex(df.index).fillna(0.0)
    beta_nsei = ret.rolling(40, min_periods=15).cov(nsei_aligned) / nsei_aligned.rolling(40, min_periods=15).var().replace(0, np.nan)

    spx_idx = spx_ret.index.to_numpy()
    spx_vals = spx_ret.to_numpy()
    spx_lag = np.full(len(df), np.nan)
    for i, d_str in enumerate(df.index):
        pos = np.searchsorted(spx_idx, d_str, side='left') - 1
        if pos >= 0:
            spx_lag[i] = spx_vals[pos]
    spx_lag_s = pd.Series(spx_lag, index=df.index)
    beta_spx = ret.rolling(40, min_periods=15).cov(spx_lag_s) / spx_lag_s.rolling(40, min_periods=15).var().replace(0, np.nan)

    sma_20 = c.rolling(20, min_periods=10).mean()
    std_20 = c.rolling(20, min_periods=10).std()
    rsi_14 = compute_rsi(c, 14)

    out = pd.DataFrame(index=df.index)
    out['yf_prev_range'] = hl_range
    out['yf_prev_max_move'] = max_move
    out['yf_prev_moved'] = moved_ind
    out['yf_prev_ret'] = ret
    out['yf_prev_abs_ret'] = ret.abs()
    out['yf_prev_gap'] = (o / pc.replace(0, np.nan) - 1.0).abs()
    out['yf_atr_5'] = atr_5
    out['yf_atr_14'] = atr_14
    out['yf_atr_30'] = atr_30
    out['yf_atr_ratio'] = atr_5 / atr_14.replace(0, np.nan)
    out['yf_atr_diff'] = (atr_5 - atr_5.shift(1)) / atr_5.shift(1).replace(0, np.nan)
    out['yf_atr_pct_rank'] = max_move.rolling(60, min_periods=15).rank(pct=True)
    out['yf_parkinson_5'] = np.sqrt(park_sq.rolling(5, min_periods=2).mean().clip(lower=0.0))
    out['yf_parkinson_14'] = np.sqrt(park_sq.rolling(14, min_periods=5).mean().clip(lower=0.0))
    out['yf_parkinson_30'] = np.sqrt(park_sq.rolling(30, min_periods=10).mean().clip(lower=0.0))
    out['yf_gk_14'] = np.sqrt(gk_sq.rolling(14, min_periods=5).mean().clip(lower=0.0))
    out['yf_range_ema5'] = range_ema5
    out['yf_range_ema15'] = range_ema15
    out['yf_kalman_resid'] = max_move - range_ema15
    out['yf_hawkes_move'] = hawkes_series(moved_ind.to_numpy(), 0.5)
    out['yf_hawkes_range'] = hawkes_series(max_move.fillna(0.0).to_numpy(), 0.6)
    out['yf_bb_width'] = (4.0 * std_20) / sma_20.replace(0, np.nan)
    out['yf_rsi_14'] = rsi_14
    out['yf_rsi_dist'] = (rsi_14 - 50.0).abs()
    out['yf_adx_14'] = compute_adx(h, l, c, 14)
    out['yf_hurst_40'] = rolling_hurst(log_ret.fillna(0.0).to_numpy(), 40)
    out['yf_cusum_vol'] = cusum_max
    med_vol_20 = v.rolling(20, min_periods=5).median().replace(0, np.nan)
    out['yf_log_vol_ratio'] = np.log1p((v / med_vol_20).clip(lower=0.0))
    out['yf_move_rate_20'] = moved_ind.rolling(20, min_periods=5).mean()
    out['yf_move_rate_60'] = moved_ind.rolling(60, min_periods=10).mean()
    out['yf_beta_nsei_40'] = beta_nsei.clip(-3.0, 4.0)
    out['yf_beta_spx_40'] = beta_spx.clip(-3.0, 4.0)
    return out


def compute_macro_series(start: str, end: str) -> dict[str, pd.DataFrame]:
    """Download and compute strictly causal daily macro series."""
    out = {}
    for sym, alias in MACRO_SYMS.items():
        d = yf.download(sym, start=start, end=end, auto_adjust=False, progress=False)
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = [c[0] for c in d.columns]
        d = d.sort_index()
        d.index = pd.to_datetime(d.index).strftime('%Y%m%d')
        c = d['Close']
        h = d['High']
        l = d['Low']
        pc = c.shift(1)
        ret = c.pct_change()
        tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1) / c.replace(0, np.nan)
        atr_5 = tr.ewm(span=5, adjust=False, min_periods=2).mean()
        atr_14 = tr.ewm(span=14, adjust=False, min_periods=5).mean()
        res = pd.DataFrame(index=d.index)
        res['close'] = c
        res['ret'] = ret
        res['abs_ret'] = ret.abs()
        res['range'] = (h - l) / c.replace(0, np.nan)
        res['chg_1'] = c - pc
        res['chg_5'] = c - c.shift(5)
        res['ma10_ratio'] = c / c.rolling(10, min_periods=2).mean()
        res['atr_14'] = atr_14
        res['atr_ratio'] = atr_5 / atr_14.replace(0, np.nan)
        res['hawkes'] = hawkes_series(c.pct_change().abs().fillna(0.0).to_numpy(), 0.5)
        out[alias] = res
    return out


def fetch_hourly_preopen(start: str, end: str) -> dict[str, pd.DataFrame]:
    """Download 1-hour bars for pre-open Asian & global futures snapshots."""
    out = {}
    for sym, alias in HOURLY_PREOPEN_SYMS.items():
        hd = yf.download(sym, start=start, end=end, interval='1h', auto_adjust=False, progress=False)
        if isinstance(hd.columns, pd.MultiIndex):
            hd.columns = [c[0] for c in hd.columns]
        out[alias] = hd.sort_index()
    return out


def fetch_earnings_schedule(names: list[str]) -> dict[str, list[pd.Timestamp]]:
    """Fetch public quarterly announcement timestamps in Asia/Kolkata."""
    sched = {}
    for n in names:
        try:
            ed = yf.Ticker(n + '.NS').get_earnings_dates(limit=16)
            if ed is not None and len(ed) > 0:
                sched[n] = sorted(ed.index.tz_convert('Asia/Kolkata'))
            else:
                sched[n] = []
        except Exception:
            sched[n] = []
    return sched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dates', default='data/all_dates.txt')
    ap.add_argument('--names', default='data/n50_names.txt')
    ap.add_argument('--out', default='user_historical_info.csv')
    ap.add_argument('--start', default='2025-11-01')
    ap.add_argument('--end', default='2026-11-05')
    a = ap.parse_args()

    dates = open(a.dates).read().split()
    names = open(a.names).read().split()

    print('Downloading daily macro indices...')
    macro = compute_macro_series(a.start, a.end)
    nsei_ret = macro['nsei']['ret']
    spx_ret = macro['spx']['ret']

    print('Downloading 1h pre-open global futures & Asian indices...')
    hourly = fetch_hourly_preopen('2026-02-28', '2026-11-02')

    print('Fetching quarterly earnings announcement dates...')
    earn_sched = fetch_earnings_schedule(names)

    print('Downloading %d NSE stock histories...' % len(names))
    tickers = [n + '.NS' for n in names]
    raw_stocks = yf.download(tickers, start=a.start, end=a.end, auto_adjust=False, group_by='ticker', progress=False)

    stock_feats = {}
    for n in names:
        t = n + '.NS'
        sdf = raw_stocks[t].dropna(subset=['Close']).copy()
        sdf.index = pd.to_datetime(sdf.index).strftime('%Y%m%d')
        stock_feats[n] = compute_stock_indicators(sdf, nsei_ret, spx_ret)

    all_rows = []
    macro_cols = ['close', 'ret', 'abs_ret', 'range', 'chg_1', 'chg_5', 'ma10_ratio', 'atr_14', 'atr_ratio', 'hawkes']
    nsei_idx = macro['nsei'].index.to_numpy()

    for d in dates:
        dt_obj = datetime.datetime.strptime(d, '%Y%m%d')
        weekday = dt_obj.weekday()

        # Daily macro lookup strictly < d
        m_row = {}
        for alias, mdf in macro.items():
            idx = mdf.index.to_numpy()
            pos = int(np.searchsorted(idx, d, side='left')) - 1
            if pos >= 0:
                rec = mdf.iloc[pos]
                for mc in macro_cols:
                    val = rec[mc]
                    m_row[f'{alias}_{mc}'] = round(float(val), 6) if pd.notna(val) and math.isfinite(val) else ''
            else:
                for mc in macro_cols:
                    m_row[f'{alias}_{mc}'] = ''

        n_pos = int(np.searchsorted(nsei_idx, d, side='left')) - 1
        prev_nse_d = nsei_idx[n_pos] if n_pos >= 0 else d
        if n_pos >= 0:
            prev_nse_dt = datetime.datetime.strptime(prev_nse_d, '%Y%m%d')
            days_gap = (dt_obj - prev_nse_dt).days
        else:
            days_gap = 1

        # Strictly pre-open 1h overnight/Asian snapshot: bar_start <= D 02:45 UTC (closes <= 09:15 IST)
        cutoff_utc = pd.Timestamp(d + ' 02:45:00', tz='UTC')
        prev_close_utc = pd.Timestamp(prev_nse_d + ' 10:00:00', tz='UTC')  # prev NSE close 15:30 IST
        for alias, hd in hourly.items():
            sub = hd[hd.index <= cutoff_utc]
            sub_prev = hd[hd.index <= prev_close_utc]
            pre_ret = pre_abs = pre_range = ''
            if len(sub) >= 1 and len(sub_prev) >= 1:
                last_c = float(sub['Close'].iloc[-1])
                ref_c = float(sub_prev['Close'].iloc[-1])
                if ref_c > 0 and last_c > 0 and math.isfinite(last_c) and math.isfinite(ref_c):
                    r = (last_c / ref_c) - 1.0
                    pre_ret = round(r, 6)
                    pre_abs = round(abs(r), 6)
                win = sub[sub.index > prev_close_utc]
                if len(win) >= 1 and last_c > 0:
                    rng = (float(win['High'].max()) - float(win['Low'].min())) / last_c
                    if math.isfinite(rng):
                        pre_range = round(rng, 6)
            m_row[f'{alias}_pre_ret'] = pre_ret
            m_row[f'{alias}_pre_abs'] = pre_abs
            m_row[f'{alias}_pre_range'] = pre_range

        dt_open_ist = pd.Timestamp(d + ' 09:15:00', tz='Asia/Kolkata')
        dt_prev_close_ist = pd.Timestamp(prev_nse_d + ' 15:30:00', tz='Asia/Kolkata')
        dt_eod_ist = pd.Timestamp(d + ' 15:30:00', tz='Asia/Kolkata')

        day_stock_rows = []
        for n in names:
            sf = stock_feats[n]
            idx = sf.index.to_numpy()
            pos = int(np.searchsorted(idx, d, side='left')) - 1
            ed_list = earn_sched.get(n, [])
            earn_post = 1 if any(dt_prev_close_ist < ts <= dt_open_ist for ts in ed_list) else 0
            earn_same = 1 if any(dt_open_ist <= ts <= dt_eod_ist for ts in ed_list) else 0
            earn_active = 1 if (earn_post or earn_same) else 0
            earn_near_1d = 1 if any(
                abs((ts.tz_localize(None) - dt_open_ist.tz_localize(None)).total_seconds()) <= 36 * 3600
                for ts in ed_list
            ) else 0

            row = {
                'date': d,
                'name': n,
                'weekday': weekday,
                'days_gap': days_gap,
                'is_monday': 1 if weekday == 0 else 0,
                'is_tuesday': 1 if weekday == 1 else 0,
                'is_thursday': 1 if weekday == 3 else 0,
                'earn_post': earn_post,
                'earn_same_day': earn_same,
                'earn_active': earn_active,
                'earn_near_1d': earn_near_1d,
            }
            if pos >= 0:
                rec = sf.iloc[pos]
                for col in sf.columns:
                    val = rec[col]
                    row[col] = round(float(val), 6) if pd.notna(val) and math.isfinite(val) else ''
            else:
                for col in sf.columns:
                    row[col] = ''
            row.update(m_row)
            spx_r = row.get('spx_ret', '')
            es_r = row.get('es_pre_ret', '')
            beta_s = row.get('yf_beta_spx_40', '')
            row['pred_spx_shock'] = round(abs(float(beta_s) * float(spx_r)), 6) if (spx_r != '' and beta_s != '') else ''
            row['pred_es_shock'] = round(abs(float(beta_s) * float(es_r)), 6) if (es_r != '' and beta_s != '') else ''
            day_stock_rows.append(row)

        prev_moved_vals = [float(r['yf_prev_moved']) for r in day_stock_rows if r['yf_prev_moved'] != '']
        prev_range_vals = [float(r['yf_prev_max_move']) for r in day_stock_rows if r['yf_prev_max_move'] != '']
        atr14_vals = [float(r['yf_atr_14']) for r in day_stock_rows if r['yf_atr_14'] != '']
        mkt_move_prev = round(float(np.mean(prev_moved_vals)), 6) if prev_moved_vals else ''
        mkt_range_prev = round(float(np.mean(prev_range_vals)), 6) if prev_range_vals else ''
        mkt_atr14 = round(float(np.mean(atr14_vals)), 6) if atr14_vals else ''
        for r in day_stock_rows:
            r['mkt_yf_move_rate_prev'] = mkt_move_prev
            r['mkt_yf_mean_range_prev'] = mkt_range_prev
            r['mkt_yf_mean_atr_14'] = mkt_atr14
        all_rows.extend(day_stock_rows)

    out_df = pd.DataFrame(all_rows)
    out_df.to_csv(a.out, index=False)
    print(f'wrote {a.out}: {len(out_df)} rows ({len(dates)} dates x {len(names)} names), {len(out_df.columns)} cols')


if __name__ == '__main__':
    main()
