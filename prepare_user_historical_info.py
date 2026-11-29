#!/usr/bin/env python3
"""Build user_historical_info.csv with strictly pre-open (< 09:15 IST on date D) features.

  python prepare_user_historical_info.py --dates data/all_dates.txt --names data/n50_names.txt \
                                         --out user_historical_info.csv

Strictly zero look-ahead guarantees for row (date=D, name=S):
  1. NSE Cash & F&O Bhavcopies (nsearchives.nseindia.com): strictly nse_date < D.
  2. NSE stocks (<TICKER>.NS), ^NSEI, ^INDIAVIX daily bars: strictly bar_date < D.
  3. US daily indices (^GSPC, ^IXIC, ^VIX): strictly us_date < D (~01:30-02:30 IST on D).
  4. FX/Commodity daily bars (BZ=F, INR=X): strictly bar_date < D.
  5. Hourly (1h) Asian & Global Futures bars (ES=F, NQ=F, ^N225, ^HSI, BZ=F, INR=X):
     strictly bar_start_utc <= D 02:45 UTC (meaning bar_end_ist <= D 09:15 IST).
  6. Corporate Earnings schedule flags: derived solely from announcement timestamps.
All rolling/EWM/Hawkes/CUSUM/Hurst indicators are strictly backward-looking.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime
import io
import math
import os
import warnings
import zipfile

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from scipy.optimize import brentq
from scipy.stats import norm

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

NSE_HEADERS = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}


def bs_call_put(F: float, K: float, T: float, sigma: float, is_call: bool, r: float = 0.065) -> float:
    """Black-76 discounted option price."""
    if T <= 0 or sigma <= 0 or F <= 0 or K <= 0:
        return max(F - K, 0.0) if is_call else max(K - F, 0.0)
    vol_sqrt_t = sigma * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * vol_sqrt_t * vol_sqrt_t) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    disc = math.exp(-r * T)
    if is_call:
        return disc * (F * norm.cdf(d1) - K * norm.cdf(d2))
    return disc * (K * norm.cdf(-d2) - F * norm.cdf(-d1))


def implied_vol(price: float, F: float, K: float, T: float, is_call: bool, r: float = 0.065) -> float:
    """Solve Black-76 implied volatility (annualized %); returns NaN if invalid."""
    if not (math.isfinite(price) and math.isfinite(F) and math.isfinite(K) and T > 0 and price > 0 and F > 0 and K > 0):
        return float('nan')
    disc = math.exp(-r * T)
    intrinsic = disc * (max(F - K, 0.0) if is_call else max(K - F, 0.0))
    if price <= intrinsic + 1e-4:
        return float('nan')
    try:
        iv = brentq(lambda s: bs_call_put(F, K, T, s, is_call, r) - price, 0.01, 2.50, maxiter=40, xtol=1e-4)
        return iv * 100.0
    except Exception:
        return float('nan')


def download_one_bhavcopy(d_str: str, cache_dir: str, n50_set: set[str]) -> tuple[str, dict, dict]:
    """Download and parse one day's NSE CM & F&O Bhavcopy strictly into lightweight summaries."""
    os.makedirs(cache_dir, exist_ok=True)
    cm_cache = os.path.join(cache_dir, f'{d_str}_cm.parquet')
    fo_cache = os.path.join(cache_dir, f'{d_str}_fo.parquet')

    # Check if cached JSON exists
    json_cache = os.path.join(cache_dir, f'{d_str}.json')
    if os.path.exists(json_cache):
        import json
        with open(json_cache) as f:
            obj = json.load(f)
        return d_str, obj.get('cm', {}), obj.get('fo', {})

    cm_out, fo_out = {}, {}
    cm_url = f'https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{d_str}_F_0000.csv.zip'
    fo_url = f'https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{d_str}_F_0000.csv.zip'

    try:
        rcm = requests.get(cm_url, headers=NSE_HEADERS, timeout=15)
        if rcm.status_code == 200:
            with zipfile.ZipFile(io.BytesIO(rcm.content)) as z:
                cm_df = pd.read_csv(
                    z.open(z.namelist()[0]),
                    usecols=['TckrSymb', 'SctySrs', 'HghPric', 'LwPric', 'ClsPric', 'PrvsClsgPric', 'TtlTrfVal'],
                )
            eq = cm_df[cm_df['SctySrs'] == 'EQ'].copy()
            pc = pd.to_numeric(eq['PrvsClsgPric'], errors='coerce')
            hi = pd.to_numeric(eq['HghPric'], errors='coerce')
            lo = pd.to_numeric(eq['LwPric'], errors='coerce')
            cl = pd.to_numeric(eq['ClsPric'], errors='coerce')
            val = pd.to_numeric(eq['TtlTrfVal'], errors='coerce')
            mv = pd.concat([(hi - pc).abs(), (pc - lo).abs()], axis=1).max(axis=1) / pc.replace(0, np.nan)
            eq['mv'] = mv
            liq = eq[val >= 1e8]
            mkt_mv2 = float((liq['mv'] > 0.02).mean()) if len(liq) > 0 else float('nan')

            n50_eq = eq[eq['TckrSymb'].isin(n50_set)]
            n50_mv2 = float((n50_eq['mv'] > 0.02).mean()) if len(n50_eq) > 0 else float('nan')
            cm_out['_mkt'] = {'mkt_cm_move2_frac': mkt_mv2, 'n50_cm_move2_frac': n50_mv2}
            for _, r in n50_eq.iterrows():
                sym = str(r['TckrSymb']).strip()
                h_v, l_v, c_v, pc_v, mv_v = float(r['HghPric']), float(r['LwPric']), float(r['ClsPric']), float(r['PrvsClsgPric']), float(r['mv'])
                rng_denom = h_v - l_v
                close_pos = (c_v - l_v) / rng_denom if rng_denom > 1e-6 else 0.5
                pk_sq = (math.log(max(h_v / max(l_v, 1e-6), 1.0)) ** 2) / (4.0 * math.log(2.0)) if (h_v > 0 and l_v > 0) else 0.0
                cm_out[sym] = {
                    'close': c_v,
                    'close_pos': close_pos,
                    'max_move': mv_v if math.isfinite(mv_v) else 0.0,
                    'pk_sq': pk_sq,
                }
    except Exception:
        pass

    try:
        rfo = requests.get(fo_url, headers=NSE_HEADERS, timeout=15)
        if rfo.status_code == 200:
            with zipfile.ZipFile(io.BytesIO(rfo.content)) as z:
                fo_df = pd.read_csv(
                    z.open(z.namelist()[0]),
                    usecols=['FinInstrmTp', 'TckrSymb', 'XpryDt', 'StrkPric', 'OptnTp', 'ClsPric', 'SttlmPric', 'UndrlygPric', 'OpnIntrst', 'ChngInOpnIntrst', 'TtlTradgVol'],
                )
            fo_df = fo_df[fo_df['TckrSymb'].isin(n50_set)].copy()
            fo_df['XpryKey'] = fo_df['XpryDt'].astype(str).str.replace('-', '')
            fo_df['Px'] = np.where(pd.to_numeric(fo_df['ClsPric'], errors='coerce') > 0,
                                   pd.to_numeric(fo_df['ClsPric'], errors='coerce'),
                                   pd.to_numeric(fo_df['SttlmPric'], errors='coerce'))
            d_dt = datetime.datetime.strptime(d_str, '%Y%m%d')

            for sym, grp in fo_df.groupby('TckrSymb'):
                sto = grp[grp['FinInstrmTp'] == 'STO']
                stf = grp[grp['FinInstrmTp'] == 'STF']
                expiries = sorted(x for x in sto['XpryKey'].unique() if x >= d_str)
                exp_list = sorted(x for x in grp['XpryKey'].unique() if x >= d_str)

                fut_oi = float(stf['OpnIntrst'].sum()) if len(stf) else 0.0
                fut_oi_chg = float(stf['ChngInOpnIntrst'].sum()) / max(fut_oi, 1.0) if len(stf) else 0.0

                atm_iv = straddle_pct = straddle_daily = otm_skew = pcr_vol = pcr_oi = float('nan')
                if expiries:
                    # Pick nearest expiry with >= 5 cal days for stable BS IV, else nearest > d_str, else nearest >= d_str
                    future_exps = [x for x in expiries if (datetime.datetime.strptime(x, '%Y%m%d') - d_dt).days >= 5]
                    iv_exp = future_exps[0] if future_exps else ([x for x in expiries if x > d_str] or expiries)[0]
                    near_exps = [x for x in expiries if x > d_str] or expiries
                    near_exp = near_exps[0]

                    sub_iv = sto[sto['XpryKey'] == iv_exp]
                    S = float(sub_iv['UndrlygPric'].iloc[0])
                    cal_days = max((datetime.datetime.strptime(iv_exp, '%Y%m%d') - d_dt).days, 1)
                    T = cal_days / 365.0
                    if S > 0:
                        ce = sub_iv[sub_iv['OptnTp'] == 'CE'].set_index('StrkPric')['Px']
                        pe = sub_iv[sub_iv['OptnTp'] == 'PE'].set_index('StrkPric')['Px']
                        common_k = sorted(set(ce.index) & set(pe.index))
                        if common_k:
                            k_arr = np.array(common_k, dtype=float)
                            atm_k = float(k_arr[np.argmin(np.abs(k_arr - S))])
                            c_px = float(ce.loc[atm_k])
                            p_px = float(pe.loc[atm_k])
                            # Put-call parity implied forward F
                            F = atm_k + math.exp(0.065 * T) * (c_px - p_px)
                            if F <= 0:
                                F = S * math.exp(0.065 * T)
                            iv_c = implied_vol(c_px, F, atm_k, T, True)
                            iv_p = implied_vol(p_px, F, atm_k, T, False)
                            ivs = [v for v in (iv_c, iv_p) if math.isfinite(v)]
                            if ivs:
                                atm_iv = float(np.mean(ivs))

                            # OTM skew: 5% OTM Put IV - 5% OTM Call IV
                            put_ks = k_arr[k_arr <= 0.97 * S]
                            call_ks = k_arr[k_arr >= 1.03 * S]
                            if len(put_ks) and len(call_ks):
                                pk = float(put_ks[np.argmin(np.abs(put_ks - 0.95 * S))])
                                ck = float(call_ks[np.argmin(np.abs(call_ks - 1.05 * S))])
                                iv_otm_p = implied_vol(float(pe.loc[pk]), F, pk, T, False)
                                iv_otm_c = implied_vol(float(ce.loc[ck]), F, ck, T, True)
                                if math.isfinite(iv_otm_p) and math.isfinite(iv_otm_c):
                                    otm_skew = iv_otm_p - iv_otm_c

                    # Near-expiry straddle & PCR
                    sub_near = sto[sto['XpryKey'] == near_exp]
                    Sn = float(sub_near['UndrlygPric'].iloc[0])
                    near_days = max((datetime.datetime.strptime(near_exp, '%Y%m%d') - d_dt).days, 1)
                    ce_n = sub_near[sub_near['OptnTp'] == 'CE'].set_index('StrkPric')['Px']
                    pe_n = sub_near[sub_near['OptnTp'] == 'PE'].set_index('StrkPric')['Px']
                    ck_n = sorted(set(ce_n.index) & set(pe_n.index))
                    if ck_n and Sn > 0:
                        k_arr = np.array(ck_n, dtype=float)
                        ak = float(k_arr[np.argmin(np.abs(k_arr - Sn))])
                        straddle_pct = (float(ce_n.loc[ak]) + float(pe_n.loc[ak])) / Sn
                        tdays = max(near_days * (5.0 / 7.0), 1.0)
                        straddle_daily = straddle_pct / math.sqrt(tdays)

                    ce_vol = float(sto[sto['OptnTp'] == 'CE']['TtlTradgVol'].sum())
                    pe_vol = float(sto[sto['OptnTp'] == 'PE']['TtlTradgVol'].sum())
                    ce_oi = float(sto[sto['OptnTp'] == 'CE']['OpnIntrst'].sum())
                    pe_oi = float(sto[sto['OptnTp'] == 'PE']['OpnIntrst'].sum())
                    pcr_vol = min(pe_vol / max(ce_vol, 1.0), 10.0) if ce_vol > 0 else float('nan')
                    pcr_oi = min(pe_oi / max(ce_oi, 1.0), 10.0) if ce_oi > 0 else float('nan')

                fo_out[str(sym)] = {
                    'atm_iv': None if not math.isfinite(atm_iv) else atm_iv,
                    'straddle_pct': None if not math.isfinite(straddle_pct) else straddle_pct,
                    'straddle_daily': None if not math.isfinite(straddle_daily) else straddle_daily,
                    'otm_skew': None if not math.isfinite(otm_skew) else otm_skew,
                    'pcr_vol': None if not math.isfinite(pcr_vol) else pcr_vol,
                    'pcr_oi': None if not math.isfinite(pcr_oi) else pcr_oi,
                    'fut_oi_chg': fut_oi_chg,
                    'expiries': exp_list,
                }
    except Exception:
        pass

    if cm_out or fo_out:
        import json
        with open(json_cache, 'w') as f:
            json.dump({'cm': cm_out, 'fo': fo_out}, f)
    return d_str, cm_out, fo_out


def hawkes_series(arr: np.ndarray, kappa: float) -> np.ndarray:
    alpha = math.exp(-kappa)
    out = np.zeros(len(arr), dtype=float)
    for i, val in enumerate(arr):
        v = 0.0 if not math.isfinite(val) else float(val)
        out[i] = v if i == 0 else out[i - 1] * alpha + v
    return out * kappa


def rolling_hurst(ret: np.ndarray, window: int = 40) -> np.ndarray:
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
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    plus_di = 100.0 * pd.Series(plus_dm, index=high.index).ewm(alpha=1.0 / window, adjust=False).mean() / atr.replace(0, np.nan)
    minus_di = 100.0 * pd.Series(minus_dm, index=high.index).ewm(alpha=1.0 / window, adjust=False).mean() / atr.replace(0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()


def compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def compute_stock_indicators(df: pd.DataFrame, nsei_ret: pd.Series, spx_ret: pd.Series) -> pd.DataFrame:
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
    out['yf_parkinson_20'] = np.sqrt(park_sq.rolling(20, min_periods=5).mean().clip(lower=0.0))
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
    out['yf_cusum_vol'] = np.maximum(cusum_pos, cusum_neg)
    med_vol_20 = v.rolling(20, min_periods=5).median().replace(0, np.nan)
    out['yf_log_vol_ratio'] = np.log1p((v / med_vol_20).clip(lower=0.0))
    out['yf_move_rate_20'] = moved_ind.rolling(20, min_periods=5).mean()
    out['yf_move_rate_60'] = moved_ind.rolling(60, min_periods=10).mean()
    out['yf_beta_nsei_40'] = beta_nsei.clip(-3.0, 4.0)
    out['yf_beta_spx_40'] = beta_spx.clip(-3.0, 4.0)
    return out


def compute_macro_series(start: str, end: str) -> dict[str, pd.DataFrame]:
    out = {}
    for sym, alias in MACRO_SYMS.items():
        d = yf.download(sym, start=start, end=end, auto_adjust=False, progress=False)
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = [c[0] for c in d.columns]
        d = d.sort_index()
        d.index = pd.to_datetime(d.index).strftime('%Y%m%d')
        c, h, l = d['Close'], d['High'], d['Low']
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
        res['ma20_ratio'] = c / c.rolling(20, min_periods=5).mean()
        res['rv_5'] = ret.rolling(5, min_periods=2).std()
        res['atr_14'] = atr_14
        res['atr_ratio'] = atr_5 / atr_14.replace(0, np.nan)
        res['hawkes'] = hawkes_series(ret.abs().fillna(0.0).to_numpy(), 0.5)
        out[alias] = res
    return out


def fetch_hourly_preopen(start: str, end: str) -> dict[str, pd.DataFrame]:
    out = {}
    for sym, alias in HOURLY_PREOPEN_SYMS.items():
        hd = yf.download(sym, start=start, end=end, interval='1h', auto_adjust=False, progress=False)
        if isinstance(hd.columns, pd.MultiIndex):
            hd.columns = [c[0] for c in hd.columns]
        out[alias] = hd.sort_index()
    return out


def fetch_earnings_schedule(names: list[str]) -> dict[str, list[pd.Timestamp]]:
    sched = {}
    for n in names:
        try:
            ed = yf.Ticker(n + '.NS').get_earnings_dates(limit=16)
            sched[n] = sorted(ed.index.tz_convert('Asia/Kolkata')) if (ed is not None and len(ed) > 0) else []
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
    n50_set = set(names)

    print('Downloading daily macro indices...')
    macro = compute_macro_series(a.start, a.end)
    nsei_ret = macro['nsei']['ret']
    spx_ret = macro['spx']['ret']

    print('Downloading NSE CM & F&O Bhavcopies (2026-02..2026-10)...')
    nsei_dates = [d for d in macro['nsei'].index if d >= '20260201' and d <= '20261031']
    cm_hist, fo_hist = {}, {}
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(download_one_bhavcopy, d, '.cache_nse', n50_set) for d in nsei_dates]
        for fut in as_completed(futs):
            d_s, cm_d, fo_d = fut.result()
            if cm_d:
                cm_hist[d_s] = cm_d
            if fo_d:
                fo_hist[d_s] = fo_d
    bhav_dates = sorted(set(cm_hist) | set(fo_hist))
    print(f'Parsed NSE Bhavcopy days: {len(bhav_dates)} CM / {len(fo_hist)} FO')

    # Precompute causal rolling CM stats per stock across bhav_dates
    cm_rolling = {n: {} for n in names}
    for n in names:
        ds_n, mv_l, pk_l, cp_l = [], [], [], []
        for bd in bhav_dates:
            rec = cm_hist.get(bd, {}).get(n)
            if rec:
                ds_n.append(bd)
                mv_l.append(rec['max_move'])
                pk_l.append(rec['pk_sq'])
                cp_l.append(rec['close_pos'])
        s_mv = pd.Series(mv_l, index=ds_n)
        s_pk = pd.Series(pk_l, index=ds_n)
        s_cp = pd.Series(cp_l, index=ds_n)
        df_n = pd.DataFrame({
            'cm_close_pos': s_cp,
            'cm_max_mv_ma_5': s_mv.rolling(5, min_periods=1).mean(),
            'cm_max_mv_ma_20': s_mv.rolling(20, min_periods=5).mean(),
            'cm_move2_rate_20': (s_mv > 0.02).astype(float).rolling(20, min_periods=5).mean(),
            'cm_pk_vol_20': np.sqrt(s_pk.rolling(20, min_periods=5).mean().clip(lower=0.0)),
        })
        cm_rolling[n] = df_n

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
    macro_cols = ['close', 'ret', 'abs_ret', 'range', 'chg_1', 'chg_5', 'ma10_ratio', 'ma20_ratio', 'rv_5', 'atr_14', 'atr_ratio', 'hawkes']
    nsei_idx = macro['nsei'].index.to_numpy()
    bhav_arr = np.array(bhav_dates)

    for d in dates:
        dt_obj = datetime.datetime.strptime(d, '%Y%m%d')
        weekday = dt_obj.weekday()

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
        days_gap = (dt_obj - datetime.datetime.strptime(prev_nse_d, '%Y%m%d')).days if n_pos >= 0 else 1

        # Latest Bhavcopy strictly < d
        b_pos = int(np.searchsorted(bhav_arr, d, side='left')) - 1
        prev_bhav_d = str(bhav_arr[b_pos]) if b_pos >= 0 else ''
        mkt_cm_rec = cm_hist.get(prev_bhav_d, {}).get('_mkt', {})
        m_row['mkt_cm_move2_frac'] = round(float(mkt_cm_rec['mkt_cm_move2_frac']), 6) if mkt_cm_rec.get('mkt_cm_move2_frac') is not None and math.isfinite(mkt_cm_rec['mkt_cm_move2_frac']) else ''
        m_row['n50_cm_move2_frac'] = round(float(mkt_cm_rec['n50_cm_move2_frac']), 6) if mkt_cm_rec.get('n50_cm_move2_frac') is not None and math.isfinite(mkt_cm_rec['n50_cm_move2_frac']) else ''

        # Strictly pre-open 1h overnight/Asian snapshot: bar_start <= D 02:45 UTC (closes <= 09:15 IST)
        cutoff_utc = pd.Timestamp(d + ' 02:45:00', tz='UTC')
        prev_close_utc = pd.Timestamp(prev_nse_d + ' 10:00:00', tz='UTC')
        for alias, hd in hourly.items():
            sub = hd[hd.index <= cutoff_utc]
            sub_prev = hd[hd.index <= prev_close_utc]
            pre_ret = pre_abs = pre_range = ''
            if len(sub) >= 1 and len(sub_prev) >= 1:
                last_c = float(sub['Close'].iloc[-1])
                ref_c = float(sub_prev['Close'].iloc[-1])
                if ref_c > 0 and last_c > 0 and math.isfinite(last_c) and math.isfinite(ref_c):
                    r = (last_c / ref_c) - 1.0
                    pre_ret, pre_abs = round(r, 6), round(abs(r), 6)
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
                'date': d, 'name': n, 'weekday': weekday, 'days_gap': days_gap,
                'is_monday': 1 if weekday == 0 else 0,
                'is_tuesday': 1 if weekday == 1 else 0,
                'is_thursday': 1 if weekday == 3 else 0,
                'earn_post': earn_post, 'earn_same_day': earn_same,
                'earn_active': earn_active, 'earn_near_1d': earn_near_1d,
            }
            if pos >= 0:
                rec = sf.iloc[pos]
                for col in sf.columns:
                    val = rec[col]
                    row[col] = round(float(val), 6) if pd.notna(val) and math.isfinite(val) else ''
            else:
                for col in sf.columns:
                    row[col] = ''

            # Causal NSE CM rolling features strictly < d
            cm_df_n = cm_rolling[n]
            cm_idx = cm_df_n.index.to_numpy()
            c_pos = int(np.searchsorted(cm_idx, d, side='left')) - 1
            if c_pos >= 0:
                crec = cm_df_n.iloc[c_pos]
                for col in cm_df_n.columns:
                    val = crec[col]
                    row[col] = round(float(val), 6) if pd.notna(val) and math.isfinite(val) else ''
            else:
                for col in cm_df_n.columns:
                    row[col] = ''

            # Causal NSE F&O Bhavcopy features strictly from prev_bhav_d (< d)
            fo_rec = fo_hist.get(prev_bhav_d, {}).get(n, {})
            for fk in ('atm_iv', 'straddle_pct', 'straddle_daily', 'otm_skew', 'pcr_vol', 'pcr_oi', 'fut_oi_chg'):
                val = fo_rec.get(fk)
                row[f'fo_{fk}'] = round(float(val), 6) if val is not None and math.isfinite(val) else ''
            row['is_stock_exp_today'] = 1 if d in fo_rec.get('expiries', []) else 0

            row.update(m_row)
            spx_r, es_r, beta_s = row.get('spx_ret', ''), row.get('es_pre_ret', ''), row.get('yf_beta_spx_40', '')
            row['pred_spx_shock'] = round(abs(float(beta_s) * float(spx_r)), 6) if (spx_r != '' and beta_s != '') else ''
            row['pred_es_shock'] = round(abs(float(beta_s) * float(es_r)), 6) if (es_r != '' and beta_s != '') else ''
            day_stock_rows.append(row)

        prev_moved_vals = [float(r['yf_prev_moved']) for r in day_stock_rows if r['yf_prev_moved'] != '']
        prev_range_vals = [float(r['yf_prev_max_move']) for r in day_stock_rows if r['yf_prev_max_move'] != '']
        atr14_vals = [float(r['yf_atr_14']) for r in day_stock_rows if r['yf_atr_14'] != '']
        fo_iv_vals = [float(r['fo_atm_iv']) for r in day_stock_rows if r['fo_atm_iv'] != '']
        mkt_move_prev = round(float(np.mean(prev_moved_vals)), 6) if prev_moved_vals else ''
        mkt_range_prev = round(float(np.mean(prev_range_vals)), 6) if prev_range_vals else ''
        mkt_atr14 = round(float(np.mean(atr14_vals)), 6) if atr14_vals else ''
        mkt_fo_iv = round(float(np.mean(fo_iv_vals)), 6) if fo_iv_vals else ''
        for r in day_stock_rows:
            r['mkt_yf_move_rate_prev'] = mkt_move_prev
            r['mkt_yf_mean_range_prev'] = mkt_range_prev
            r['mkt_yf_mean_atr_14'] = mkt_atr14
            r['mkt_fo_atm_iv'] = mkt_fo_iv
        all_rows.extend(day_stock_rows)

    out_df = pd.DataFrame(all_rows)
    out_df.to_csv(a.out, index=False)
    print(f'wrote {a.out}: {len(out_df)} rows ({len(dates)} dates x {len(names)} names), {len(out_df.columns)} cols')


if __name__ == '__main__':
    main()
