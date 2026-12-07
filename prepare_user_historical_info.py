#!/usr/bin/env python3
"""Build user_historical_info.csv: pre-open (< 09:15 IST on date D) features for every (date, name).

  python prepare_user_historical_info.py --dates data/all_dates.txt --names data/n50_names.txt \
                                         --out user_historical_info.csv

Only the columns predict.py uses are written. Cut-offs for the row dated D:
  1. NSE cash & F&O Bhavcopies (nsearchives.nseindia.com): trading day < D.
  2. Yahoo daily bars for <TICKER>.NS, ^NSEI, ^INDIAVIX: bar date < D.
  3. Yahoo daily bars for ^GSPC, ^VIX: US session < D (closes ~01:30-02:30 IST on D).
  4. Yahoo hourly bars for ES=F, ^HSI, INR=X: bar start <= D 02:45 UTC, i.e. bar end <= 09:15 IST.
  5. Earnings: `earn_post` uses the actual release time, but only releases between the previous
     NSE close and 09:15 on D (already public at the open). `earn_same_day` and `earn_near_1d` use
     only the calendar DATE of the results, which is public in advance (SEBI LODR Reg. 29 requires
     at least two working days' notice of the board meeting that approves results).
All rolling / EWM / Hawkes indicators are backward-looking.

Reproducibility: Bhavcopy summaries are cached in .cache_nse/ (gitignored). Yahoo data and the
earnings calendar are downloaded live, so a re-run can differ slightly from the committed CSV;
train_model.py should be re-run after regenerating it.
"""
import argparse
import datetime
import io
import json
import math
import os
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from scipy.optimize import brentq
from scipy.stats import norm

warnings.filterwarnings('ignore')

MACRO_SYMS = {'^NSEI': 'nsei', '^INDIAVIX': 'ivix', '^GSPC': 'spx', '^VIX': 'usvix'}
HOURLY_PREOPEN_SYMS = {'ES=F': 'es', '^HSI': 'hsi', 'INR=X': 'inr'}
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
    # Parsed summaries are cached per day as JSON (.cache_nse/, gitignored)
    json_cache = os.path.join(cache_dir, f'{d_str}.json')
    if os.path.exists(json_cache):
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


def yf_daily(sym, start, end) -> pd.DataFrame:
    d = yf.download(sym, start=start, end=end, auto_adjust=False, progress=False)
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = [c[0] for c in d.columns]
    d = d.sort_index()
    d.index = pd.to_datetime(d.index).strftime('%Y%m%d')
    return d


def compute_stock_indicators(df: pd.DataFrame, spx_ret: pd.Series) -> pd.DataFrame:
    """Per-stock features from daily bars; row for bar date t uses bars up to and including t."""
    df = df.sort_index()
    h, l, c = df['High'], df['Low'], df['Close']
    pc = c.shift(1)
    ret = c.pct_change()

    max_move = pd.concat([(h - pc).abs(), (pc - l).abs()], axis=1).max(axis=1) / pc.replace(0, np.nan)
    hl_range = (h - l) / c.replace(0, np.nan)
    max_move = max_move.fillna(hl_range)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1) / c.replace(0, np.nan)
    atr_5 = tr.ewm(span=5, adjust=False, min_periods=2).mean()
    atr_14 = tr.ewm(span=14, adjust=False, min_periods=5).mean()
    park_sq = np.log((h / l.replace(0, np.nan)).clip(lower=1.0)) ** 2 / (4.0 * math.log(2.0))
    sma_20 = c.rolling(20, min_periods=10).mean()
    std_20 = c.rolling(20, min_periods=10).std()

    # beta to the previous US session's S&P 500 return (the one known before the NSE open)
    spx_idx, spx_vals = spx_ret.index.to_numpy(), spx_ret.to_numpy()
    pos = np.searchsorted(spx_idx, df.index.to_numpy(), side='left') - 1
    spx_lag = pd.Series(np.where(pos >= 0, spx_vals[np.clip(pos, 0, None)], np.nan), index=df.index)
    beta_spx = ret.rolling(40, min_periods=15).cov(spx_lag) / spx_lag.rolling(40, min_periods=15).var().replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out['yf_prev_range'] = hl_range
    out['yf_atr_14'] = atr_14
    out['yf_atr_ratio'] = atr_5 / atr_14.replace(0, np.nan)
    out['yf_parkinson_14'] = np.sqrt(park_sq.rolling(14, min_periods=5).mean().clip(lower=0.0))
    out['yf_range_ema15'] = max_move.ewm(span=15, adjust=False, min_periods=1).mean()
    out['yf_hawkes_range'] = hawkes_series(max_move.fillna(0.0).to_numpy(), 0.6)
    out['yf_bb_width'] = (4.0 * std_20) / sma_20.replace(0, np.nan)
    out['_beta_spx'] = beta_spx.clip(-3.0, 4.0)
    return out


def fetch_hourly_preopen(start: str, end: str) -> dict:
    out = {}
    for sym, alias in HOURLY_PREOPEN_SYMS.items():
        hd = yf.download(sym, start=start, end=end, interval='1h', auto_adjust=False, progress=False)
        if isinstance(hd.columns, pd.MultiIndex):
            hd.columns = [c[0] for c in hd.columns]
        out[alias] = hd.sort_index()
    return out


def fetch_earnings_schedule(names: list) -> dict:
    sched = {}
    for n in names:
        try:
            ed = yf.Ticker(n + '.NS').get_earnings_dates(limit=16)
            sched[n] = sorted(ed.index.tz_convert('Asia/Kolkata')) if (ed is not None and len(ed) > 0) else []
        except Exception:
            sched[n] = []
    return sched


def last_before(series_index: np.ndarray, d: str) -> int:
    """Position of the last index entry strictly before date string d (-1 if none)."""
    return int(np.searchsorted(series_index, d, side='left')) - 1


def fmt(v):
    return round(float(v), 6) if v is not None and pd.notna(v) and math.isfinite(float(v)) else ''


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

    print('Downloading daily indices...')
    macro = {alias: yf_daily(sym, a.start, a.end) for sym, alias in MACRO_SYMS.items()}
    nsei, ivix, spx, usvix = macro['nsei'], macro['ivix'], macro['spx'], macro['usvix']
    spx_ret = spx['Close'].pct_change()
    nsei_range = (nsei['High'] - nsei['Low']) / nsei['Close']

    print('Loading NSE cash & F&O Bhavcopies...')
    nsei_dates = [d for d in nsei.index if '20260201' <= d <= '20261031']
    cm_hist, fo_hist = {}, {}
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(download_one_bhavcopy, d, '.cache_nse', n50_set) for d in nsei_dates]
        for fut in as_completed(futs):
            d_s, cm_d, fo_d = fut.result()
            if cm_d:
                cm_hist[d_s] = cm_d
            if fo_d:
                fo_hist[d_s] = fo_d
    bhav_arr = np.array(sorted(set(cm_hist) | set(fo_hist)))
    print(f'Bhavcopy days: {len(cm_hist)} CM / {len(fo_hist)} FO')

    cm_rolling = {}
    for n in names:
        recs = [(bd, cm_hist[bd][n]) for bd in bhav_arr if n in cm_hist.get(bd, {})]
        idx = [bd for bd, _ in recs]
        mv = pd.Series([r['max_move'] for _, r in recs], index=idx)
        pk = pd.Series([r['pk_sq'] for _, r in recs], index=idx)
        cm_rolling[n] = pd.DataFrame({
            'cm_close_pos': pd.Series([r['close_pos'] for _, r in recs], index=idx),
            'cm_max_mv_ma_5': mv.rolling(5, min_periods=1).mean(),
            'cm_max_mv_ma_20': mv.rolling(20, min_periods=5).mean(),
            'cm_move2_rate_20': (mv > 0.02).astype(float).rolling(20, min_periods=5).mean(),
            'cm_pk_vol_20': np.sqrt(pk.rolling(20, min_periods=5).mean().clip(lower=0.0)),
        })

    print('Downloading hourly pre-open bars...')
    hourly = fetch_hourly_preopen('2026-02-28', '2026-11-02')

    print('Fetching earnings calendar...')
    earn_sched = fetch_earnings_schedule(names)

    print('Downloading %d NSE stock histories...' % len(names))
    raw = yf.download([n + '.NS' for n in names], start=a.start, end=a.end, auto_adjust=False,
                      group_by='ticker', progress=False)
    stock_feats = {}
    for n in names:
        sdf = raw[n + '.NS'].dropna(subset=['Close']).copy()
        sdf.index = pd.to_datetime(sdf.index).strftime('%Y%m%d')
        stock_feats[n] = compute_stock_indicators(sdf, spx_ret)

    nsei_idx = nsei.index.to_numpy()
    rows = []
    for d in dates:
        dt = datetime.datetime.strptime(d, '%Y%m%d')
        n_pos = last_before(nsei_idx, d)
        prev_nse_d = nsei_idx[n_pos]
        day = {'days_gap': (dt - datetime.datetime.strptime(prev_nse_d, '%Y%m%d')).days}

        def prev_val(frame_or_series, col=None):
            s = frame_or_series[col] if col else frame_or_series
            p = last_before(s.index.to_numpy(), d)
            return s.iloc[p] if p >= 0 else None

        day['ivix_close'] = fmt(prev_val(ivix, 'Close'))
        day['usvix_close'] = fmt(prev_val(usvix, 'Close'))
        spx_r = prev_val(spx_ret)
        day['spx_abs_ret'] = fmt(abs(spx_r) if spx_r is not None and pd.notna(spx_r) else None)
        day['nsei_range'] = fmt(prev_val(nsei_range))

        b_pos = last_before(bhav_arr, d)
        prev_bhav_d = str(bhav_arr[b_pos]) if b_pos >= 0 else ''
        mkt = cm_hist.get(prev_bhav_d, {}).get('_mkt', {})
        day['mkt_cm_move2_frac'] = fmt(mkt.get('mkt_cm_move2_frac'))
        day['n50_cm_move2_frac'] = fmt(mkt.get('n50_cm_move2_frac'))

        # Overnight window: previous NSE close (10:00 UTC) .. last hourly bar starting <= 02:45 UTC on D
        cutoff_utc = pd.Timestamp(d + ' 02:45:00', tz='UTC')
        prev_close_utc = pd.Timestamp(prev_nse_d + ' 10:00:00', tz='UTC')
        es_pre_ret = None
        for alias, hd in hourly.items():
            sub, sub_prev = hd[hd.index <= cutoff_utc], hd[hd.index <= prev_close_utc]
            pre_ret = pre_range = None
            if len(sub) and len(sub_prev):
                last_c, ref_c = float(sub['Close'].iloc[-1]), float(sub_prev['Close'].iloc[-1])
                if last_c > 0 and ref_c > 0:
                    pre_ret = last_c / ref_c - 1.0
                win = sub[sub.index > prev_close_utc]
                if len(win) and last_c > 0:
                    pre_range = (float(win['High'].max()) - float(win['Low'].min())) / last_c
            if alias == 'es':
                es_pre_ret = pre_ret
                day['es_pre_range'] = fmt(pre_range)
            elif alias == 'inr':
                day['inr_pre_range'] = fmt(pre_range)
            elif alias == 'hsi':
                day['hsi_pre_abs'] = fmt(abs(pre_ret) if pre_ret is not None else None)

        open_ist = pd.Timestamp(d + ' 09:15:00', tz='Asia/Kolkata')
        prev_close_ist = pd.Timestamp(prev_nse_d + ' 15:30:00', tz='Asia/Kolkata')
        d_date = dt.date()

        day_rows = []
        for n in names:
            row = {'date': d, 'name': n, **day}
            ed = earn_sched.get(n, [])
            ed_dates = {ts.date() for ts in ed}
            row['earn_post'] = int(any(prev_close_ist < ts <= open_ist for ts in ed))
            row['earn_same_day'] = int(d_date in ed_dates)
            row['earn_active'] = int(row['earn_post'] or row['earn_same_day'])
            row['earn_near_1d'] = int(any(abs((x - d_date).days) <= 1 for x in ed_dates))

            sf = stock_feats[n]
            p = last_before(sf.index.to_numpy(), d)
            rec = sf.iloc[p] if p >= 0 else None
            for col in sf.columns:
                if not col.startswith('_'):
                    row[col] = fmt(rec[col]) if rec is not None else ''

            cm = cm_rolling[n]
            cp = last_before(cm.index.to_numpy(), d)
            for col in cm.columns:
                row[col] = fmt(cm.iloc[cp][col]) if cp >= 0 else ''

            fo = fo_hist.get(prev_bhav_d, {}).get(n, {})
            for k in ('atm_iv', 'straddle_daily', 'otm_skew', 'pcr_vol'):
                row['fo_' + k] = fmt(fo.get(k))
            row['is_stock_exp_today'] = int(d in fo.get('expiries', []))

            beta = rec['_beta_spx'] if rec is not None else None
            ok = beta is not None and pd.notna(beta)
            row['pred_spx_shock'] = fmt(abs(beta * spx_r)) if ok and spx_r is not None and pd.notna(spx_r) else ''
            row['pred_es_shock'] = fmt(abs(beta * es_pre_ret)) if ok and es_pre_ret is not None else ''
            day_rows.append(row)

        atr = [r['yf_atr_14'] for r in day_rows if r['yf_atr_14'] != '']
        for r in day_rows:
            r['mkt_yf_mean_atr_14'] = fmt(np.mean(atr)) if atr else ''
        rows.extend(day_rows)

    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    print(f'wrote {a.out}: {len(out)} rows, {len(out.columns)} cols')


if __name__ == '__main__':
    main()
