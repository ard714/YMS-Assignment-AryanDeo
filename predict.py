#!/usr/bin/env python3
"""Pre-open Nifty-50 >2% move predictor (two-stage Ridge + regime-shifted threshold).

  python predict.py --date YYYYMMDD --historical-info DIR --user-historical-info FILE --out-dir DIR

Standard library only. Parameters come from model_weights.json (written by train_model.py).
"""
import argparse
import csv
import json
import math
import os


def num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def linear(values: list, params: dict) -> float:
    """Median-impute, standardise, then apply Ridge coefficients."""
    acc = params['intercept']
    for i, val in enumerate(values):
        x = params['medians'][i] if val is None else val
        acc += (x - params['mean'][i]) / params['scale'][i] * params['coef'][i]
    return acc


def build_features(today_rows: list, user_by_name: dict) -> list:
    """Same derived features as train_model.add_derived_features (keep the two in sync)."""
    feats = []
    for r in today_rows:
        name = r['name'].strip()
        f = {k: num(v) for k, v in user_by_name.get(name, {}).items() if k not in ('date', 'name')}
        pclose, phi, plo = num(r.get('pclose')), num(r.get('phi')), num(r.get('plo'))
        pvol, mddv = num(r.get('pvolume')), num(r.get('mddv_20'))
        vix = num(r.get('vix'))

        eff_vix = vix if vix is not None else f.get('fo_atm_iv')
        f['eff_vix'] = eff_vix
        f['daily_sd'] = eff_vix / 100.0 / math.sqrt(252.0) if eff_vix is not None else None
        f['log_eff_vix'] = math.log1p(max(0.0, eff_vix)) if eff_vix is not None else None
        atr14 = f.get('yf_atr_14')
        f['iv_rv_spread'] = f['daily_sd'] - atr14 if (f['daily_sd'] is not None and atr14 is not None) else None
        f['info_log_vol_ratio'] = math.log1p(max(0.0, pvol / mddv)) if (pvol is not None and mddv) else None
        if phi is not None and plo is not None and pclose:
            f['prev_range_info'] = (phi - plo) / pclose
        else:
            f['prev_range_info'] = f.get('yf_prev_range')
        f['_vzs'] = num(r.get('vix_zscore_smooth'))
        f['_name'] = name
        feats.append(f)

    eff = [f['eff_vix'] for f in feats if f['eff_vix'] is not None]
    logs = [f['log_eff_vix'] for f in feats if f['log_eff_vix'] is not None]
    mkt_mean = sum(logs) / len(logs) if logs else None
    cs_mean = sum(eff) / len(eff) if eff else None
    cs_std = math.sqrt(sum((x - cs_mean) ** 2 for x in eff) / (len(eff) - 1)) if len(eff) > 1 else None
    for f in feats:
        f['mkt_mean_eff_vix'] = mkt_mean
        if f['_vzs'] is not None:
            f['vix_zscore_eff'] = f['_vzs']
        elif f['eff_vix'] is not None and cs_std:
            f['vix_zscore_eff'] = (f['eff_vix'] - cs_mean) / cs_std
        else:
            f['vix_zscore_eff'] = None
    return feats


def macro_values(feats: list, cols: list) -> list:
    """Market-wide features are identical across stocks; take the first non-missing value of each."""
    out = []
    for c in cols:
        out.append(next((f[c] for f in feats if f.get(c) is not None), None))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--date', required=True)
    ap.add_argument('--historical-info', required=True)
    ap.add_argument('--user-historical-info', default=None)
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args()

    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model_weights.json')) as f:
        w = json.load(f)
    cfg = w['config']

    with open(os.path.join(a.historical_info, a.date + '_n50.info.csv'), newline='') as f:
        today_rows = list(csv.DictReader(f))

    user_by_name = {}
    if a.user_historical_info and os.path.exists(a.user_historical_info):
        with open(a.user_historical_info, newline='') as f:
            for r in csv.DictReader(f):
                if r.get('date') == a.date:
                    user_by_name[r['name'].strip()] = r

    feats = build_features(today_rows, user_by_name)
    regime = linear(macro_values(feats, cfg['macro_cols']), w['s1'])
    cut = cfg['t0'] - cfg['b'] * (regime - cfg['center'])

    out_rows = []
    for f in feats:
        f['day_regime'] = regime
        f['inter_regime'] = f['daily_sd'] * regime if f['daily_sd'] is not None else None
        mu = linear([f.get(c) for c in cfg['s2_cols']], w['s2'])
        out_rows.append({'name': f['_name'], 'prediction': mu >= cut})

    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, a.date + '.predictions.csv'), 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=['name', 'prediction'])
        wr.writeheader()
        wr.writerows(out_rows)


if __name__ == '__main__':
    main()
