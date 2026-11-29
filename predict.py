#!/usr/bin/env python3
"""Pre-open Nifty-50 >2% move predictor using pure standard library + model_weights.json.

Interface:
  python predict.py --date YYYYMMDD --historical-info DIR --user-historical-info FILE --out-dir DIR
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


def norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def dot_linear(values: list, params: dict) -> float:
    medians = params['medians']
    mean = params['mean']
    scale = params['scale']
    coef = params['coef']
    acc = params['intercept']
    for i, val in enumerate(values):
        x = medians[i] if val is None else val
        acc += ((x - mean[i]) / scale[i]) * coef[i]
    return acc


def score_model(model_params: dict, row_feats_list: list[dict]) -> list[float]:
    """Run Stage-1 regime + Stage-2 LogNormal survival & logistic blend for all stocks on one date."""
    macro_cols = model_params['macro_cols']
    s2_cols = model_params['s2_cols']
    sigma = model_params['sigma']
    surv_w = model_params['surv_w']

    # Stage 1: Day-level macro features (identical across all 50 rows, take first row)
    f0 = row_feats_list[0]
    m_vals = [f0.get(c) for c in macro_cols]
    day_regime = dot_linear(m_vals, model_params['s1'])

    probs = []
    for f in row_feats_list:
        f_local = dict(f)
        f_local['day_regime'] = day_regime
        if 'implied_daily_sd' in s2_cols:
            iv = f_local.get('implied_daily_sd')
            f_local['inter_regime'] = (iv * day_regime) if iv is not None else None
        else:
            atr = f_local.get('yf_atr_14')
            f_local['inter_regime'] = (atr * day_regime) if atr is not None else None

        s2_vals = [f_local.get(c) for c in s2_cols]
        mu = dot_linear(s2_vals, model_params['s2_reg'])
        p_surv = 1.0 - norm_cdf((math.log(2.0) - mu) / sigma)
        p_clf = sigmoid(dot_linear(s2_vals, model_params['s2_clf']))
        probs.append(surv_w * p_surv + (1.0 - surv_w) * p_clf)
    return probs


def build_features(today_rows: list[dict], user_by_name: dict[str, dict]) -> list[dict]:
    """Assemble strictly pre-open features matching train_model.py."""
    feats = []
    log_vix_vals = []
    for r in today_rows:
        name = r['name'].strip()
        u = user_by_name.get(name, {})
        f = {}
        for k, v in u.items():
            if k not in ('date', 'name'):
                f[k] = num(v)

        pclose = num(r.get('pclose'))
        phi = num(r.get('phi'))
        plo = num(r.get('plo'))
        pvol = num(r.get('pvolume'))
        mddv = num(r.get('mddv_20'))
        vix = num(r.get('vix'))
        vix_1m = num(r.get('vix_1m'))
        vzs = num(r.get('vix_zscore_smooth'))

        f['info_log_vol_ratio'] = math.log1p(max(0.0, pvol / mddv)) if (pvol is not None and mddv and mddv > 0) else None
        if phi is not None and plo is not None and pclose and pclose > 0:
            f['prev_range_info'] = (phi - plo) / pclose
        else:
            f['prev_range_info'] = f.get('yf_prev_range')

        f['implied_daily_sd'] = (vix / 100.0 / math.sqrt(252.0)) if vix is not None else None
        f['log_vix'] = math.log1p(max(0.0, vix)) if vix is not None else None
        f['vix_zscore_smooth'] = vzs
        f['vix_term_1m'] = (vix / vix_1m) if (vix is not None and vix_1m and vix_1m > 0) else None
        atr14 = f.get('yf_atr_14')
        f['iv_rv_spread'] = (f['implied_daily_sd'] - atr14) if (f['implied_daily_sd'] is not None and atr14 is not None) else None
        f['_has_vix'] = vix is not None
        f['_name'] = name
        if f['log_vix'] is not None:
            log_vix_vals.append(f['log_vix'])
        feats.append(f)

    mkt_mean_vix = (sum(log_vix_vals) / len(log_vix_vals)) if log_vix_vals else None
    for f in feats:
        f['mkt_mean_vix'] = mkt_mean_vix
    return feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--date', required=True)
    ap.add_argument('--historical-info', required=True)
    ap.add_argument('--user-historical-info', default=None)
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, 'model_weights.json')) as f:
        weights = json.load(f)

    info_path = os.path.join(a.historical_info, a.date + '_n50.info.csv')
    with open(info_path, newline='') as f:
        today_rows = list(csv.DictReader(f))

    user_by_name = {}
    if a.user_historical_info and os.path.exists(a.user_historical_info):
        with open(a.user_historical_info, newline='') as f:
            for r in csv.DictReader(f):
                if r.get('date') == a.date:
                    user_by_name[r['name'].strip()] = r

    feats = build_features(today_rows, user_by_name)
    probs_A = score_model(weights['model_A'], feats)
    has_vix = any(f['_has_vix'] for f in feats)

    cfg = weights['config']
    if has_vix:
        probs_B = score_model(weights['model_B'], feats)
        wA, wB = cfg['weight_A'], cfg['weight_B']
        th_blend = cfg['threshold_blend']
        th_A = cfg['threshold_A_only']
        out_rows = []
        for f, pA, pB in zip(feats, probs_A, probs_B):
            if f['_has_vix']:
                pred = (wA * pA + wB * pB) >= th_blend
            else:
                pred = pA >= th_A
            out_rows.append({'name': f['_name'], 'prediction': bool(pred)})
    else:
        th_A = cfg['threshold_A_only']
        out_rows = [{'name': f['_name'], 'prediction': bool(pA >= th_A)} for f, pA in zip(feats, probs_A)]

    os.makedirs(a.out_dir, exist_ok=True)
    out_path = os.path.join(a.out_dir, a.date + '.predictions.csv')
    with open(out_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['name', 'prediction'])
        w.writeheader()
        w.writerows(out_rows)


if __name__ == '__main__':
    main()
