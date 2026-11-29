#!/usr/bin/env python3
"""Pre-open Nifty-50 >2% move predictor using the 10-fold unified survival ensemble.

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


def build_features(today_rows: list[dict], user_by_name: dict[str, dict]) -> list[dict]:
    """Assemble strictly pre-open features matching train_model.py."""
    feats = []
    log_eff_vals = []
    eff_vals = []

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
        vzs = num(r.get('vix_zscore_smooth'))
        fo_iv = f.get('fo_atm_iv')

        eff_vix = vix if vix is not None else fo_iv
        f['eff_vix'] = eff_vix
        f['daily_sd'] = (eff_vix / 100.0 / math.sqrt(252.0)) if eff_vix is not None else None
        f['log_eff_vix'] = math.log1p(max(0.0, eff_vix)) if eff_vix is not None else None
        atr14 = f.get('yf_atr_14')
        f['iv_rv_spread'] = (f['daily_sd'] - atr14) if (f['daily_sd'] is not None and atr14 is not None) else None
        f['info_log_vol_ratio'] = math.log1p(max(0.0, pvol / mddv)) if (pvol is not None and mddv and mddv > 0) else None
        if phi is not None and plo is not None and pclose and pclose > 0:
            f['prev_range_info'] = (phi - plo) / pclose
        else:
            f['prev_range_info'] = f.get('yf_prev_range')
        f['_vzs'] = vzs
        f['_name'] = name

        if eff_vix is not None:
            eff_vals.append(eff_vix)
        if f['log_eff_vix'] is not None:
            log_eff_vals.append(f['log_eff_vix'])
        feats.append(f)

    mkt_mean_eff_vix = (sum(log_eff_vals) / len(log_eff_vals)) if log_eff_vals else None
    cs_mean = (sum(eff_vals) / len(eff_vals)) if eff_vals else None
    if len(eff_vals) > 1 and cs_mean is not None:
        cs_std = math.sqrt(sum((x - cs_mean) ** 2 for x in eff_vals) / (len(eff_vals) - 1))
    else:
        cs_std = None

    for f in feats:
        f['mkt_mean_eff_vix'] = mkt_mean_eff_vix
        vzs = f['_vzs']
        eff_vix = f['eff_vix']
        if vzs is not None:
            f['vix_zscore_eff'] = vzs
        elif eff_vix is not None and cs_mean is not None and cs_std and cs_std > 0:
            f['vix_zscore_eff'] = (eff_vix - cs_mean) / cs_std
        else:
            f['vix_zscore_eff'] = None
    return feats


def predict_ensemble(weights: dict, feats: list[dict]) -> list[float]:
    cfg = weights['config']
    macro_cols = cfg['macro_cols']
    stock_cols = cfg['stock_cols']
    s2_cols = cfg['s2_cols']
    bw = cfg['blend_weights']
    w1, w2, w3, w4 = bw['ridge_surv'], bw['lgb_surv'], bw['lgb_clf'], bw['lr']

    use_lgb = (w2 > 0) or (w3 > 0)
    if use_lgb:
        import lightgbm as lgb
        import numpy as np

    f0 = feats[0]
    m_vals = [f0.get(c) for c in macro_cols]
    n_rows = len(feats)
    n_folds = len(weights['folds'])
    accum = [0.0] * n_rows

    for fold in weights['folds']:
        day_regime = dot_linear(m_vals, fold['s1'])
        s2_matrix = []
        for f in feats:
            f_local = dict(f)
            f_local['day_regime'] = day_regime
            dsd = f_local.get('daily_sd')
            f_local['inter_regime'] = (dsd * day_regime) if dsd is not None else None
            s2_matrix.append([f_local.get(c) for c in s2_cols])

        if use_lgb:
            x_np = np.array([[np.nan if v is None else float(v) for v in row] for row in s2_matrix], dtype=float)
            p_lsurv = [
                1.0 - norm_cdf((math.log(2.0) - float(mu)) / fold['sig_lgb'])
                for mu in lgb.Booster(model_str=fold['lgb_reg_str']).predict(x_np)
            ] if w2 > 0 else [0.0] * n_rows
            p_lclf = [
                float(p) for p in lgb.Booster(model_str=fold['lgb_clf_str']).predict(x_np)
            ] if w3 > 0 else [0.0] * n_rows
        else:
            p_lsurv = [0.0] * n_rows
            p_lclf = [0.0] * n_rows

        for idx, s2_vals in enumerate(s2_matrix):
            p_r = 1.0 - norm_cdf((math.log(2.0) - dot_linear(s2_vals, fold['s2_ridge'])) / fold['sig_ridge']) if w1 > 0 else 0.0
            p_lr = sigmoid(dot_linear(s2_vals, fold['s2_lr'])) if w4 > 0 else 0.0
            accum[idx] += w1 * p_r + w2 * p_lsurv[idx] + w3 * p_lclf[idx] + w4 * p_lr

    return [a / n_folds for a in accum]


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
    probs = predict_ensemble(weights, feats)
    th = weights['config']['threshold']

    out_rows = [{'name': f['_name'], 'prediction': bool(p >= th)} for f, p in zip(feats, probs)]

    os.makedirs(a.out_dir, exist_ok=True)
    out_path = os.path.join(a.out_dir, a.date + '.predictions.csv')
    with open(out_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['name', 'prediction'])
        w.writeheader()
        w.writerows(out_rows)


if __name__ == '__main__':
    main()
