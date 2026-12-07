#!/usr/bin/env python3
"""Train the two-stage Ridge model and choose its decision rule on TRAINING DATES ONLY.

Reads only:
  - data/train_labels.csv               (97 training dates, 4,850 rows)
  - data/historical_info/*_n50.info.csv (training info files)
  - user_historical_info.csv            (joined to the training dates only)
Never reads evaluator/data/ and uses no statistic of the test dates (not even their base rate).

Model
  Stage 1 (day level):   Ridge on 12 market-wide pre-open features -> forecast N50 move rate r_D.
  Stage 2 (stock level): Ridge on 26 stock features + r_D (+ daily_sd * r_D) -> forecast mu = log(max_move_pct).

Decision rule (regime-shifted threshold)
  flag stock i on day D  if  mu_iD >= t0 - b * (r_D - center)
  center = training move rate. b > 0 lowers the bar on days forecast to be volatile and raises it
  on days forecast to be calm; b = 0 is a plain fixed threshold.

Selection (10-fold GroupKFold by date, out-of-fold predictions)
  The test dates are drawn at random from the same period as the training dates, and the graded
  model is trained on all training dates, so leaving out whole dates mirrors grading.
  Constraints: OOF precision >= 0.72 overall AND >= 0.60 on the forecast-calm half of training
  days (days whose out-of-fold stage-1 forecast is at or below its median). This stress test keeps
  precision above the bar on the days the model itself expects to be quiet, which is where a
  calmer-than-training test period would hurt. (Splitting on the *realised* move rate instead was
  tried: it conditions on the outcome and leaves only ~20 flags in the calm half, so the floor
  was decided by a handful of rows and the selection flipped on trivial data changes.)
  Objective: OOF score. Among configurations within TOL of the best score we take the simplest
  (smallest b, then strongest regularisation).
  A chronological walk-forward of the chosen configuration is printed as an extra diagnostic.
"""
import glob
import json
import math
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')

MACRO_COLS = [
    'ivix_close', 'usvix_close', 'spx_abs_ret', 'nsei_range', 'days_gap',
    'es_pre_range', 'inr_pre_range', 'hsi_pre_abs',
    'mkt_mean_eff_vix', 'n50_cm_move2_frac', 'mkt_cm_move2_frac', 'mkt_yf_mean_atr_14',
]

STOCK_COLS = [
    'daily_sd', 'log_eff_vix', 'fo_atm_iv', 'fo_straddle_daily', 'fo_pcr_vol', 'fo_otm_skew',
    'vix_zscore_eff', 'iv_rv_spread', 'is_stock_exp_today',
    'yf_atr_14', 'yf_atr_ratio', 'yf_parkinson_14', 'cm_pk_vol_20',
    'cm_max_mv_ma_5', 'cm_max_mv_ma_20', 'cm_move2_rate_20',
    'yf_range_ema15', 'yf_hawkes_range', 'yf_bb_width', 'cm_close_pos',
    'prev_range_info', 'info_log_vol_ratio',
    'earn_active', 'earn_near_1d', 'pred_spx_shock', 'pred_es_shock',
]
S2_COLS = STOCK_COLS + ['day_regime', 'inter_regime']

N_FOLDS = 10
ALPHA1_GRID = (10.0, 60.0, 200.0)
ALPHA2_GRID = (30.0, 150.0, 500.0)
B_GRID = (0.0, 0.5, 1.0, 1.5, 2.0)
T0_GRID = np.linspace(0.60, 1.00, 161)
PREC_FLOOR_ALL = 0.72
PREC_FLOOR_CALM = 0.60
TOL = 0.005
WF_START, WF_STEP = 40, 5


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Same derived features as predict.build_features (keep the two in sync)."""
    df = df.copy()
    pclose = pd.to_numeric(df['pclose'], errors='coerce')
    phi = pd.to_numeric(df['phi'], errors='coerce')
    plo = pd.to_numeric(df['plo'], errors='coerce')
    pvol = pd.to_numeric(df['pvolume'], errors='coerce')
    mddv = pd.to_numeric(df['mddv_20'], errors='coerce').replace(0, np.nan)
    vix = pd.to_numeric(df['vix'], errors='coerce')
    fo_iv = pd.to_numeric(df['fo_atm_iv'], errors='coerce')
    vzs = pd.to_numeric(df['vix_zscore_smooth'], errors='coerce')

    eff_vix = vix.fillna(fo_iv)
    df['eff_vix'] = eff_vix
    df['daily_sd'] = eff_vix / 100.0 / math.sqrt(252.0)
    df['log_eff_vix'] = np.log1p(eff_vix.clip(lower=0.0))
    df['iv_rv_spread'] = df['daily_sd'] - pd.to_numeric(df['yf_atr_14'], errors='coerce')
    df['info_log_vol_ratio'] = np.log1p((pvol / mddv).clip(lower=0.0))
    df['prev_range_info'] = ((phi - plo) / pclose.replace(0, np.nan)).fillna(
        pd.to_numeric(df['yf_prev_range'], errors='coerce'))

    g = df.groupby('date')
    df['mkt_mean_eff_vix'] = g['log_eff_vix'].transform('mean')
    cs_mean = g['eff_vix'].transform('mean')
    cs_std = g['eff_vix'].transform('std').replace(0, np.nan)
    df['vix_zscore_eff'] = vzs.fillna((eff_vix - cs_mean) / cs_std)
    return df


def score_metrics(y: np.ndarray, flag: np.ndarray) -> dict:
    tp = int(((y == 1) & flag).sum())
    fp = int(((y == 0) & flag).sum())
    fn = int(((y == 1) & ~flag).sum())
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    s = math.sqrt(1.0 / (0.75 / p + 0.25 / r)) if (p > 0 and r > 0) else 0.0
    return dict(p=round(p, 4), r=round(r, 4), s=round(s, 4), n_flag=int(flag.sum()), n=len(y))


def stage2_matrix(df: pd.DataFrame, s1) -> pd.DataFrame:
    d_x = df.groupby('date')[MACRO_COLS].first()
    reg = dict(zip(d_x.index, s1.predict(d_x)))
    X = df[STOCK_COLS].copy()
    X['day_regime'] = df['date'].map(reg).values
    X['inter_regime'] = X['daily_sd'] * X['day_regime']
    return X[S2_COLS]


def fit(tr: pd.DataFrame, a1: float, a2: float) -> dict:
    d_x = tr.groupby('date')[MACRO_COLS].first()
    d_y = tr.groupby('date')['moved'].mean()
    s1 = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), Ridge(alpha=a1)).fit(d_x, d_y)
    y_log = np.log(np.clip(tr['max_move_pct'].values, 0.05, None))
    s2 = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), Ridge(alpha=a2))
    s2.fit(stage2_matrix(tr, s1), y_log)
    return dict(s1=s1, s2=s2)


def predict(m: dict, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    X = stage2_matrix(df, m['s1'])
    return m['s2'].predict(X), X['day_regime'].values


def flags(mu, regime, t0, b, center):
    return mu >= t0 - b * (regime - center)


def bootstrap_precision(dates: np.ndarray, y: np.ndarray, f: np.ndarray, n_days: int = 41,
                        n_boot: int = 2000, seed: int = 0) -> dict:
    """Precision over random samples of n_days whole training days (diagnostic of day-to-day risk)."""
    tab = pd.DataFrame({'d': dates, 'tp': (y == 1) & f, 'fl': f}).groupby('d')[['tp', 'fl']].sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(tab), size=(n_boot, n_days))
    tp, fl = tab['tp'].values[idx].sum(1), tab['fl'].values[idx].sum(1)
    prec = tp / np.maximum(fl, 1)
    return {'p05': round(float(np.quantile(prec, 0.05)), 4), 'p50': round(float(np.median(prec)), 4),
            'frac_below_060': round(float((prec <= 0.60).mean()), 4)}


def main():
    labels = pd.read_csv('data/train_labels.csv', dtype={'date': str})
    info = pd.concat([pd.read_csv(f, dtype={'date': str})
                      for f in sorted(glob.glob('data/historical_info/*_n50.info.csv'))], ignore_index=True)
    user = pd.read_csv('user_historical_info.csv', dtype={'date': str})
    df = info.merge(labels, on=['date', 'name']).merge(user, on=['date', 'name'])
    df = add_derived_features(df).sort_values(['date', 'name']).reset_index(drop=True)
    y = df['moved'].astype(int).values
    center = float(y.mean())

    print(f'train rows {len(df)} ({df.date.nunique()} dates), base rate {center:.3f}')

    cands = []
    for a1 in ALPHA1_GRID:
        for a2 in ALPHA2_GRID:
            mu, reg = np.zeros(len(df)), np.zeros(len(df))
            for tr, va in GroupKFold(n_splits=N_FOLDS).split(df, y, df['date']):
                mu[va], reg[va] = predict(fit(df.iloc[tr], a1, a2), df.iloc[va])
            day_reg = pd.Series(reg).groupby(df['date'].values).first()
            calm = df['date'].isin(set(day_reg[day_reg <= day_reg.median()].index)).values
            for b in B_GRID:
                best = None
                for t0 in T0_GRID:
                    f = flags(mu, reg, t0, b, center)
                    m_all, m_calm = score_metrics(y, f), score_metrics(y[calm], f[calm])
                    if m_all['p'] >= PREC_FLOOR_ALL and m_calm['p'] >= PREC_FLOOR_CALM:
                        if best is None or m_all['s'] > best['all']['s']:
                            best = dict(a1=a1, a2=a2, b=b, t0=float(t0), all=m_all, calm=m_calm,
                                        boot=bootstrap_precision(df['date'].values, y, f))
                if best:
                    cands.append(best)
                    print(f'a1={a1:5.0f} a2={a2:5.0f} b={b:.1f} t0={best["t0"]:.3f}: OOF P={best["all"]["p"]:.3f} '
                          f'R={best["all"]["r"]:.3f} S={best["all"]["s"]:.3f} | calm P={best["calm"]["p"]:.3f} '
                          f'R={best["calm"]["r"]:.3f} n={best["calm"]["n_flag"]} | boot41 P05={best["boot"]["p05"]:.3f}')

    top = max(c['all']['s'] for c in cands)
    near = [c for c in cands if c['all']['s'] >= top - TOL]
    sel = sorted(near, key=lambda c: (c['b'], -c['a2'], -c['a1']))[0]
    a1, a2, b, t0 = sel['a1'], sel['a2'], sel['b'], sel['t0']
    print(f'\nbest OOF score {top:.4f}; selected (simplest within {TOL}): a1={a1} a2={a2} b={b} t0={t0:.4f} '
          f'-> OOF P={sel["all"]["p"]:.3f} R={sel["all"]["r"]:.3f} S={sel["all"]["s"]:.3f}; '
          f'41-day bootstrap precision {sel["boot"]}')

    # Diagnostic only (not used for selection): chronological expanding-window walk-forward.
    dates = sorted(df['date'].unique())
    wf_mu, wf_reg, wf_y = [], [], []
    for k in range(WF_START, len(dates), WF_STEP):
        tr = df[df['date'].isin(dates[:k])]
        va = df[df['date'].isin(dates[k:k + WF_STEP])]
        mu_k, reg_k = predict(fit(tr, a1, a2), va)
        wf_mu.append(mu_k), wf_reg.append(reg_k), wf_y.append(va['moved'].astype(int).values)
    wf_y = np.concatenate(wf_y)
    wf_m = score_metrics(wf_y, flags(np.concatenate(wf_mu), np.concatenate(wf_reg), t0, b, center))
    print(f'walk-forward diagnostic (dates {WF_START}..{len(dates)-1}, base rate {wf_y.mean():.3f}): '
          f'P={wf_m["p"]:.3f} R={wf_m["r"]:.3f} S={wf_m["s"]:.3f} flagged={wf_m["n_flag"]}')

    final = fit(df, a1, a2)

    def lin(pipe):
        imp, sc, est = pipe.steps[0][1], pipe.steps[1][1], pipe.steps[2][1]
        return {'medians': [float(x) for x in imp.statistics_],
                'mean': [float(x) for x in sc.mean_],
                'scale': [float(x) if x > 1e-12 else 1.0 for x in sc.scale_],
                'coef': [float(x) for x in est.coef_.ravel()],
                'intercept': float(np.atleast_1d(est.intercept_)[0])}

    payload = {
        'config': {'macro_cols': MACRO_COLS, 's2_cols': S2_COLS, 'alpha1': a1, 'alpha2': a2,
                   't0': t0, 'b': b, 'center': center},
        'validation': {'oof_all': sel['all'], 'oof_forecast_calm_half': sel['calm'],
                       'bootstrap_41_days': sel['boot'], 'walk_forward': wf_m},
        's1': lin(final['s1']),
        's2': lin(final['s2']),
    }
    with open('model_weights.json', 'w') as f:
        json.dump(payload, f, indent=1)
    print('saved model_weights.json')


if __name__ == '__main__':
    main()
