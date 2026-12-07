# NOTES

## Summary

Two-stage Ridge model: a day-level forecast of how active the market will be, then a stock-level
forecast of `log(max_move_pct)`. A stock is flagged when its forecast is above a single threshold.
Everything (features, regularisation, threshold) was chosen on the 97 training dates only, with
10-fold cross-validation that leaves out whole dates. No test labels, test dates or test statistics
(including the test base rate quoted in the README) were used.

| Validation (training dates only) | Precision | Recall | Score |
|---|---|---|---|
| 10-fold out-of-fold, all 97 dates (selection metric) | 0.728 | 0.389 | 0.773 |
| Out-of-fold, days the model forecasts as calm (base rate 28.7%) | 0.604 | 0.091 | 0.501 |
| Precision over random 41-day samples of training days | 5th pct 0.652, median 0.727 | | |
| Walk-forward diagnostic: train on dates 0..k, predict next 5, k ≥ 40 (base rate 29.7%) | 0.577 | 0.106 | 0.523 |

The walk-forward result is weak, and that is the main risk (see "Limitations").

## Features (`prepare_user_historical_info.py` → `user_historical_info.csv`, 36 columns)

Row `(D, stock)` uses only information public before 09:15 IST on D:

- **NSE Bhavcopies, trading day < D.**
  - Options: at-the-money implied volatility (Black-76, forward from put-call parity, nearest
    expiry ≥ 5 days), near-expiry straddle as a daily move, 5% OTM put-minus-call skew, put/call
    volume ratio, and whether D is the stock's monthly expiry.
  - Cash market: 5/20-day averages of the realised max move, 20-day rate of >2% moves, 20-day
    Parkinson volatility, close position in the day's range, and the share of liquid NSE stocks
    and of N50 stocks that moved >2%.
- **Yahoo daily bars, bar date < D.** For each stock: ATR(14), ATR(5)/ATR(14), Parkinson(14),
  EMA of the max move, a Hawkes-style decayed sum of past moves, Bollinger width, previous range.
  Market-wide: India VIX close, Nifty range, previous US session's |S&P 500 return| and VIX, and
  calendar gap to the previous session.
- **Yahoo hourly bars ending ≤ 09:15 IST on D.** Overnight range of S&P futures and USD/INR,
  |Hang Seng move| since the NSE close, and `|beta_to_S&P × overnight futures return|`.
- **Earnings.**
  - `earn_post`: results released between the previous NSE close and 09:15 on D, so public at the open.
  - `earn_same_day` / `earn_near_1d`: the results date is D, or within one calendar day of D. These
    use only the date, which is public in advance (SEBI LODR Reg. 29 requires at least two working
    days' notice of the board meeting that approves results).
- **Derived in `predict.py` from the info file.** Daily implied move `vix/√252`, implied minus
  realised volatility, `log(pvolume/mddv_20)`, the previous day's range, the cross-sectional mean
  of log VIX, and the VIX z-score.
- **Missing values on training dates.** On training dates where the info file is blanked, `vix`
  is replaced by our own option IV (Spearman 0.90 with `vix` on unblanked days), and the z-score
  by a z-score across the 50 stocks.

## Model (`train_model.py`, weights in `model_weights.json`, `predict.py` is standard library only)

1. **Stage 1, day level.** Ridge (α₁ = 10) on 12 market-wide features, one row per date, predicts
   the share of N50 stocks that will move >2% that day.
2. **Stage 2, stock level.** Ridge (α₂ = 500) on 26 stock features, the stage-1 forecast, and
   `daily_sd × forecast` predicts `log(max_move_pct)`. The regression uses how far a stock moved,
   not just whether it crossed 2%, which was more stable than a classifier.
3. **Decision.** Flag the stock if the predicted log-move is ≥ 0.7625 (a move of about 2.14%).

The largest stage-2 coefficients are the day forecast, the overnight futures shock, implied
volatility, earnings, and the option straddle. In stage 1 the largest are India VIX, the overnight
Hang Seng move, and yesterday's breadth of >2% moves.

## How it was tuned, on training dates only

- **Validation design.** The test dates are drawn at random from the same period
  (`data/all_dates.txt`), and the graded model is trained on all training dates. So 10-fold CV
  that leaves out whole dates matches how grading works.
- **Selection.** Grid over α₁ ∈ {10, 60, 200}, α₂ ∈ {30, 150, 500}, the regime shift b (below) ∈
  {0, …, 2}, and the threshold. A configuration must meet two precision floors:
  - out-of-fold precision ≥ 0.72 overall;
  - ≥ 0.60 on the days the model itself forecasts as calm (at or below the median stage-1
    forecast).

  The second floor is a stress test for a quieter test period. Among the configurations within
  0.005 of the best score, the simplest one is chosen.
- **The test base rate is not used.** An earlier version picked its threshold using the README's
  34.4% test base rate. That was removed.

## What did not work / what changed

- **A threshold that moves with the day forecast** (`flag if mu ≥ t0 − b·(forecast − mean)`).
  With a 0.70 precision floor it raised the out-of-fold score by about 0.02. At the safer 0.72
  floor the gain is under 0.005, so the simpler fixed threshold (b = 0) was chosen. The code still
  supports it.
- **Flagging a fixed share of stocks each day, scaled by the day forecast.** It always flags some
  stocks on quiet days, and precision on calm days fell to about 0.50. Rejected.
- **A stress test on the days that were actually calm** (realised move rate below the median).
  It conditions on the outcome, and near the threshold it left only about 20 flagged rows, so the
  selected model changed when 27 rows changed. Replaced by the forecast-calm split.
- **The earlier earnings flag `earn_same_day`** fired only when results came out between 09:15
  and 15:30 on D. That uses the release time, which is not known in advance. Those rows moved 83%
  of the time, but results released after the close on D move only 30% that day, so the time of
  day was leaking. It now uses the date only. With the same selection procedure, the old
  flag gave an out-of-fold score of 0.775 vs 0.773 now, so the leak was small but real.
- **LightGBM (classifier and regressor on log-move), logistic regression, and blends.** In an
  earlier 10-fold comparison they scored 0.760–0.769 out-of-fold vs 0.775 for Ridge on log-move.
  Removed, along with Hurst, ADX, RSI, CUSUM and about 130 other unused columns in the feature file.
- **An average of the 10 fold models.** Replaced by one Ridge fit on all 97 dates, which is simpler
  and is the model the selection was carried out for.

## Limitations

- **Calm periods.** The chronological walk-forward on the last 57 training dates (base rate 29.7%)
  gives precision 0.58 at recall 0.11. Part of this is that it extrapolates from a busy first half
  into a calm second half with less training data, which grading does not do. But it shows
  precision depends on the regime. If the test days are calmer than the average training day, the
  0.60 bar is at risk.
- **Reproducibility.** Yahoo data and the earnings calendar are downloaded live, so re-running
  `prepare_user_historical_info.py` can differ slightly from the committed CSV. A re-run on
  2026-12-07 reproduced every model input exactly, apart from the intended earnings-flag change.
- **Blanked training inputs.** On 42 training dates with blanked inputs, `vix` comes from our own
  option-IV proxy, while at test time the official columns are always present. This is a small
  mismatch between the inputs seen in training and at test time.
