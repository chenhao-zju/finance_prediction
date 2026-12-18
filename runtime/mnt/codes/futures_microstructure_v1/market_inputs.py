"""Causal opening-gap and transaction-price inputs from the existing raw bars."""
import numpy as np
import pandas as pd


def build(frame, session_keys):
    t = pd.to_datetime(frame.Time).dt.floor('min')
    if not len(t):
        return np.empty(0, np.int64), np.empty((0, 9), np.float32)
    block, _ = session_keys(t)
    block_change = np.r_[True, block[1:] != block[:-1]]
    first = np.maximum.accumulate(np.where(block_change, np.arange(len(t)), 0))
    price = frame[['Open', 'High', 'Low', 'Close']].where(lambda v: v.gt(0))
    log = np.log(price)
    c, o = log.Close.to_numpy(), log.Open.to_numpy()
    prior_close = np.full(len(t), np.nan)
    has_prior = first > 0
    prior_close[has_prior] = c[first[has_prior] - 1]
    opening_gap = o[first] - prior_close
    session_move = c - o[first]
    last_gap_minutes = t.diff().dt.total_seconds().to_numpy()[first] / 60
    gap = np.column_stack([opening_gap, session_move, opening_gap + session_move,
                           np.log1p(last_gap_minutes)])
    # Turnover per unit equals VWAP times the contract multiplier (and
    # a feed-specific volume convention). The adjusted OHLC has another
    # scale. Midrange yields a proxy for their ratio up to one bar range.
    mid = (log.High + log.Low) / 2
    log_unit_value = np.log(frame.Amount.where(frame.Amount.gt(0))) - np.log(
        frame.Volume.where(frame.Volume.gt(0)))
    raw_basis = log_unit_value - mid
    reference = raw_basis.shift(1).rolling(120, min_periods=30).median()
    range_ = log.High - log.Low
    # A large discrepancy usually means a changed conversion ratio or
    # an invalid amount. Mark it missing; never clip it to a price bound.
    deviation = (raw_basis - reference).where(
        (range_ >= 0) & ((raw_basis - reference).abs() <= 0.005 + 2 * range_))
    vwap_proxy = mid + deviation
    position = ((log.Close - vwap_proxy) / range_.where(range_.gt(0))).clip(-3, 3)
    flow = np.column_stack([deviation, log.Close - vwap_proxy, position,
                           (log_unit_value - log_unit_value.shift(1)).where(~block_change),
                           deviation.notna()])
    x = np.column_stack([gap, flow]).astype(np.float32)
    x[~np.isfinite(x)] = np.nan
    return t.astype('int64').to_numpy() // 60_000_000_000, x
