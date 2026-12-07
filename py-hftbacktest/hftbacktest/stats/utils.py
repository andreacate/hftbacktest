import warnings
from typing import List

import polars as pl
import numpy as np

SECONDS_PER_DAY = 24 * 60 * 60


def drawdown_series(df: pl.DataFrame, book_size: float | None = None):
    """Return signed absolute and percentage drawdown from net equity.

    ``book_size`` is treated as starting capital added to the recorded equity
    series. Without it, percentage drawdown is relative to the running equity
    peak and is undefined while that peak is non-positive.
    """
    equity = (df['equity_wo_fee'] - df['fee']).to_numpy().astype(float, copy=False)
    valid_equity = np.isfinite(equity)
    peak = np.maximum.accumulate(np.where(valid_equity, equity, -np.inf))
    peak[peak == -np.inf] = np.nan
    drawdown = equity - peak
    denominator = peak if book_size is None else peak + book_size
    drawdown_pct = np.full(drawdown.shape, np.nan, dtype=float)
    valid = denominator > 0
    np.divide(-drawdown * 100.0, denominator, out=drawdown_pct, where=valid)
    return drawdown, drawdown_pct


def max_drawdown_duration_days(df: pl.DataFrame) -> float:
    """Return the longest peak-to-recovery interval in days."""
    if len(df) < 2:
        return 0.0

    equity = (df['equity_wo_fee'] - df['fee']).to_numpy().astype(float, copy=False)
    timestamp = df['timestamp']
    time_values = timestamp.cast(pl.Int64).to_numpy()
    time_unit = timestamp.dtype.time_unit if isinstance(timestamp.dtype, pl.Datetime) else 'ns'
    units_per_second = {'ns': 1e9, 'us': 1e6, 'ms': 1e3, 's': 1.0}[time_unit]

    peak = equity[0]
    peak_idx = 0
    underwater = False
    max_duration = 0.0
    for i in range(1, len(equity)):
        if not np.isfinite(equity[i]):
            continue
        if equity[i] < peak:
            underwater = True
            duration = (time_values[i] - time_values[peak_idx]) / units_per_second / SECONDS_PER_DAY
            max_duration = max(max_duration, duration)
        else:
            if underwater:
                duration = (time_values[i] - time_values[peak_idx]) / units_per_second / SECONDS_PER_DAY
                max_duration = max(max_duration, duration)
            peak = equity[i]
            peak_idx = i
            underwater = False
    return max_duration


def get_num_samples_per_day(timestamp: pl.Series) -> float:
    interval = timestamp.diff()
    if (interval[1:-1] != interval[2:]).sum() > 0:
        warnings.warn('The sampling interval is not consistent. Use resample().', UserWarning)
    sampling_interval = (timestamp[1] - timestamp[0]).total_seconds()
    return SECONDS_PER_DAY / sampling_interval


def get_total_days(timestamp: pl.Series) -> float:
    return (timestamp[-1] - timestamp[0]).total_seconds() / SECONDS_PER_DAY


def monthly(df: pl.DataFrame) -> List[pl.DataFrame]:
    return df.with_columns(
        pl.col('timestamp').dt.strftime('%Y%m').alias('dt')
    ).partition_by('dt')


def daily(df: pl.DataFrame) -> List[pl.DataFrame]:
    return df.with_columns(
        pl.col('timestamp').dt.strftime('%Y%m%d').alias('dt')
    ).partition_by('dt')


def hourly(df: pl.DataFrame) -> List[pl.DataFrame]:
    return df.with_columns(
        pl.col('timestamp').dt.strftime('%Y%m%d:%H').alias('dt')
    ).partition_by('dt')


def resample(df: pl.DataFrame, frequency: str) -> pl.DataFrame:
    agg_cols = []
    for col in df.columns:
        if col == 'timestamp':
            continue
        elif col == 'trading_value_':
            agg_cols.append(pl.col(col).sum())
        elif col == 'trading_volume_':
            agg_cols.append(pl.col(col).sum())
        elif col == 'num_trades_':
            agg_cols.append(pl.col(col).sum())
        else:
            agg_cols.append(pl.col(col).last())
    return df.group_by_dynamic('timestamp', every=frequency).agg(*agg_cols)
