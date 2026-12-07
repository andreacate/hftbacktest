import warnings
from typing import List

import numpy as np
import polars as pl

SECONDS_PER_DAY = 24 * 60 * 60


def net_equity_series(df: pl.DataFrame) -> np.ndarray:
    """Return net equity (equity before fees minus fees) as a float array."""
    return (df['equity_wo_fee'] - df['fee']).to_numpy().astype(float, copy=False)


def drawdown_series(df: pl.DataFrame, book_size: float | None = None):
    """Return signed absolute drawdown and positive percentage drawdown.

    Percentage values use ``book_size + running peak equity`` as the
    denominator and are expressed in percentage points. A percentage is not
    defined without ``book_size`` for zero-start backtests, so that series is
    all NaN in that case. Samples with non-finite equity or a non-positive
    denominator also have NaN percentage drawdown.
    """
    equity = net_equity_series(df)
    finite = np.isfinite(equity)
    peak = np.maximum.accumulate(np.where(finite, equity, -np.inf))

    drawdown = np.full(equity.shape, np.nan, dtype=float)
    has_peak = finite & np.isfinite(peak)
    np.subtract(equity, peak, out=drawdown, where=has_peak)

    drawdown_pct = np.full(equity.shape, np.nan, dtype=float)
    if book_size is not None:
        # A zero-start equity peak is not a meaningful percentage denominator.
        denominator = peak + book_size
        valid = has_peak & np.isfinite(denominator) & (denominator > 0)
        np.divide(-drawdown * 100.0, denominator, out=drawdown_pct, where=valid)
    return drawdown, drawdown_pct


def max_drawdown_duration_days(df: pl.DataFrame) -> float:
    """Return the longest peak-to-recovery duration in days as a Python float.

    Non-finite equity samples are ignored. An unrecovered drawdown runs through
    the last finite equity sample.
    """
    if len(df) < 2:
        return float(0.0)

    equity = net_equity_series(df)
    finite = np.isfinite(equity)
    if not finite.any():
        return float(0.0)

    timestamp = df['timestamp']
    time_values = timestamp.cast(pl.Int64).to_numpy()
    time_unit = timestamp.dtype.time_unit if isinstance(timestamp.dtype, pl.Datetime) else 'ns'
    units_per_second = {'ns': 1e9, 'us': 1e6, 'ms': 1e3, 's': 1.0}[time_unit]

    indices = np.arange(len(equity))
    peak = np.maximum.accumulate(np.where(finite, equity, -np.inf))
    is_peak = finite & (equity >= peak)
    last_peak_idx = np.maximum.accumulate(np.where(is_peak, indices, -1))
    underwater = finite & (equity < peak)

    # Count open drawdowns through each finite sample. At recovery, use the
    # previous peak index so the recovery timestamp closes the full interval.
    duration = np.zeros(len(equity), dtype=float)
    valid_duration = underwater & (last_peak_idx >= 0)
    duration[valid_duration] = (
        time_values[valid_duration] - time_values[last_peak_idx[valid_duration]]
    ) / units_per_second / SECONDS_PER_DAY

    previous_finite_idx = np.maximum.accumulate(np.where(finite, indices, -1))
    previous_finite_idx = np.roll(previous_finite_idx, 1)
    previous_finite_idx[0] = -1
    has_previous = finite & (previous_finite_idx >= 0)
    safe_previous_idx = np.maximum(previous_finite_idx, 0)
    recovered = has_previous & (equity >= peak[safe_previous_idx])
    # Only the previous finite sample being underwater makes this a recovery;
    # NaN gaps do not interrupt an open drawdown.
    recovered_indices = np.flatnonzero(recovered)
    if len(recovered_indices):
        prior_indices = previous_finite_idx[recovered_indices]
        prior_underwater = equity[prior_indices] < peak[prior_indices]
        recovered_indices = recovered_indices[prior_underwater]
        prior_indices = prior_indices[prior_underwater]
        recovery_peak_idx = last_peak_idx[prior_indices]
        duration[recovered_indices] = (
            time_values[recovered_indices] - time_values[recovery_peak_idx]
        ) / units_per_second / SECONDS_PER_DAY

    return float(np.max(duration))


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
