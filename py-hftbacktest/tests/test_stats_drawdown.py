import time

import numpy as np
import polars as pl
import pytest

from hftbacktest.stats import (
    AverageDrawdown,
    AverageDrawdownPercent,
    LinearAssetRecord,
    MaxDrawdown,
    MaxDrawdownDuration,
    MaxDrawdownPercent,
    ReturnOverMDD,
)
from hftbacktest.stats.stats import Record, compute_metrics
from hftbacktest.stats.utils import max_drawdown_duration_days


UNITS_PER_DAY = {
    'ns': 86_400_000_000_000,
    'us': 86_400_000_000,
    'ms': 86_400_000,
}


def make_df(equity, time_unit='ns', timestamps=None):
    equity = np.asarray(equity, dtype=float)
    if timestamps is None:
        timestamps = np.arange(len(equity), dtype=np.int64) * UNITS_PER_DAY[time_unit]
    timestamp = pl.Series('timestamp', np.asarray(timestamps, dtype=np.int64)).cast(
        pl.Datetime(time_unit)
    )
    return pl.DataFrame({
        'timestamp': timestamp,
        'equity_wo_fee': equity,
        'fee': np.zeros(len(equity), dtype=float),
        'position': np.zeros(len(equity), dtype=float),
        'price': np.ones(len(equity), dtype=float),
    })


def metric_value(metric, df, **kwargs):
    return metric(**kwargs).compute(df, {})[metric.__name__]


def reference_duration_days(equity, timestamps, unit):
    """Simple loop matching the duration definition, including NaN skipping."""
    scale = UNITS_PER_DAY[unit]
    peak = None
    peak_idx = None
    underwater = False
    longest = 0.0
    for idx, value in enumerate(equity):
        if not np.isfinite(value):
            continue
        if peak is None:
            peak = value
            peak_idx = idx
        elif value < peak:
            underwater = True
            longest = max(longest, (timestamps[idx] - timestamps[peak_idx]) / scale)
        else:
            if underwater:
                longest = max(longest, (timestamps[idx] - timestamps[peak_idx]) / scale)
            peak = value
            peak_idx = idx
            underwater = False
    return float(longest)


def test_max_drawdown_retains_original_values_with_and_without_book_size():
    df = make_df([0, 20, 10, 20, 25])
    original_drawdown = np.array([0, 0, -10, 0, 0], dtype=float)

    assert metric_value(MaxDrawdown, df) == abs(original_drawdown.min())
    assert metric_value(MaxDrawdown, df, book_size=100) == abs(original_drawdown.min()) / 100
    assert metric_value(ReturnOverMDD, df) == pytest.approx(25 / abs(original_drawdown.min()))


def test_percent_metrics_require_book_size_and_use_total_equity_peak():
    df = make_df([0, 10, 5])

    assert np.isnan(metric_value(MaxDrawdownPercent, df))
    assert np.isnan(metric_value(AverageDrawdownPercent, df))
    assert metric_value(MaxDrawdownPercent, df, book_size=100) == pytest.approx(5 / 110 * 100)
    assert metric_value(AverageDrawdownPercent, df, book_size=100) == pytest.approx((5 / 110 * 100) / 3)


def test_percent_metrics_handle_non_positive_denominators_and_negative_equity():
    non_positive_total_equity = make_df([-10, -20])
    assert np.isnan(metric_value(MaxDrawdownPercent, non_positive_total_equity, book_size=5))
    assert np.isnan(metric_value(AverageDrawdownPercent, non_positive_total_equity, book_size=5))

    all_negative = make_df([-10, -20, -15])
    assert np.isnan(metric_value(MaxDrawdownPercent, all_negative))
    assert metric_value(MaxDrawdownPercent, all_negative, book_size=100) == pytest.approx(10 / 90 * 100)


def test_average_drawdown_includes_zero_drawdown_periods():
    df = make_df([0, 10, 8, 10])

    assert metric_value(AverageDrawdown, df) == pytest.approx(2 / 4)
    assert metric_value(AverageDrawdown, df, book_size=100) == pytest.approx(2 / 4)
    assert metric_value(AverageDrawdownPercent, df, book_size=100) == pytest.approx((2 / 110 * 100) / 4)


@pytest.mark.parametrize(
    ('equity', 'expected_days'),
    [
        ([10, 7, 9, 10], 3.0),
        ([10, 7, 8], 2.0),
        ([10, 10, 10], 0.0),
        ([10], 0.0),
    ],
)
def test_max_drawdown_duration_basic_cases(equity, expected_days):
    df = make_df(equity)
    assert metric_value(MaxDrawdownDuration, df) == pytest.approx(expected_days)


@pytest.mark.parametrize('time_unit', ['ns', 'us', 'ms'])
def test_max_drawdown_duration_respects_datetime_units(time_unit):
    df = make_df([10, 7, 9, 10], time_unit=time_unit)
    assert df['timestamp'].dtype == pl.Datetime(time_unit)
    assert metric_value(MaxDrawdownDuration, df) == pytest.approx(3.0)


def test_max_drawdown_duration_ignores_leading_and_middle_nans():
    equity = np.array([np.nan, 10, 7, np.nan, 8], dtype=float)
    df = make_df(equity)
    assert metric_value(MaxDrawdownDuration, df) == pytest.approx(3.0)
    assert max_drawdown_duration_days(make_df([np.nan, np.nan])) == 0.0


def test_max_drawdown_duration_matches_reference_loop_on_random_data():
    rng = np.random.default_rng(128)
    equity = np.cumsum(rng.normal(size=10_000))
    steps = rng.integers(1, 100_000, size=len(equity), dtype=np.int64)
    timestamps = np.cumsum(steps)
    df = make_df(equity, timestamps=timestamps)

    actual = metric_value(MaxDrawdownDuration, df)
    expected = reference_duration_days(equity, timestamps, 'ns')
    assert actual == pytest.approx(expected)


def test_compute_metrics_filters_extra_kwargs_for_metric_classes():
    df = make_df([0, 10, 5])
    results = compute_metrics(
        df,
        [MaxDrawdownPercent, MaxDrawdownDuration, AverageDrawdown, AverageDrawdownPercent],
        {'book_size': 100, 'unused_option': 'ignored'},
    )

    assert results['MaxDrawdownPercent'] == pytest.approx(5 / 110 * 100)
    assert results['AverageDrawdown'] == pytest.approx(5 / 3)
    assert results['AverageDrawdownPercent'] == pytest.approx((5 / 110 * 100) / 3)
    assert isinstance(results['MaxDrawdownDuration'], float)


def test_default_metrics_and_summary_keys_match_upstream():
    expected_default_metrics = (
        'SR',
        'Sortino',
        'Ret',
        'MaxDrawdown',
        'DailyNumberOfTrades',
        'DailyTradingValue',
        'ReturnOverMDD',
        'ReturnOverTrade',
        'MaxPositionValue',
    )
    expected_summary_keys = (
        'SR',
        'Sortino',
        'Return',
        'MaxDrawdown',
        'DailyNumberOfTrades',
        'DailyTradingValue',
        'ReturnOverMDD',
        'ReturnOverTrade',
        'MaxPositionValue',
    )
    assert tuple(metric.__name__ for metric in Record.DEFAULT_METRICS) == expected_default_metrics

    df = make_df([0, 2, 1, 3]).with_columns(
        pl.Series('position', [0.0, 1.0, 1.0, 2.0])
    )
    stats = LinearAssetRecord(df).resample(None).stats()
    assert stats.summary().columns == ['start', 'end', *expected_summary_keys]


def test_plot_backends_handle_percent_and_absolute_drawdown():
    without_book_size = LinearAssetRecord(make_df([0, 10, 5])).resample(None).stats(
        metrics=[MaxDrawdownPercent]
    )
    fig = without_book_size.plot(backend='matplotlib')
    assert any(ax.get_ylabel() == 'Drawdown (absolute units)' for ax in fig.axes)
    without_book_size.plot(backend='holoviews')

    with_book_size = LinearAssetRecord(make_df([0, 10, 5])).resample(None).stats(
        metrics=[MaxDrawdownPercent], book_size=100
    )
    percent_fig = with_book_size.plot(backend='matplotlib')
    assert any(ax.get_ylabel() == 'Drawdown (%)' for ax in percent_fig.axes)
    with_book_size.plot(backend='holoviews')


def test_duration_vectorization_performance():
    size = 1_000_000
    equity = np.cumsum(np.resize(np.array([1.0, -1.0]), size))
    timestamps = np.arange(size, dtype=np.int64) * 1_000_000_000
    df = make_df(equity, timestamps=timestamps)

    start = time.perf_counter()
    result = max_drawdown_duration_days(df)
    elapsed = time.perf_counter() - start

    assert isinstance(result, float)
    assert elapsed < 1.0
