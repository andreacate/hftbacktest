Statistics
==========

Drawdown metrics
----------------

The drawdown metrics use net equity, calculated as ``equity_wo_fee - fee``.
``AverageDrawdown`` always returns absolute net-equity units. It accepts a
``book_size`` argument so it can be constructed with the same keyword
arguments as percentage metrics; that argument does not change its value. For
backward compatibility, ``MaxDrawdown`` returns a fraction of ``book_size``
when it is provided, while otherwise returning absolute net-equity units.

``MaxDrawdownPercent`` and ``AverageDrawdownPercent`` return percentage points
using ``book_size + running peak net equity`` as the denominator (for example,
``12.5`` means 12.5%). They return NaN when ``book_size`` is omitted, because
percentage drawdown is undefined for the zero-start equity common in
backtests. Samples with non-finite equity or a non-positive denominator are
ignored. ``AverageDrawdown`` and ``AverageDrawdownPercent`` include finite
zero-drawdown observations in their averages. ``MaxDrawdownDuration`` returns
the longest peak-to-recovery interval in days; an open drawdown lasts through
the final finite equity sample.

These four metrics are opt-in and do not change the default summary metrics.
Pass metric classes to ``metrics`` to use shared keyword arguments such as
``book_size``:

.. code-block:: python

    from hftbacktest.stats.stats import Record
    from hftbacktest.stats import MaxDrawdownPercent, MaxDrawdownDuration

    stats = record.stats(
        metrics=[*Record.DEFAULT_METRICS, MaxDrawdownPercent, MaxDrawdownDuration],
        book_size=100000,
    )

.. autoclass:: hftbacktest.stats.Stats()
    :members:
    :member-order: bysource

.. autoclass:: hftbacktest.stats.LinearAssetRecord
    :inherited-members:
    :member-order: bysource

.. autoclass:: hftbacktest.stats.InverseAssetRecord
    :inherited-members:
    :member-order: bysource

Metrics
-------

.. autoclass:: hftbacktest.stats.Metric

.. autoclass:: hftbacktest.stats.Ret

.. autoclass:: hftbacktest.stats.AnnualRet

.. autoclass:: hftbacktest.stats.SR

.. autoclass:: hftbacktest.stats.Sortino

.. autoclass:: hftbacktest.stats.MaxDrawdown

.. autoclass:: hftbacktest.stats.MaxDrawdownPercent

.. autoclass:: hftbacktest.stats.MaxDrawdownDuration

.. autoclass:: hftbacktest.stats.AverageDrawdown

.. autoclass:: hftbacktest.stats.AverageDrawdownPercent

.. autoclass:: hftbacktest.stats.ReturnOverMDD

.. autoclass:: hftbacktest.stats.ReturnOverTrade

.. autoclass:: hftbacktest.stats.NumberOfTrades

.. autoclass:: hftbacktest.stats.DailyNumberOfTrades

.. autoclass:: hftbacktest.stats.TradingVolume

.. autoclass:: hftbacktest.stats.DailyTradingVolume

.. autoclass:: hftbacktest.stats.TradingValue

.. autoclass:: hftbacktest.stats.DailyTradingValue

.. autoclass:: hftbacktest.stats.MaxPositionValue

.. autoclass:: hftbacktest.stats.MeanPositionValue

.. autoclass:: hftbacktest.stats.MedianPositionValue

.. autoclass:: hftbacktest.stats.MaxLeverage
