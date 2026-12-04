#!/usr/bin/env python
# -*- coding: utf-8; py-indent-offset:4 -*-
###############################################################################
#
# Copyright (C) 2015-2023 Daniel Rodriguez
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
#
###############################################################################
'''Exponential smoothing on data that starts late (leading NaN).

A feed listed after the start of the panel carries NaN until its first real
bar. Seeded on them, ExponentialSmoothing (EMA, SMMA and what is built on
them: RSI, MACD, ATR ...) stayed NaN for the whole run. It now waits for the
first value: NaN before, then the smoothing of the series that starts there.
'''
from __future__ import (absolute_import, division, print_function,
                        unicode_literals)

import math

import testcommon  # noqa: F401  (puts the module root on sys.path)

import numpy as np
import pandas as pd

import backtrader as bt
import backtrader.indicators as btind

N = 90
LEAD = 23


def _frame(lead=0, seed=5):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range('2021-01-04', periods=N)
    close = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, N)))
    openp = close * (1 + rng.normal(0, 0.005, N))
    frame = pd.DataFrame({
        'open': openp,
        'high': np.maximum(openp, close) * 1.004,
        'low': np.minimum(openp, close) * 0.996,
        'close': close,
        'volume': 1e5}, index=index)
    if lead:
        frame.iloc[:lead] = np.nan
    return frame


BUILT = {
    'ema': lambda d: btind.EMA(d.close, period=9),
    'smma': lambda d: btind.SMMA(d.close, period=6),
    'expsmoothing': lambda d: btind.ExponentialSmoothing(
        d.close, period=9, alpha=0.3),
    'rsi': lambda d: btind.RSI(d.close, period=6),
    'rsi_safe': lambda d: btind.RSI_Safe(d.close, period=6),
    'macd': lambda d: btind.MACD(d.close, period_me1=5, period_me2=11,
                                 period_signal=4),
    'kama': lambda d: btind.KAMA(d.close, period=8, fast=2, slow=20),
    'ema_of_sma': lambda d: btind.EMA(btind.SMA(d.close, period=5), period=7),
    'atr': lambda d: btind.ATR(d, period=6),
}
# the ATR's true range on a feed's first value has no previous close: it is
# high - low there, so its seed starts one bar before the cut series' one
CUT_EQUAL = [k for k in BUILT if k != 'atr']


class Holder(bt.Strategy):
    def __init__(self):
        self.inds = dict((k, make(self.data)) for k, make in BUILT.items())


def _lines(frame, runonce=True):
    cerebro = bt.Cerebro(stdstats=False, runonce=runonce)
    cerebro.adddata(bt.feeds.PandasData(dataname=frame))
    cerebro.addstrategy(Holder)
    strat = cerebro.run()[0]
    n = len(frame)
    return dict(
        (k, [np.array(list(line.array)[:n], dtype=float) for line in ind.lines])
        for k, ind in strat.inds.items())


def _same(a, b):
    return np.array_equal(a, b, equal_nan=True)


def test_late_series_reads_like_the_series_cut_at_its_first_value():
    for runonce in (True, False):
        late = _lines(_frame(LEAD), runonce)
        cut = _lines(_frame(LEAD).iloc[LEAD:], runonce)
        for name, lines in late.items():
            for k, line in enumerate(lines):
                assert np.isnan(line[:LEAD]).all(), (name, runonce)
                assert np.isfinite(line[-30:]).all(), (name, k, runonce)
                if name in CUT_EQUAL:
                    assert _same(line[LEAD:], cut[name][k]), (name, k, runonce)


def test_ema_seed_and_first_values():
    lines = _lines(_frame(LEAD))
    x = _frame(LEAD)['close'].to_numpy()
    ema = lines['ema'][0]
    assert np.isnan(ema[:LEAD + 8]).all()
    assert ema[LEAD + 8] == math.fsum(x[LEAD:LEAD + 9]) / 9
    a = 2.0 / 10.0
    assert ema[LEAD + 9] == ema[LEAD + 8] * (1.0 - a) + x[LEAD + 9] * a

    def first(arr):
        return int(np.argmax(np.isfinite(arr)))

    assert first(lines['rsi'][0]) == LEAD + 6
    assert first(lines['atr'][0]) == LEAD + 5
    assert [first(v) for v in lines['macd']] == [LEAD + 10, LEAD + 13]


def test_once_and_next_agree():
    for lead in (0, LEAD):
        once = _lines(_frame(lead), True)
        step = _lines(_frame(lead), False)
        for name in once:
            for k in range(len(once[name])):
                assert _same(once[name][k], step[name][k]), (name, k, lead)


def test_causal_bar_by_bar():
    frame = _frame(LEAD)
    whole = _lines(frame)
    for t in range(LEAD, N, 9):
        prefix = _lines(frame.iloc[:t + 1])
        for name, lines in whole.items():
            for k, line in enumerate(lines):
                a, b = line[t], prefix[name][k][t]
                assert a == b or (np.isnan(a) and np.isnan(b)), (name, k, t)


def test_no_leading_nan_is_unchanged():
    '''The recursion as written before the change, bit for bit.'''
    x = _frame()['close'].to_numpy()
    ema = _lines(_frame())['ema'][0]
    ref = np.full(N, np.nan)
    ref[8] = math.fsum(x[:9]) / 9
    for i in range(9, N):
        ref[i] = ref[i - 1] * (1.0 - 0.2) + x[i] * 0.2
    assert _same(ema, ref)


def test_hole_after_the_first_value_is_carried():
    frame = _frame()
    frame.iloc[40] = frame.iloc[39]
    frame.iloc[40, frame.columns.get_loc('close')] = np.nan
    for runonce in (True, False):
        ema = _lines(frame, runonce)['ema'][0]
        assert np.isfinite(ema[8:40]).all()
        assert np.isnan(ema[40:]).all()


def test_run(main=False):
    test_late_series_reads_like_the_series_cut_at_its_first_value()
    test_ema_seed_and_first_values()
    test_once_and_next_agree()
    test_causal_bar_by_bar()
    test_no_leading_nan_is_unchanged()
    test_hole_after_the_first_value_is_carried()


if __name__ == '__main__':
    test_run(main=True)
