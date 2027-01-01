"""Tests for the Pythonic time-vector model against R-generated fixtures."""

from __future__ import annotations

import datetime as dt
import json
import warnings
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pytest

import mixtime as mt


FIXTURE_PATH = Path(__file__).resolve().parents[2] / "fixtures" / "time_model.json"
FIXTURES = json.loads(FIXTURE_PATH.read_text())


def _listify(value):
    if isinstance(value, list):
        return value
    return [value]


def _expected_values(case):
    return _listify(case["values"])


def _assert_values(actual, expected):
    actual = np.asarray(actual)
    expected = np.asarray(expected, dtype=object)
    assert actual.shape == expected.shape
    for got, want in zip(actual, expected):
        if want is None:
            assert np.isnan(got)
        else:
            assert np.isclose(float(got), float(want), rtol=0, atol=1e-12)


def _assert_formatted(actual, expected):
    assert list(actual) == _listify(expected)


def _assert_metadata(actual, case):
    assert actual.chronon.name == case["chronon"]
    assert float(actual.chronon.n) == float(case["n"])
    if case.get("cycle") not in (None, "isoyear"):
        assert actual.cycle is not None
        assert actual.cycle.name == case["cycle"]
    if case["chronon"] != "week":
        assert actual.calendar.name == "gregorian"
    assert actual.discrete == case["discrete"]


CONSTRUCTOR_INPUTS = {
    "year_strings": (mt.year, ["2024", "2025"], True),
    "yearquarter_strings": (mt.yearquarter, ["2024-Q1", "2024-Q2", "2023-Q4"], True),
    "yearmonth_strings": (mt.yearmonth, ["2024-01", "2024-02", "2024-03"], True),
    "yearweek_strings": (mt.yearweek, ["2024-W01", "2024-W03", "2024-W09"], True),
    "date_strings": (mt.date, ["2024-01-15", "2024-02-29", "1970-01-01"], True),
    "datetime_strings": (
        mt.datetime,
        ["2024-01-15 12:34:56", "2024-01-15 00:00:00"],
        True,
    ),
    "yearmonth_numeric_double": (mt.yearmonth, 648.0, None),
    "yearmonth_numeric_integer": (mt.yearmonth, 648, None),
    "year_numeric": (mt.year, 2024.0, None),
    "yearmonth_continuous": (mt.yearmonth, dt.date(2024, 1, 15), False),
    "yearquarter_continuous": (mt.yearquarter, dt.date(2024, 2, 15), False),
    "year_continuous": (mt.year, dt.date(2024, 7, 1), False),
    "date_continuous": (mt.date, dt.datetime(2024, 1, 15, 12), False),
    "datetime_continuous": (
        mt.datetime,
        dt.datetime(2024, 1, 15, 12, 0, 0, 250000),
        False,
    ),
}


ZONED_CONSTRUCTOR_INPUTS = {
    "date_zoned_strings": lambda: mt.date(
        ["2024-01-15", "2024-03-10"], tz="America/New_York"
    ),
    "yearmonth_zoned_strings": lambda: mt.yearmonth(
        ["2024-01", "2024-03"], tz="America/New_York"
    ),
    "year_zoned_strings": lambda: mt.year(
        ["2024", "2025"], tz="America/New_York"
    ),
    "datetime_zoned_strings": lambda: mt.datetime(
        ["2024-03-10 01:30:00", "2024-03-10 03:30:00"],
        tz="America/New_York",
    ),
    "datetime_zoned_gap": lambda: mt.datetime(
        "2024-03-10 02:30:00", tz="America/New_York"
    ),
    "datetime_zoned_ambiguous": lambda: mt.datetime(
        "2024-11-03 01:30:00", tz="America/New_York"
    ),
    "date_zoned_continuous": lambda: mt.date(
        dt.datetime(
            2024, 1, 15, 12, tzinfo=ZoneInfo("America/New_York")
        ),
        discrete=False,
    ),
    "datetime_zoned_from_posixct": lambda: mt.datetime(
        dt.datetime(
            2024, 3, 10, 1, 30, tzinfo=ZoneInfo("America/New_York")
        )
    ),
}


@pytest.mark.parametrize("case", FIXTURES["constructors"], ids=lambda c: c["name"])
def test_constructors(case):
    if case["name"] in ZONED_CONSTRUCTOR_INPUTS:
        if case["name"] == "datetime_zoned_gap":
            with pytest.warns(UserWarning, match="does not exist in time zone"):
                actual = ZONED_CONSTRUCTOR_INPUTS[case["name"]]()
        else:
            actual = ZONED_CONSTRUCTOR_INPUTS[case["name"]]()
    else:
        constructor, data, discrete = CONSTRUCTOR_INPUTS[case["name"]]
        actual = constructor(data, discrete=discrete)
    _assert_values(actual.values, _expected_values(case))
    _assert_formatted(actual.format(), case["formatted"])
    _assert_metadata(actual, case)


PARSING_INPUTS = {
    "yearmonth_2024_jan": (mt.yearmonth, "2024 Jan"),
    "yearmonth_jan_2024": (mt.yearmonth, "Jan 2024"),
    "yearmonth_slash": (mt.yearmonth, "2024/1"),
    "yearmonth_dash": (mt.yearmonth, "2024-1"),
    "yearquarter_2024_q1": (mt.yearquarter, "2024 Q1"),
    "yearquarter_compact": (mt.yearquarter, "2024Q1"),
    "yearquarter_q1_2024": (mt.yearquarter, "Q1 2024"),
    "yearquarter_slash": (mt.yearquarter, "2024/1"),
    "yearquarter_month": (mt.yearquarter, "2024-01"),
    "date_day_month_name": (mt.date, "15 Jan 2024"),
    "date_month_name_day": (mt.date, "Jan 15, 2024"),
    "date_slash": (mt.date, "2024/01/15"),
    "date_short_digits": (mt.date, "2024-1-5"),
    "datetime_iso_t": (mt.datetime, "2024-01-15T12:34:56"),
}


@pytest.mark.parametrize("case", FIXTURES["parsing"], ids=lambda c: c["name"])
def test_parsing(case):
    constructor, data = PARSING_INPUTS[case["name"]]
    actual = constructor(data)
    _assert_values(actual.values, _expected_values(case))
    _assert_formatted(actual.format(), case["formatted"])
    _assert_metadata(actual, case)


CYCLICAL_INPUTS = {
    "month_of_year": (
        mt.month_of_year,
        ["2024-01-15", "2024-02-29", "2024-12-31"],
        True,
    ),
    "day_of_year": (
        mt.day_of_year,
        ["2024-01-15", "2024-02-29", "2024-12-31"],
        True,
    ),
    "day_of_month": (
        mt.day_of_month,
        ["2024-01-15", "2024-02-29", "2024-12-31"],
        True,
    ),
    "day_of_week": (
        mt.day_of_week,
        ["2024-01-15", "2024-02-29", "2024-12-31"],
        True,
    ),
    "week_of_year": (
        mt.week_of_year,
        ["2024-01-15", "2024-02-29", "2024-12-31"],
        True,
    ),
    "time_of_day": (
        mt.time_of_day,
        ["2024-01-15 12:34:56", "2024-01-15 00:00:00"],
        True,
    ),
    "month_of_year_continuous": (mt.month_of_year, dt.date(2024, 1, 15), False),
    "day_of_year_continuous": (mt.day_of_year, dt.date(2024, 1, 15), False),
    "day_of_month_continuous": (mt.day_of_month, dt.date(2024, 1, 15), False),
    "day_of_week_continuous": (mt.day_of_week, dt.date(2024, 1, 15), False),
    "day_of_week_continuous_datetime": (
        mt.day_of_week,
        dt.datetime(2024, 1, 15, 12),
        False,
    ),
    "week_of_year_continuous": (mt.week_of_year, dt.date(2024, 1, 15), False),
    "time_of_day_continuous": (
        mt.time_of_day,
        dt.datetime(2024, 1, 15, 12, 34, 56, 250000),
        False,
    ),
}


@pytest.mark.parametrize("case", FIXTURES["cyclical"], ids=lambda c: c["name"])
def test_cyclical(case):
    constructor, data, discrete = CYCLICAL_INPUTS[case["name"]]
    actual = constructor(data, discrete=discrete)
    _assert_values(actual.as_numeric(), _expected_values(case))
    _assert_formatted(actual.format(), case["formatted"])
    assert actual.kind == "cyclical"
    _assert_metadata(actual, case)


CYCLICAL_FREE_INPUTS = {
    "month_positions": lambda: mt.month_of_year([1, 3, 12]),
    "month_invalid": lambda: mt.month_of_year([0, 13, 3, None]),
    "day_of_month_invalid": lambda: mt.day_of_month([1, 31, 32]),
    "time_of_day_positions": lambda: mt.time_of_day([0, 3600, 86399]),
    "week_of_year_positions": lambda: mt.week_of_year([1, 3, 53, 54]),
    "month_continuous": lambda: mt.month_of_year(3.4, discrete=False),
    "month_shift_wrap": lambda: mt.month_of_year([11, 12, 1]) + 1,
    "month_sub_wrap": lambda: mt.month_of_year([1, 2]) - 1,
    "month_shift_duration": lambda: mt.month_of_year([11, 12, 1])
    + mt.months(2),
    "month_seq_descending": lambda: mt.seq(
        mt.month_of_year(11), mt.month_of_year(2), by=-1
    ),
    "month_seq_ascending": lambda: mt.seq(
        mt.month_of_year(1), mt.month_of_year(12), by=1
    ),
    "day_of_week_seq_length": lambda: mt.seq(
        mt.day_of_week(6), mt.day_of_week(3), length_out=4
    ),
    "month_difference": lambda: mt.month_of_year([3, 1])
    - mt.month_of_year(1),
    "day_difference": lambda: mt.day_of_month([31, 1])
    - mt.day_of_month(1),
}


@pytest.mark.parametrize(
    "case", FIXTURES["cyclical_free"], ids=lambda c: c["name"]
)
def test_cyclical_free(case):
    actual = CYCLICAL_FREE_INPUTS[case["name"]]()
    assert actual.kind == case["kind"]
    _assert_values(actual.as_numeric(), _expected_values(case))
    _assert_formatted(actual.format(), case["formatted"])
    _assert_metadata(actual, case)


CYCLICAL_FREE_COMPARISON_INPUTS = {
    "free_eq": lambda: (
        mt.month_of_year([11, 12, 1]) == mt.month_of_year([2, 3, 4])
    ),
    "free_ne": lambda: (
        mt.month_of_year([11, 12, 1]) != mt.month_of_year([2, 3, 4])
    ),
    "free_lt": lambda: (
        mt.month_of_year([11, 12, 1]) < mt.month_of_year([2, 3, 4])
    ),
    "free_le": lambda: (
        mt.month_of_year([11, 12, 1]) <= mt.month_of_year([2, 3, 4])
    ),
    "free_gt": lambda: (
        mt.month_of_year([11, 12, 1]) > mt.month_of_year([2, 3, 4])
    ),
    "free_ge": lambda: (
        mt.month_of_year([11, 12, 1]) >= mt.month_of_year([2, 3, 4])
    ),
    "free_vs_located_eq": lambda: (
        mt.month_of_year(3) == mt.month_of_year(dt.date(2024, 3, 15))
    ),
    "free_vs_located_lt": lambda: (
        mt.month_of_year(4) < mt.month_of_year(dt.date(2024, 3, 15))
    ),
}


@pytest.mark.parametrize(
    "case", FIXTURES["cyclical_free_comparisons"], ids=lambda c: c["name"]
)
def test_cyclical_free_comparisons(case):
    actual = np.asarray(CYCLICAL_FREE_COMPARISON_INPUTS[case["name"]]())
    assert actual.tolist() == _listify(case["result"])


CYCLICAL_FREE_ORDERING_INPUTS = {
    "months": lambda: mt.month_of_year([11, 12, 1]),
    "days_of_week": lambda: mt.day_of_week([6, 1, 3]),
}


@pytest.mark.parametrize(
    "case", FIXTURES["cyclical_free_ordering"], ids=lambda c: c["name"]
)
def test_cyclical_free_ordering(case):
    x = CYCLICAL_FREE_ORDERING_INPUTS[case["name"]]()
    _assert_formatted(x.format(), case["formatted"])
    assert x.argsort().tolist() == [
        int(v) - 1 for v in _listify(case["order"])
    ]
    _assert_formatted(x.sort().format(), case["sorted"])
    _assert_formatted(x.sort(decreasing=True).format(), case["decreasing"])
    assert x.min().format() == case["min"]
    assert x.max().format() == case["max"]


def _invalid_strategy_input(base, strategy):
    if base == "date":
        x, by = mt.date("2021-01-31"), mt.months(1)
    elif base == "date_continuous":
        x = mt.date(
            dt.datetime(2021, 1, 31, 12), discrete=False
        )
        by = mt.months(1)
    elif base == "datetime":
        x, by = mt.datetime("2021-01-31 08:00:00"), mt.months(1)
    elif base == "datetime_gap":
        x = mt.datetime("2024-03-09 02:30:00", tz="America/New_York")
        by = mt.days(1)
    elif base == "hour_gap":
        x = mt.linear_time(
            mt.datetime("2024-03-09 02:00:00", tz="America/New_York"),
            mt.cal_gregorian.hour(1, tz="America/New_York"),
        )
        by = mt.days(1)
    else:
        raise AssertionError(base)
    return mt.time_shift(x, by, on_invalid=strategy)


@pytest.mark.parametrize(
    "case", FIXTURES["invalid_strategies"], ids=lambda c: c["name"]
)
def test_invalid_strategies(case):
    prefix, strategy = case["name"].rsplit("_", 1)
    if strategy == "reject":
        with pytest.warns(UserWarning, match="replaced with `NA`"):
            actual = _invalid_strategy_input(prefix, strategy)
    else:
        actual = _invalid_strategy_input(prefix, strategy)
    _assert_values(actual.values, _expected_values(case))
    _assert_formatted(actual.format(), case["formatted"])
    _assert_metadata(actual, case)


def test_cyclical_free_api_and_errors():
    x = mt.month_of_year([11, 12, 1])
    y = mt.month_of_year([2, 3, 4])
    assert (x + mt.months(2)).format() == ["Jan", "Feb", "Mar"]
    assert (x - y).format() == ["9 months", "9 months", "-3 months"]
    assert mt.month_of_year(3).format(
        "{cyc(month,year,label=TRUE,abbreviate=TRUE)}"
    ) == ["Mar"]
    assert mt.month_of_year(3.4, discrete=False).format(
        "{frac(.time)}"
    ) == ["40.0%"]
    assert mt.time_of_day(3723).format(
        "{cyc(hour,day)}:{cyc(minute,hour)}:{cyc(second,minute)}"
    ) == ["01:02:03"]
    assert (
        mt.time_compose(
            mt.yearmonth("2024-02"), mt.day_of_month(28)
        ).format()
        == ["2024-02-28"]
    )
    with pytest.raises(ValueError, match="varies"):
        mt.day_of_month(28) + 1
    with pytest.raises(ValueError, match="temporally indeterminate"):
        mt.month_of_year(1) + mt.days(1)
    with pytest.raises(ValueError, match="temporally indeterminate"):
        mt.month_of_year(1) + mt.years(1)
    with pytest.raises(ValueError, match="differing cycles"):
        mt.month_of_year(3) - mt.cyclical_time(
            3, mt.cal_gregorian.month(1), mt.cal_gregorian.quarter(1)
        )
    with pytest.raises(TypeError, match="free cyclical"):
        mt.day_of_month(1) - mt.date("2024-01-01")
    with pytest.raises(TypeError, match="free cyclical"):
        mt.date("2024-01-01") - mt.day_of_month(1)
    with pytest.raises(TypeError):
        -mt.month_of_year(3)
    with pytest.raises(TypeError):
        mt.month_of_year(3) * 2
    with pytest.raises(ValueError, match="on_invalid"):
        mt.time_shift(
            mt.date("2021-01-31"), mt.months(1), on_invalid="bogus"
        )
    with pytest.raises(ValueError, match="did not exist"):
        mt.time_shift(
            mt.date("2021-01-31"), mt.months(1), on_invalid="error"
        )
    gap = mt.datetime("2025-10-05 03:30:00", tz="Australia/Melbourne")
    day_part = mt.time_components(
        mt.date("2025-10-05", tz="Australia/Melbourne"),
        d=mt.lin("day"),
    )["d"]
    cal = mt.cal_gregorian
    mel = "Australia/Melbourne"
    hu = mt.Unit("hour", 1, cal, mel)
    du = mt.Unit("day", 1, cal, mel)
    mu = mt.Unit("minute", 1, cal, mel)
    with pytest.warns(UserWarning, match="did not exist"):
        composed = mt.time_compose(
            day_part,
            mt.cyc(hu, du, 3),
            mt.cyc(mu, hu, 31),
            on_invalid="reject",
        )
    assert composed.format() == ["NA"]


def _duration_months_3(data, **kwargs):
    return mt.duration(data, mt.cal_gregorian.month(3), **kwargs)


DURATION_INPUTS = {
    "years": (mt.years, [1, 2, 0.5]),
    "quarters": (mt.quarters, [1, 2, 0.5]),
    "months": (mt.months, [1, 2, 0.5]),
    "weeks": (mt.weeks, [1, 2, 0.5]),
    "days": (mt.days, [1, 2, 0.5]),
    "hours": (mt.hours, [1, 2, 0.5]),
    "minutes": (mt.minutes, [1, 2, 0.5]),
    "seconds": (mt.seconds, [1, 2, 0.5]),
    "milliseconds": (mt.milliseconds, [1, 2, 0.5]),
    "years_fractional": (mt.years, [1 / 3, 1.5, 2]),
    "months_fractional": (mt.months, [0.967741935483871]),
    "days_fractional": (mt.days, [1 / 3, -0.5]),
    "seconds_fractional": (mt.seconds, [0.123456789]),
    "milliseconds_fractional": (mt.milliseconds, [1.2345]),
    "years_discrete": (mt.years, [1, 2, 0, -1]),
    "days_discrete": (mt.days, [1, 2, 0, -1]),
    "months_3_discrete": (_duration_months_3, [1, 2]),
    "months_3_continuous": (_duration_months_3, [1.5, 2.5]),
}


@pytest.mark.parametrize("case", FIXTURES["durations"], ids=lambda c: c["name"])
def test_durations(case):
    constructor, data = DURATION_INPUTS[case["name"]]
    actual = constructor(data, discrete=case["discrete"])
    _assert_values(actual.values, _expected_values(case))
    _assert_formatted(actual.format(), case["formatted"])
    assert actual.kind == "duration"
    _assert_metadata(actual, case)


OPERATION_INPUTS = {
    "floor_year": lambda: mt.time_floor(
        mt.yearmonth(["2024-01", "2024-02", "2024-07", "2024-12"]), "year"
    ),
    "ceiling_year": lambda: mt.time_ceiling(
        mt.yearmonth(["2024-01", "2024-02", "2024-07", "2024-12"]), "year"
    ),
    "round_year": lambda: mt.time_round(
        mt.yearmonth(["2024-01", "2024-02", "2024-07", "2024-12"]), "year"
    ),
    "seq_by_two": lambda: mt.seq(
        mt.yearmonth("2024-01"), mt.yearmonth("2024-06"), by=2
    ),
    "add_months": lambda: mt.yearmonth(
        ["2024-01", "2024-02", "2024-07", "2024-12"]
    )
    + mt.months(1),
    "subtract_months": lambda: mt.yearmonth(
        ["2024-01", "2024-02", "2024-07", "2024-12"]
    )
    - mt.months(1),
    "diff_months": lambda: mt.yearmonth(
        ["2024-01", "2024-02", "2024-07", "2024-12"]
    ).diff(),
    "diff_months_lag2": lambda: mt.yearmonth(
        ["2024-01", "2024-02", "2024-07", "2024-12"]
    ).diff(lag=2),
    "diff_months_differences2": lambda: mt.yearmonth(
        ["2024-01", "2024-02", "2024-07", "2024-12"]
    ).diff(differences=2),
    "diff_dates": lambda: mt.date(
        ["2024-01-01", "2024-01-05", "2024-01-10"]
    ).diff(),
    "difference_months": lambda: mt.yearmonth(
        ["2024-01", "2024-02", "2024-07", "2024-12"]
    )
    - mt.yearmonth("2023-12"),
    "difference_cross": lambda: mt.yearmonth(
        dt.date(2024, 1, 31), discrete=False
    )
    - mt.date(dt.date(2024, 1, 1), discrete=False),
    "difference_quarter_month": lambda: mt.yearquarter(
        dt.date(2024, 1, 31), discrete=False
    )
    - mt.yearmonth(dt.date(2024, 1, 1), discrete=False),
    "difference_month_week": lambda: mt.yearmonth(
        dt.date(2024, 1, 31), discrete=False
    )
    - mt.yearweek(dt.date(2024, 1, 1), discrete=False),
    "add_continuous_months": lambda: mt.yearmonth(
        dt.date(2024, 1, 31), discrete=False
    )
    + mt.months(1),
    "duration_common_weeks_days": lambda: mt.weeks(1) + mt.days(7),
    "duration_common_months_years": lambda: mt.months(1) + mt.years(1),
    "duration_discrete_add": lambda: mt.years(1, discrete=True)
    + mt.months(1, discrete=True),
    "duration_discrete_sub": lambda: mt.years(1, discrete=True)
    - mt.months(1, discrete=True),
    "duration_discrete_scalar_add": lambda: mt.years(1, discrete=True) + 1,
    "duration_discrete_scalar_sub": lambda: mt.years(1, discrete=True) - 0.5,
    "duration_discrete_scalar_mul": lambda: mt.years(1, discrete=True) * 2,
    "duration_discrete_scalar_div": lambda: mt.years(1, discrete=True) / 2,
    "number_minus_duration": lambda: 1.0 - mt.days([3, 4]),
    "time_plus_number": lambda: mt.date(["2024-01-01", "2024-01-02"]) + 1.0,
    "number_plus_time": lambda: 1.0 + mt.date(["2024-01-01", "2024-01-02"]),
    "time_minus_number": lambda: mt.date(["2024-01-01", "2024-01-02"]) - 1.0,
    "time_shift_months": lambda: mt.time_shift(
        mt.yearmonth(["2024-01", "2024-02", "2024-07", "2024-12"]),
        mt.months(1),
    ),
    "time_shift_days": lambda: mt.time_shift(
        mt.date(["2024-01-15", "2024-02-29"]), mt.days(1)
    ),
    "time_shift_date_months_clamp": lambda: mt.time_shift(
        mt.date("2024-01-31"), mt.months(1)
    ),
    "time_shift_date_years_leap": lambda: mt.time_shift(
        mt.date("2024-02-29"), mt.years(1)
    ),
    "time_shift_datetime_days_dst_forward": lambda: mt.time_shift(
        mt.datetime("2024-03-09 12:00:00", tz="America/New_York"),
        mt.days(1),
    ),
    "time_shift_datetime_hours_dst_forward": lambda: mt.time_shift(
        mt.datetime("2024-03-09 12:00:00", tz="America/New_York"),
        mt.hours(24),
    ),
    "time_shift_datetime_days_dst_backward": lambda: mt.time_shift(
        mt.datetime("2024-11-02 12:00:00", tz="America/New_York"),
        mt.days(1),
    ),
    "time_shift_datetime_days_vector": lambda: mt.time_shift(
        mt.datetime(
            ["2024-03-09 12:00:00", "2024-11-02 12:00:00"],
            tz="America/New_York",
        ),
        mt.days(1),
    ),
    "time_shift_datetime_months_clamp_tz": lambda: mt.time_shift(
        mt.datetime("2021-01-31 09:30:00", tz="America/New_York"),
        mt.months(1),
    ),
    "time_shift_datetime_years_leap_tz": lambda: mt.time_shift(
        mt.datetime("2024-02-29 09:30:00", tz="America/New_York"),
        mt.years(1),
    ),
    "time_shift_datetime_quarters_tz": lambda: mt.time_shift(
        mt.datetime("2024-01-31 09:30:00", tz="America/New_York"),
        mt.quarters(1),
    ),
    "time_shift_melbourne_gap": lambda: mt.time_shift(
        mt.datetime("2025-10-04 02:30:00", tz="Australia/Melbourne"),
        mt.days(1),
    ),
    "time_shift_melbourne_ambiguous": lambda: mt.time_shift(
        mt.datetime("2025-04-05 02:30:00", tz="Australia/Melbourne"),
        mt.days(1),
    ),
    "time_shift_zoned_hour_days": lambda: mt.time_shift(
        mt.linear_time(
            mt.datetime("2024-03-09 08:00:00", tz="America/New_York"),
            mt.cal_gregorian.hour(1, tz="America/New_York"),
        ),
        mt.days(1),
    ),
    "time_shift_zoned_hour_hours": lambda: mt.time_shift(
        mt.linear_time(
            mt.datetime("2024-03-09 08:00:00", tz="America/New_York"),
            mt.cal_gregorian.hour(1, tz="America/New_York"),
        ),
        mt.hours(24),
    ),
    "time_shift_zoned_hour_months": lambda: mt.time_shift(
        mt.linear_time(
            mt.datetime("2024-03-09 08:00:00", tz="America/New_York"),
            mt.cal_gregorian.hour(1, tz="America/New_York"),
        ),
        mt.months(1),
    ),
    "time_round_zoned_hour_day": lambda: mt.time_round(
        mt.datetime("2024-03-10 08:00:00", tz="America/New_York"),
        mt.cal_gregorian.day(1),
    ),
    "time_floor_zoned_hour_day": lambda: mt.time_floor(
        mt.linear_time(
            mt.datetime("2024-03-10 08:00:00", tz="America/New_York"),
            mt.cal_gregorian.hour(1, tz="America/New_York"),
        ),
        "day",
    ),
    "time_ceiling_zoned_hour_day": lambda: mt.time_ceiling(
        mt.linear_time(
            mt.datetime("2024-03-10 08:00:00", tz="America/New_York"),
            mt.cal_gregorian.hour(1, tz="America/New_York"),
        ),
        "day",
    ),
    "seq_calendar_zoned_hour_days": lambda: mt.seq(
        mt.linear_time(
            mt.datetime("2024-03-09 08:00:00", tz="America/New_York"),
            mt.cal_gregorian.hour(1, tz="America/New_York"),
        ),
        mt.linear_time(
            mt.datetime("2024-03-11 08:00:00", tz="America/New_York"),
            mt.cal_gregorian.hour(1, tz="America/New_York"),
        ),
        by="day",
    ),
    "seq_zoned_hour_hours": lambda: mt.seq(
        mt.linear_time(
            mt.datetime("2024-03-09 08:00:00", tz="America/New_York"),
            mt.cal_gregorian.hour(1, tz="America/New_York"),
        ),
        mt.linear_time(
            mt.datetime("2024-03-11 08:00:00", tz="America/New_York"),
            mt.cal_gregorian.hour(1, tz="America/New_York"),
        ),
        by=mt.hours(24),
    ),
    "seq_calendar_zoned_hour_months": lambda: mt.seq(
        mt.linear_time(
            mt.datetime("2024-01-31 08:00:00", tz="America/New_York"),
            mt.cal_gregorian.hour(1, tz="America/New_York"),
        ),
        mt.linear_time(
            mt.datetime("2024-05-31 08:00:00", tz="America/New_York"),
            mt.cal_gregorian.hour(1, tz="America/New_York"),
        ),
        by="month",
    ),
    "date_timezone_utc": lambda: mt.date(
        dt.datetime(
            2024,
            1,
            15,
            23,
            tzinfo=dt.timezone(dt.timedelta(hours=-5)),
        ),
        tz="UTC",
    ),
    "time_shift_continuous_months": lambda: mt.time_shift(
        mt.yearmonth(dt.date(2024, 1, 31), discrete=False), mt.months(1)
    ),
    "continuous_string_month": lambda: mt.yearmonth("2024-01", discrete=False),
    "continuous_string_quarter": lambda: mt.yearquarter(
        "2024-Q1", discrete=False
    ),
    "continuous_string_week": lambda: mt.yearweek("2024-W03", discrete=False),
    "continuous_string_year": lambda: mt.year("2024", discrete=False),
    "continuous_string_date": lambda: mt.date("2024-01-15", discrete=False),
    "continuous_string_datetime": lambda: mt.datetime(
        "2024-01-15 12:34:56", discrete=False
    ),
    "seq_length_out_fractional": lambda: mt.seq(
        mt.yearmonth("2024-01"),
        mt.yearmonth("2024-12"),
        length_out=5,
    ),
    "seq_length_out_integral": lambda: mt.seq(
        mt.date("2024-01-01"),
        mt.date("2024-01-10"),
        length_out=4,
    ),
    "seq_fractional_step_month": lambda: mt.seq(
        mt.yearmonth("2024-01"), mt.yearmonth("2024-02"), by=0.5
    ),
    "seq_fractional_step_date": lambda: mt.seq(
        mt.date("2024-01-01"), mt.date("2024-01-02"), by=0.5
    ),
    "seq_fractional_step_date_06": lambda: mt.seq(
        mt.date("2024-01-01"), mt.date("2024-01-02"), by=0.6
    ),
    "seq_calendar_months_clamp": lambda: mt.seq(
        mt.date("2024-01-31"), mt.date("2024-05-31"), by="month"
    ),
    "seq_calendar_months_endpoint_alignment": lambda: mt.seq(
        mt.date("2024-01-31"), mt.date("2024-04-30"), by="month"
    ),
    "seq_calendar_months_reverse": lambda: mt.seq(
        mt.date("2024-05-31"), mt.date("2024-01-31"), by="-1 month"
    ),
    "seq_calendar_two_months": lambda: mt.seq(
        mt.date("2024-01-31"), mt.date("2025-07-31"), by=mt.months(2)
    ),
    "seq_calendar_fractional_years": lambda: mt.seq(
        mt.date("2024-01-31"), mt.date("2026-01-31"), by=mt.years(1.5)
    ),
    "seq_calendar_quarters": lambda: mt.seq(
        mt.date("2024-01-31"), mt.date("2025-01-31"), by="quarter"
    ),
    "seq_calendar_years_leap": lambda: mt.seq(
        mt.date("2024-02-29"), mt.date("2026-02-28"), by="year"
    ),
    "seq_calendar_days": lambda: mt.seq(
        mt.date("2024-01-01"), mt.date("2024-01-10"), by="3 days"
    ),
    "seq_calendar_weeks": lambda: mt.seq(
        mt.date("2024-01-03"), mt.date("2024-01-24"), by="week"
    ),
    "seq_calendar_datetime_dst": lambda: mt.seq(
        mt.datetime("2024-03-09 02:30:00", tz="America/New_York"),
        mt.datetime("2024-03-11 02:30:00", tz="America/New_York"),
        by="day",
    ),
    "seq_calendar_datetime_month_dst": lambda: mt.seq(
        mt.datetime("2024-02-10 02:30:00", tz="America/New_York"),
        mt.datetime("2024-05-10 02:30:00", tz="America/New_York"),
        by="month",
    ),
    "seq_calendar_datetime_months_clamp": lambda: mt.seq(
        mt.datetime("2024-01-31 09:30:00", tz="America/New_York"),
        mt.datetime("2024-05-31 09:30:00", tz="America/New_York"),
        by="month",
    ),
}


@pytest.mark.parametrize("case", FIXTURES["operations"], ids=lambda c: c["name"])
def test_operations(case):
    actual = OPERATION_INPUTS[case["name"]]()
    _assert_values(actual.values, _expected_values(case))
    _assert_formatted(actual.format(), case["formatted"])
    _assert_metadata(actual, case)


def test_time_vector_diff_edges_and_validation():
    x = mt.yearmonth(["2024-01", "2024-03", "2024-06"])

    assert x.diff().format() == ["2.0 months", "3.0 months"]
    assert x.diff(lag=2).format() == ["5.0 months"]
    assert x.diff(differences=2).format() == ["1.0 months"]
    assert x.diff(lag=10).format() == []
    assert mt.yearmonth("2024-01").diff().format() == []
    assert mt.days([1, 3, 6]).diff().format() == ["2.0 days", "3.0 days"]

    for kwargs in (
        {"lag": 0},
        {"lag": 1.5},
        {"differences": 0},
        {"differences": 2.5},
    ):
        with pytest.raises(ValueError, match="lag and differences"):
            x.diff(**kwargs)


UNIQUENESS_INPUTS = {
    "unique_months": lambda: mt.yearmonth(
        ["2024-01", "2024-02", "2024-01", "2024-03", "2024-02"]
    ).unique(),
    "unique_months_na": lambda: mt.yearmonth(
        ["2024-01", None, "2024-01", None]
    ).unique(),
    "unique_dates": lambda: mt.date(
        ["2024-01-01", "2024-01-01", "2024-01-02"]
    ).unique(),
    "unique_continuous": lambda: mt.yearmonth(
        [648.5, 648.5, 649.5]
    ).unique(),
    "unique_cyclical": lambda: mt.month_of_year(
        [dt.date(2024, 1, 15), dt.date(2024, 1, 15), dt.date(2024, 3, 15)]
    ).unique(),
}


@pytest.mark.parametrize("case", FIXTURES["uniqueness"], ids=lambda c: c["name"])
def test_unique(case):
    actual = UNIQUENESS_INPUTS[case["name"]]()
    _assert_values(actual.as_numeric(), _expected_values(case))
    _assert_formatted(actual.format(), case["formatted"])
    _assert_metadata(actual, case)


DUPLICATED_INPUTS = {
    "duplicated_months": lambda: mt.yearmonth(
        ["2024-01", "2024-02", "2024-01", "2024-03", "2024-02"]
    ).duplicated(),
    "duplicated_na": lambda: mt.yearmonth(
        ["2024-01", None, "2024-01", None]
    ).duplicated(),
    "duplicated_dates": lambda: mt.date(
        ["2024-01-01", "2024-01-01", "2024-01-02"]
    ).duplicated(),
}


@pytest.mark.parametrize("case", FIXTURES["duplicates"], ids=lambda c: c["name"])
def test_duplicated(case):
    actual = DUPLICATED_INPUTS[case["name"]]()
    assert actual.tolist() == case["values"]


def test_unique_and_duplicated_keep_variants():
    x = mt.yearmonth(["2024-01", "2024-02", "2024-01", "2024-03"])

    assert x.duplicated().tolist() == [False, False, True, False]
    assert x.duplicated(keep="last").tolist() == [True, False, False, False]
    assert x.duplicated(keep=False).tolist() == [True, False, True, False]

    # R's mixtime method ignores fromLast; keep="last" is a Python extension.
    with pytest.raises(ValueError, match="keep must be"):
        x.duplicated(keep="middle")

    assert mt.days([1, 2, 1]).unique().format() == ["1.0 days", "2.0 days"]
    assert mt.yearmonth([]).unique().format() == []
    assert mt.yearmonth([]).duplicated().tolist() == []


NUMERIC_ARITHMETIC_INPUTS = {
    "duration_ratio_days": lambda: mt.days([3, 4]) / mt.days(2),
    "duration_ratio_hours": lambda: mt.hours(2) / mt.minutes(30),
    "duration_ratio_months": lambda: mt.months(3) / mt.months(1),
}


@pytest.mark.parametrize(
    "case", FIXTURES["numeric_arithmetic"], ids=lambda c: c["name"]
)
def test_numeric_arithmetic(case):
    actual = NUMERIC_ARITHMETIC_INPUTS[case["name"]]()
    assert np.allclose(np.asarray(actual, dtype=float), case["values"])


def test_time_vector_numeric_arithmetic_preserves_chronon():
    x = mt.date(["2024-01-01", "2024-01-02"])

    # Python integers map to R integers, so the result stays discrete;
    # Python floats map to R doubles and make the result continuous.
    assert (x + 1).format() == ["2024-01-02", "2024-01-03"]
    assert (x + 1).discrete is True
    assert (x + 1.0).discrete is False
    # R 0.5.2 rejects subtracting a time point from a number.
    with pytest.raises(TypeError, match="subtract a time point"):
        1 - x

    with pytest.raises(ValueError, match="calendar and fixed units"):
        mt.months(1) / mt.days(1)


def test_as_numeric_matches_r_cycle_positions_and_keeps_raw_values():
    months = mt.month_of_year(["2024-01-15", "2024-02-29", "2024-12-31"])
    assert months.values.tolist() == [648, 649, 659]
    assert months.as_numeric().tolist() == [1, 2, 12]
    assert months.format() == ["Jan", "Feb", "Dec"]


def test_numeric_year_uses_calendar_years():
    assert mt.year(2024).format() == ["2024"]
    assert mt.year(2024).values.tolist() == [54]
    assert mt.year([2024, 2025], discrete=False).format() == [
        "2024 0.0%",
        "2025 0.0%",
    ]


def test_discrete_conversion_requires_nesting():
    with pytest.raises(ValueError, match="temporally indeterminate"):
        mt.yearmonth(mt.yearweek("2024-W03"))
    with pytest.raises(ValueError, match="temporally indeterminate"):
        mt.day_of_week(mt.yearmonth("2024-01-15"))
    with pytest.raises(ValueError, match="temporally indeterminate"):
        mt.yearweek("2024-W03").astype("month")

    # Continuous values are instants and may convert across irregular units.
    continuous_week = mt.yearweek(dt.date(2024, 1, 15), discrete=False)
    assert mt.yearmonth(continuous_week, discrete=False).format() == [
        "2024 Jan 45.2%"
    ]
    with pytest.raises(ValueError, match="temporally indeterminate"):
        mt.date(mt.yearweek("2024-W03"))


COMPARISON_INPUTS = {
    "month_vs_day_start": lambda: mt.yearmonth("2024-01")
    == mt.date("2024-01-01"),
    "month_vs_day_end": lambda: mt.yearmonth("2024-01") == mt.date("2024-01-31"),
    "month_vs_month": lambda: mt.yearmonth("2024-01")
    == mt.yearmonth("2024-01"),
    "continuous_month_vs_day": lambda: mt.yearmonth(
        dt.date(2024, 1, 15), discrete=False
    )
    == mt.date(dt.date(2024, 1, 15), discrete=False),
    "span_vs_instant_same_value": lambda: mt.yearmonth("2024-01")
    == mt.yearmonth(dt.date(2024, 1, 1), discrete=False),
    "duration_discrete_vs_continuous": lambda: mt.years(1, discrete=True)
    == mt.years(1),
    "month_vs_day_gt": lambda: mt.yearmonth("2024-01") > mt.date("2024-01-01"),
    "month_vs_day_lt": lambda: mt.yearmonth("2024-01") < mt.date("2024-01-01"),
    "month_vs_day_ge": lambda: mt.yearmonth("2024-01") >= mt.date("2024-01-01"),
}


@pytest.mark.parametrize("case", FIXTURES["comparisons"], ids=lambda c: c["name"])
def test_comparisons(case):
    actual = COMPARISON_INPUTS[case["name"]]()
    assert bool(np.all(actual)) == case["result"]


@pytest.mark.parametrize("case", FIXTURES["mixed"], ids=lambda c: c["name"])
def test_mixed(case):
    actual = mt.mixtime(
        mt.yearmonth(["2024-01", "2024-02"]),
        mt.yearquarter(["2024-Q2", "2024-Q3"]),
    )
    _assert_values(actual.values, _expected_values(case))
    _assert_formatted(actual.format(), case["formatted"])
    assert len(actual) == len(case["values"])


MIXED_COMPARISON_INPUTS = {
    "mixed_linear_self": lambda: (
        mt.mixtime(
            mt.yearmonth(["2024-01", "2024-02"]),
            mt.year(["2024", "2025"]),
        ),
        mt.mixtime(
            mt.yearmonth(["2024-01", "2024-02"]),
            mt.year(["2024", "2025"]),
        ),
    ),
    "mixed_linear_scalar": lambda: (
        mt.mixtime(
            mt.yearmonth(["2024-01", "2024-02"]),
            mt.year(["2024", "2025"]),
        ),
        mt.yearmonth(["2024-01"]),
    ),
    "year_vs_month_interval": lambda: (
        mt.year(["1980"]),
        mt.yearmonth(["1980-12"]),
    ),
    "mixed_instant_span": lambda: (
        mt.mixtime(
            mt.yearmonth("2024-01"),
            mt.date("2024-01-15"),
            mt.year(["2024"]),
        ),
        mt.date("2024-02-01"),
    ),
    "cyclical_positions": lambda: (
        mt.month_of_year(["2024-12-15", "2025-01-15", "2024-06-15"]),
        mt.month_of_year(["2024-03-15"]),
    ),
    "cyclical_mixed_chronon": lambda: (
        mt.mixtime(
            mt.month_of_year(["2024-12-15", "2025-01-15"]),
            mt.day_of_year(["2024-06-01"]),
        ),
        mt.day_of_year(["2024-03-01"]),
    ),
}

_MIXED_OPS = {
    "==": "__eq__",
    "!=": "__ne__",
    "<": "__lt__",
    "<=": "__le__",
    ">": "__gt__",
    ">=": "__ge__",
}


@pytest.mark.parametrize(
    "case", FIXTURES["mixed_comparisons"], ids=lambda c: c["name"]
)
def test_mixed_comparisons(case):
    left, right = MIXED_COMPARISON_INPUTS[case["name"]]()
    _assert_formatted(left.format(), case["left"])
    _assert_formatted(right.format(), case["right"])
    for op, method in _MIXED_OPS.items():
        actual = np.asarray(getattr(left, method)(right)).tolist()
        expected = _listify(case["results"][op])
        assert actual == expected, op


MIXED_ARITHMETIC_INPUTS = {
    "same_month": lambda: (
        mt.mixtime(mt.yearmonth(["2024-01", "2024-02"])),
        mt.mixtime(mt.yearmonth(["2024-01", "2024-02"])),
    ),
    "mixed_self": lambda: (
        mt.mixtime(
            mt.yearmonth(["2024-01", "2024-02"]),
            mt.year(["2024", "2025"]),
        ),
        mt.mixtime(
            mt.yearmonth(["2024-01", "2024-02"]),
            mt.year(["2024", "2025"]),
        ),
    ),
    "mixed_shifted": lambda: (
        mt.mixtime(
            mt.yearmonth(["2024-01", "2024-02"]),
            mt.year(["2024", "2025"]),
        ),
        mt.mixtime(
            mt.yearmonth(["2024-02", "2024-03"]),
            mt.year(["2025", "2026"]),
        ),
    ),
    "date_month": lambda: (
        mt.mixtime(mt.date("2024-01-31"), mt.yearmonth("2024-01")),
        mt.mixtime(mt.date("2024-02-29"), mt.yearmonth("2024-02")),
    ),
    "recycle_scalar": lambda: (
        mt.mixtime(mt.yearmonth("2024-01")),
        mt.mixtime(mt.yearmonth(["2024-01", "2024-02"])),
    ),
    "continuous_mixed": lambda: (
        mt.mixtime(
            mt.yearmonth(dt.date(2024, 1, 15), discrete=False),
            mt.date(dt.date(2024, 1, 15), discrete=False),
        ),
        mt.mixtime(
            mt.yearmonth(dt.date(2024, 2, 15), discrete=False),
            mt.date(dt.date(2024, 2, 15), discrete=False),
        ),
    ),
    "missing_month": lambda: (
        mt.mixtime(mt.yearmonth(["2024-01", None])),
        mt.mixtime(mt.yearmonth(["2024-02", "2024-03"])),
    ),
    "missing_mixed": lambda: (
        mt.mixtime(mt.yearmonth(["2024-01", None]), mt.year(["2024"])),
        mt.mixtime(
            mt.yearmonth(["2024-02", "2024-03"]), mt.year(["2025"])
        ),
    ),
    "missing_both": lambda: (
        mt.mixtime(mt.yearmonth(["2024-01", None])),
        mt.mixtime(mt.yearmonth([None, "2024-03"])),
    ),
    "cyclical_shifted": lambda: (
        mt.mixtime(mt.month_of_year(["2024-01-15", "2024-03-15"])),
        mt.mixtime(mt.month_of_year(["2024-02-15", "2024-01-15"])),
    ),
}


@pytest.mark.parametrize(
    "case", FIXTURES["mixed_arithmetic"], ids=lambda c: c["name"]
)
def test_mixed_arithmetic(case):
    left, right = MIXED_ARITHMETIC_INPUTS[case["name"]]()
    _assert_formatted(left.format(), case["left"])
    _assert_formatted(right.format(), case["right"])

    actual = left - right
    _assert_formatted(actual.format(), case["formatted"])
    assert len(actual.parts) == len(case["parts"])
    for part, expected in zip(actual.parts, case["parts"]):
        assert part.kind == expected["kind"]
        assert part.chronon.name == expected["chronon"]["name"]
        assert float(part.chronon.n) == float(expected["chronon"]["n"])
        assert part.discrete is expected["discrete"]
        _assert_values(part.values, _listify(expected["values"]))
        _assert_formatted(part.format(), expected["formatted"])


def test_mixed_arithmetic_recycling_errors():
    left = mt.mixtime(mt.yearmonth(["2024-01", "2024-02"]))
    right = mt.mixtime(mt.yearmonth(["2024-01", "2024-02", "2024-03"]))
    with pytest.raises(ValueError, match="recycle"):
        left - right


def test_mixtime_reverse_subtraction():
    mixed = mt.mixtime(
        mt.date(["2024-01-05"]), mt.date(["2024-02-05"])
    )
    left = mt.date(["2024-01-01"])

    reversed_result = left - mixed
    assert reversed_result.format() == ["-4.0 days", "-35.0 days"]
    assert [part.chronon.name for part in reversed_result.parts] == ["day"]

    forward = mixed - left
    assert forward.format() == ["4.0 days", "35.0 days"]

    months = mt.mixtime(mt.yearmonth(["2024-01", "2024-02"]))
    with pytest.raises(ValueError, match="indeterminate"):
        mt.date(["2024-01-01", "2024-01-02"]) - months


def test_mixed_arithmetic_rejects_discrete_different_chronons():
    left = mt.mixtime(mt.yearmonth("2024-01"))
    right = mt.mixtime(mt.year("2024"))
    with pytest.raises(ValueError, match="indeterminate"):
        left - right


def test_mixed_arithmetic_rejects_duration_minus_time():
    left = mt.mixtime(mt.months(1))
    right = mt.mixtime(mt.yearmonth("2024-01"))
    with pytest.raises(TypeError, match="duration"):
        left - right


def test_mixed_arithmetic_time_point_kinds_match_time_vector():
    left = mt.month_of_year(["2024-01-15", "2024-03-15"])
    right = mt.yearmonth(["2024-02", "2024-01"])
    expected = left - right
    actual = mt.mixtime(left) - mt.mixtime(right)
    _assert_formatted(actual.format(), expected.format())


ORDERING_INPUTS = {
    "linear_mixed": lambda: mt.mixtime(
        mt.yearmonth(["2024-01", "2024-02"]),
        mt.year(["2024", "2025"]),
    ),
    "linear_mixed_instants": lambda: mt.mixtime(
        mt.yearmonth("2024-01"),
        mt.date("2024-01-15"),
        mt.year(["2024"]),
        mt.yearmonth("2024-02"),
    ),
    "linear_continuous_mixed": lambda: mt.mixtime(
        mt.yearmonth([648 + 14 / 31], discrete=False),
        mt.date([19742], discrete=False),
        mt.year([2024 + 152 / 366], discrete=False),
    ),
    "cyclical_months": lambda: mt.mixtime(
        mt.month_of_year(["2024-12-15", "2025-01-15", "2024-06-15"]),
        mt.month_of_year(["2024-03-15"]),
    ),
    "cyclical_mixed_chronon": lambda: mt.mixtime(
        mt.month_of_year(["2024-12-15", "2025-01-15"]),
        mt.day_of_year(["2024-06-01"]),
    ),
}


@pytest.mark.parametrize(
    "case", FIXTURES["ordering"], ids=lambda c: c["name"]
)
def test_mixed_ordering(case):
    actual = ORDERING_INPUTS[case["name"]]()
    _assert_formatted(actual.format(), case["formatted"])

    expected_order = [int(value) - 1 for value in _listify(case["order"])]
    assert actual.argsort().tolist() == expected_order
    _assert_formatted(actual.sort().format(), case["sorted"])
    _assert_formatted(
        actual.sort(decreasing=True).format(), case["decreasing"]
    )

    minimum = actual.min()
    maximum = actual.max()
    assert minimum.format() == case["min"]
    assert maximum.format() == case["max"]
    assert minimum.chronon.name == case["min_chronon"]["name"]
    assert maximum.chronon.name == case["max_chronon"]["name"]
    assert minimum.discrete is case["min_discrete"]
    assert maximum.discrete is case["max_discrete"]


def test_mixed_comparison_recycling_errors():
    left = mt.mixtime(mt.yearmonth(["2024-01", "2024-02"]))
    right = mt.mixtime(mt.yearmonth(["2024-01", "2024-02", "2024-03"]))
    with pytest.raises(ValueError, match="recycle"):
        left == right
    with pytest.raises(ValueError):
        mt.yearmonth(["2024-01", "2024-02"]) == mt.yearmonth(
            ["2024-01", "2024-02", "2024-03"]
        )


def test_mixed_ordering_rejects_mixed_modes():
    mixed = mt.mixtime(mt.yearmonth("2024-01"), mt.months(1))
    with pytest.raises(TypeError, match="one mode"):
        mixed.sort()
    with pytest.raises(TypeError, match="one mode"):
        mixed == mixed


def test_missing_comparison_policy():
    values = mt.mixtime(mt.yearmonth(["2024-01", None]), mt.year(["2024"]))
    assert (values == values).tolist() == [True, True, True]
    assert (values != values).tolist() == [False, False, False]
    assert (values < values).tolist() == [False, False, False]
    assert (values <= values).tolist() == [True, False, True]
    assert values.min().format() == "NA"
    assert values.min(skipna=True).format() == "2024 Jan"
    assert values.max().format() == "NA"
    assert values.max(skipna=True).format() == "2024"


def test_time_vector_comparison_uses_intervals():
    assert not bool(mt.yearmonth("2024-01") <= mt.date("2024-01-15"))
    assert bool(mt.yearmonth("2024-01") <= mt.date("2024-01-31"))
    assert bool(mt.year(["1980"]) <= mt.yearmonth("1980-12"))
    assert not bool(mt.year(["1980"]) >= mt.yearmonth("1980-12"))


def test_time_vector_ordering_and_reductions():
    months = mt.yearmonth(["2024-03", "2024-01", "2024-02"])

    assert months.argsort().tolist() == [1, 2, 0]
    _assert_formatted(
        months.sort().format(),
        ["2024 Jan", "2024 Feb", "2024 Mar"],
    )
    _assert_formatted(
        months.sort(decreasing=True).format(),
        ["2024 Mar", "2024 Feb", "2024 Jan"],
    )
    assert months.min().format() == "2024 Jan"
    assert months.max().format() == "2024 Mar"
    assert months.min().chronon.name == "month"
    assert months.max().discrete is True


def test_time_vector_nlargest_nsmallest_and_copy():
    values = mt.yearmonth(["2024-03", None, "2024-01", "2024-02"])

    assert values.nsmallest(2).format() == ["2024 Jan", "2024 Feb"]
    assert values.nlargest(2).format() == ["2024 Mar", "2024 Feb"]
    assert values.nlargest(1, keep="all").format() == ["2024 Mar"]
    assert values.nlargest(0).format() == []
    assert mt.yearmonth([None, None]).nlargest(2).format() == []

    cyclical = mt.month_of_year(
        ["2024-12-15", "2024-01-15", "2024-06-15"]
    )
    assert cyclical.nlargest(2).format() == ["Dec", "Jun"]

    copied = values.copy()
    copied.values[0] = 0
    assert values.format() == ["2024 Mar", "NA", "2024 Jan", "2024 Feb"]
    assert copied.format() == ["1970 Jan", "NA", "2024 Jan", "2024 Feb"]

    mixed = mt.mixtime(
        mt.yearmonth(["2024-01"]), mt.date(["2024-03-01"])
    )
    mixed_copy = mixed.copy()
    mixed_copy.parts[0].values[0] = 0
    assert mixed.format() == ["2024 Jan", "2024-03-01"]
    assert mixed_copy.format() == ["1970 Jan", "2024-03-01"]


def test_time_vector_cyclical_ordering_matches_r_fixture():
    case = next(
        case for case in FIXTURES["ordering"]
        if case["name"] == "cyclical_months"
    )
    months = mt.month_of_year(
        ["2024-12-15", "2025-01-15", "2024-06-15", "2024-03-15"]
    )

    assert months.argsort().tolist() == [
        int(value) - 1 for value in _listify(case["order"])
    ]
    _assert_formatted(months.sort().format(), case["sorted"])
    assert months.min().format() == case["min"]
    assert months.max().format() == case["max"]


def test_time_vector_ordering_missing_values():
    values = mt.yearmonth(["2024-02", None, "2024-01"])

    assert values.argsort().tolist() == [2, 0, 1]
    assert values.argsort(na_position="drop").tolist() == [2, 0]
    assert values.argsort(na_position="first").tolist() == [1, 2, 0]
    _assert_formatted(
        values.sort().format(),
        ["2024 Jan", "2024 Feb"],
    )
    _assert_formatted(
        values.sort(na_position="last").format(),
        ["2024 Jan", "2024 Feb", "NA"],
    )
    assert values.min().format() == "NA"
    assert values.max().format() == "NA"
    assert values.min(skipna=True).format() == "2024 Jan"
    assert values.max(skipna=True).format() == "2024 Feb"


def test_time_vector_reductions_on_empty_vector():
    with pytest.raises(ValueError, match="empty sequence"):
        mt.yearmonth([]).min()
    with pytest.raises(ValueError, match="empty sequence"):
        mt.yearmonth([]).max()


def test_mixtime_reductions_on_empty_container():
    for values in (mt.mixtime(), mt.mixtime(mt.yearmonth([]))):
        with pytest.raises(ValueError, match="empty sequence"):
            values.min()
        with pytest.raises(ValueError, match="empty sequence"):
            values.max()


PREDICATE_INPUTS = {
    "cyclical_free_month": lambda: mt.time_is_cyclical_free(
        mt.month_of_year(3)
    ),
    "cyclical_free_located_month": lambda: mt.time_is_cyclical_free(
        mt.month_of_year(dt.date(2024, 3, 15))
    ),
    "cyclical_month_not_free": lambda: mt.time_is_cyclical(
        mt.month_of_year(3)
    ),
    "linear_yearmonth": lambda: mt.time_is_linear(
        mt.yearmonth(["2024-01-15", "2024-02-29"])
    ),
    "linear_month_of_year": lambda: mt.time_is_linear(
        mt.month_of_year(["2024-01-15", "2024-02-29"])
    ),
    "cyclical_yearmonth": lambda: mt.time_is_cyclical(
        mt.yearmonth(["2024-01-15", "2024-02-29"])
    ),
    "cyclical_month_of_year": lambda: mt.time_is_cyclical(
        mt.month_of_year(["2024-01-15", "2024-02-29"])
    ),
    "duration_months": lambda: mt.time_is_duration(mt.months([1, 2])),
    "duration_yearmonth": lambda: mt.time_is_duration(
        mt.yearmonth(["2024-01-15", "2024-02-29"])
    ),
    "determinate_year_month": lambda: mt.time_is_determinate_at(
        mt.year(2020), mt.cal_gregorian.month(1)
    ),
    "determinate_continuous_year_month": lambda: mt.time_is_determinate_at(
        mt.year(2020, discrete=False), mt.cal_gregorian.month(1)
    ),
    "determinate_month_year": lambda: mt.time_is_determinate_at(
        mt.yearmonth("2020-02"), mt.cal_gregorian.year(1)
    ),
    "determinate_month_week": lambda: mt.time_is_determinate_at(
        mt.yearmonth("2020-01"), mt.cal_gregorian.week(1)
    ),
    "determinate_day_month": lambda: mt.time_is_determinate_at(
        mt.date("2020-01-01"), mt.cal_gregorian.month(1)
    ),
    "determinate_day_week": lambda: mt.time_is_determinate_at(
        mt.date("2020-01-01"), mt.cal_gregorian.week(1)
    ),
    "determinate_week_month": lambda: mt.time_is_determinate_at(
        mt.yearweek("2020-W01"), mt.cal_gregorian.month(1)
    ),
    "determinate_quarter_month": lambda: mt.time_is_determinate_at(
        mt.yearquarter("2020-Q1"), mt.cal_gregorian.month(1)
    ),
    "determinate_datetime_hour": lambda: mt.time_is_determinate_at(
        mt.datetime("2020-01-01 00:00:00"), mt.cal_gregorian.hour(1)
    ),
    "complete_year_partial": lambda: mt.time_is_complete_at(
        mt.yearmonth("2020-01") + mt.months(np.arange(10)),
        mt.cal_gregorian.year(1),
    ),
    "complete_year_full": lambda: mt.time_is_complete_at(
        mt.yearmonth("2020-01") + mt.months(np.arange(15)),
        mt.cal_gregorian.year(1),
    ),
    "complete_quarter_full": lambda: mt.time_is_complete_at(
        mt.yearquarter(["2020-Q1", "2020-Q2", "2020-Q3", "2020-Q4"]),
        mt.cal_gregorian.year(1),
    ),
    "complete_month_missing": lambda: mt.time_is_complete_at(
        mt.yearmonth(["2020-01", "2020-03"]),
        mt.cal_gregorian.year(1),
    ),
    "complete_days_month": lambda: mt.time_is_complete_at(
        mt.date("2020-01-01") + mt.days(np.arange(31)),
        mt.cal_gregorian.month(1),
    ),
    "complete_days_week": lambda: mt.time_is_complete_at(
        mt.date("2020-01-01") + mt.days(np.arange(7)),
        mt.cal_gregorian.week(1),
    ),
}


@pytest.mark.parametrize("case", FIXTURES["predicates"], ids=lambda c: c["name"])
def test_predicates(case):
    actual = PREDICATE_INPUTS[case["name"]]()
    assert list(actual) == _listify(case["result"])


def test_predicates_missing_and_multi_unit():
    x = mt.date([None, "2024-01-01"])
    assert list(mt.time_is_determinate_at(x, "month")) == [None, True]
    assert list(mt.time_is_complete_at(x, "year")) == [None, False]
    assert list(
        mt.time_is_determinate_at(mt.date("2020-01-01"), mt.cal_gregorian.month(3))
    ) == [True]
    assert list(
        mt.time_is_determinate_at(mt.date("2020-01-01"), mt.cal_gregorian.hour(5))
    ) == [False]

    m = mt.mixtime(mt.year(2020), mt.date("2020-01-01"))
    assert list(mt.time_is_determinate_at(m, "month")) == [False, True]
    assert list(mt.time_is_linear(m)) == [True, True]
    assert list(mt.time_is_duration(m)) == [False, False]
    with pytest.raises(ValueError, match="mixed-granularity"):
        mt.time_is_complete_at(m, "year")


COMPONENT_INPUTS = {
    "yearmonth": lambda: mt.time_components(
        mt.yearmonth(
            [
                dt.date(2026, 2, 14) + dt.timedelta(days=offset)
                for offset in (0, 40, 400)
            ]
        ),
        yr=mt.lin("year"),
        mth=mt.cyc("month", "year"),
    ),
    "date_week": lambda: mt.time_components(
        mt.date(
            [
                dt.date(2025, 12, 15) + dt.timedelta(days=offset)
                for offset in range(4)
            ]
        ),
        dow=mt.cyc("day", "week"),
        doy=mt.cyc("day", "year"),
    ),
    "datetime": lambda: mt.time_components(
        mt.datetime("2024-03-15 12:34:56"),
        yr=mt.lin("year"),
        mth=mt.cyc("month", "year"),
        dom=mt.cyc("day", "month"),
        hod=mt.cyc("hour", "day"),
        min=mt.cyc("minute", "hour"),
        sec=mt.cyc("second", "minute"),
        mq=mt.cyc("month", "quarter"),
        qy=mt.cyc("quarter", "year"),
    ),
    "indeterminate": lambda: mt.time_components(
        mt.yearmonth("2024-01"), day=mt.cyc("day", "month")
    ),
    "continuous": lambda: mt.time_components(
        mt.yearmonth(dt.date(2024, 1, 15), discrete=False),
        yr=mt.lin("year"),
        mth=mt.cyc("month", "year"),
        dom=mt.cyc("day", "month"),
    ),
    "zoned_datetime": lambda: mt.time_components(
        mt.datetime(
            ["2024-03-10 01:30:00", "2024-03-10 03:30:00"],
            tz="America/New_York",
        ),
        yr=mt.lin("year"),
        mth=mt.cyc("month", "year"),
        dom=mt.cyc("day", "month"),
        hod=mt.cyc("hour", "day"),
        md=mt.cyc("minute", "hour"),
        sec=mt.cyc("second", "minute"),
    ),
    "zoned_datetime_continuous": lambda: mt.time_components(
        mt.datetime(
            [
                dt.datetime(
                    2024, 3, 10, 1, 30,
                    tzinfo=ZoneInfo("America/New_York"),
                ),
                dt.datetime(
                    2024, 3, 10, 3, 30,
                    tzinfo=ZoneInfo("America/New_York"),
                ),
            ],
            tz="America/New_York",
            discrete=False,
        ),
        yr=mt.lin("year"),
        mth=mt.cyc("month", "year"),
        dom=mt.cyc("day", "month"),
        hod=mt.cyc("hour", "day"),
        md=mt.cyc("minute", "hour"),
    ),
    "zoned_date": lambda: mt.time_components(
        mt.date("2024-01-15", tz="America/New_York"),
        yr=mt.lin("year"),
        mth=mt.cyc("month", "year"),
        dom=mt.cyc("day", "month"),
        dow=mt.cyc("day", "week"),
    ),
}


@pytest.mark.parametrize("case", FIXTURES["components"], ids=lambda c: c["name"])
def test_components(case):
    actual = COMPONENT_INPUTS[case["name"]]()
    assert list(actual) == list(case["columns"])
    for name, expected in case["columns"].items():
        column = actual[name]
        _assert_values(column.as_numeric(), _expected_values(expected))
        _assert_formatted(column.format(), expected["formatted"])
        assert column.chronon.name == expected["chronon"]["name"]
        assert float(column.chronon.n) == float(expected["chronon"]["n"])
        if expected["cycle"] is None:
            assert column.cycle is None
        else:
            assert column.cycle is not None
            assert column.cycle.name == expected["cycle"]["name"]
            assert float(column.cycle.n) == float(expected["cycle"]["n"])


COMPOSE_INPUTS = {
    "year_month_day": lambda: mt.time_compose(
        mt.lin("year", 1980),
        mt.cyc("month", "year", 3),
        mt.cyc("day", "month", 15),
    ),
    "year": lambda: mt.time_compose(mt.lin("year", 1980)),
    "month": lambda: mt.time_compose(mt.cyc("month", "year", 3)),
    "multi_unit": lambda: mt.time_compose(
        mt.lin(mt.cal_gregorian.month(3), 3),
        mt.cyc(mt.cal_gregorian.month(1), mt.cal_gregorian.month(3), 3),
    ),
    "tagged": lambda: _compose_tagged(),
    "zoned_ambiguous_earliest": lambda: _compose_zoned_ambiguous_earliest(),
    "zoned_ambiguous_latest": lambda: _compose_zoned_ambiguous(
        on_ambiguous="latest"
    ),
    "zoned_ambiguous_offset": lambda: _compose_zoned_ambiguous(
        offset="duration"
    ),
    "zoned_ambiguous_abbrev": lambda: _compose_zoned_ambiguous(
        offset=["AEDT", "AEST"]
    ),
    "zoned_ambiguous_reject": lambda: _compose_zoned_ambiguous_reject(),
    "zoned_ambiguous_root_absolute": lambda: _compose_zoned_root_absolute(),
    "zoned_free_minute_day": lambda: _compose_zoned_free(),
    "zoned_gap_clamp": lambda: _compose_zoned_gap(),
    "zoned_gap_offset_aest": lambda: _compose_zoned_gap(offset="AEST"),
    "zoned_gap_offset_aedt": lambda: _compose_zoned_gap(offset="AEDT"),
    "zoned_gap_offset_hours10": lambda: _compose_zoned_gap(
        offset=mt.hours(10)
    ),
}


def _zoned_ambiguous_vector():
    mel = "Australia/Melbourne"
    first = mt.datetime("2026-04-05 01:30:00", tz=mel) + mt.hours(1)
    second = mt.datetime("2026-04-05 01:30:00", tz=mel) + mt.hours(2)
    return mt.LinearTime(
        [first.values[0], second.values[0]],
        first.chronon,
        discrete=True,
        calendar=first.calendar,
        timezone=first.timezone,
    )


def _compose_zoned_ambiguous(**kwargs):
    x = _zoned_ambiguous_vector()
    parts = mt.time_components(
        x,
        d=mt.lin("day"),
        h=mt.cyc("hour", "day"),
        m=mt.cyc("minute", "hour"),
    )
    offset = kwargs.pop("offset", None)
    if offset == "duration":
        offset = mt.tz_offset(x)
    return mt.time_compose(parts["d"], parts["h"], parts["m"], offset=offset, **kwargs)


def _compose_zoned_ambiguous_earliest():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return _compose_zoned_ambiguous()


def _compose_zoned_ambiguous_reject():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return _compose_zoned_ambiguous(on_ambiguous="reject")


def _compose_zoned_root_absolute():
    x = _zoned_ambiguous_vector()
    parts = mt.time_components(
        x,
        h=mt.lin("hour"),
        m=mt.cyc("minute", "hour"),
    )
    return mt.time_compose(parts["h"], parts["m"])


def _compose_zoned_free():
    x = _zoned_ambiguous_vector()
    parts = mt.time_components(
        x,
        d=mt.lin("day"),
        h=mt.cyc("hour", "day"),
        m=mt.cyc("minute", "hour"),
    )
    return mt.time_compose(parts["h"], parts["m"])


def _compose_zoned_gap(**kwargs):
    mel = "Australia/Melbourne"
    cal = mt.cal_gregorian
    day = mt.time_components(
        mt.date("2025-10-05", tz=mel), d=mt.lin("day")
    )["d"]
    hu = mt.Unit("hour", 1, cal, mel)
    du = mt.Unit("day", 1, cal, mel)
    mu = mt.Unit("minute", 1, cal, mel)
    return mt.time_compose(
        day,
        mt.cyc(hu, du, 3),
        mt.cyc(mu, hu, 31),
        **kwargs,
    )


def _compose_tagged():
    parts = mt.time_components(
        mt.date(dt.date(2024, 3, 15)),
        yr=mt.lin("year"),
        mth=mt.cyc("month", "year"),
        dom=mt.cyc("day", "month"),
    )
    return mt.time_compose(parts["yr"], parts["mth"], parts["dom"])


@pytest.mark.parametrize("case", FIXTURES["compose"], ids=lambda c: c["name"])
def test_compose(case):
    actual = COMPOSE_INPUTS[case["name"]]()
    _assert_values(actual.as_numeric(), _expected_values(case))
    _assert_formatted(actual.format(), case["formatted"])
    assert actual.chronon.name == case["chronon"]["name"]
    assert float(actual.chronon.n) == float(case["chronon"]["n"])
    if case["cycle"] is None:
        assert actual.cycle is None
    else:
        assert actual.cycle is not None
        assert actual.cycle.name == case["cycle"]["name"]
        assert float(actual.cycle.n) == float(case["cycle"]["n"])


def test_components_and_compose_python_api():
    mixed = mt.mixtime(
        mt.yearmonth(["2026-02", "2026-03"]),
        mt.date([dt.date(2026, 2, 14), dt.date(2026, 3, 15)]),
    )
    components = mt.time_components(
        mixed, yr=mt.lin("year"), mth=mt.cyc("month", "year")
    )
    assert isinstance(components["yr"], mt.Mixtime)
    assert components["yr"].format() == ["2026", "2026", "2026", "2026"]
    assert components["mth"].format() == ["Feb", "Mar", "Feb", "Mar"]

    composed = mt.time_compose(
        mt.lin("year", [1980, 1981]), mt.cyc("month", "year", 3)
    )
    assert composed.format() == ["1980 Mar", "1981 Mar"]

    with pytest.raises(ValueError, match="Invalid position"):
        mt.time_compose(mt.lin("year", 1980), mt.cyc("month", "year", 13))
    with pytest.raises(ValueError, match="without a lin\\(\\) component"):
        mt.time_compose(mt.cyc("day", "month", 15), mt.cyc("month", "year", 3))
    # Fixed-length cyclical chains still compose without a linear anchor.
    composed_fixed = mt.time_compose(
        mt.cyc("month", "quarter", 3), mt.cyc("quarter", "year", 1)
    )
    assert composed_fixed.format() == ["Mar"]
    with pytest.raises(ValueError, match="at least one component"):
        mt.time_components(mt.date("2024-01-01"))
    with pytest.raises(TypeError, match="need values"):
        mt.time_compose(mt.lin("year"))


FIXED_CARDINALITY_INPUTS = {
    "month_year": lambda: mt.chronon_cardinality_is_fixed(
        mt.cal_gregorian.month, mt.cal_gregorian.year
    ),
    "day_month": lambda: mt.chronon_cardinality_is_fixed(
        mt.cal_gregorian.day, mt.cal_gregorian.month
    ),
    "day_hour": lambda: mt.chronon_cardinality_is_fixed(
        mt.cal_gregorian.day, mt.cal_gregorian.hour
    ),
    "week_year": lambda: mt.chronon_cardinality_is_fixed(
        mt.cal_gregorian.week, mt.cal_gregorian.year
    ),
    "second_day": lambda: mt.chronon_cardinality_is_fixed(
        mt.cal_gregorian.second, mt.cal_gregorian.day
    ),
}


@pytest.mark.parametrize(
    "case", FIXTURES["fixed_cardinality"], ids=lambda c: c["name"]
)
def test_fixed_cardinality(case):
    assert FIXED_CARDINALITY_INPUTS[case["name"]]() is case["result"]


ALIGN_DISCRETE_INPUTS = {
    "mixed": lambda: mt.mixtime(
        mt.yearmonth("2024-01"),
        mt.date("2024-01-31"),
        mt.year("2024"),
    )
}


@pytest.mark.parametrize(
    "case", FIXTURES["align_discrete"], ids=lambda c: c["name"]
)
def test_align_discrete(case):
    x = ALIGN_DISCRETE_INPUTS[case["name"]]()
    _assert_formatted(x.format(), case["formatted"])
    _assert_formatted(x.sort().format(), case["default"])
    _assert_formatted(x.sort(align_discrete=0).format(), case["zero"])
    _assert_formatted(x.sort(align_discrete=1).format(), case["one"])


GRANULE_INPUTS = {
    "yearmonth_date": lambda: (
        mt.yearmonth("2024-01"),
        mt.date("2024-01-01"),
    ),
    "week_month": lambda: (
        mt.yearweek("2024-W01"),
        mt.yearmonth("2024-01"),
    ),
    "week_hour": lambda: (
        mt.yearweek("2024-W01"),
        mt.linear_time(1, "hour"),
    ),
    "second_minute": lambda: (
        mt.linear_time(1, "second"),
        mt.linear_time(1, "minute"),
    ),
    "year_quarter": lambda: (
        mt.year("2024"),
        mt.yearquarter("2024-Q1"),
    ),
    "month_2_3": lambda: (
        mt.cal_gregorian.month(2),
        mt.cal_gregorian.month(3),
    ),
    "year_2_month": lambda: (
        mt.cal_gregorian.year(2),
        mt.cal_gregorian.month(1),
    ),
    "week_day": lambda: (
        mt.yearweek("2024-W01"),
        mt.date("2024-01-01"),
    ),
    "year_week": lambda: (
        mt.year("2024"),
        mt.yearweek("2024-W01"),
    ),
}


def _assert_unit(actual, expected):
    assert actual.name == expected["name"]
    assert float(actual.n) == float(expected["n"])


def test_chronon_common_is_deprecated_alias():
    with pytest.warns(DeprecationWarning, match="chronon_glb"):
        unit = mt.chronon_common(
            mt.yearmonth("2024-01"), mt.date("2024-01-01")
        )
    assert unit.name == "day"
    assert mt.cal_gregorian.month(3.0).n == 3
    assert isinstance(mt.cal_gregorian.month(3.0).n, int)


@pytest.mark.parametrize("case", FIXTURES["granules"], ids=lambda c: c["name"])
def test_chronon_bounds(case):
    inputs = GRANULE_INPUTS[case["name"]]()
    _assert_unit(mt.chronon_glb(*inputs), case["glb"])
    if case["lub"] is None:
        with pytest.raises(ValueError, match="common coarser chronon"):
            mt.chronon_lub(*inputs)
    else:
        _assert_unit(mt.chronon_lub(*inputs), case["lub"])


@pytest.mark.parametrize("case", FIXTURES["circsum"], ids=lambda c: c["name"])
def test_circsum(case):
    result = mt.circsum(case["x"], case["size"], case["step"])
    _assert_values(result, case["result"])


def test_circsum_default_step_and_chronon_helpers():
    _assert_values(mt.circsum([1, 2, 3, 4, 5], 3), [6, 10, 9, 8, 12])

    mixed = mt.mixtime(mt.yearmonth("2024-01"), mt.date("2024-01-01"))
    _assert_unit(mt.chronon_glb(mixed), {"name": "day", "n": 1})
    _assert_unit(mt.chronon_lub(mixed), {"name": "month", "n": 1})
    with pytest.warns(DeprecationWarning, match="chronon_glb"):
        _assert_unit(mt.chronon_common(mixed), {"name": "day", "n": 1})

    _assert_unit(
        mt.chronon_glb(mt.yearmonth("2024-01"), ptype="day"),
        {"name": "day", "n": 1},
    )
    _assert_unit(
        mt.chronon_lub(mt.yearmonth("2024-01"), ptype="year"),
        {"name": "year", "n": 1},
    )
    with pytest.raises(ValueError, match="at least one chronon"):
        mt.chronon_glb()
    with pytest.raises(ValueError, match="at least one chronon"):
        mt.chronon_lub()


# -- Python API behaviours not directly represented in the R fixture --------


def test_indexing_returns_length_one_vectors():
    x = mt.yearmonth(["2024-01", "2024-02"])
    assert len(x[0]) == 1
    assert x[0].format() == ["2024 Jan"]
    assert x[-1].format() == ["2024 Feb"]

    assert x[[1, 0]].format() == ["2024 Feb", "2024 Jan"]
    assert x[(1, 0)].format() == ["2024 Feb", "2024 Jan"]
    assert x[np.array([True, False])].format() == ["2024 Jan"]
    with pytest.raises(IndexError, match="boolean index"):
        x[np.array([True, False, True])]


def test_time_vector_take_and_fill():
    x = mt.yearmonth(["2024-01", "2024-02"])

    assert x.take([1, 0]).format() == ["2024 Feb", "2024 Jan"]
    assert x.take([1, 0]).chronon.name == "month"

    filled = x.take([1, -1], allow_fill=True)
    assert filled.format() == ["2024 Feb", "NA"]
    assert filled.isna().tolist() == [False, True]
    assert filled.chronon.name == "month"
    assert filled.discrete is True

    # An explicit fill value must share the vector's chronon metadata.
    with pytest.raises(ValueError, match="chronon metadata"):
        x.take(
            [0, -1],
            allow_fill=True,
            fill_value=mt.date("2024-01-01").scalar(0),
        )

    empty = mt.yearmonth([])
    # R stores empty time vectors as integer, so they default to discrete.
    assert empty.discrete is True
    assert empty.take([-1, -1], allow_fill=True).format() == ["NA", "NA"]
    filled_empty = empty.take(
        [-1, -1],
        allow_fill=True,
        fill_value=mt.yearmonth("2024-01").scalar(0),
    )
    assert filled_empty.format() == ["2024 Jan", "2024 Jan"]
    assert filled_empty.discrete is True
    with pytest.raises(IndexError, match="empty TimeVector"):
        empty.take([0], allow_fill=True)


def test_scalar_access_preserves_metadata():
    x = mt.yearmonth(["2024-01", "2024-02"])
    scalar = x.scalar(0)
    assert isinstance(scalar, mt.TimeScalar)
    assert scalar.format() == "2024 Jan"
    assert scalar.chronon.name == "month"
    assert scalar.kind == "linear"
    assert scalar.discrete is True
    # Existing extraction behavior is intentionally unchanged.
    assert x[0].format() == ["2024 Jan"]

    cyclical = mt.month_of_year(["2024-01-15"]).scalar(0)
    assert cyclical.kind == "cyclical"
    assert cyclical.cycle is not None
    assert cyclical.cycle.name == "year"

    duration = mt.days(2).scalar(0)
    assert duration.kind == "duration"
    assert duration.format() == "2.0 days"


def test_missing_scalars_and_masks():
    x = mt.date(["2024-01-01", None])
    assert x.isna().tolist() == [False, True]
    assert x.notna().tolist() == [True, False]
    assert x.scalar(1).isna()
    assert x.scalar(1).format() == "NA"
    assert mt.TimeScalar.missing(x.scalar(0)).format() == "NA"
    assert x.scalar(0) == x.scalar(0)
    assert hash(x.scalar(0)) == hash(x.scalar(0))
    assert x.scalar(0) != x.scalar(1)


def test_time_scalar_ordering_uses_interval_semantics():
    month = mt.yearmonth("2024-01").scalar(0)
    day = mt.date("2023-12-31").scalar(0)

    assert day < month
    assert month > day
    assert not month < day
    assert not day > month

    # Equality stays metadata-strict for pandas factorization and joins.
    assert month != mt.date("2024-01-01").scalar(0)

    missing = mt.TimeScalar.missing(month)
    assert not missing < month
    assert not missing >= month


def test_mixed_scalar_take_and_shift():
    m = mt.mixtime(
        mt.yearmonth(["2024-01", "2024-02"]),
        mt.date(["2024-03-01", None]),
    )
    assert m.scalar(1).chronon.name == "month"
    assert m.scalar(2).chronon.name == "day"
    assert m.isna().tolist() == [False, False, False, True]
    assert (m == m).tolist() == [True, True, True, True]
    assert (m != m).tolist() == [False, False, False, False]

    taken = m.take([2, -1, 0], allow_fill=True)
    assert taken.format() == ["2024-03-01", "NA", "2024 Jan"]
    assert [part.chronon.name for part in taken.parts] == ["day", "month"]
    assert taken.scalar(1).isna()
    assert taken.scalar(1).chronon.name == "month"

    shifted = mt.mixtime(
        mt.yearmonth(["2024-01", "2024-02"]),
        mt.yearmonth(["2024-03"]),
    ) + mt.months(1)
    assert shifted.format() == ["2024 Feb", "2024 Mar", "2024 Apr"]


def test_mixed_indexing_including_negative_index():
    m = mt.mixtime(mt.yearmonth(["2024-01"]), mt.yearquarter(["2024-Q2"]))
    assert m[0].format() == ["2024 Jan"]
    assert m[-1].format() == ["2024 Q2"]
    assert m[1:].format() == ["2024 Q2"]

    many = mt.mixtime(
        mt.yearmonth(["2024-01", "2024-02"]),
        mt.date(["2024-03-01"]),
    )
    assert many[[2, 0]].format() == ["2024-03-01", "2024 Jan"]
    assert many[np.array([True, False, True])].format() == [
        "2024 Jan",
        "2024-03-01",
    ]
    with pytest.raises(IndexError, match="boolean index"):
        many[np.array([True, False])]


def test_format_tokens():
    x = mt.yearmonth(["2024-01", "2024-02"])
    assert x.format("%Y-%m") == ["2024-01", "2024-02"]
    assert x.format("{lin(year)}-{cyc(month,year)}") == ["2024-Jan", "2024-Feb"]
    assert x.format("%%Y") == ["%Y", "%Y"]
    assert mt.yearweek("2024-W03").format("%Y-%m-%d") == ["2024-01-18"]


def test_arithmetic_and_comparison():
    x = mt.yearmonth(["2024-01", "2024-02"])
    y = x + mt.months(1)
    assert y.format() == ["2024 Feb", "2024 Mar"]
    assert np.array_equal(y > x, [True, True])
    assert np.array_equal(y - mt.months(1) == x, [True, True])


def test_unary_minus_only_applies_to_durations():
    negated = -mt.days(3)
    assert negated.format() == ["-3.0 days"]
    assert negated.discrete is False

    with pytest.raises(TypeError, match="unary -"):
        -mt.date("2024-01-01")
    with pytest.raises(TypeError, match="unary -"):
        -mt.yearmonth("2024-01")


def test_timezone_aware_datetime():
    x = mt.datetime("2024-01-15 12:34:56+00:00", tz="UTC")
    assert x.format() == ["2024-01-15 12:34:56"]


def test_non_utc_datetime_format_includes_abbreviation():
    x = mt.datetime("2024-01-15 12:34:56", tz="America/New_York")
    assert x.format() == ["2024-01-15 12:34:56 EST"]


def test_fractional_calendar_shifts_are_explicitly_unsupported():
    with pytest.raises(NotImplementedError, match="fractional month"):
        mt.date("2024-01-31") + mt.months(1.5)
    with pytest.raises(NotImplementedError, match="fractional month"):
        mt.datetime("2024-01-31 09:30:00", tz="America/New_York") + mt.quarters(0.5)


def test_offset_date_strings_convert_to_requested_timezone():
    assert mt.date("2024-01-15T23:00:00-05:00").format() == ["2024-01-16"]
    assert mt.date(
        "2024-01-15T23:00:00-05:00", tz="America/New_York"
    ).format() == ["2024-01-15 EST"]
    assert mt.yearweek("2024-01-15T23:00:00-05:00").format() == ["2024 W03"]


METADATA_INPUTS = {
    "yearmonth": lambda: mt.yearmonth("2024-01"),
    "yearquarter": lambda: mt.yearquarter("2024-Q1"),
    "yearweek": lambda: mt.yearweek("2024-W03"),
    "date": lambda: mt.date("2024-01-15"),
    "datetime": lambda: mt.datetime("2024-01-15 12:00:00", tz="UTC"),
    "month_of_year": lambda: mt.month_of_year(dt.date(2024, 1, 15)),
    "day_of_week": lambda: mt.day_of_week(dt.date(2024, 1, 15)),
    "time_of_day": lambda: mt.time_of_day(
        dt.datetime(2024, 1, 15, 12, 34, 56, tzinfo=ZoneInfo("UTC"))
    ),
    "duration_months": lambda: mt.months(2),
    "mixed": lambda: mt.mixtime(
        mt.yearmonth("2024-01"), mt.date("2024-01-15"), mt.months(2)
    ),
}


def _unit_text(unit):
    return "NA" if unit is None else repr(unit)


@pytest.mark.parametrize("case", FIXTURES["metadata"], ids=lambda c: c["name"])
def test_metadata(case):
    x = METADATA_INPUTS[case["name"]]()
    chronon = mt.time_chronon(x)
    if isinstance(chronon, list):
        assert [_unit_text(unit) for unit in chronon] == _listify(
            case["chronon"]
        )
    else:
        assert [_unit_text(chronon)] == _listify(case["chronon"])

    cycle = mt.time_cycle(x)
    if isinstance(cycle, list):
        assert [_unit_text(unit) for unit in cycle] == _listify(case["cycle"])
    else:
        assert [_unit_text(cycle)] == _listify(case["cycle"])

    calendar = mt.time_calendar(x)
    assert not isinstance(calendar, list)
    # Python has one Gregorian calendar with a week unit rather than R's
    # separate cal_isoweek calendar.
    expected_calendar = (
        "gregorian" if case["calendar"] == "isoweek" else case["calendar"]
    )
    assert calendar.name == expected_calendar
    assert mt.is_mixtime(x) is (case["name"] == "mixed")


def test_metadata_accepts_python_temporal_values():
    assert mt.time_chronon(dt.date(2024, 1, 15)) == mt.cal_gregorian.day
    assert (
        mt.time_chronon(dt.datetime(2024, 1, 15))
        == mt.cal_gregorian.second
    )
    assert mt.time_cycle(dt.date(2024, 1, 15)) is None
    assert mt.time_calendar(dt.date(2024, 1, 15)) is mt.cal_gregorian
    unit = mt.cal_gregorian.month(3)
    assert mt.time_chronon(unit) == unit
    assert mt.time_cycle(unit) is None
    assert mt.time_calendar(unit) is mt.cal_gregorian
    assert mt.is_mixtime(unit) is False


TIMEZONE_INPUTS = {
    "naive_datetime": lambda: mt.datetime("2024-01-15 12:00:00"),
    "utc_datetime": lambda: mt.datetime("2024-01-15 12:00:00", tz="UTC"),
    "ny_winter_datetime": lambda: mt.datetime(
        "2024-01-15 12:00:00", tz="America/New_York"
    ),
    "ny_summer_datetime": lambda: mt.datetime(
        "2024-07-15 12:00:00", tz="America/New_York"
    ),
    "sydney_datetime": lambda: mt.datetime(
        "2024-01-15 12:00:00", tz="Australia/Sydney"
    ),
    "naive_date": lambda: mt.date("2024-01-15"),
    "ny_date": lambda: mt.date("2024-01-15", tz="America/New_York"),
    "ny_yearmonth": lambda: mt.yearmonth(
        "2024-01", tz="America/New_York"
    ),
    "ny_yearquarter": lambda: mt.yearquarter(
        "2024-Q1", tz="America/New_York"
    ),
    "ny_year": lambda: mt.year("2024", tz="America/New_York"),
    "ny_week": lambda: mt.yearweek(
        "2024-W03", tz="America/New_York"
    ),
    "ny_hour": lambda: mt.linear_time(
        1, mt.cal_gregorian.hour(1, tz="America/New_York")
    ),
    "kolkata_hour": lambda: mt.linear_time(
        473695, mt.cal_gregorian.hour(1, tz="Asia/Kolkata")
    ),
    "st_johns_hour": lambda: mt.linear_time(
        473703, mt.cal_gregorian.hour(1, tz="America/St_Johns")
    ),
    "kathmandu_minute": lambda: mt.linear_time(
        28421655, mt.cal_gregorian.minute(1, tz="Asia/Kathmandu")
    ),
    "mixed": lambda: mt.mixtime(
        mt.datetime("2024-01-15 12:00:00", tz="America/New_York"),
        mt.date("2024-01-15", tz="America/New_York"),
        mt.yearmonth("2024-01", tz="America/New_York"),
    ),
}


@pytest.mark.parametrize("case", FIXTURES["timezones"], ids=lambda c: c["name"])
def test_timezones(case):
    x = TIMEZONE_INPUTS[case["name"]]()
    assert mt.tz_name(x) == _listify(case["tz_name"])
    assert mt.tz_abbreviation(x) == _listify(case["abbreviation"])

    offset = mt.tz_offset(x)
    if isinstance(offset, mt.Mixtime):
        _assert_values(
            np.concatenate([part.values for part in offset.parts]),
            _listify(case["offset_values"]),
        )
    else:
        _assert_values(offset.values, _listify(case["offset_values"]))
        assert offset.chronon.name == case["offset_chronon"]["name"]
        assert float(offset.chronon.n) == float(case["offset_chronon"]["n"])
    _assert_formatted(offset.format(), case["offset_formatted"])


TIMEZONE_FORMAT_INPUTS = {
    "zoned_datetime_custom": lambda: mt.datetime(
        ["2024-03-10 01:30:00", "2024-03-10 03:30:00"],
        tz="America/New_York",
    ),
    "zoned_date_custom": lambda: mt.date(
        "2024-01-15", tz="America/New_York"
    ),
}


@pytest.mark.parametrize(
    "case", FIXTURES["timezone_formats"], ids=lambda c: c["name"]
)
def test_timezone_format_tokens(case):
    x = TIMEZONE_FORMAT_INPUTS[case["name"]]()
    _assert_formatted(x.format(case["format"]), case["formatted"])


def test_compose_timezone_warnings_and_errors():
    x = _zoned_ambiguous_vector()
    parts = mt.time_components(
        x,
        d=mt.lin("day"),
        h=mt.cyc("hour", "day"),
        m=mt.cyc("minute", "hour"),
    )
    with pytest.warns(UserWarning, match="ambiguous in time zone"):
        earliest = mt.time_compose(parts["d"], parts["h"], parts["m"])
    assert earliest.format() == [
        "2026-04-05 02:30 AEDT",
        "2026-04-05 02:30 AEDT",
    ]
    with pytest.warns(UserWarning, match="replaced with `NA`"):
        rejected = mt.time_compose(
            parts["d"], parts["h"], parts["m"], on_ambiguous="reject"
        )
    assert rejected.format() == ["NA", "NA"]
    with pytest.raises(ValueError, match="ambiguous in time zone"):
        mt.time_compose(
            parts["d"], parts["h"], parts["m"], on_ambiguous="error"
        )
    with pytest.raises(ValueError, match="doesn't match the UTC offset"):
        mt.time_compose(
            parts["d"], parts["h"], parts["m"], offset=mt.hours(5)
        )
    with pytest.raises(ValueError, match="duration of fixed length"):
        mt.time_compose(
            parts["d"], parts["h"], parts["m"], offset=mt.months(1)
        )
    with pytest.raises(ValueError, match="time zone aware"):
        mt.time_compose(
            mt.lin("year", 1980),
            mt.cyc("month", "year", 3),
            offset=mt.hours(10),
        )


TRANSITION_INPUTS = {
    "ny_2024": lambda: (
        dt.datetime(2024, 1, 1, tzinfo=ZoneInfo("America/New_York")),
        dt.datetime(2024, 12, 31, tzinfo=ZoneInfo("America/New_York")),
    ),
    "london_2024": lambda: (
        dt.datetime(2024, 1, 1, tzinfo=ZoneInfo("Europe/London")),
        dt.datetime(2024, 12, 31, tzinfo=ZoneInfo("Europe/London")),
    ),
    "utc_2024": lambda: (
        dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc),
        dt.datetime(2024, 12, 31, tzinfo=dt.timezone.utc),
    ),
}


@pytest.mark.parametrize(
    "case", FIXTURES["transitions"], ids=lambda c: c["name"]
)
def test_tz_transitions(case):
    start, end = TRANSITION_INPUTS[case["name"]]()
    result = mt.tz_transitions(start, end)
    assert set(result) == {"time", "offset_before", "offset_after"}
    _assert_values(result["time"].values, _listify(case["time"]))
    _assert_values(
        result["offset_before"].values, _listify(case["offset_before"])
    )
    _assert_values(
        result["offset_after"].values, _listify(case["offset_after"])
    )
    assert result["time"].discrete is False
    assert result["time"].timezone == "UTC"
    assert result["offset_before"].chronon.name == "second"
    assert result["offset_after"].chronon.name == "second"
    assert result["offset_before"].chronon.timezone == "UTC"
    assert result["offset_after"].chronon.timezone == "UTC"
    assert result["offset_before"].timezone == "UTC"
    assert result["offset_after"].timezone == "UTC"


def test_timezone_helpers_accept_python_temporal_values():
    aware = dt.datetime(
        2024, 1, 15, 12, tzinfo=ZoneInfo("America/New_York")
    )
    assert mt.tz_name(aware) == ["America/New_York"]
    assert mt.tz_abbreviation(aware) == ["EST"]
    assert mt.tz_offset(aware).format() == ["-18000.0 seconds"]
    assert mt.tz_offset(dt.date(2024, 1, 15)).format() == ["0.0 days"]
    naive = dt.datetime(2024, 1, 15, 12)
    assert mt.tz_abbreviation(
        naive, tz="America/New_York"
    ) == ["EST"]
    assert mt.tz_offset(
        naive, tz="America/New_York"
    ).format() == ["-18000.0 seconds"]
    assert mt.tz_name(
        mt.cal_gregorian.hour(1, tz="America/New_York")
    ) == "America/New_York"


def test_tz_transitions_accept_time_vectors():
    start = mt.datetime("2024-01-01", tz="America/New_York")
    end = mt.datetime("2024-12-31", tz="America/New_York")
    result = mt.tz_transitions(start, end)
    assert result["time"].format() == [
        "2024-03-10 07:00:00 0.0%",
        "2024-11-03 06:00:00 0.0%",
    ]


def test_tz_transitions_accept_naive_values_with_explicit_tz():
    result = mt.tz_transitions(
        dt.datetime(2024, 1, 1),
        dt.datetime(2024, 12, 31),
        tz="America/New_York",
    )
    assert result["time"].values.tolist() == [1710054000.0, 1730613600.0]


def test_pandas_extension_series_roundtrip():
    pd = pytest.importorskip("pandas")

    x = mt.yearmonth(["2024-01", "2024-02"])
    series = x.to_pandas_series(name="when")

    assert series.dtype == mt.MixtimeDtype()
    assert isinstance(series.array, mt.MixtimeArray)
    assert series.name == "when"
    assert series.iloc[0] == x.scalar(0)
    assert [value.format() for value in series] == ["2024 Jan", "2024 Feb"]
    assert series.isna().tolist() == [False, False]

    constructed = pd.Series(mt.MixtimeArray(x))
    assert constructed.dtype == mt.MixtimeDtype()
    assert [value.format() for value in constructed] == ["2024 Jan", "2024 Feb"]

    explicit = pd.Series([x.scalar(0), x.scalar(1)], dtype=mt.MixtimeDtype())
    assert explicit.dtype == mt.MixtimeDtype()
    assert explicit.iloc[1] == x.scalar(1)


def test_pandas_extension_arrow_and_parquet_roundtrip(tmp_path):
    pd = pytest.importorskip("pandas")
    pa = pytest.importorskip("pyarrow")

    values = mt.mixtime(
        mt.yearmonth(["2024-01", "2024-02"]),
        mt.date(["2024-03-01", None]),
    )
    series = values.to_pandas_series(name="when")

    arrow = pa.array(series.array)
    assert pa.types.is_struct(arrow.type)
    rows = arrow.to_pylist()
    assert rows[0]["chronon_name"] == "month"
    assert rows[2]["chronon_name"] == "day"
    assert rows[3]["value"] is None

    restored_array = mt.MixtimeDtype().__from_arrow__(arrow)
    assert isinstance(restored_array, mt.MixtimeArray)
    _assert_formatted(
        [value.format() for value in restored_array], values.format()
    )

    path = tmp_path / "mixtime.parquet"
    pd.DataFrame({"when": series, "value": [1, 2, 3, 4]}).to_parquet(path)
    restored = pd.read_parquet(path)
    assert restored["when"].dtype == mt.MixtimeDtype()
    assert isinstance(restored["when"].array, mt.MixtimeArray)
    _assert_formatted(
        [value.format() for value in restored["when"]], values.format()
    )
    assert [
        part.chronon.name for part in restored["when"].array._data.parts
    ] == ["month", "day"]
    assert restored["when"].isna().tolist() == [False, False, False, True]


def test_pandas_extension_arrow_preserves_metadata():
    pytest.importorskip("pandas")
    pa = pytest.importorskip("pyarrow")

    values = mt.mixtime(
        mt.datetime(["2024-07-15 12:00:00", None], tz="America/New_York"),
        mt.month_of_year(["2024-01-15", "2024-06-15"]),
        mt.months([1, 2]),
    )
    restored = mt.MixtimeDtype().__from_arrow__(pa.array(mt.MixtimeArray(values)))
    _assert_formatted(
        [value.format() for value in restored], values.format()
    )
    parts = restored._data.parts
    assert parts[0].chronon.name == "second"
    assert parts[0].timezone == "America/New_York"
    assert parts[1].kind == "cyclical"
    assert parts[1].cycle is not None and parts[1].cycle.name == "year"
    assert parts[2].kind == "duration"

    split = mt.mixtime(
        mt.date(["2024-01-01"]),
        mt.yearmonth([None]),
        mt.date(["2024-01-02"]),
    )
    restored_split = mt.MixtimeDtype().__from_arrow__(
        pa.array(mt.MixtimeArray(split))
    )
    assert [part.chronon.name for part in restored_split._data.parts] == [
        "day",
        "month",
        "day",
    ]


def test_pandas_mixed_extension_dataframe():
    pd = pytest.importorskip("pandas")

    m = mt.mixtime(
        mt.yearmonth(["2024-01", "2024-02"]),
        mt.date(["2024-03-01", None]),
    )
    series = m.to_pandas_series()
    assert series.dtype == mt.MixtimeDtype()
    assert series.iloc[1].chronon.name == "month"
    assert series.iloc[2].chronon.name == "day"
    assert series.iloc[3].isna()

    frame = pd.DataFrame({"when": series, "value": [1, 2, 3, 4]})
    assert frame["when"].dtype == mt.MixtimeDtype()
    assert frame["when"].iloc[2].format() == "2024-03-01"
    assert frame["when"].isna().tolist() == [False, False, False, True]


def test_pandas_mixed_sort_filter_and_between():
    pd = pytest.importorskip("pandas")

    m = mt.mixtime(
        mt.yearmonth(["2024-01", "2024-02"]),
        mt.year(["2024", "2025"]),
    )
    series = m.to_pandas_series(name="when")

    assert [value.format() for value in series.sort_values()] == [
        "2024 Jan",
        "2024 Feb",
        "2024",
        "2025",
    ]
    assert [value.format() for value in series.sort_values(ascending=False)] == [
        "2025",
        "2024",
        "2024 Feb",
        "2024 Jan",
    ]

    lower = mt.yearmonth("2024-01").scalar(0)
    upper = mt.yearmonth("2024-02").scalar(0)
    mask = series.between(lower, upper)
    assert mask.tolist() == [True, True, False, False]
    assert [value.format() for value in series[mask]] == ["2024 Jan", "2024 Feb"]
    assert series.array.between(lower, upper).tolist() == [True, True, False, False]
    assert (
        series.between(lower, upper, inclusive="neither").tolist()
        == [False, False, False, False]
    )

    frame = pd.DataFrame({"when": series, "value": [1, 2, 3, 4]})
    assert [
        value.format() for value in frame.sort_values("when")["when"]
    ] == ["2024 Jan", "2024 Feb", "2024", "2025"]
    assert [value.format() for value in frame[frame["when"] >= upper]["when"]] == [
        "2024 Feb",
        "2025",
    ]


def test_pandas_mixed_min_max_and_arg_reductions():
    pd = pytest.importorskip("pandas")

    m = mt.mixtime(
        mt.yearmonth(["2024-01", "2024-02"]),
        mt.year(["2024", "2025"]),
    )
    series = m.to_pandas_series()

    assert series.min().format() == "2024 Jan"
    assert series.max().format() == "2025"
    assert series.idxmin() == 0
    assert series.idxmax() == 3
    assert series.array.argmin() == 0
    assert series.array.argmax() == 3

    assert [value.format() for value in series.array.nsmallest(2)] == [
        "2024 Jan",
        "2024 Feb",
    ]
    assert [value.format() for value in series.array.nlargest(2)] == [
        "2025",
        "2024",
    ]

    with_missing = mt.mixtime(
        mt.yearmonth(["2024-01", None]), mt.year(["2024"])
    ).to_pandas_series()
    assert with_missing.isna().tolist() == [False, True, False]
    assert with_missing.min().format() == "2024 Jan"
    assert with_missing.min(skipna=False).isna()
    assert with_missing.sort_values().isna().tolist() == [False, False, True]
    assert (with_missing == with_missing).tolist() == [True, True, True]


def test_pandas_mixed_groupby_merge_and_concat():
    pd = pytest.importorskip("pandas")

    m = mt.mixtime(
        mt.yearmonth(["2024-01", "2024-02"]),
        mt.year(["2024", "2025"]),
    )
    series = m.to_pandas_series(name="when")
    frame = pd.DataFrame({"when": series, "value": [1, 2, 3, 4]})

    grouped = frame.groupby("when", sort=False)["value"].sum()
    assert grouped.tolist() == [1, 2, 3, 4]
    assert [value.format() for value in grouped.index] == [
        "2024 Jan",
        "2024 Feb",
        "2024",
        "2025",
    ]

    left = pd.DataFrame({"when": series, "left": [1, 2, 3, 4]})
    right = pd.DataFrame({"when": series, "right": [5, 6, 7, 8]})
    merged = left.merge(right, on="when").sort_values("left")
    assert merged["left"].tolist() == [1, 2, 3, 4]
    assert merged["right"].tolist() == [5, 6, 7, 8]
    assert merged["when"].dtype == mt.MixtimeDtype()

    concatenated = pd.concat([series, series], ignore_index=True)
    assert concatenated.dtype == mt.MixtimeDtype()
    assert len(concatenated) == 8
    assert len(pd.concat([series, series]).drop_duplicates()) == 4
    assert len(series.unique()) == 4


def test_pandas_cyclical_sort_and_between():
    pd = pytest.importorskip("pandas")

    cyc = mt.mixtime(
        mt.month_of_year(["2024-12-15", "2025-01-15", "2024-06-15"]),
        mt.month_of_year(["2024-03-15"]),
    )
    series = cyc.to_pandas_series()

    assert [value.format() for value in series.sort_values()] == [
        "Jan",
        "Mar",
        "Jun",
        "Dec",
    ]
    assert series.min().format() == "Jan"
    assert series.max().format() == "Dec"
    assert series.between(
        mt.month_of_year(["2024-01-15"]).scalar(0),
        mt.month_of_year(["2024-03-15"]).scalar(0),
    ).tolist() == [False, True, False, True]


def test_pandas_extension_duration_arithmetic():
    pd = pytest.importorskip("pandas")

    values = mt.mixtime(
        mt.yearmonth(["2024-01", "2024-02"]),
        mt.date(["2024-01-31"]),
    )
    series = values.to_pandas_series()

    shifted = series + mt.months(1)
    assert shifted.dtype == mt.MixtimeDtype()
    _assert_formatted(
        [value.format() for value in shifted],
        ["2024 Feb", "2024 Mar", "2024-02-29"],
    )

    restored = shifted - mt.months(1)
    assert restored.dtype == mt.MixtimeDtype()
    # Month-end clamping is not reversible: 2024-02-29 - months(1) is
    # 2024-01-29, not the original 2024-01-31.
    _assert_formatted(
        [value.format() for value in restored],
        ["2024 Jan", "2024 Feb", "2024-01-29"],
    )

    differences = series - series
    assert differences.dtype == mt.MixtimeDtype()
    _assert_formatted(
        [value.format() for value in differences],
        ["0.0 months", "0.0 months", "0.0 days"],
    )


def test_pandas_extension_scalar_minus_series():
    pd = pytest.importorskip("pandas")

    months = mt.yearmonth(["2024-01", "2024-02"]).to_pandas_series()
    first = months.iloc[0]

    reversed_diff = first - months
    assert reversed_diff.dtype == mt.MixtimeDtype()
    _assert_formatted(
        [value.format() for value in reversed_diff],
        ["0.0 months", "-1.0 months"],
    )
    _assert_formatted(
        [value.format() for value in months - first],
        ["0.0 months", "1.0 months"],
    )

    mixed = mt.mixtime(
        mt.date(["2024-01-05"]), mt.date(["2024-02-05"])
    ).to_pandas_series()
    left = mt.date("2024-01-01").scalar(0)
    _assert_formatted(
        [value.format() for value in left - mixed],
        ["-4.0 days", "-35.0 days"],
    )

    with pytest.raises(TypeError, match="duration"):
        mt.days(1).scalar(0) - months


def test_pandas_extension_string_conversion():
    pd = pytest.importorskip("pandas")

    values = mt.mixtime(
        mt.yearmonth(["2024-01", None]),
        mt.year(["2024"]),
    )
    series = values.to_pandas_series()

    text = series.astype(str)
    assert text.tolist()[0] == "2024 Jan"
    assert text.tolist()[2] == "2024"
    assert text.isna().tolist() == [False, True, False]

    string = series.astype("string")
    assert string.tolist()[0] == "2024 Jan"
    assert string.isna().tolist() == [False, True, False]

    unicode_array = series.array.astype("U")
    assert unicode_array.tolist() == ["2024 Jan", "NA", "2024"]
    assert series.astype("mixtime").dtype == mt.MixtimeDtype()


def test_pandas_extension_category_conversion():
    pd = pytest.importorskip("pandas")

    series = mt.mixtime(
        mt.yearmonth(["2024-01", None]),
        mt.date(["2024-03-01"]),
    ).to_pandas_series()

    categorical = series.astype("category")
    assert isinstance(categorical.dtype, pd.CategoricalDtype)
    assert categorical.dtype.categories.dtype == mt.MixtimeDtype()
    assert categorical.isna().tolist() == [False, True, False]
    assert [value.format() for value in categorical.dropna()] == [
        "2024 Jan",
        "2024-03-01",
    ]

    ordered = series.array.astype(
        pd.CategoricalDtype(
            categories=pd.Index(
                [series.iloc[0]], dtype=mt.MixtimeDtype()
            ),
            ordered=True,
        )
    )
    assert ordered.categories.dtype == mt.MixtimeDtype()
    assert ordered.isna().tolist() == [False, True, True]


def test_pandas_extension_take_concat_and_numpy():
    pd = pytest.importorskip("pandas")

    x = mt.date(["2024-01-01", None, "2024-01-02"])
    array = mt.MixtimeArray(x)
    taken = array.take([0, -1, 1], allow_fill=True)
    assert taken.isna().tolist() == [False, True, True]
    assert taken[0].format() == "2024-01-01"

    left = pd.Series(array)
    right = pd.Series(array)
    joined = pd.concat([left, right], ignore_index=True)
    assert joined.dtype == mt.MixtimeDtype()
    assert len(joined) == 6

    values = left.to_numpy()
    assert all(isinstance(value, mt.TimeScalar) for value in values)
    assert left.astype(object).iloc[0] == x.scalar(0)
    assert left.astype("mixtime").dtype == mt.MixtimeDtype()
    assert pd.array([x.scalar(0), x.scalar(2)], dtype="mixtime").dtype == mt.MixtimeDtype()

    filled = left.fillna(x.scalar(0))
    assert filled.isna().tolist() == [False, False, False]
    assert filled.iloc[1].format() == "2024-01-01"
    assert left.dropna().tolist() == [x.scalar(0), x.scalar(2)]
    assert left.where(left.notna(), x.scalar(0)).isna().tolist() == [
        False,
        False,
        False,
    ]


def test_pandas_extension_value_counts_honours_dropna():
    pytest.importorskip("pandas")

    series = mt.yearmonth(
        ["2024-01", "2024-02", None, "2024-02"]
    ).to_pandas_series()

    default = series.value_counts()
    assert default.tolist() == [2, 1]
    assert [value.format() for value in default.index] == [
        "2024 Feb",
        "2024 Jan",
    ]

    with_missing = series.value_counts(dropna=False)
    assert with_missing.tolist() == [2, 1, 1]
    assert with_missing.index.isna().tolist() == [False, False, True]

    normalized = series.value_counts(normalize=True)
    assert np.allclose(normalized.to_numpy(), [2 / 3, 1 / 3])


def test_pandas_extension_shift_and_diff():
    pd = pytest.importorskip("pandas")

    values = mt.yearmonth(["2024-01", "2024-02", "2024-04"])
    series = values.to_pandas_series()

    shifted = series.shift(1)
    assert shifted.dtype == mt.MixtimeDtype()
    assert shifted.isna().tolist() == [True, False, False]
    assert [part.chronon.name for part in shifted.array._data.parts] == [
        "month"
    ]
    assert shifted.iloc[1] == values.scalar(0)

    differences = series.diff()
    assert differences.dtype == mt.MixtimeDtype()
    assert differences.isna().tolist() == [True, False, False]
    _assert_formatted(
        [value.format() for value in differences],
        ["NA", "1.0 months", "2.0 months"],
    )

    mixed = mt.mixtime(
        mt.yearmonth(["2024-01", "2024-02"]),
        mt.date(["2024-03-01", "2024-04-01"]),
    ).to_pandas_series()
    mixed_shifted = mixed.shift(1)
    assert [part.chronon.name for part in mixed_shifted.array._data.parts] == [
        "month",
        "day",
    ]
    assert mixed_shifted.isna().tolist() == [True, False, False, False]

    discontinuous = mt.mixtime(
        mt.yearmonth(["2024-01", "2024-02"]),
        mt.year(["2024", "2025"]),
    ).to_pandas_series()
    with pytest.raises(ValueError, match="indeterminate"):
        discontinuous.diff()


def test_pandas_extension_json_and_csv_export():
    pd = pytest.importorskip("pandas")

    series = mt.mixtime(
        mt.yearmonth(["2024-01", None]),
        mt.date(["2024-03-01"]),
    ).to_pandas_series(name="t")

    assert series.to_json() == (
        '{"0":"2024 Jan","1":null,"2":"2024-03-01"}'
    )
    assert series.to_csv().splitlines() == [
        ",t",
        "0,2024 Jan",
        "1,",
        "2,2024-03-01",
    ]


def test_pandas_extension_interpolate_is_unsupported():
    pytest.importorskip("pandas")

    series = mt.yearmonth(["2024-01", None, "2024-03"]).to_pandas_series()
    with pytest.raises(NotImplementedError, match="interpolate"):
        series.interpolate()


def test_pandas_extension_quantile_is_unsupported():
    pytest.importorskip("pandas")

    series = mt.yearmonth(["2024-01", None, "2024-03"]).to_pandas_series()
    with pytest.raises(NotImplementedError, match="quantile"):
        series.quantile(0.5)


def test_pandas_extension_cumulative_min_max():
    pd = pytest.importorskip("pandas")

    values = mt.yearmonth(["2024-03", "2024-01", None, "2024-02"])
    series = values.to_pandas_series()

    cumulative_min = series.cummin()
    assert cumulative_min.dtype == mt.MixtimeDtype()
    assert [value.format() for value in cumulative_min] == [
        "2024 Mar",
        "2024 Jan",
        "NA",
        "2024 Jan",
    ]
    assert cumulative_min.isna().tolist() == [False, False, True, False]
    assert [part.chronon.name for part in cumulative_min.array._data.parts] == [
        "month"
    ]

    cumulative_max = series.cummax()
    assert [value.format() for value in cumulative_max] == [
        "2024 Mar",
        "2024 Mar",
        "NA",
        "2024 Mar",
    ]

    # skipna=False keeps the first missing value and poisons later results.
    assert [value.format() for value in series.cummin(skipna=False)] == [
        "2024 Mar",
        "2024 Jan",
        "NA",
        "NA",
    ]

    with pytest.raises(NotImplementedError, match="cumsum"):
        series.cumsum()


def test_pandas_is_optional():
    pytest.importorskip("pandas")
    x = mt.yearmonth(["2024-01", "2024-02"])
    assert list(x.to_pandas().astype(str)) == ["2024-01", "2024-02"]
    assert list(mt.date(["2024-01-15", "2024-02-29"]).to_pandas().astype(str)) == [
        "2024-01-15",
        "2024-02-29",
    ]
    assert list(
        mt.datetime(["2024-01-15 12:34:56"]).to_pandas().astype(str)
    ) == ["2024-01-15 12:34:56"]
    assert list(
        mt.yearweek(["2024-W01", "2024-W03"]).to_pandas().astype(str)
    ) == ["2024-01-01/2024-01-07", "2024-01-15/2024-01-21"]


def test_pandas_input_coercion():
    pd = pytest.importorskip("pandas")

    stamps = pd.to_datetime(["2024-01-15", "2024-02-29"])
    assert mt.date(pd.Series(stamps)).format() == ["2024-01-15", "2024-02-29"]
    assert mt.date(pd.DatetimeIndex(stamps)).format() == [
        "2024-01-15",
        "2024-02-29",
    ]
    assert mt.yearmonth(
        pd.Series(pd.period_range("2024-01", periods=2, freq="M"))
    ).format() == ["2024 Jan", "2024 Feb"]
    assert mt.yearmonth(pd.Series([1, 2])).values.tolist() == [1, 2]
    assert mt.yearmonth(pd.Series([1.5, 2.5])).discrete is False
    assert mt.date(pd.Series(["2024-01-15", None])).format() == [
        "2024-01-15",
        "NA",
    ]
    assert mt.date(pd.Series([pd.Timestamp("2024-01-15"), pd.NaT])).format() == [
        "2024-01-15",
        "NA",
    ]
    aware = pd.Series(pd.to_datetime(["2024-01-15 12:00:00+00:00"]))
    assert mt.datetime(aware, tz="America/New_York").format() == [
        "2024-01-15 07:00:00 EST"
    ]
    assert mt.date(pd.NaT).format() == ["NA"]
    assert mt.date(np.datetime64("NaT", "ns")).format() == ["NA"]
    assert mt.date(
        np.array(["2024-01-15", "NaT"], dtype="datetime64[ns]")
    ).format() == ["2024-01-15", "NA"]


def test_discrete_shift_rejects_indeterminate_duration():
    quarters = mt.yearquarter(["2024-Q2", "2024-Q3"])
    with pytest.raises(ValueError, match="temporally indeterminate"):
        quarters + mt.months(1)
    assert (quarters + mt.months(3)).format() == ["2024 Q3", "2024 Q4"]

    dates = mt.date(["2024-01-15", "2024-02-29"])
    assert (dates + mt.months(1)).format() == ["2024-02-15", "2024-03-29"]
    assert (dates + mt.weeks(1)).format() == ["2024-01-22", "2024-03-07"]


def test_different_chronon_difference_requires_continuous():
    with pytest.raises(ValueError, match="indeterminate"):
        mt.yearmonth("2024-01") - mt.date("2024-01-01")


def test_mixed_rounding_applies_to_each_part():
    m = mt.mixtime(
        mt.yearmonth(["2024-01", "2024-02"]),
        mt.yearquarter(["2024-Q2", "2024-Q3"]),
    )
    assert mt.time_floor(m, "year").format() == [
        "2024 Jan",
        "2024 Jan",
        "2024 Q1",
        "2024 Q1",
    ]


def test_mixed_time_shift_applies_to_each_part():
    m = mt.mixtime(mt.yearmonth(["2024-01"]), mt.yearquarter(["2024-Q2"]))
    assert mt.time_shift(m, mt.months(3)).format() == [
        "2024 Apr",
        "2024 Q3",
    ]


def test_sequence_rejects_indeterminate_discrete_step():
    start = mt.yearquarter("2024-Q1")
    end = mt.yearquarter("2024-Q4")
    with pytest.raises(ValueError, match="temporally indeterminate"):
        mt.seq(start, end, by=mt.months(1))
    assert mt.seq(start, end, by=mt.months(3)).format() == [
        "2024 Q1",
        "2024 Q2",
        "2024 Q3",
        "2024 Q4",
    ]


def test_rounding_rejects_zero_granule_duration():
    with pytest.raises(ValueError, match="must not be zero"):
        mt.time_floor(mt.yearmonth("2024-01"), mt.months(0))


def test_week_granule_uses_monday_start():
    dates = mt.date(["2024-01-15", "2024-01-17", "2024-01-18", "2024-01-21"])
    assert mt.time_floor(dates, "week").format() == ["2024-01-15"] * 4
    assert mt.time_ceiling(dates, "week").format() == ["2024-01-22"] * 4
    assert mt.time_round(dates, "week").format() == [
        "2024-01-15",
        "2024-01-15",
        "2024-01-15",
        "2024-01-22",
    ]


def test_week_duration_is_seven_days():
    assert (mt.date("2024-01-15") + mt.weeks(1)).format() == ["2024-01-22"]
    assert (mt.date("2024-01-15") + mt.days(7)).format() == ["2024-01-22"]
    assert mt.weeks(1).astype("day").values.tolist() == [7]


def test_discrete_yearweek_to_date_is_indeterminate():
    weeks = mt.yearweek(["2024-W01", "2024-W03"])
    with pytest.raises(ValueError, match="temporally indeterminate"):
        mt.date(weeks)


def test_continuous_calendar_shifts_and_unsupported_cross_category_shifts():
    continuous_date = mt.date(dt.date(2024, 1, 31), discrete=False)
    assert (continuous_date + mt.months(1)).format() == ["2024-02-29 0.0%"]
    with pytest.raises(NotImplementedError, match="Continuous shifts"):
        mt.yearmonth(dt.date(2024, 1, 31), discrete=False) + mt.days(1)
    with pytest.raises(ValueError, match="calendar and fixed"):
        mt.months(1).astype("day")
    with pytest.raises(ValueError, match="calendar and fixed"):
        mt.months(1) + mt.days(31)


def test_duration_and_time_point_comparisons_raise():
    with pytest.raises(TypeError, match="duration with a time point"):
        mt.years(1) == mt.yearmonth("2024-01")
    with pytest.raises(TypeError, match="duration with a time point"):
        mt.years(1) > mt.yearmonth("2024-01")


def test_duration_comparison_uses_fixed_week_length():
    assert np.array_equal(mt.weeks(1) == mt.days(7), [True])
    assert np.array_equal(mt.weeks(1) > mt.days(6), [True])
    assert (mt.weeks(1) - mt.days(7)).format() == ["0.0 days"]
    assert (mt.weeks(1) + mt.days(7)).format() == ["14.0 days"]
    assert (mt.months(1) + mt.years(1)).format() == ["13.0 months"]
    assert (mt.quarters(1) + mt.years(1)).format() == ["5.0 quarters"]


def test_duration_defaults_to_continuous_and_supports_discrete():
    assert mt.years(1).discrete is False
    assert mt.years(1).format() == ["1.0 years"]
    assert mt.years(1, discrete=True).discrete is True
    assert mt.years(1, discrete=True).format() == ["1 year"]
    assert mt.years([1, 2]).format() == ["1.0 years", "2.0 years"]
    assert mt.years([1, 2], discrete=True).format() == ["1 year", "2 years"]


def test_sequence_by_week_name_adds_seven_days():
    start = mt.date("2024-01-15")
    end = mt.date("2024-02-05")
    assert mt.seq(start, end, by="week").format() == [
        "2024-01-15",
        "2024-01-22",
        "2024-01-29",
        "2024-02-05",
    ]


def test_sequence_calendar_steps_accept_durations_units_and_counted_strings():
    month_start = mt.date("2024-01-31")
    month_end = mt.date("2024-05-31")
    expected = mt.seq(month_start, month_end, by="month").format()
    assert mt.seq(month_start, month_end, by=mt.months(1)).format() == expected
    assert (
        mt.seq(month_start, month_end, by=mt.cal_gregorian.month(1)).format()
        == expected
    )
    assert mt.seq(month_start, month_end, by="1 month").format() == expected
    assert mt.seq(month_start, month_end, by="months").format() == expected

    two_month_end = mt.date("2025-07-31")
    expected = mt.seq(month_start, two_month_end, by=mt.months(2)).format()
    assert mt.seq(month_start, two_month_end, by="2 months").format() == expected

    quarter_end = mt.date("2025-01-31")
    expected = mt.seq(month_start, quarter_end, by="quarter").format()
    assert mt.seq(month_start, quarter_end, by=mt.quarters(1)).format() == expected
    assert (
        mt.seq(
            month_start, quarter_end, by=mt.cal_gregorian.quarter(1)
        ).format()
        == expected
    )

    day_end = mt.date("2024-01-10")
    expected = mt.seq(mt.date("2024-01-01"), day_end, by="3 days").format()
    assert mt.seq(mt.date("2024-01-01"), day_end, by=mt.days(3)).format() == expected
    assert (
        mt.seq(
            mt.date("2024-01-01"), day_end, by=mt.cal_gregorian.day(3)
        ).format()
        == expected
    )


def test_sequence_counted_unit_strings_work_for_calendar_chronons():
    start = mt.yearmonth("2024-01")
    end = mt.yearmonth("2024-06")
    assert mt.seq(start, end, by="2 months").format() == mt.seq(
        start, end, by=mt.months(2)
    ).format()


def test_sequence_calendar_steps_return_empty_for_wrong_direction():
    assert len(
        mt.seq(mt.date("2024-05-31"), mt.date("2024-01-31"), by="month")
    ) == 0
    assert len(
        mt.seq(mt.date("2024-01-31"), mt.date("2024-05-31"), by="-1 month")
    ) == 0


def test_sequence_rejects_fractional_month_steps():
    start = mt.date("2024-01-31")
    end = mt.date("2024-05-31")
    with pytest.raises(NotImplementedError, match="fractional month"):
        mt.seq(start, end, by=mt.months(1.5))
    with pytest.raises(NotImplementedError, match="fractional month"):
        mt.seq(start, end, by="1.5 months")


def test_sequence_counted_fractional_years_use_whole_months():
    start = mt.date("2024-01-31")
    end = mt.date("2026-01-31")
    expected = mt.seq(start, end, by=mt.years(1.5)).format()
    assert mt.seq(start, end, by="1.5 years").format() == expected


def test_duration_rejects_time_point_input():
    with pytest.raises(ValueError, match="duration vectors"):
        mt.duration(mt.yearmonth("2024-01"), "month")


def test_duration_conversion_uses_fixed_ratios_without_an_anchor():
    assert mt.duration(mt.weeks(1), "day").format() == ["7.0 days"]
    assert mt.duration(mt.days(4), "week", discrete=True).format() == ["0 weeks"]
    assert mt.duration(mt.days(4), "week", discrete=False).format() == [
        "0.5714286 weeks"
    ]
    with pytest.raises(ValueError, match="calendar and fixed"):
        mt.duration(mt.months(1), "day")


def test_discrete_duration_conversion_truncates_toward_zero():
    assert mt.days(-4).astype("week", discrete=True).format() == ["0 weeks"]
    assert mt.duration(mt.days(-4), "week", discrete=True).format() == ["0 weeks"]
    assert mt.days(-4).astype("week", discrete=False).format() == [
        "-0.5714286 weeks"
    ]


def test_sequence_rejects_incompatible_chronons():
    with pytest.raises(ValueError, match="Incompatible time chronons"):
        mt.seq(mt.yearmonth("2024-01"), mt.yearquarter("2024-Q4"))
    with pytest.raises(ValueError, match="Incompatible time chronons"):
        mt.seq(mt.date("2024-01-01"), mt.yearmonth("2024-12"))


def test_duration_arithmetic_returns_continuous_durations():
    x = mt.years(1, discrete=True) + mt.months(1, discrete=True)
    assert x.discrete is False
    assert x.format() == ["13.0 months"]
    y = mt.years(1, discrete=True) - mt.months(1, discrete=True)
    assert y.discrete is False
    assert y.format() == ["11.0 months"]


def test_discrete_duration_scalar_arithmetic_is_continuous():
    x = mt.years(1, discrete=True)
    assert (x + 1).format() == ["2.0 years"]
    assert (x - 0.5).format() == ["0.5 years"]
    assert (x * 2).format() == ["2.0 years"]
    assert (x / 2).format() == ["0.5 years"]
    assert (-x).format() == ["-1.0 years"]


def test_continuous_values_are_stored_as_double():
    x = mt.yearmonth("2024-01", discrete=False)
    assert x.values.dtype == np.float64
    assert mt.yearmonth("2024-01").values.dtype == np.int64


def test_time_constructors_reject_duration_input():
    with pytest.raises(ValueError, match="duration to a time point"):
        mt.yearmonth(mt.months(1))
    with pytest.raises(ValueError, match="duration to a time point"):
        mt.date(mt.days(1))


def test_inequality_is_elementwise():
    x = mt.yearmonth(["2024-01", "2024-02"])
    y = mt.yearmonth(["2024-01", "2024-03"])
    assert np.array_equal(x != y, [False, True])


def test_equality_missing_operand_is_elementwise():
    x = mt.yearmonth(["2024-01", None])
    assert np.array_equal(x == None, [False, True])  # noqa: E711
    assert np.array_equal(x != None, [True, False])  # noqa: E711
    assert np.array_equal(x == np.nan, [False, True])

    pd = pytest.importorskip("pandas")
    assert np.array_equal(x == pd.NA, [False, True])

    mixed = mt.mixtime(
        mt.yearmonth(["2024-01", None]), mt.date(["2024-03-01"])
    )
    assert np.array_equal(mixed == None, [False, True, False])  # noqa: E711
    assert np.array_equal(mixed != None, [True, False, True])  # noqa: E711


def test_equality_rejects_unsupported_operands():
    x = mt.yearmonth(["2024-01", "2024-02"])
    mixed = mt.mixtime(mt.yearmonth(["2024-01"]))

    for operand in ("2024 Jan", 1, dt.date(2024, 1, 1)):
        with pytest.raises(TypeError, match="Cannot compare"):
            x == operand
        with pytest.raises(TypeError, match="Cannot compare"):
            x != operand
        with pytest.raises(TypeError, match="Cannot compare"):
            mixed == operand
        with pytest.raises(TypeError, match="Cannot compare"):
            mixed != operand


def test_sequence_rejects_combining_by_and_length_out():
    with pytest.raises(ValueError, match="combining by and length_out"):
        mt.seq(
            mt.yearmonth("2024-01"),
            mt.yearmonth("2024-12"),
            by=2,
            length_out=5,
        )


def test_discrete_inference_from_input_type():
    assert mt.yearmonth(648).discrete is True
    assert mt.yearmonth(648).format() == ["2024 Jan"]
    assert mt.yearmonth(648.0).discrete is False
    assert mt.yearmonth(648.0).format() == ["2024 Jan 0.0%"]
    assert mt.yearmonth(648.5).discrete is False
    assert mt.yearmonth(648.5).format() == ["2024 Jan 50.0%"]
    assert mt.yearmonth([648, 649]).discrete is True
    assert mt.yearmonth([648.0, 649.0]).discrete is False
    assert mt.date(dt.date(2024, 1, 15)).discrete is True
    assert mt.month_of_year("2024-01-15").discrete is True
    # R stores empty vectors as integer, so they default to discrete.
    assert mt.yearmonth([]).discrete is True
    assert mt.date([]).discrete is True
    assert mt.month_of_year([]).discrete is True
    assert mt.yearmonth([], discrete=False).discrete is False


def test_sequence_validates_length_one_and_finite_steps():
    with pytest.raises(ValueError, match="length-one"):
        mt.seq(
            mt.yearmonth(["2024-01", "2024-02"]),
            mt.yearmonth("2024-06"),
        )
    with pytest.raises(ValueError, match="finite non-zero"):
        mt.seq(mt.yearmonth("2024-01"), mt.yearmonth("2024-06"), by=0)
    with pytest.raises(ValueError, match="finite non-zero"):
        mt.seq(mt.yearmonth("2024-01"), mt.yearmonth("2024-06"), by=np.inf)


def test_time_shift_requires_a_duration():
    with pytest.raises(TypeError, match="Duration"):
        mt.time_shift(mt.yearmonth("2024-01"), mt.yearmonth("2024-02"))


def test_duration_conversion_rejects_cross_category_even_when_anchored():
    with pytest.raises(ValueError, match="Cannot convert a duration"):
        mt.cal_gregorian.convert(
            np.asarray([1.0]),
            mt.cal_gregorian.month,
            mt.cal_gregorian.day,
            duration=True,
            anchored=True,
        )
