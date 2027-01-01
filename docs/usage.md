# Usage

This guide covers the Python time model. See also [Timezones](timezones.md),
[pandas columns](pandas.md), [Scope](scope.md), and [Divergences from R](divergences.md).

## Time vectors

```python
import mixtime as mt

months = mt.yearmonth(["2024-01", "2024-02", "2024-03"])
print(months.values)    # [648 649 650]  (months since 1970-01)
print(months.format())  # ['2024 Jan', '2024 Feb', '2024 Mar']

dates = mt.date(["2024-01-15", "2024-02-29"])
print(dates.values)     # [19737 19782]  (days since 1970-01-01)
print(dates.format())   # ['2024-01-15', '2024-02-29']
```

Constructors accept strings, `datetime.date`, `datetime.datetime`,
`numpy.datetime64`, existing time vectors, and one-dimensional pandas
`Series`/`Index` objects. For linear time vectors, numeric input is interpreted
as chronon counts since the Unix epoch, except Gregorian `year()` where numeric
input is a calendar year (`year(2024)` is year 2024, stored as 54 years since
1970, matching R). For cyclical constructors, numeric input creates
underspecified free cyclical time using the cycle's display position (for
example `month_of_year(3)` is March), matching R 0.5.2; out-of-range positions
become `NA`. Integer counts, strings, and temporal objects default to discrete
chronons; floating-point counts default to continuous chronons. Pass
`discrete=` explicitly to override that inference.

Values are stored as chronon counts in `.values`. Located cyclical time stores
absolute chronon counts there, while free cyclical time stores the raw 0-based
within-cycle offset; use `.as_numeric()` for R's `as.numeric()` view, which is
the position within the cycle offset by the label start (`month_of_year` is
1-based, `time_of_day` is 0-based).

## Cyclical components

```python
when = mt.date(["2024-01-15", "2024-02-29", "2024-12-31"])

print(mt.month_of_year(when).format())     # ['Jan', 'Feb', 'Dec']
print(mt.month_of_year(when).values)       # [648, 649, 659] (absolute chronons)
print(mt.month_of_year(when).as_numeric()) # [1, 2, 12]
print(mt.day_of_week(when).format())       # ['Mon', 'Thu', 'Tue']
print(mt.day_of_year(when).format())       # ['D15', 'D60', 'D366']
print(mt.week_of_year(when).format())      # ['W03', 'W09', 'W01']

# Numeric positions are underspecified (free) cyclical time
print(mt.month_of_year(3).format())        # ['Mar']
print(mt.month_of_year(13).format())       # ['NA']
print(mt.time_is_cyclical_free(mt.month_of_year(3)))  # [ True]
```

## Durations, arithmetic, rounding, and sequences

```python
x = mt.yearmonth(["2024-01", "2024-02", "2024-07", "2024-12"])

print((x + mt.months(1)).format())
print((x - mt.yearmonth("2023-12")).format())  # duration in months
print(mt.time_floor(x, "year").format())
print(mt.time_ceiling(x, "year").format())
print(mt.seq(mt.yearmonth("2024-01"), mt.yearmonth("2024-06"), by=2).format())
print(
    mt.seq(mt.date("2024-01-31"), mt.date("2024-05-31"), by="month").format()
)
# ['2024-01-31', '2024-02-29', '2024-03-31', '2024-04-30', '2024-05-31']
```

`time_floor`, `time_ceiling`, and `time_round` accept a unit name, a unit object
such as `mt.cal_gregorian.year`, a duration such as `mt.years(1)`, or a time
vector whose chronon is used.

For `date` and `datetime`, `seq()` accepts day, week, month, quarter, and year
steps as a duration, unit, or string (`"month"`, `"1 month"`, `"3 days"`). These
steps use anchor-based calendar shifts: day/week sequences preserve local
wall-clock time across DST changes, and month/quarter/year sequences clamp
month ends. Month-like endpoint alignment follows R, so a clamped endpoint can
be excluded when the end is earlier in its month/quarter/year than the start.
For example, `seq(date("2024-01-31"), date("2024-04-30"), by="month")` stops at
`2024-03-31`, while ending on `2024-05-31` includes all five month ends.

Durations are continuous by default, matching R's double-valued helpers:
`mt.years(1)` formats as `1.0 years`. Pass `discrete=True` for whole-granule
durations, such as `mt.years(1, discrete=True)`.

Day-or-longer shifts on `date` and `datetime` use calendar fields. For a
timezone-aware `datetime`, day and week shifts preserve the local wall-clock
time across DST changes, while sub-day durations add elapsed time. Month,
quarter, and year shifts clamp the day to the target month:

```python
ny = mt.datetime("2024-03-09 12:00:00", tz="America/New_York")
print((ny + mt.days(1)).format())    # ['2024-03-10 12:00:00 EDT']
print((ny + mt.hours(24)).format())  # ['2024-03-10 13:00:00 EDT']
print((mt.date("2024-01-31") + mt.months(1)).format())  # ['2024-02-29']
```

DST gaps and ambiguous local times use R's default clamp behavior: a skipped
local time moves back by the gap, and an ambiguous time resolves to its first
occurrence. Pass `on_invalid=` to `time_shift()`, `seq()`, or `time_compose()`
for `"previous"`, `"next"`, `"overflow"`, `"reject"` (warning and `NA`), or
`"error"`. Shifts requiring a fractional month (including fractional quarters)
are not implemented; fractional years that resolve to whole months are allowed.

## Mixed granularity

```python
mixed = mt.mixtime(
    mt.yearmonth(["2024-01", "2024-02"]),
    mt.yearquarter(["2024-Q2", "2024-Q3"]),
)
print(mixed.format())
# ['2024 Jan', '2024 Feb', '2024 Q2', '2024 Q3']
```

Each part keeps its own chronon, cycle, calendar, and timezone.

Subtracting two mixed vectors is elementwise and returns a mixed vector of
durations. Each pair uses its finest common chronon; a length-one operand is
recycled, and discrete operands with different chronons raise rather than
silently choosing an anchor.

```python
later = mt.mixtime(mt.yearmonth(["2024-02"]), mt.year(["2025"]))
earlier = mt.mixtime(mt.yearmonth(["2024-01"]), mt.year(["2024"]))
print((later - earlier).format())  # ['1.0 months', '1.0 years']
```

## Mixed comparison and ordering

Time points compare as half-open intervals: a discrete value spans its whole
granule, while a continuous value is an instant. Comparisons across
granularities therefore follow R's interval relations rather than comparing
converted start values.

| Operator | Holds when |
| --- | --- |
| `a == b` | `start(a) == start(b)` and `end(a) == end(b)` |
| `a != b` | not `a == b` |
| `a < b` | `end(a) <= start(b)` |
| `a > b` | `start(a) >= end(b)` |
| `a <= b` | `end(a) <= end(b)` |
| `a >= b` | `start(a) >= start(b)` |

`<=`/`>=` are therefore not shorthand for `(< or ==)`/`(> or ==)` across
different granularities. `Mixtime` comparisons apply the same rules
element-wise; a length-one operand is broadcast and other length mismatches
raise instead of silently returning `False`.

```python
import mixtime as mt

mixed = mt.mixtime(
    mt.yearmonth(["2024-01", "2024-02"]),
    mt.year(["2024", "2025"]),
)
print(mixed.sort().format())   # ['2024 Jan', '2024 Feb', '2024', '2025']
print(mixed.min().format())    # 2024 Jan
print(mixed.max().format())    # 2025

months = mt.month_of_year(["2024-12-15", "2025-01-15", "2024-06-15"])
print(months.sort().format())  # ['Jan', 'Jun', 'Dec']
```

`TimeVector.sort()`/`argsort()` order one granularity directly; cyclical
vectors order by position within the cycle. `Mixtime.sort()`/`argsort()` use
R's mixed order proxy: parts convert to their finest shared chronon, discrete
values shift by half a chronon so a span sorts at its midpoint, and cyclical
parts order by position within the cycle. `Mixtime` comparisons broadcast a
length-one operand and raise on other length mismatches. Missing values
compare equal in `==` masks; ordering comparisons involving a missing value
are `False`, where R would return `NA`. `TimeVector.min()`/`max()` and
`Mixtime.min()`/`max()` follow R's proxy ordering and return the actual selected
element as a `TimeScalar` (preserving its chronon, kind, and discreteness);
missing values propagate by default like R's `na.rm = FALSE`, and
`skipna=True` skips them.

## Components

`time_components()` extracts linear and cyclical parts, and `time_compose()`
builds time points back from them. `cyc()` values are 1-indexed positions within
the cycle, matching R's formula convention. Component columns keep absolute
chronon counts in `.values` and expose R's cycle positions through
`.as_numeric()`. Components inherit the source chronon's timezone, so
timezone-aware components format with their abbreviations and compose on the
local wall-clock timeline. `time_compose()` without a `lin()` anchor only
combines components with fixed-length links; variable-length links such as
day-of-month need a linear anchor. Timezone-aware composition accepts
`on_ambiguous="earliest"|"latest"|"reject"|"error"` and `offset=` (a
fixed-length duration such as `mt.tz_offset(x)` or timezone abbreviations) to
resolve repeated or skipped local times.

```python
when = mt.datetime("2024-03-15 12:34:56")
parts = mt.time_components(
    when,
    year=mt.lin("year"),
    month=mt.cyc("month", "year"),
    day=mt.cyc("day", "month"),
)
print(parts["month"].format())  # ['Mar']
print(mt.time_compose(
    mt.lin("year", 1980),
    mt.cyc("month", "year", 3),
    mt.cyc("day", "month", 15),
).format())  # ['1980-03-15']
```

## Chronon bounds

`chronon_glb()` returns the closest common chronon no coarser than every input;
`chronon_lub()` returns the closest common chronon no finer than every input.

```python
print(mt.chronon_glb(mt.yearmonth("2024-01"), mt.date("2024-01-01")))  # 1 day
print(mt.chronon_lub(mt.yearmonth("2024-01"), mt.date("2024-01-01")))  # 1 month
print(mt.circsum([1, 2, 3, 4], 2, 2))  # [3. 7.]
```

## Predicates

```python
x = mt.yearmonth(["2024-01", "2024-02"])
print(mt.time_is_linear(x))                 # [ True  True]
print(mt.time_is_determinate_at(x, "year")) # [True True]
print(mt.time_is_complete_at(x, "year"))    # [False False]
```

`time_is_determinate_at()` tests whether a discrete time point can resolve a
granule; continuous time points resolve every granule. `time_is_complete_at()`
tests whether the vector contains every finer chronon of each coarser granule.
Missing and infinite values are reported as `None`.

## Low-level Rust kernel

The original NumPy kernel remains available:

```python
import numpy as np
import mixtime

days = np.array([0.0, 59.0, 60.0, 365.0])
months, offsets = mixtime.day_to_month(days)
```

Each kernel function takes a one-dimensional `float64` NumPy array and returns
two `float64` arrays, `(div, mod)`. The input buffer is read directly, and the
output arrays are filled directly by Rust.

| Function | Conversion |
|---|---|
| `day_to_month(x, from_n=1.0, to_n=1.0)` | day → month |
| `day_to_quarter(x, from_n=1.0)` | day → quarter (3-month blocks) |
| `day_to_year(x, from_n=1.0, to_n=1.0)` | day → year |
| `month_to_day(x, from_n=1.0, to_n=1.0)` | month → day |
| `year_to_day(x, from_n=1.0, to_n=1.0)` | year → day |

## Typing

The package ships `py.typed` and inline annotations, so mypy and pyright see
real signatures for the Python layer. The Rust module also ships a stub
(`mixtime/_rs.pyi`), so kernel calls are checked instead of treated as `Any`.
Prefer the documented wrappers above over importing `mixtime._rs` directly.
