# Divergences from R

These are intentional Pythonic choices, not accidental behavior changes. The
R-generated fixtures in `../fixtures/time_model.json` still pin the shared
Gregorian chronon values and default formatted output.

- **Discrete inference.** Time constructors infer discrete chronons from the
  input type: integer counts, strings, and temporal objects are discrete;
  floating-point counts are continuous. Empty inputs are discrete, matching R's
  integer-typed empty vectors. R's convenience constructors default
  `discrete = TRUE`, while Python's integer literals are not R's default
  doubles; use `discrete=False` (or a float input) for continuous values. Pass
  `discrete=True` or `discrete=False` to override the inference. Unlike R,
  empty Python vectors keep the constructor's chronon instead of an `NA`
  chronon.
- **Superset parsing.** R's constructors apply one candidate format to a whole
  character vector. The Python constructors parse each element independently,
  so a vector can mix `"2024 Jan"` and `"Jan 2024"`. Python also accepts full
  date strings where R's `yearmonth()`/`yearquarter()` parsers reject them.
- **Format tokens.** Both R-style `{lin(year)}` / `{cyc(month,year)}` tokens and
  strftime-style `%Y-%m-%d` tokens are supported. R's `format()` treats `%`
  strings as literal text.
- **ISO week metadata.** `yearweek()` and `week_of_year()` reproduce R's week
  values and formatting, but the Python objects use the Gregorian calendar with
  a `week` chronon and a `year` cycle. R reports `cal_isoweek` and `isoyear`.
- **ISO week to date.** Week chronons are Monday-start blocks. Like R 0.5.2,
  converting a discrete week to a day is rejected as temporally indeterminate;
  continuous weeks convert to dates. Python formats the resulting date as a
  Gregorian date (`2024-01-15`) rather than R's ISO-week label
  (`2024-W03-Mon`).
- **Time-vector indexing.** `x[i]` returns a length-one time vector, not a
  Python scalar, mirroring R's length-one result. Use `.scalar(i)` for a
  `TimeScalar` with chronon metadata, or `.values[0]` for the scalar chronon
  count. pandas `series.iloc[i]` returns a `TimeScalar`. Lists, tuples, and
  boolean masks select multiple positions. `.take(indices)` is
  the positional bulk form; with `allow_fill=True`, `-1` inserts a missing
  value. `Mixtime.take` borrows the surrounding part's metadata unless an
  explicit `TimeScalar` fill is given, and `TimeVector.take` requires an
  explicit fill to share the vector's chronon metadata.
- **Mutable values.** `TimeVector.values` and `np.asarray(vector)` expose the
  underlying NumPy buffer. In-place edits mutate the vector, unlike R's
  copy-on-modify; use `.copy()` on a `TimeVector` or `Mixtime` before sharing
  or modifying values.
- **Different-chronon subtraction.** Subtracting two discrete time vectors of
  different chronons raises, matching R's indeterminacy rule. Continuous
  differences use the finest common chronon (for example, month − day is a
  duration in days) and always return a continuous duration.
- **Deduplication.** `TimeVector.unique()`/`duplicated()` match R's
  single-chronon behavior, including missing values as one duplicate.
  `duplicated(keep="last")` and `keep=False` are Python extensions because R's
  mixtime method silently ignores `fromLast`. Mixed `Mixtime` deduplication is
  not ported: R's vecvec implementation drops parts, so use the pandas
  extension instead.
- **Mixed subtraction symmetry.** `Mixtime - Mixtime`, `Mixtime - TimeVector`,
  and `TimeVector - Mixtime` are element-wise and recycle a length-one operand.
  The reverse form swaps operands but applies the same subtraction rules.
- **Discrete shifts.** Adding a duration that does not nest within the time
  chronon raises. For example, `yearquarter(...) + months(1)` is indeterminate,
  while `+ months(3)` is allowed. `date` and `datetime` are exceptions for
  day-or-longer durations because they use calendar-field arithmetic.
- **Calendar shifts and DST.** Zoned shifts are context-aware for all
  chronons: `date`/`datetime` and longer chronons plus `days`, `weeks`,
  `months`, `quarters`, or `years` use local wall-clock arithmetic, while
  sub-day units (hours/minutes/seconds) on zoned chronons are exact real-time
  shifts, matching R. New York `2024-03-09 12:00` plus one day stays at 12:00
  after the DST change, while plus 24 hours is one hour later; an hour chronon
  shifted by one day likewise keeps its local hour. Month, quarter, and year
  shifts clamp the day to the target month (`2024-01-31 + months(1)` becomes
  `2024-02-29`). A local time skipped by a DST gap clamps backward by the gap,
  and an ambiguous local time resolves to its first occurrence. These are R's
  defaults (`on_invalid = "clamp"`); pass `on_invalid=` to `time_shift()`,
  `seq()`, or `time_compose()` for `"previous"`, `"next"`, `"overflow"`,
  `"reject"` (warning + `NA`), or `"error"`. R's global
  `mixtime.on_invalid`/`mixtime.on_ambiguous` options are not exposed. Shifts
  that require a fractional month (including fractional quarters) raise
  `NotImplementedError`; fractional day/week shifts are supported, and
  fractional years that resolve to whole months are allowed (`years(1.5)` is 18
  months).
- **Continuous cross-category shifts.** Fixed-to-calendar shifts on
  `date`/`datetime` are supported with clamping. Shifts from a calendar chronon
  to a finer fixed unit (`yearmonth + days(1)`) still raise
  `NotImplementedError` because R's continuous result needs calendar
  decomposition that is not yet ported. `date + hours(1)` remains
  indeterminate.
- **Duration defaults.** Duration helpers are continuous by default, matching
  R's double-valued helpers (`years(1)` formats as `1.0 years`). Pass
  `discrete=True` for whole-granule durations (`years(1, discrete=True)`
  formats as `1 year`). Duration conversion between calendar and fixed units
  raises, as it does in R without a time context. Durations scale with `*` and
  `/` by numbers, and `duration / duration` returns a numeric ratio in the
  common chronon (raising across calendar/fixed units).
- **Raw numeric arithmetic.** `time + number`, `number + time`, and
  `time - number` advance raw chronon counts, matching R's implicit-chronon
  arithmetic. Like R 0.5.2, `number - time` and unary negation of a time point
  raise `TypeError`; only durations can be negated or subtracted from numbers.
  Python `int` operands map to R integers and keep the vector discrete; Python
  `float` operands map to R doubles and make it continuous.
- **Sequences.** `seq()` rejects incompatible chronons instead of converting
  the endpoint. It supports `from`/`to` with `by` or `length_out`; R's
  `from` + `length_out` + `by` form is not implemented. For `date` and
  `datetime`, day/week/month/quarter/year steps are supported as a duration,
  unit, or string. Day/week sequences use local anchor shifts and preserve
  wall-clock time across DST; month-like sequences use anchor shifts with
  month-end clamping. Month-like endpoint alignment follows R, so a clamped
  endpoint can be excluded when the end is earlier in its month/quarter/year
  than the start. R's clamping warning is not emitted. Counted unit strings
  accept fractional counts (`by="1.5 years"` is 18 months); R's parser
  truncates the numeric prefix to an integer.
- **Rounding granules.** `time_floor(x, mt.year(1))` treats the vector's chronon
  as the granule. R's `year(1L)` is a linear time value and is easy to misuse as
  a granule; use `"year"`, `mt.cal_gregorian.year`, or `mt.years(1)` in Python.
- **Python date range.** Date formatting uses `datetime.date`, so the supported
  display range is 0001-01-01 through 9999-12-31. The Rust kernel remains usable
  outside that range.
- **Offset-only datetimes and timezone parsing.** A datetime string with a UTC
  offset but no `tz=` argument is normalized to UTC for storage and display.
  Pass `tz=` to display it in a named zone. Non-UTC named zones append their
  abbreviation to default formatting for every chronon (date, month, year,
  components, etc.), matching R; UTC and naive time do not. Aware Python
  temporal values inherit their named zone when `tz=` is omitted, while naive
  date-only values converted to a timezone-aware target raise the same
  naive-to-aware `ValueError` as R. Strings are parsed in local wall-clock time
  before timezone resolution; a nonexistent local time produces a
  `UserWarning` (not R's `mixtime_parse_failure` condition class) and `NA`.
  `tz=""` is the explicit naive sentinel, analogous to R's `tz = NA`.
- **Metadata accessors.** R's `time_chronon()` and `time_cycle()` return
  duration vectors; this port returns the underlying `Unit` metadata (or a
  list of units for a `Mixtime`). `time_calendar()` returns a `Calendar`; a
  `Mixtime` with differing calendars returns a list. Python has one Gregorian
  calendar with a week unit, so `time_calendar(yearweek(...))` is Gregorian
  rather than R's separate `cal_isoweek`.
- **Timezone helpers.** `tz_name()` returns `None` for naive time (R returns
  `NA_character_`), while `tz_abbreviation()` returns `""` there, as R does.
  `tz_offset()` returns a `Duration` in the element's chronon and scales by R's
  nominal cardinalities (31 days per month, 93 days per quarter, 365 days per
  year, 7 days per week), matching R's `tz_offset()` output rather than using
  actual local interval length. Zoned storage/conversion uses bucket indices
  and local/UTC context rules matching R 0.5.2, including fractional-hour zones
  such as `Asia/Kolkata` and `Asia/Kathmandu`. `tz_transitions()` returns a
  dictionary of `time`, `offset_before`, and `offset_after` vectors instead of
  an R data frame, with UTC-typed offset durations; a naive start requires an
  explicit `tz=` because Python has no portable `Sys.timezone()` equivalent.
  Transition scanning uses one-hour steps, so two offset changes inside the
  same hour could be missed. Python raises `ValueError`/emits `UserWarning`
  instead of R's cli condition classes for invalid offsets, ambiguous local
  times, and skipped local times.
- **pandas week output.** `yearweek(...).to_pandas()` returns a Monday–Sunday
  `PeriodIndex` with `freq="W-SUN"`, not an ISO week label.
- **pandas input.** Constructors accept one-dimensional `Series` and `Index`
  objects; `DataFrame` and other columnar inputs are not coerced. `pd.NA` and
  `pd.NaT` become `NaN`, so the usual missing-value rules apply.
- **pandas extension dtype.** `to_pandas_series()` and
  `pd.Series(mt.MixtimeArray(x))` produce a `"mixtime"` column. Direct
  `pd.Series(x)` still treats the vector as its numeric chronon buffer, because
  the core vector is not a pandas `ExtensionArray` and pandas remains optional.
  Use the explicit series helper when column semantics are wanted; when passing
  `dtype=` directly, use `dtype=mt.MixtimeDtype()` so the optional module is
  loaded. `to_pandas()` continues to return a
  `PeriodIndex`/`DatetimeIndex` and is not replaced.
- **pandas `isna` on scalars.** pandas has no protocol for custom scalar
  missingness, so `pd.isna(series.iloc[i])` is `False` even when the
  `TimeScalar` is missing. Use `series.iloc[i].isna()` for one scalar or
  `series.isna()` for the column mask; the extension array reports missing
  values correctly.
- **pandas scalar equality.** `TimeScalar` equality is strict about chronon,
  cycle, calendar, timezone, and discreteness so pandas factorization and joins
  keep different chronons distinct, matching R's `unique()`. Scalar ordering
  and vector/pandas mask comparisons use R's half-open interval semantics
  instead, so different chronons can be ordered without being equal. Missing
  values compare equal to other missing values in equality masks, while
  ordering comparisons involving a missing value are `False`; R's three-valued
  `NA` propagation is not reproduced in boolean masks.
- **Predicate missing values.** `time_is_determinate_at()` and
  `time_is_complete_at()` return object arrays with `None` for missing or
  infinite values, whereas R returns logical `NA`.
- **Completeness with mixed granularity.** `time_is_complete_at()` rejects a
  `Mixtime` with more than one part, matching R's current restriction; a
  single-part `Mixtime` is accepted.
- **Chronon bounds.** `chronon_glb()`/`chronon_lub()` implement the Gregorian
  partial order directly. Week and calendar units have no common coarser
  chronon, so `chronon_lub()` raises `ValueError` for that combination, as R
  does. `chronon_common()` is a deprecated alias for `chronon_glb()` and emits
  a `DeprecationWarning`, mirroring R 0.5.2's warning. A supplied `ptype` is
  returned unchecked, matching R's current TODO. `circsum()` returns a NumPy
  array rather than R's numeric vector.
- **Component API.** R uses `time_components(x, yr = lin(year))` and formula
  composition such as `time_compose(lin(year) ~ 1980)`. Python uses
  `time_components(x, yr=lin("year"))`, returns a dictionary of columns rather
  than a data frame, and composes with `lin("year", 1980)` (or a
  `(spec, value)` pair). `cyc()` composition values are 1-indexed, matching R's
  convention. `time_components()` columns store absolute chronon counts in
  `.values`; formatting and `.as_numeric()` reduce them to the position within
  the cycle, with label starts matching R 0.5.2 (`month_of_year` and
  `day_of_month`/`day_of_week` start at 1; `time_of_day` starts at 0). Component
  granules and cycles inherit the source chronon's timezone; on zoned
  (offset-bearing) chronons components use R's direct discrete conversion
  branch (so continuous zoned inputs yield integer-valued discrete components,
  matching R), while naive/UTC inputs preserve continuous components and
  flooring behavior. Discrete components that cannot be resolved are `NA`.
  `time_compose()` accepts one linear anchor and a connected cyclical chain,
  rejects mixed-chronon `Mixtime` components, and (like R 0.5.2) rejects
  variable-cardinality links such as day-of-month without a `lin()` anchor.
  Python spec granules from `lin("...")`/`cyc("...")` carry no timezone unless
  given as a `Unit(..., tz=...)`; all chained components must agree on the
  exact chronon and timezone, as in R. Timezone-aware composition resolves
  repeated local times via a zoned `lin()` root's absolute value, then
  `offset` (duration or abbreviation), then `on_ambiguous` (defaulting to
  earliest and warning unless explicitly passed, matching R's
  `mixtime.on_ambiguous` option behavior without exposing global options).
  Skipped local times use `on_invalid=` (default `"clamp"`), with `offset`
  giving the literal instant. A chain without `lin()` returns
  :class:`~mixtime.CyclicalFree` after dropping the timezone, matching R's
  underspecified free cyclical values/formatting.
- **Indeterminate conversions.** Discrete conversions whose target chronon
  does not nest within the source (for example week to day or month to day)
  raise `ValueError("... temporally indeterminate")`, matching R 0.5.2's
  error behavior. Continuous values are instants and convert freely. Python
  uses `ValueError` rather than R's `mixtime_error_indeterminate` condition
  class.
- **Free cyclical time.** Bare numeric cyclical constructors (for example
  `month_of_year(3)`) create `CyclicalFree` (R's `mt_cyclical_free`) with
  0-based raw offsets, label-start-aware `as_numeric()`, R formatting,
  wrapping shifts for fixed cycles, free subtraction, total-order comparisons
  (including against located cyclical values), ordering, and
  `time_is_cyclical_free()`. Variable cycles raise for shifts; free `seq()`
  supports endpoint, step, and `length_out` runs; free math/summary helpers
  remain unported.
- **Unported 0.5.x surface.** Python does not yet implement
  `chronon_traverse()`, the unit scheme API (`unit_labels`, `unit_scheme`,
  `vocab`), the `dur()` duration format/parse token, global
  `mixtime.on_invalid` and `mixtime.on_ambiguous` options, free cyclical
  math/summary helpers, or the remaining zoo/tsibble coercion helpers. These
  are deferred to Phase B; the shared Gregorian behavior ported here is pinned
  against R 0.5.2 fixtures. `chronon_cardinality_is_fixed()` and
  `sort(align_discrete=)` are implemented.
- **Comparison operands.** Time points use R's half-open interval rule, so a
  discrete month is not equal to its first day and ordering is interval-based
  across chronons. `Mixtime` comparisons are element-wise, broadcast a
  length-one operand, and raise on other length mismatches. Mixed `Mixtime`
  ordering follows R's order proxy, including the half-chronon offset for
  discrete parts and position-within-cycle ordering for cyclical parts. Bare
  chronon counts and character operands are not accepted: vector and `Mixtime`
  equality raises `TypeError` for them, matching the ordering operators, rather
  than silently returning scalar `False`. `TimeScalar` keeps normal Python
  scalar equality and returns `False` for non-time operands.
- **Missing comparisons.** Missing values compare equal to other missing values
  in `==` masks and unequal in `!=`; ordering operators involving a missing
  value are `False`. Comparing a vector or `Mixtime` with `None`, `NaN`, or
  `pd.NA` is an element-wise missing comparison: `x == None` is `True` exactly
  where `x` is missing. R returns a logical `NA` instead.
- **min/max missing values.** `TimeVector.min()`/`max()` and
  `Mixtime.min()`/`max()` default to `skipna=False`, matching R's
  `na.rm = FALSE`; pass `skipna=True` to skip missing values. pandas'
  `Series.min()`/`max()` still follow pandas' own `skipna=True` default.
  Empty containers raise `ValueError` rather than returning R's `Inf`/`-Inf`.
- **Missing values.** Missing time values are represented by `NaN` in a float
  array and formatted as `"NA"`; `TimeScalar` stores missing as `None`.
  pandas `pd.NA` and `NaT` normalize to missing. R distinguishes typed `NA`
  variants.
