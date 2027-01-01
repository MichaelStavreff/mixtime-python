# Scope

Ported:

- Gregorian linear time at year, quarter, month, day, and second granularity
- ISO week time (`yearweek`, `week_of_year`) using R's Thursday-anchored week
  chronons
- parsing and default formatting for common Gregorian formats
- cyclical components (`month_of_year`, `day_of_year`, `day_of_month`,
  `day_of_week`, `week_of_year`, `time_of_day`)
- durations (`years`, `quarters`, `months`, `weeks`, `days`, `hours`,
  `minutes`, `seconds`, `milliseconds`)
- time arithmetic, comparison, rounding, and sequences, including DST-aware
  day/week shifts, clamped month/quarter/year shifts on `date`/`datetime`,
  calendar-aware date/datetime sequences, continuous shifts within a category,
  common-chronon differences, lagged `diff()` differences, elementwise mixed
  time-point differences, raw numeric chronon arithmetic, duration ratios, R's
  half-open interval comparisons, discrete non-nesting conversion rejection,
  cyclical `as_numeric()` positions, single-chronon deduplication, and
  mixed-granularity `Mixtime` sort/argsort/min/max using R's order proxy
- UTC and IANA timezone-aware dates/datetimes and all civil chronons, R 0.5.2
  bucket storage and local/UTC conversions, timezone-aware formatting and
  context-aware shifts/rounding, zoned components, and `tz_name`,
  `tz_abbreviation`, `tz_offset`, and `tz_transitions`
- type predicates and granule determinacy/completeness predicates
- Gregorian component extraction and composition (`time_components`,
  `time_compose`, `lin`, `cyc`), including R 0.5.2's fixed-cardinality rule for
  composition without `lin()`, `time_compose(on_ambiguous=, offset=)` DST
  ambiguity/offset resolution, and `on_invalid=` handled across `time_shift`,
  `seq`, and `time_compose`
- underspecified free cyclical time (`CyclicalFree` / R's `mt_cyclical_free`):
  bare numeric cyclical constructors, formatting, wrapping arithmetic,
  subtraction, comparison/ordering, free sequences, and
  `time_is_cyclical_free()`
- `chronon_cardinality_is_fixed()` and `sort(align_discrete=)` / ordering
  alignment
- chronon bounds (`chronon_glb`, `chronon_lub`, and deprecated warning alias
  `chronon_common`) and circular sums (`circsum`)
- optional pandas `Series`/`Index` input, `PeriodIndex`/`DatetimeIndex` output,
  and `"mixtime"` ExtensionArray columns for Series/DataFrame, including
  chronological sorting, filtering, `between`, `min`/`max`, `nlargest`/
  `nsmallest`, grouping, merging, de-duplication, `value_counts`, concatenation,
  and Arrow/Parquet round-trips
- the low-level Rust chronon splits

Not yet ported in the 0.5.x phase:

- `chronon_traverse()` and the unit naming/scheme API (`unit_labels`,
  `unit_scheme`, `vocab`)
- the `dur()` duration format/parse token
- global `mixtime.on_invalid` and `mixtime.on_ambiguous` options, free
  cyclical math/summary helpers, and remaining 0.5.x
  coercion/numeric-conversion and calendar-mismatch edge cases
- `zoo::yearmon()` / `yearqtr()` / tsibble coercion helpers

Broader deferred surface:

- Symmetry454, civil/lunar/solar/astronomical calendars
- the full R format-token language and all labelled parsing variants
- the complete vctrs/S7 coercion surface
- ggplot2 and tsibble integration
- complete `Mixtime` arithmetic beyond duration shifts and time-point
  differences; full non-pandas columnar coercion remains incomplete
- shifts requiring a fractional month
- shifts from calendar chronons to finer fixed units (for example,
  `yearmonth + days(1)`)
- R's `seq(from, length.out=, by=)` form

See [`COVERAGE.md`](COVERAGE.md) for the R branch-to-test map and
[`DECISION.md`](DECISION.md) for the scope decision.
