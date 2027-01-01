"""Pythonic time vectors for the Gregorian calendar."""

from __future__ import annotations

import datetime as _dt
import re
import warnings
from calendar import monthrange
from typing import Any, Iterable, Iterator
from zoneinfo import ZoneInfo

import numpy as np

from .parse import (
    parse_date,
    parse_month,
    parse_quarter,
    parse_time,
    parse_week,
    parse_year,
)
from .units import Calendar, Unit, _nests_in, cal_gregorian
from .tzconvert import (
    abbreviation_at,
    convert_graph,
    convert_values,
    floor_ulp,
    from_local,
    from_utc,
    granules_identical,
    has_offset,
    inherit_props,
    is_local_unit,
    local_candidates,
    local_values as _tz_local_values,
    offset_at,
    round_ulp,
    to_local,
    to_utc,
)

_EPOCH_DATE = _dt.date(1970, 1, 1)
_MONTH_ABBR = ("Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_MONTH_FULL = ("January", "February", "March", "April", "May", "June",
               "July", "August", "September", "October", "November", "December")
_WEEKDAY_ABBR = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
_WEEKDAY_FULL = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
                 "Saturday", "Sunday")
_UTC_TIMEZONES = {None, "", "UTC", "Etc/UTC"}
_CALENDAR_SHIFT_UNITS = {"day", "week", "month", "quarter", "year"}
_MONTHS_PER_UNIT = {"month": 1, "quarter": 3, "year": 12}


def _timezone_is_utc(tz: str | None) -> bool:
    return tz in _UTC_TIMEZONES


class TimeVector:
    """A one-dimensional vector of time points or durations.

    Values are stored as chronon counts. For linear and cyclical time, the
    epoch is 1970-01-01; for durations, values are plain counts of ``chronon``.
    """

    kind = "linear"

    def __init__(
        self,
        values: Any,
        chronon: Unit,
        *,
        discrete: bool = True,
        calendar: Calendar | None = None,
        cycle: Unit | None = None,
        timezone: str | None = None,
    ) -> None:
        self.calendar = calendar or chronon.calendar or cal_gregorian
        self.chronon = _normalize_unit(chronon, self.calendar)
        self.cycle = _normalize_unit(cycle, self.calendar) if cycle is not None else None
        self.discrete = bool(discrete)
        resolved_tz = timezone if timezone is not None else self.chronon.timezone
        self.timezone = None if resolved_tz in (None, "") else resolved_tz
        self.values = _coerce_values(values, self.discrete)

    # -- sequence protocol -------------------------------------------------
    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, index: Any) -> "TimeVector":
        if isinstance(index, (list, tuple, np.ndarray)):
            positions = np.asarray(index)
            if positions.dtype == bool:
                if positions.size != len(self):
                    raise IndexError(
                        "boolean index must match the TimeVector length"
                    )
                positions = np.flatnonzero(positions)
            return self._new(np.asarray(self.values)[positions])
        return self._new(self.values[index])

    def __iter__(self) -> Iterator["TimeVector"]:
        for index in range(len(self)):
            yield self[index]

    def scalar(self, index: int) -> Any:
        """Return one element as a :class:`~mixtime.scalar.TimeScalar`.

        ``x[i]`` deliberately keeps returning a length-one vector for
        compatibility with R-style extraction.  Use this method when a real
        scalar is needed, for example for pandas.
        """
        from .scalar import TimeScalar

        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError("TimeVector index out of range")
        return TimeScalar.from_vector(self, self.values[index])

    def isna(self) -> np.ndarray:
        """Return a boolean mask for missing values."""
        return np.asarray([_is_missing(value) for value in self.values], dtype=bool)

    def notna(self) -> np.ndarray:
        """Return the complement of :meth:`isna`."""
        return np.logical_not(self.isna())

    def take(
        self,
        indices: Any,
        *,
        allow_fill: bool = False,
        fill_value: Any = None,
    ) -> "TimeVector":
        """Select positions, optionally filling ``-1`` with a missing value."""
        from .scalar import (
            TimeScalar,
            _is_missing_value,
            _scalar_from_item,
        )

        positions = np.asarray(indices, dtype=np.int64).ravel()
        if not allow_fill:
            return self._new(np.asarray(self.values)[positions])

        fill = np.nan
        if fill_value is not None and not _is_missing_value(fill_value):
            scalar = _scalar_from_item(fill_value)
            if not scalar.isna():
                like = TimeScalar.from_vector(self, np.nan)
                if scalar._meta_key() != like._meta_key():
                    raise ValueError(
                        "fill value has different chronon metadata"
                    )
                fill = scalar.value

        if len(self) == 0:
            if not np.all(positions == -1):
                raise IndexError("cannot take from an empty TimeVector")
            values = np.full(len(positions), fill, dtype=np.float64)
        else:
            values = np.asarray(self.values, dtype=np.float64)[positions]
            values[positions == -1] = fill
        return self._new(values)

    def copy(self) -> "TimeVector":
        """Return a copy whose values can be mutated independently."""
        return self._new(np.array(self.values, copy=True))

    def diff(self, lag: int = 1, differences: int = 1) -> "TimeVector":
        """Return lagged differences, matching R's ``diff.mt_time``.

        Each difference is computed with the vector's own subtraction, so time
        points produce durations and durations stay durations.
        """
        if (
            not isinstance(lag, (int, np.integer))
            or not isinstance(differences, (int, np.integer))
            or lag < 1
            or differences < 1
        ):
            raise ValueError("lag and differences must be integers >= 1")
        result: TimeVector = self
        for _ in range(int(differences)):
            count = max(len(result) - int(lag), 0)
            if count == 0:
                result = result.take([])
            else:
                result = result[int(lag):] - result[:count]
        return result

    def unique(self) -> "TimeVector":
        """Return unique values in first-occurrence order.

        Matches R's ``unique()`` for a single-chronon vector: missing values
        count as one value and the vector's metadata is preserved. R's mixed
        ``Mixtime`` deduplication is not ported because the vecvec
        implementation loses parts; use the pandas extension for that.
        """
        seen: set[float | None] = set()
        positions: list[int] = []
        for position, value in enumerate(self.values):
            key = _unique_key(value)
            if key not in seen:
                seen.add(key)
                positions.append(position)
        return self.take(positions)

    def duplicated(self, keep: str | bool = "first") -> np.ndarray:
        """Return a boolean mask of duplicate values.

        ``keep="first"`` mirrors R's default ``duplicated()``. ``keep="last"``
        follows base R's ``fromLast = TRUE`` semantics (mixtime's own method
        ignores that argument), and ``keep=False`` marks every occurrence of a
        duplicated value, as in pandas.
        """
        if keep not in ("first", "last", False):
            raise ValueError("keep must be 'first', 'last', or False")
        positions: dict[float | None, list[int]] = {}
        for position, value in enumerate(self.values):
            positions.setdefault(_unique_key(value), []).append(position)
        result = np.zeros(len(self), dtype=bool)
        for indices in positions.values():
            if len(indices) < 2:
                continue
            if keep == "first":
                result[indices[1:]] = True
            elif keep == "last":
                result[indices[:-1]] = True
            else:
                result[indices] = True
        return result

    def _n_extreme(
        self, n: int, *, largest: bool, keep: str
    ) -> "TimeVector":
        if keep not in {"first", "last", "all"}:
            raise ValueError("keep must be 'first', 'last', or 'all'")
        if n <= 0:
            return self.take([])
        proxy = self.order_values()
        present = np.flatnonzero(~np.isnan(proxy))
        if present.size == 0:
            return self.take([])
        values = -proxy[present] if largest else proxy[present]
        if keep == "last":
            order = present[::-1][np.argsort(values[::-1], kind="stable")]
        else:
            order = present[np.argsort(values, kind="stable")]
        if keep == "all" and order.size > n:
            boundary = proxy[order[n - 1]]
            order = order[proxy[order] == boundary]
        else:
            order = order[:n]
        return self.take(order)

    def nlargest(self, n: int = 5, keep: str = "first") -> "TimeVector":
        """Return the ``n`` latest values, chronologically."""
        return self._n_extreme(n, largest=True, keep=keep)

    def nsmallest(self, n: int = 5, keep: str = "first") -> "TimeVector":
        """Return the ``n`` earliest values, chronologically."""
        return self._n_extreme(n, largest=False, keep=keep)

    # -- ordering ----------------------------------------------------------
    def order_values(self) -> np.ndarray:
        """Return the values used to order this vector.

        Linear and duration vectors order by their chronon value. Cyclical
        vectors order by their position within the cycle, matching R's
        ``vec_proxy_order``. Missing values remain ``NaN``.
        """
        values = np.asarray(self.values, dtype=np.float64)
        if self.kind != "cyclical":
            return values
        if self.cycle is None:
            raise ValueError("cyclical time is missing its cycle")
        return _cyclical_positions(
            values,
            self.chronon,
            self.cycle,
            self.calendar,
            self.timezone,
            continuous=not self.discrete,
        )

    def as_numeric(self) -> np.ndarray:
        """Return values as R's ``as.numeric()`` sees them.

        Linear time and durations return their raw chronon counts. Cyclical
        time returns each value's position within its cycle, offset by the
        label scheme's starting value (for example ``1`` for month-of-year and
        day-of-week, ``0`` for hour/minute/second); missing values stay
        ``NaN``. The raw underlying buffer remains available as ``values``.
        """
        values = np.asarray(self.values, dtype=np.float64)
        if self.kind != "cyclical":
            return values.copy()
        if self.cycle is None:
            raise ValueError("cyclical time is missing its cycle")
        positions = _cyclical_positions(
            values,
            self.chronon,
            self.cycle,
            self.calendar,
            self.timezone,
            continuous=not self.discrete,
        )
        return positions + _cyclical_label_start(self.chronon, self.cycle)

    def argsort(
        self,
        *,
        decreasing: bool = False,
        na_position: str = "last",
        align_discrete: float = 0.5,
    ) -> np.ndarray:
        """Return positions that sort this vector chronologically.

        ``na_position`` is ``"first"``, ``"last"``, or ``"drop"``. The default
        keeps missing values last, matching R's ``order()``.
        """
        return _argsort_proxy(
            self.order_values(),
            decreasing=decreasing,
            na_position=na_position,
        )

    def sort(
        self,
        *,
        decreasing: bool = False,
        na_position: str = "drop",
        align_discrete: float = 0.5,
    ) -> "TimeVector":
        """Sort chronologically; missing values are dropped by default.

        R's ``sort()`` drops missing values unless ``na.last`` is supplied, so
        ``na_position="drop"`` is the default here.
        """
        order = self.argsort(
            decreasing=decreasing,
            na_position=na_position,
        )
        return self._new(np.asarray(self.values)[order])

    def _extreme(self, which: str, *, skipna: bool = False) -> Any:
        from .scalar import TimeScalar

        values = np.asarray(self.values, dtype=np.float64)
        if values.size == 0:
            raise ValueError(f"{which}() arg is an empty sequence")
        missing = np.isnan(values)
        if missing.all() or (not skipna and missing.any()):
            return TimeScalar.from_vector(self, np.nan)
        proxy = self.order_values()
        order = _argsort_proxy(proxy, decreasing=False, na_position="drop")
        index = order[0] if which == "min" else order[-1]
        return TimeScalar.from_vector(self, values[index])

    def min(self, *, skipna: bool = False) -> Any:
        """Return the earliest value as a :class:`~mixtime.scalar.TimeScalar`.

        Missing values propagate unless ``skipna=True``, matching R's
        ``min(..., na.rm = FALSE)`` default. Cyclical time orders by position
        within its cycle and returns the actual stored element.
        """
        return self._extreme("min", skipna=skipna)

    def max(self, *, skipna: bool = False) -> Any:
        """Return the latest value as a :class:`~mixtime.scalar.TimeScalar`.

        Missing values propagate unless ``skipna=True``, matching R's
        ``max(..., na.rm = FALSE)`` default. Cyclical time orders by position
        within its cycle and returns the actual stored element.
        """
        return self._extreme("max", skipna=skipna)

    def __array__(self, dtype: Any = None) -> np.ndarray:
        if dtype is None:
            return np.asarray(self.values)
        return np.asarray(self.values, dtype=dtype)

    def _new(
        self, values: Any, *, discrete: bool | None = None
    ) -> "TimeVector":
        return type(self)(
            values,
            self.chronon,
            discrete=self.discrete if discrete is None else discrete,
            calendar=self.calendar,
            cycle=self.cycle,
            timezone=self.timezone,
        )

    # -- display -----------------------------------------------------------
    def format(self, fmt: str | None = None) -> list[str]:
        """Format every element as a string.

        Without ``fmt``, each kind uses its canonical representation, for
        example ``"2024 Mar"`` for months, ``"2024-03-01"`` for days, and
        ``"1.0 months"`` for durations. Missing values render as ``"NA"``.

        ``fmt`` accepts R-style component tokens (``{lin(year)}``,
        ``{cyc(month, year)}``) and strftime-style tokens: ``%Y``, ``%y``,
        ``%m``, ``%b``, ``%B``, ``%d``, ``%q``, ``%H``, ``%M``, ``%S``,
        ``%f``, ``%j``, ``%a``, ``%A``, and ``%%``.
        """
        if fmt is None:
            return [self._format_one(value) for value in self.values]
        return [self._format_with(value, fmt) for value in self.values]

    def __str__(self) -> str:
        return " ".join(self.format())

    def __repr__(self) -> str:
        body = ", ".join(self.format())
        return f"<{type(self).__name__}({self.chronon.name})[{len(self)}]: {body}>"

    # -- conversion --------------------------------------------------------
    def astype(self, chronon: Unit | str, *, discrete: bool | None = None) -> "TimeVector":
        """Convert to another chronon, keeping the vector kind.

        Time points convert as anchored calendar positions, so a day inside a
        month maps to that month. Durations convert as unanchored spans;
        converting a duration between calendar units (month, quarter, year)
        and fixed units (week, day, second) raises ``ValueError`` because the
        ratio depends on the calendar position. ``discrete`` defaults to the
        current setting, and discrete durations truncate fractions.
        """
        unit = _normalize_unit(chronon, self.calendar)
        target_discrete = self.discrete if discrete is None else discrete
        if self.kind == "duration":
            values = self.calendar.convert(
                self.values,
                self.chronon,
                unit,
                discrete=False,
                duration=True,
                anchored=False,
            )
            if target_discrete:
                values = _coerce_values(np.trunc(values), True)
            return type(self)(
                values,
                unit,
                discrete=target_discrete,
                calendar=self.calendar,
                cycle=self.cycle,
                timezone=self.timezone,
            )
        _check_discrete_conversion(self.chronon, unit, self.discrete)
        target_unit = inherit_props(unit, self.chronon)
        values = convert_values(
            self.values,
            self.chronon,
            target_unit,
            self.calendar,
            discrete=bool(target_discrete),
        )
        out_tz = None if target_unit.timezone in (None, "") else target_unit.timezone
        return type(self)(
            values,
            target_unit,
            discrete=target_discrete,
            calendar=self.calendar,
            cycle=self.cycle,
            timezone=out_tz,
        )

    # -- arithmetic --------------------------------------------------------
    def __add__(self, other: Any) -> "TimeVector":
        if isinstance(other, Duration):
            if isinstance(self, Duration):
                unit = _common_unit(self.chronon, other.chronon, duration=True)
                left = self.calendar.convert(
                    self.values,
                    self.chronon,
                    unit,
                    discrete=False,
                    duration=True,
                    anchored=False,
                )
                right = self.calendar.convert(
                    other.values,
                    other.chronon,
                    unit,
                    discrete=False,
                    duration=True,
                    anchored=False,
                )
                # Duration arithmetic returns a continuous duration in R,
                # even when both inputs are whole-granule durations.
                return Duration(
                    _coerce_values(left + right, False),
                    unit,
                    discrete=False,
                    calendar=self.calendar,
                )
            return self._shift_duration(other, 1, "clamp")
        if isinstance(self, Duration) and isinstance(other, TimeVector):
            return other + self
        if isinstance(self, Duration) and np.isscalar(other):
            return Duration(
                _coerce_values(self.values + float(other), False),
                self.chronon,
                discrete=False,
                calendar=self.calendar,
            )
        if not isinstance(self, Duration) and np.isscalar(other):
            # A bare number advances raw chronon counts, mirroring R's
            # implicit-chronon arithmetic. Python integers map to R integers
            # (discrete) and Python floats to R doubles (continuous).
            discrete = self.discrete and isinstance(other, (int, np.integer))
            return self._new(
                _coerce_values(self.values + float(other), discrete),
                discrete=discrete,
            )
        return NotImplemented

    def __radd__(self, other: Any) -> "TimeVector":
        return self.__add__(other)

    def __sub__(self, other: Any) -> "TimeVector":
        if isinstance(self, Duration) and isinstance(other, Duration):
            unit = _common_unit(self.chronon, other.chronon, duration=True)
            left = self.calendar.convert(
                self.values,
                self.chronon,
                unit,
                discrete=False,
                duration=True,
                anchored=False,
            )
            right = self.calendar.convert(
                other.values,
                other.chronon,
                unit,
                discrete=False,
                duration=True,
                anchored=False,
            )
            # A difference between time points is a continuous duration, even
            # when both time points are discrete (matching R's double result).
            return Duration(
                _coerce_values(left - right, False),
                unit,
                discrete=False,
                calendar=self.calendar,
            )
        if isinstance(other, Duration) and not isinstance(self, Duration):
            return self._shift_duration(other, -1, "clamp")
        if isinstance(self, TimeVector) and isinstance(other, TimeVector) and not isinstance(self, Duration):
            if isinstance(other, CyclicalFree):
                raise TypeError(
                    "Cannot subtract a free cyclical position from a time point"
                )
            if self.calendar is not other.calendar:
                raise ValueError("Cannot subtract time vectors from different calendars")
            if not granules_identical(
                self.chronon, other.chronon
            ) and (self.discrete or other.discrete):
                raise ValueError(
                    "The difference between time points of different chronons is "
                    "indeterminate when either is discrete"
                )
            unit = _common_unit(self.chronon, other.chronon, duration=False)
            left = _convert_time_values(
                self.values,
                self.chronon,
                unit,
                self.calendar,
                discrete=False,
            )
            right = _convert_time_values(
                other.values,
                other.chronon,
                unit,
                other.calendar,
                discrete=False,
            )
            # A difference between time points is a continuous duration, even
            # when both time points are discrete (matching R's double result).
            return Duration(
                _coerce_values(left - right, False),
                unit,
                discrete=False,
                calendar=self.calendar,
            )
        if isinstance(self, Duration) and np.isscalar(other):
            return Duration(
                _coerce_values(self.values - float(other), False),
                self.chronon,
                discrete=False,
                calendar=self.calendar,
            )
        if not isinstance(self, Duration) and np.isscalar(other):
            discrete = self.discrete and isinstance(other, (int, np.integer))
            return self._new(
                _coerce_values(self.values - float(other), discrete),
                discrete=discrete,
            )
        return NotImplemented

    def __rsub__(self, other: Any) -> "TimeVector":
        if not isinstance(self, Duration):
            raise TypeError(
                "Can't subtract a time point from a number or duration, "
                "or negate it; subtract a duration from the time point "
                "instead, or take the difference of two time points"
            )
        if np.isscalar(other):
            discrete = self.discrete and isinstance(other, (int, np.integer))
            return self._new(
                _coerce_values(float(other) - self.values, discrete),
                discrete=discrete,
            )
        return NotImplemented

    def _shift_duration(
        self,
        other: "Duration",
        sign: int,
        on_invalid: str = "clamp",
    ) -> "TimeVector":
        """Shift by ``other`` using R's ``on_invalid`` strategies."""
        _check_on_invalid(on_invalid)
        shifted = self._calendar_shift_values(other, sign, on_invalid)
        if shifted is not None:
            values, invalid = shifted
        else:
            values, invalid = self._shift_with_duration(
                other, sign, on_invalid
            )
        _signal_invalid(invalid, on_invalid)
        return self._new(_coerce_values(values, self.discrete))

    def _shift_with_duration(
        self, other: "Duration", sign: int, on_invalid: str = "clamp"
    ) -> tuple[np.ndarray, np.ndarray]:
        """Context-aware duration shift following R's ``chronon_shift()``."""
        # Validate the duration for this chronon/discreteness before shifting.
        if self.discrete:
            if not _nests_in(self.chronon, other.chronon):
                calendar_like = {"year", "quarter", "month"}
                cross = (
                    (self.chronon.name in calendar_like)
                    != (other.chronon.name in calendar_like)
                )
                if cross and _fixed_seconds_for_unit(
                    self.chronon
                ) is None and _fixed_seconds_for_unit(other.chronon) is None:
                    raise ValueError(
                        f"Cannot shift {self.chronon!r} time points by "
                        f"{other.chronon!r}; the result is temporally "
                        "indeterminate"
                    )
                if cross:
                    raise ValueError(
                        f"Cannot shift {self.chronon!r} time points by "
                        f"{other.chronon!r}; the result is temporally "
                        "indeterminate"
                    )
                converted_duration = self.calendar.convert(
                    other.values,
                    other.chronon,
                    self.chronon,
                    discrete=False,
                    duration=True,
                    anchored=True,
                )
                _check_discrete_shift(
                    self.chronon, other.chronon, converted_duration
                )
        else:
            _check_duration_shift(self.chronon, other.chronon, self.discrete)

        duration_unit = Unit(
            other.chronon.name,
            1,
            other.chronon.calendar or self.calendar,
            None,
        )
        amounts = (
            np.asarray(other.values, dtype=float).reshape(-1)
            * float(other.chronon.n)
            * float(sign)
        )
        self_count = len(self)
        if self_count == 0 or amounts.size == 0:
            if self_count != 0 and amounts.size != 0:
                raise ValueError(
                    "duration length must be 1 or match the time vector length"
                )
            count = 0
        elif self_count == 1:
            count = amounts.size
        elif amounts.size == 1:
            count = self_count
        elif amounts.size == self_count:
            count = self_count
        else:
            raise ValueError(
                "duration length must be 1 or match the time vector length"
            )
        if amounts.size == 1 and count > 1:
            amounts = np.full(count, float(amounts[0]), dtype=float)
        elif amounts.size == 0:
            amounts = np.asarray([], dtype=float)

        ctx_unit = Unit(
            self.chronon.name,
            self.chronon.n,
            self.chronon.calendar or self.calendar,
            self.chronon.timezone,
        )
        x = np.asarray(
            convert_values(
                self.values,
                self.chronon,
                ctx_unit,
                self.calendar,
                discrete=False,
            ),
            dtype=float,
        )
        if count > 0 and x.size == 1 and count > 1:
            x = np.full(count, float(x[0]), dtype=float)
        base_unit = ctx_unit
        base_x = x
        if float(base_unit.n) != 1.0:
            base_unit = Unit(
                ctx_unit.name, 1, ctx_unit.calendar, ctx_unit.timezone
            )
            base_x = np.asarray(
                convert_values(
                    x, ctx_unit, base_unit, self.calendar, discrete=False
                ),
                dtype=float,
            )

        fixed = _fixed_seconds_for_unit(duration_unit)
        exact = (
            has_offset(base_unit.timezone)
            and fixed is not None
            and fixed < 86_400.0
        )
        invalid = np.zeros(count, dtype=bool)
        if exact:
            seconds = np.asarray(
                to_utc(base_unit, base_x, self.calendar), dtype=float
            ) + amounts * float(fixed)
            shifted = np.asarray(
                from_utc(
                    base_unit, seconds, self.calendar, discrete=False
                ),
                dtype=float,
            )
        else:
            local = np.asarray(
                to_local(base_unit, base_x, self.calendar), dtype=float
            )
            unit_ctx = Unit(
                duration_unit.name,
                1,
                duration_unit.calendar,
                base_unit.timezone,
            )
            if _shift_needs_clamping(base_unit, unit_ctx):
                local, day_invalid = _local_shift_clamped(
                    local,
                    base_unit,
                    unit_ctx,
                    amounts,
                    self.calendar,
                    discrete=self.discrete,
                    on_invalid=on_invalid,
                )
                invalid |= day_invalid
            else:
                at = np.asarray(
                    convert_graph(
                        local,
                        base_unit,
                        unit_ctx,
                        self.calendar,
                        discrete=False,
                    ),
                    dtype=float,
                )
                local = np.asarray(
                    convert_graph(
                        at + amounts,
                        unit_ctx,
                        base_unit,
                        self.calendar,
                        discrete=False,
                    ),
                    dtype=float,
                )
            resolved, gap_invalid = from_local(
                base_unit,
                local,
                self.calendar,
                discrete=self.discrete,
                on_invalid=on_invalid,
            )
            shifted = np.asarray(resolved, dtype=float)
            invalid |= np.asarray(gap_invalid, dtype=bool)

        if base_unit is not ctx_unit:
            shifted = np.asarray(
                convert_values(
                    shifted,
                    base_unit,
                    ctx_unit,
                    self.calendar,
                    discrete=False,
                ),
                dtype=float,
            )
        out = np.asarray(
            convert_values(
                shifted,
                ctx_unit,
                self.chronon,
                self.calendar,
                discrete=False,
            ),
            dtype=float,
        )
        if self.discrete:
            out = np.asarray(round_ulp(out), dtype=float)
        return _coerce_values(out, self.discrete), invalid

    def _duration_values_in_chronon(self, other: "Duration") -> np.ndarray:
        _check_duration_shift(self.chronon, other.chronon, self.discrete)
        values = self.calendar.convert(
            other.values,
            other.chronon,
            self.chronon,
            discrete=False,
            duration=True,
            anchored=True,
        )
        if self.discrete:
            _check_discrete_shift(self.chronon, other.chronon, values)
        return values

    def _calendar_shift_values(
        self, other: "Duration", sign: int, on_invalid: str = "clamp"
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Shift dates and datetimes with calendar-field arithmetic.

        Day-or-longer durations keep the local wall-clock reading for
        datetimes, which is what R does in a time zone. Month/year shifts clamp
        the day to the last valid day of the target month. Returns ``None``
        when the ordinary chronon conversion path should be used instead.
        """
        if self.kind != "linear" or isinstance(self, Duration):
            return None
        duration_name = other.chronon.name
        if duration_name not in _CALENDAR_SHIFT_UNITS:
            return None
        time_name = self.chronon.name
        if time_name == "day":
            return _shift_date_values(
                self.values,
                other,
                sign,
                self.discrete,
                on_invalid=on_invalid,
            )
        if time_name == "second":
            return _shift_datetime_values(
                self.values,
                other,
                sign,
                self.timezone,
                discrete=self.discrete,
                on_invalid=on_invalid,
            )
        return None

    def __mul__(self, other: Any) -> "Duration":
        if isinstance(self, Duration) and np.isscalar(other):
            return Duration(
                _coerce_values(self.values * float(other), False),
                self.chronon,
                discrete=False,
                calendar=self.calendar,
            )
        return NotImplemented

    def __rmul__(self, other: Any) -> "Duration":
        return self.__mul__(other)

    def __truediv__(self, other: Any) -> Any:
        if isinstance(self, Duration) and isinstance(other, Duration):
            unit = _common_unit(self.chronon, other.chronon, duration=True)
            left = self.calendar.convert(
                self.values,
                self.chronon,
                unit,
                discrete=False,
                duration=True,
                anchored=False,
            )
            right = other.calendar.convert(
                other.values,
                other.chronon,
                unit,
                discrete=False,
                duration=True,
                anchored=False,
            )
            values = left / right
            return float(values[0]) if values.size == 1 else values
        if isinstance(self, Duration) and np.isscalar(other):
            return Duration(
                _coerce_values(self.values / float(other), False),
                self.chronon,
                discrete=False,
                calendar=self.calendar,
            )
        return NotImplemented

    def __neg__(self) -> "Duration":
        if isinstance(self, Duration):
            return Duration(
                _coerce_values(-self.values, False),
                self.chronon,
                discrete=False,
                calendar=self.calendar,
            )
        raise TypeError("unary - is only supported for durations")

    def __eq__(self, other: Any) -> np.ndarray:
        if isinstance(other, TimeVector):
            return self._compare(other, "==")
        if _is_time_scalar(other):
            return self._compare(other.to_vector(), "==")
        if _is_missing(other):
            return self._compare(self._missing_like(), "==")
        raise TypeError(f"Cannot compare TimeVector with {type(other)}")

    def __ne__(self, other: Any) -> np.ndarray:
        return np.logical_not(self.__eq__(other))

    def _missing_like(self) -> "TimeVector":
        """Return an all-missing vector with this vector's metadata."""
        return self.take(np.full(len(self), -1), allow_fill=True)

    def __lt__(self, other: Any) -> np.ndarray:
        return self._compare(other, "<")

    def __le__(self, other: Any) -> np.ndarray:
        return self._compare(other, "<=")

    def __gt__(self, other: Any) -> np.ndarray:
        return self._compare(other, ">")

    def __ge__(self, other: Any) -> np.ndarray:
        return self._compare(other, ">=")

    def _compare(self, other: Any, op: str) -> np.ndarray:
        if _is_time_scalar(other):
            other = other.to_vector()
        if not isinstance(other, TimeVector):
            raise TypeError(f"Cannot compare TimeVector with {type(other)!r}")
        if isinstance(self, Duration) != isinstance(other, Duration):
            raise TypeError("Cannot compare a duration with a time point")
        if self.kind == "cyclical_free" or other.kind == "cyclical_free":
            if op == "!=":
                return np.logical_not(self._compare(other, "=="))
            self_missing = self.isna()
            other_missing = other.isna()
            missing = self_missing | other_missing
            result = np.asarray(
                _free_vector_relation(self, other, op), dtype=bool
            )
            if op == "==":
                return np.where(
                    self_missing & other_missing,
                    True,
                    np.where(missing, False, result),
                )
            return np.where(missing, False, result)
        if self.kind != other.kind:
            raise TypeError(
                f"Cannot compare {self.kind} time with {other.kind} time"
            )

        if op == "!=":
            return np.logical_not(self._compare(other, "=="))

        self_missing = self.isna()
        other_missing = other.isna()
        missing = self_missing | other_missing

        if isinstance(self, Duration):
            common = _common_unit(self.chronon, other.chronon, duration=True)
            left = _convert_defined(
                self.values,
                self.chronon,
                common,
                self.calendar,
                duration=True,
                anchored=False,
            )
            right = _convert_defined(
                other.values,
                other.chronon,
                common,
                other.calendar,
                duration=True,
                anchored=False,
            )
            result = _duration_relation(op, left, right)
        else:
            common = _comparison_unit(self.chronon, other.chronon)
            if self.kind == "cyclical":
                cycle = _common_cycle([self, other])
                assert cycle is not None
                x_start, x_end = _cyclical_interval(
                    self.values,
                    self.chronon,
                    common,
                    cycle,
                    self.calendar,
                    self.discrete,
                    self.timezone,
                )
                y_start, y_end = _cyclical_interval(
                    other.values,
                    other.chronon,
                    common,
                    cycle,
                    other.calendar,
                    other.discrete,
                    other.timezone,
                )
            else:
                x_start, x_end = _linear_interval(
                    self.values,
                    self.chronon,
                    common,
                    self.calendar,
                    self.discrete,
                )
                y_start, y_end = _linear_interval(
                    other.values,
                    other.chronon,
                    common,
                    other.calendar,
                    other.discrete,
                )
            result = _relation(op, x_start, x_end, y_start, y_end)

        result = np.asarray(result, dtype=bool)
        if op == "==":
            result = np.where(
                self_missing & other_missing,
                True,
                np.where(missing, False, result),
            )
        else:
            result = np.where(missing, False, result)
        return result

    def to_pandas(self) -> Any:
        """Return a pandas index for linear Gregorian time.

        pandas is optional; importing this method without pandas raises a
        clear ImportError.
        """
        try:
            import pandas as pd
        except ImportError as exc:  # pragma: no cover - depends on env
            raise ImportError(
                "pandas is required for to_pandas(); install mixtime[pandas]"
            ) from exc

        if self.kind != "linear":
            raise TypeError("to_pandas() is only implemented for linear time")

        name = self.chronon.name
        if name == "year":
            periods = [
                pd.Period(year=int(np.floor(value)) + 1970, freq="Y")
                for value in self.values
            ]
            return pd.PeriodIndex(periods, freq="Y")
        if name == "quarter":
            periods = []
            for value in self.values:
                year = int(np.floor(value / 4.0)) + 1970
                quarter = int(np.floor(value) % 4) + 1
                periods.append(pd.Period(year=year, quarter=quarter, freq="Q"))
            return pd.PeriodIndex(periods, freq="Q")
        if name == "month":
            periods = []
            for value in self.values:
                year = int(np.floor(value / 12.0)) + 1970
                month = int(np.floor(value) % 12) + 1
                periods.append(pd.Period(year=year, month=month, freq="M"))
            return pd.PeriodIndex(periods, freq="M")
        if name == "week":
            starts = [
                _date_from_day(float(value) * 7.0 - 3.0) for value in self.values
            ]
            return pd.PeriodIndex(starts, freq="W-SUN")
        if name == "day":
            return pd.DatetimeIndex([_date_from_day(value) for value in self.values])
        if name in {"second", "millisecond", "microsecond", "nanosecond"}:
            if self.timezone in (None, "", "UTC", "Etc/UTC"):
                values = [
                    _datetime_from_seconds(value, "UTC").replace(tzinfo=None)
                    for value in self.values
                ]
            else:
                values = [
                    _datetime_from_seconds(value, self.timezone)
                    for value in self.values
                ]
            return pd.DatetimeIndex(values)
        raise NotImplementedError(f"to_pandas() is not implemented for {name}")

    def to_pandas_series(self, name: str | None = None) -> Any:
        """Return this vector as a pandas Series with ``MixtimeDtype``.

        This is separate from :meth:`to_pandas`, which returns a pandas
        ``PeriodIndex``/``DatetimeIndex`` for linear time.
        """
        try:
            import pandas as pd
        except ImportError as exc:  # pragma: no cover - depends on env
            raise ImportError(
                "pandas is required for to_pandas_series(); "
                "install mixtime[pandas]"
            ) from exc

        from .pandas_ext import MixtimeArray

        return pd.Series(MixtimeArray(self), name=name)

    # -- default formatting ------------------------------------------------
    def _format_one(self, value: Any) -> str:
        if _is_missing(value):
            return "NA"
        if isinstance(value, (int, float, np.number)) and not np.isfinite(value):
            return "Inf" if float(value) > 0 else "-Inf"
        name = self.chronon.name
        if self.kind == "duration":
            return _format_duration_vector(
                np.asarray([value]), self.chronon, self.discrete
            )[0]
        if self.kind == "cyclical":
            return self._format_cyclical(value)
        return self._format_linear(value)

    def _format_linear(self, value: Any) -> str:
        name = self.chronon.name
        suffix = _fraction_suffix(value, self.discrete)
        tzsuffix = _tz_suffix(value, self)

        if name == "year":
            result = _format_year_value(value, continuous=not self.discrete)
            return f"{result}{tzsuffix}"
        if name == "quarter":
            year, quarter = _quarter_parts(value)
            return f"{year} Q{quarter}{suffix}{tzsuffix}"
        if name == "month":
            year, month = _month_parts(value)
            return f"{year} {_MONTH_ABBR[month - 1]}{suffix}{tzsuffix}"
        if name == "day":
            return f"{_date_from_day(value).isoformat()}{suffix}{tzsuffix}"
        if name in {"hour", "minute", "second", "millisecond",
                    "microsecond", "nanosecond"}:
            local = _local_display_value(value, self)
            seconds = float(
                convert_graph(
                    np.asarray([local]),
                    self.chronon,
                    self.calendar.second,
                    self.calendar,
                    discrete=False,
                )[0]
            )
            dt = _datetime_from_seconds(seconds, "UTC")
            if name == "hour":
                base = f"{dt.strftime('%Y-%m-%d')} {dt.hour:02d}h"
            elif name == "minute":
                base = f"{dt.strftime('%Y-%m-%d')} {dt.hour:02d}:{dt.minute:02d}"
            elif name == "second":
                base = dt.strftime("%Y-%m-%d %H:%M:%S")
            else:
                digits = {"millisecond": 3, "microsecond": 6, "nanosecond": 9}[name]
                sub = dt.microsecond * 1000 if digits == 9 else dt.microsecond
                if digits == 3:
                    frac_digits = f"{dt.microsecond // 1000:03d}"
                elif digits == 6:
                    frac_digits = f"{dt.microsecond:06d}"
                else:
                    frac_digits = f"{dt.microsecond:06d}000"
                base = (
                    f"{dt.strftime('%Y-%m-%d %H:%M:%S')}.{frac_digits[:digits]}"
                )
            return f"{base}{suffix}{tzsuffix}"
        if name == "week":
            iso = _date_from_day(np.floor(float(value)) * 7.0).isocalendar()
            return f"{iso.year} W{iso.week:02d}{suffix}{tzsuffix}"
        return f"{value}{suffix}{tzsuffix}"

    def _format_cyclical(self, value: Any) -> str:
        if self.cycle is None:
            return self._format_linear(value)
        chronon = self.chronon.name
        cycle = self.cycle.name
        mod = _cycle_offset(
            value, self.chronon, self.cycle, self.calendar, self.timezone
        )
        suffix = _fraction_suffix(value, self.discrete)
        tzsuffix = _tz_suffix(value, self)
        floor_mod = int(np.floor(mod))

        if chronon == "month" and cycle == "year":
            return f"{_MONTH_ABBR[floor_mod % 12]}{suffix}{tzsuffix}"
        if chronon == "quarter" and cycle == "year":
            return f"Q{floor_mod + 1}{suffix}{tzsuffix}"
        if chronon == "day" and cycle == "year":
            return f"D{floor_mod + 1:02d}{suffix}{tzsuffix}"
        if chronon == "day" and cycle == "month":
            return f"D{floor_mod + 1:02d}{suffix}{tzsuffix}"
        if chronon == "day" and cycle == "week":
            return f"{_WEEKDAY_ABBR[floor_mod % 7]}{suffix}{tzsuffix}"
        if chronon == "week" and cycle == "year":
            return f"W{floor_mod + 1:02d}{suffix}{tzsuffix}"
        if chronon == "month" and cycle == "quarter":
            return f"M{floor_mod}{suffix}{tzsuffix}"
        if chronon == "hour" and cycle == "day":
            return f"h{floor_mod % 24:02d}{suffix}{tzsuffix}"
        if chronon == "minute" and cycle == "hour":
            return f"m{floor_mod % 60:02d}{suffix}{tzsuffix}"
        if chronon == "minute" and cycle == "day":
            minutes = floor_mod % 1440
            hour, minute = divmod(minutes, 60)
            return f"{hour:02d}:{minute:02d}{suffix}{tzsuffix}"
        if chronon == "second" and cycle == "minute":
            return f"s{floor_mod % 60:02d}{suffix}{tzsuffix}"
        if chronon == "second" and cycle == "day":
            seconds = floor_mod % 86_400
            hour, rem = divmod(seconds, 3600)
            minute, second = divmod(rem, 60)
            return f"{hour:02d}:{minute:02d}:{second:02d}{suffix}{tzsuffix}"
        return f"{value}{suffix}{tzsuffix}"

    def _format_with(self, value: Any, fmt: str) -> str:
        if _is_missing(value):
            return "NA"
        if isinstance(value, (int, float, np.number)) and not np.isfinite(value):
            return "Inf" if float(value) > 0 else "-Inf"
        return _format_tokens(value, self, fmt)


class LinearTime(TimeVector):
    """A vector of time points on a linear timeline.

    Created by :func:`linear_time` or the granularity constructors such as
    :func:`yearmonth` and :func:`date`. Values are chronon counts since
    1970-01-01; ``chronon`` sets the resolution and ``discrete`` whether
    values are whole granules or fractional positions.
    """

    kind = "linear"


class CyclicalTime(TimeVector):
    """A vector of positions within a repeating cycle.

    ``chronon`` is the position unit and ``cycle`` the unit that repeats, so
    :func:`month_of_year` uses a month chronon within a year cycle. Values are
    stored as absolute chronon counts and interpreted modulo ``cycle``.
    """

    kind = "cyclical"

    def __init__(self, values: Any, chronon: Unit, cycle: Unit, **kwargs: Any) -> None:
        super().__init__(values, chronon, cycle=cycle, **kwargs)


class CyclicalFree(TimeVector):
    """A position within a repeating cycle with no enclosing cycle.

    Underspecified cyclical time (R's ``mt_cyclical_free``), created from bare
    numeric positions such as ``month_of_year(3)``. Values store the raw
    0-based within-cycle offset; ``as_numeric()`` adds the label start so it
    reads back the way the constructor accepts positions. A free value has no
    enclosing cycle, so only operations that do not need one are defined.
    """

    kind = "cyclical_free"

    def __init__(
        self,
        values: Any,
        chronon: Unit,
        cycle: Unit,
        **kwargs: Any,
    ) -> None:
        kwargs.pop("timezone", None)
        calendar = kwargs.pop("calendar", None)
        calendar = calendar or chronon.calendar or cycle.calendar or cal_gregorian
        unit = _normalize_unit(chronon, calendar)
        cycle_unit = _normalize_unit(cycle, calendar)
        unit = Unit(unit.name, unit.n, calendar, None)
        cycle_unit = Unit(cycle_unit.name, cycle_unit.n, calendar, None)
        super().__init__(
            values,
            unit,
            cycle=cycle_unit,
            calendar=calendar,
            timezone=None,
            **kwargs,
        )

    def as_numeric(self) -> np.ndarray:
        values = np.asarray(self.values, dtype=np.float64)
        return values + _cyclical_label_start(self.chronon, self.cycle)

    def order_values(self) -> np.ndarray:
        return np.asarray(self.values, dtype=np.float64)

    def format(self, fmt: str | None = None) -> list[str]:
        if fmt is None:
            return [self._format_one(value) for value in self.values]
        return [_format_free_with(value, self, fmt) for value in self.values]

    def _format_one(self, value: Any) -> str:
        if _is_missing(value):
            return "NA"
        if not np.isfinite(float(value)):
            return "Inf" if float(value) > 0 else "-Inf"
        return _format_free_label(
            float(value), self.chronon.name, self.cycle.name
        )

    # -- arithmetic --------------------------------------------------------
    def __add__(self, other: Any) -> "CyclicalFree":
        if isinstance(other, Duration):
            return _free_shift_duration(self, other, 1)
        if np.isscalar(other) and not isinstance(other, (str, bytes)):
            return _free_shift_numeric(self, other, 1)
        raise TypeError(
            "Only numbers and durations can be added to or subtracted from a "
            "free cyclical position"
        )

    def __radd__(self, other: Any) -> "CyclicalFree":
        if isinstance(other, Duration):
            return _free_shift_duration(self, other, 1)
        if np.isscalar(other) and not isinstance(other, (str, bytes)):
            return _free_shift_numeric(self, other, 1)
        return NotImplemented

    def __sub__(self, other: Any) -> Any:
        if isinstance(other, CyclicalFree):
            return _free_subtract(self, other)
        if isinstance(other, Duration):
            return _free_shift_duration(self, other, -1)
        if np.isscalar(other) and not isinstance(other, (str, bytes)):
            return _free_shift_numeric(self, other, -1)
        if isinstance(other, TimeVector):
            raise TypeError(
                "Cannot subtract a time point from a free cyclical position; "
                "which cycle it falls in is unknown"
            )
        raise TypeError(
            "Only numbers and durations can be added to or subtracted from a "
            "free cyclical position"
        )

    def __rsub__(self, other: Any) -> Any:
        raise TypeError(
            "Can't subtract a free cyclical position from a number, duration, "
            "or time point"
        )

    def __mul__(self, other: Any) -> Any:
        raise TypeError(
            "A free cyclical position is a position within its cycle, not an "
            "amount of time"
        )

    def __rmul__(self, other: Any) -> Any:
        return self.__mul__(other)

    def __truediv__(self, other: Any) -> Any:
        raise TypeError(
            "A free cyclical position is a position within its cycle, not an "
            "amount of time"
        )

    def __rtruediv__(self, other: Any) -> Any:
        return self.__truediv__(other)

    def __neg__(self) -> Any:
        raise TypeError(
            "Can't negate a free cyclical position; subtract it from another "
            "position to get a duration"
        )


class Duration(TimeVector):
    """A vector of elapsed time, stored as counts of ``chronon``.

    Durations are unanchored: ``months(1)`` is one month of elapsed time, not a
    calendar position, so adding it to a time point applies calendar clamping.
    Continuous by default, matching R's ``years(1)``.
    """

    kind = "duration"

    def format(self, fmt: str | None = None) -> list[str]:
        """Format each duration, for example ``"1.5 months"``."""
        if fmt is None:
            return _format_duration_vector(
                self.values, self.chronon, self.discrete
            )
        return super().format(fmt)


class Mixtime:
    """A mixed-granularity collection of time vectors.

    Each part keeps its own chronon, cycle, calendar, and timezone. This is the
    Python equivalent of mixtime's ``vecvec`` container, without trying to
    reproduce the R class system.
    """

    def __init__(self, parts: Iterable[TimeVector]) -> None:
        self.parts = [_as_time_vector(part) for part in parts]

    def __len__(self) -> int:
        return sum(len(part) for part in self.parts)

    def __getitem__(self, index: Any) -> "Mixtime":
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            if step != 1:
                parts: list[TimeVector] = []
                for position in range(start, stop, step):
                    parts.extend(self[position].parts)
                return Mixtime(parts)
            return self._slice(start, stop)
        if isinstance(index, (list, tuple, np.ndarray)):
            positions = np.asarray(index)
            if positions.dtype == bool:
                if positions.size != len(self):
                    raise IndexError(
                        "boolean index must match the Mixtime length"
                    )
                positions = np.flatnonzero(positions)
            return self.take(positions)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError("Mixtime index out of range")
        return self._slice(index, index + 1)

    def scalar(self, index: int) -> Any:
        """Return one element as a :class:`~mixtime.scalar.TimeScalar`."""
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError("Mixtime index out of range")
        offset = 0
        for part in self.parts:
            if index < offset + len(part):
                return part.scalar(index - offset)
            offset += len(part)
        raise IndexError("Mixtime index out of range")

    def isna(self) -> np.ndarray:
        """Return a boolean mask for missing values."""
        if not self.parts:
            return np.asarray([], dtype=bool)
        return np.concatenate([part.isna() for part in self.parts])

    def notna(self) -> np.ndarray:
        """Return the complement of :meth:`isna`."""
        return np.logical_not(self.isna())

    def take(
        self,
        indices: Any,
        *,
        allow_fill: bool = False,
        fill_value: Any = None,
    ) -> "Mixtime":
        """Select positions, optionally filling ``-1`` with a missing value."""
        from .scalar import (
            TimeScalar,
            _is_generic_missing_scalar,
            _mixtime_from_scalars,
        )

        positions = np.asarray(indices, dtype=np.int64).ravel()
        if not allow_fill:
            return _mixtime_from_scalars(
                (self.scalar(int(i)) for i in positions),
                inherit_missing=False,
            )

        explicit_fill = None
        if isinstance(fill_value, TimeScalar) and not _is_generic_missing_scalar(
            fill_value
        ):
            explicit_fill = fill_value
        scalars = []
        for output_position, position in enumerate(positions):
            position = int(position)
            if position != -1:
                scalars.append(self.scalar(position))
            elif explicit_fill is not None:
                scalars.append(explicit_fill)
            elif len(self):
                # Borrow the surrounding part's metadata so a shifted or
                # diffed column does not gain a stray day-granularity part.
                like = self.scalar(min(output_position, len(self) - 1))
                scalars.append(TimeScalar.missing(like))
            else:
                scalars.append(TimeScalar.missing())
        return _mixtime_from_scalars(scalars, inherit_missing=False)

    def copy(self) -> "Mixtime":
        """Return a copy whose parts can be mutated independently."""
        return Mixtime([part.copy() for part in self.parts])

    def to_pandas_series(self, name: str | None = None) -> Any:
        """Return this mixed container as a pandas Series with ``MixtimeDtype``."""
        try:
            import pandas as pd
        except ImportError as exc:  # pragma: no cover - depends on env
            raise ImportError(
                "pandas is required for to_pandas_series(); "
                "install mixtime[pandas]"
            ) from exc

        from .pandas_ext import MixtimeArray

        return pd.Series(MixtimeArray(self), name=name)

    def __add__(self, other: Any) -> "Mixtime":
        if isinstance(other, Duration):
            return Mixtime([part + other for part in self.parts])
        return NotImplemented

    def __radd__(self, other: Any) -> "Mixtime":
        return self.__add__(other)

    def __sub__(self, other: Any) -> "Mixtime":
        if isinstance(other, Duration):
            return Mixtime([part - other for part in self.parts])
        operands = self._operand_scalars(other)
        if operands is None:
            return NotImplemented
        from .scalar import _mixtime_from_scalars

        return _mixtime_from_scalars(
            _subtract_scalars(left, right)
            for left, right in self._scalar_pairs(operands)
        )

    def __rsub__(self, other: Any) -> "Mixtime":
        operands = self._operand_scalars(other)
        if operands is None:
            return NotImplemented
        from .scalar import _mixtime_from_scalars

        return _mixtime_from_scalars(
            _subtract_scalars(right, left)
            for left, right in self._scalar_pairs(operands)
        )

    def _operand_scalars(self, other: Any) -> list[Any] | None:
        if isinstance(other, Mixtime):
            _mixtime_mode(other.parts)
            return [other.scalar(i) for i in range(len(other))]
        if isinstance(other, TimeVector):
            return [other.scalar(i) for i in range(len(other))]
        if _is_time_scalar(other):
            return [other]
        return None

    def _scalar_pairs(
        self, operands: list[Any]
    ) -> Iterator[tuple[Any, Any]]:
        """Pair this vector's scalars with ``operands``, recycling length 1."""
        n_self = len(self)
        n_other = len(operands)
        if n_self == 0 or n_other == 0:
            if n_self != n_other:
                raise ValueError(
                    f"Can't recycle a Mixtime of length {n_self} to match "
                    f"length {n_other}."
                )
            return iter(())
        if n_self == n_other:
            return zip((self.scalar(i) for i in range(n_self)), operands)
        if n_other == 1:
            right = operands[0]
            return ((self.scalar(i), right) for i in range(n_self))
        if n_self == 1:
            left = self.scalar(0)
            return ((left, right) for right in operands)
        raise ValueError(
            f"Can't recycle a Mixtime of length {n_self} to match "
            f"length {n_other}."
        )

    def _compare_scalars_against(
        self, operands: list[Any], op: str
    ) -> np.ndarray:
        _mixtime_mode(self.parts)
        return np.asarray(
            [
                _compare_scalars(left, right, op)
                for left, right in self._scalar_pairs(operands)
            ],
            dtype=bool,
        )

    def __eq__(self, other: Any) -> np.ndarray:
        if _is_missing(other):
            missing = self.take([-1] * len(self), allow_fill=True)
            operands = [missing.scalar(i) for i in range(len(missing))]
            return self._compare_scalars_against(operands, "==")
        operands = self._operand_scalars(other)
        if operands is None:
            raise TypeError(f"Cannot compare Mixtime with {type(other)}")
        return self._compare_scalars_against(operands, "==")

    def __ne__(self, other: Any) -> np.ndarray:
        return np.logical_not(self.__eq__(other))

    def __lt__(self, other: Any) -> np.ndarray:
        operands = self._operand_scalars(other)
        if operands is None:
            return NotImplemented
        return self._compare_scalars_against(operands, "<")

    def __le__(self, other: Any) -> np.ndarray:
        operands = self._operand_scalars(other)
        if operands is None:
            return NotImplemented
        return self._compare_scalars_against(operands, "<=")

    def __gt__(self, other: Any) -> np.ndarray:
        operands = self._operand_scalars(other)
        if operands is None:
            return NotImplemented
        return self._compare_scalars_against(operands, ">")

    def __ge__(self, other: Any) -> np.ndarray:
        operands = self._operand_scalars(other)
        if operands is None:
            return NotImplemented
        return self._compare_scalars_against(operands, ">=")

    # -- ordering ----------------------------------------------------------
    def order_values(self, *, align_discrete: float = 0.5) -> np.ndarray:
        """Return R's ``vec_proxy_order`` for this mixed vector.

        Every part is converted to the finest shared chronon. Discrete values
        are nudged by ``align_discrete`` chronons before conversion (default
        0.5, a span's midpoint), matching R. Cyclical parts then order by their
        position within the shared cycle rather than their absolute chronon
        count.
        """
        if not self.parts:
            return np.asarray([], dtype=np.float64)

        mode = _mixtime_mode(self.parts)
        assert mode is not None
        common = _common_chronon(self.parts)
        cycle = _common_cycle(self.parts) if mode == "cyclical" else None
        multiple = len(self.parts) > 1

        pieces: list[np.ndarray] = []
        for part in self.parts:
            values = np.asarray(part.values, dtype=np.float64)
            if multiple and part.discrete:
                values = values + float(align_discrete)
            if mode == "duration":
                converted = _convert_defined(
                    values,
                    part.chronon,
                    common,
                    part.calendar,
                    duration=True,
                    anchored=False,
                )
            elif mode == "cyclical_free":
                converted = _free_scale_values(
                    values, part.chronon, common, part.calendar
                )
            else:
                converted = _convert_time_values(
                    values,
                    part.chronon,
                    common,
                    part.calendar,
                    discrete=False,
                )
            if mode == "cyclical":
                assert cycle is not None
                converted = _cyclical_positions(
                    converted,
                    common,
                    cycle,
                    part.calendar,
                    common.timezone,
                    continuous=(not part.discrete) or (multiple and part.discrete),
                )
            pieces.append(converted)
        return np.concatenate(pieces)

    def argsort(
        self,
        *,
        decreasing: bool = False,
        na_position: str = "last",
        align_discrete: float = 0.5,
    ) -> np.ndarray:
        """Return positions that sort this vector chronologically.

        ``na_position`` is ``"first"``, ``"last"``, or ``"drop"``. The default
        keeps missing values last, matching R's ``order()``. ``align_discrete``
        is the fractional position within a discrete span used for ordering.
        """
        return _argsort_proxy(
            self.order_values(align_discrete=align_discrete),
            decreasing=decreasing,
            na_position=na_position,
        )

    def sort(
        self,
        *,
        decreasing: bool = False,
        na_position: str = "drop",
        align_discrete: float = 0.5,
    ) -> "Mixtime":
        """Sort chronologically; missing values are dropped by default.

        R's ``sort()`` drops missing values unless ``na.last`` is supplied, so
        ``na_position="drop"`` is the default here. ``align_discrete`` is the
        fractional position within a discrete span used for ordering.
        """
        return self.take(
            self.argsort(
                decreasing=decreasing,
                na_position=na_position,
                align_discrete=align_discrete,
            )
        )

    def _extreme(self, which: str, *, skipna: bool = False) -> Any:
        from .scalar import TimeScalar

        if len(self) == 0:
            raise ValueError(f"{which}() arg is an empty sequence")
        proxy = self.order_values()
        mode = _mixtime_mode(self.parts)
        if mode is None:
            raise ValueError(f"{which}() arg is an empty sequence")
        missing = np.isnan(proxy)

        def missing_scalar() -> Any:
            """Build a missing scalar carrying the reduction's metadata."""
            common = _common_chronon(self.parts)
            cycle = _common_cycle(self.parts) if mode == "cyclical" else None
            return TimeScalar(
                None,
                common,
                kind=mode,
                discrete=all(part.discrete for part in self.parts),
                calendar=self.parts[0].calendar,
                cycle=cycle,
                timezone=common.timezone or self.parts[0].timezone,
            )

        if missing.all() or (not skipna and missing.any()):
            return missing_scalar()
        order = _argsort_proxy(proxy, decreasing=False, na_position="drop")
        index = int(order[0] if which == "min" else order[-1])
        # R's Summary selects the original element with order(), so the result
        # keeps that element's own chronon, cycle, and discreteness.
        return self.scalar(index)

    def min(self, *, skipna: bool = False) -> Any:
        """Return the earliest element as a :class:`~mixtime.scalar.TimeScalar`.

        Uses R's mixed ordering proxy and returns the selected element with its
        own chronon and metadata. Missing values propagate unless
        ``skipna=True``, matching R's ``na.rm = FALSE`` default.
        """
        return self._extreme("min", skipna=skipna)

    def max(self, *, skipna: bool = False) -> Any:
        """Return the latest element as a :class:`~mixtime.scalar.TimeScalar`."""
        return self._extreme("max", skipna=skipna)

    def _n_extreme(
        self, n: int, *, largest: bool, keep: str
    ) -> "Mixtime":
        if keep not in {"first", "last", "all"}:
            raise ValueError("keep must be 'first', 'last', or 'all'")
        if n <= 0:
            return Mixtime([])
        proxy = self.order_values()
        present = np.flatnonzero(~np.isnan(proxy))
        if present.size == 0:
            return Mixtime([])
        values = -proxy[present] if largest else proxy[present]
        if keep == "last":
            order = present[::-1][np.argsort(values[::-1], kind="stable")]
        else:
            order = present[np.argsort(values, kind="stable")]
        if keep == "all" and order.size > n:
            boundary = proxy[order[n - 1]]
            order = order[proxy[order] == boundary]
        else:
            order = order[:n]
        return self.take(order)

    def nlargest(self, n: int = 5, keep: str = "first") -> "Mixtime":
        """Return the ``n`` latest values, chronologically."""
        return self._n_extreme(n, largest=True, keep=keep)

    def nsmallest(self, n: int = 5, keep: str = "first") -> "Mixtime":
        """Return the ``n`` earliest values, chronologically."""
        return self._n_extreme(n, largest=False, keep=keep)

    def _slice(self, start: int, stop: int) -> "Mixtime":
        if start < 0:
            start += len(self)
        if stop < 0:
            stop += len(self)
        out: list[TimeVector] = []
        offset = 0
        for part in self.parts:
            part_start = offset
            part_stop = offset + len(part)
            offset = part_stop
            lo = max(start, part_start)
            hi = min(stop, part_stop)
            if lo < hi:
                out.append(part[lo - part_start:hi - part_start])
        return Mixtime(out)

    def __iter__(self) -> Iterator[TimeVector]:
        for part in self.parts:
            yield from part

    def format(self, fmt: str | None = None) -> list[str]:
        """Format every element across all parts, in part order.

        ``fmt`` behaves as in :meth:`TimeVector.format`.
        """
        out: list[str] = []
        for part in self.parts:
            out.extend(part.format(fmt))
        return out

    def __str__(self) -> str:
        return " ".join(self.format())

    def __repr__(self) -> str:
        body = ", ".join(self.format())
        return f"<Mixtime[{len(self)}]: {body}>"

    @property
    def values(self) -> np.ndarray:
        """Concatenated raw chronon counts across parts.

        Parts keep their own chronon, so convert with :meth:`astype` before
        treating the result as a single scale.
        """
        if not self.parts:
            return np.asarray([], dtype=np.float64)
        return np.concatenate([np.asarray(part.values) for part in self.parts])

    def as_numeric(self) -> np.ndarray:
        """Concatenate each part's R ``as.numeric()`` view, in part order.

        Cyclical parts contribute their within-cycle positions with the label
        start offset, matching R's ``as.numeric()`` on a mixed vector.
        """
        if not self.parts:
            return np.asarray([], dtype=np.float64)
        return np.concatenate([part.as_numeric() for part in self.parts])

    def astype(self, chronon: Unit | str, *, discrete: bool | None = None) -> "Mixtime":
        """Convert every part to ``chronon``, keeping part boundaries."""
        return Mixtime([part.astype(chronon, discrete=discrete) for part in self.parts])


# ---------------------------------------------------------------------------
# Constructors


def linear_time(
    data: Any,
    chronon: Unit | str | None = None,
    *,
    discrete: bool | None = None,
    calendar: Calendar = cal_gregorian,
    tz: str | None = None,
) -> LinearTime:
    """Create a linear time vector with a chosen chronon."""
    calendar = _normalize_calendar(calendar)
    if chronon is None:
        chronon = _infer_chronon(data, calendar)
    discrete = _infer_discrete(data, discrete)
    unit = _normalize_unit(chronon, calendar, tz=tz)
    unit = _resolve_constructor_unit(unit, data, tz)
    values = _values_from_data(
        data, unit, discrete=discrete, calendar=calendar, tz=unit.timezone
    )
    out_tz = None if unit.timezone in (None, "") else unit.timezone
    return LinearTime(
        values,
        unit,
        discrete=discrete,
        calendar=calendar,
        timezone=out_tz,
    )


def _is_free_cyclical_input(data: Any) -> bool:
    if isinstance(data, (TimeVector, Mixtime, Duration)):
        return False
    pandas_values = _pandas_sequence(data)
    if pandas_values is not None:
        data = pandas_values
    if isinstance(data, (str, bytes)):
        return False
    if _is_temporal(data):
        return False
    if _is_missing(data):
        return True
    if isinstance(data, (list, tuple, np.ndarray)):
        items = list(data)
        if not items:
            return True
        for item in items:
            if _is_missing(item):
                continue
            if isinstance(item, (bool, np.bool_)):
                return False
            if not isinstance(item, (int, float, np.integer, np.floating)):
                return False
        return True
    if isinstance(data, (bool, np.bool_)):
        return False
    return isinstance(data, (int, float, np.integer, np.floating))


def _free_cyclical_values(
    data: Any,
    unit: Unit,
    cycle: Unit,
    calendar: Calendar,
    *,
    discrete: bool,
) -> np.ndarray:
    pandas_values = _pandas_sequence(data)
    if pandas_values is not None:
        data = pandas_values
    if isinstance(data, (list, tuple, np.ndarray)):
        items = list(data)
    else:
        items = [data]
    raw: list[float] = []
    for item in items:
        if _is_missing(item):
            raw.append(float("nan"))
            continue
        try:
            number = float(item)
        except (TypeError, ValueError):
            raw.append(float("nan"))
            continue
        raw.append(number if np.isfinite(number) else float("nan"))
    values = np.asarray(raw, dtype=np.float64)
    if discrete:
        values = np.where(np.isfinite(values), np.rint(values), np.nan)
    positions = values - _cyclical_label_start(unit, cycle)
    max_card = _cyclical_max_cardinality(unit, cycle, calendar)
    if max_card is not None:
        invalid = np.isfinite(positions) & (
            (positions < 0) | (positions >= max_card)
        )
        positions = np.where(invalid, np.nan, positions)
    return _coerce_values(positions, discrete)


def cyclical_time(
    data: Any,
    chronon: Unit | str,
    cycle: Unit | str,
    *,
    discrete: bool | None = None,
    calendar: Calendar = cal_gregorian,
    tz: str | None = None,
) -> CyclicalTime | CyclicalFree:
    """Create a cyclical time vector (a position within a repeating cycle).

    Numeric input creates underspecified/free cyclical time (R 0.5.2's
    ``mt_cyclical_free``), with values following the chronon's 1-based or
    0-based display labelling. Strings, temporal objects and existing time
    vectors create located cyclical time.
    """
    calendar = _normalize_calendar(calendar)
    discrete = _infer_discrete(data, discrete)
    unit = _normalize_unit(chronon, calendar, tz=tz)
    unit = _resolve_constructor_unit(unit, data, tz)
    cycle_unit = _normalize_unit(cycle, calendar, tz=tz)
    cycle_unit = inherit_props(cycle_unit, unit)
    if _is_free_cyclical_input(data):
        values = _free_cyclical_values(
            data, unit, cycle_unit, calendar, discrete=discrete
        )
        return CyclicalFree(
            values,
            unit,
            cycle_unit,
            discrete=discrete,
            calendar=calendar,
        )
    values = _values_from_data(
        data, unit, discrete=discrete, calendar=calendar, tz=unit.timezone
    )
    out_tz = None if unit.timezone in (None, "") else unit.timezone
    return CyclicalTime(
        values,
        unit,
        cycle_unit,
        discrete=discrete,
        calendar=calendar,
        timezone=out_tz,
    )


def duration(
    data: Any,
    chronon: Unit | str,
    *,
    discrete: bool | None = None,
    calendar: Calendar = cal_gregorian,
) -> Duration:
    """Create a duration vector in ``chronon`` units.

    Durations are continuous by default, matching R's double-valued helpers
    such as ``years(1)``. Pass ``discrete=True`` for whole-granule durations.
    """
    calendar = _normalize_calendar(calendar)
    unit = _normalize_unit(chronon, calendar)
    if isinstance(data, TimeVector) and not isinstance(data, Duration):
        raise ValueError(
            "duration() converts duration vectors; use mixtime() to convert "
            "time points"
        )
    if discrete is None:
        discrete = data.discrete if isinstance(data, Duration) else False
    if isinstance(data, Duration):
        values = calendar.convert(
            data.values,
            data.chronon,
            unit,
            discrete=False,
            duration=True,
            anchored=False,
        )
    else:
        values = _as_values(data)
    if discrete:
        values = _coerce_values(np.trunc(values), True)
    return Duration(values, unit, discrete=discrete, calendar=calendar)


def year(data: Any, *, discrete: bool | None = None, calendar: Calendar = cal_gregorian,
         tz: str | None = None) -> LinearTime:
    """Create a year-granularity time vector.

    Accepts year strings such as ``"2024"``, full dates, ``date``/``datetime``
    objects, or sequences of these. Numeric input is interpreted as a calendar
    year, matching R: ``year(2024)`` is year 2024 (stored as 54 years since
    1970). Other linear chronons interpret numeric input as counts since epoch.
    """
    return linear_time(data, calendar.year, discrete=discrete, calendar=calendar, tz=tz)


def yearquarter(data: Any, *, discrete: bool | None = None,
                calendar: Calendar = cal_gregorian, tz: str | None = None) -> LinearTime:
    """Create a quarter-granularity time vector.

    Accepts quarter strings (``"2024 Q1"``, ``"Q1 2024"``), month strings or dates,
    which map to their containing quarter, and numeric quarter counts since
    1970 Q1.
    """
    return linear_time(data, calendar.quarter, discrete=discrete, calendar=calendar, tz=tz)


def yearmonth(data: Any, *, discrete: bool | None = None,
              calendar: Calendar = cal_gregorian, tz: str | None = None) -> LinearTime:
    """Create a month-granularity time vector.

    Accepts month strings (``"2024-03"``, ``"2024 Mar"``), dates and datetimes, and
    numeric month counts since 1970-01.
    """
    return linear_time(data, calendar.month, discrete=discrete, calendar=calendar, tz=tz)


def yearweek(data: Any, *, discrete: bool | None = None,
             calendar: Calendar = cal_gregorian, tz: str | None = None) -> LinearTime:
    """Create a week-granularity time vector.

    Accepts ISO week strings (``"2024-W10"``), dates and datetimes, and numeric
    week counts since the epoch week. Weeks start on Monday.
    """
    return linear_time(data, _week_unit(calendar), discrete=discrete,
                       calendar=calendar, tz=tz)


def date(data: Any, *, discrete: bool | None = None,
         calendar: Calendar = cal_gregorian, tz: str | None = None) -> LinearTime:
    """Create a day-granularity time vector.

    Accepts date strings (``"2024-03-01"``), ``date``/``datetime`` objects, and
    numeric day counts since 1970-01-01. A datetime uses its local date in ``tz``.
    """
    return linear_time(data, calendar.day, discrete=discrete, calendar=calendar, tz=tz)


def datetime(data: Any, *, discrete: bool | None = None,
             calendar: Calendar = cal_gregorian, tz: str | None = None) -> LinearTime:
    """Create a second-granularity time vector.

    Accepts datetime strings (``"2024-03-01 12:30:00"``), date strings (which
    become midnight), ``date``/``datetime`` objects, and numeric second counts since
    the epoch. Naive input is interpreted in ``tz``.
    """
    return linear_time(data, calendar.second, discrete=discrete, calendar=calendar, tz=tz)


def month_of_year(data: Any, *, discrete: bool | None = None,
                  calendar: Calendar = cal_gregorian, tz: str | None = None) -> CyclicalTime:
    """Create a month-within-year cyclical vector.

    Values are month chronons interpreted modulo a year, so a date maps to its
    month position and the pattern repeats every 12 months.
    """
    return cyclical_time(data, calendar.month, calendar.year,
                         discrete=discrete, calendar=calendar, tz=tz)


def day_of_year(data: Any, *, discrete: bool | None = None,
                calendar: Calendar = cal_gregorian, tz: str | None = None) -> CyclicalTime:
    """Create a day-within-year cyclical vector.

    Values are day chronons interpreted modulo a year and render as an ordinal day
    (``"D61"``); the pattern repeats each year.
    """
    return cyclical_time(data, calendar.day, calendar.year,
                         discrete=discrete, calendar=calendar, tz=tz)


def day_of_month(data: Any, *, discrete: bool | None = None,
                 calendar: Calendar = cal_gregorian, tz: str | None = None) -> CyclicalTime:
    """Create a day-within-month cyclical vector.

    Values are day chronons interpreted modulo a month and render as an ordinal day
    (``"D01"``).
    """
    return cyclical_time(data, calendar.day, calendar.month,
                         discrete=discrete, calendar=calendar, tz=tz)


def day_of_week(data: Any, *, discrete: bool | None = None,
                calendar: Calendar = cal_gregorian, tz: str | None = None) -> CyclicalTime:
    """Create a day-within-week cyclical vector.

    Values are day chronons interpreted modulo a week and render as weekday names
    (``"Mon"``, ``"Sun"``). Weeks start on Monday.
    """
    return cyclical_time(data, calendar.day, _week_unit(calendar),
                         discrete=discrete, calendar=calendar, tz=tz)


def week_of_year(data: Any, *, discrete: bool | None = None,
                 calendar: Calendar = cal_gregorian, tz: str | None = None) -> CyclicalTime:
    """Create a week-within-year cyclical vector.

    Values are week chronons interpreted modulo a year and render as ISO week
    numbers (``"W10"``).
    """
    return cyclical_time(data, _week_unit(calendar), calendar.year,
                         discrete=discrete, calendar=calendar, tz=tz)


def time_of_day(data: Any, *, discrete: bool | None = None,
                calendar: Calendar = cal_gregorian, tz: str | None = None) -> CyclicalTime:
    """Create a time-of-day cyclical vector.

    Values are second chronons interpreted modulo a day and render as
    ``"HH:MM:SS"``; the pattern repeats every 24 hours.
    """
    return cyclical_time(data, calendar.second, calendar.day,
                         discrete=discrete, calendar=calendar, tz=tz)


def years(n: Any, *, discrete: bool = False) -> Duration:
    """Create a duration of ``n`` years.

    Continuous by default, matching R's ``years(1)``; pass ``discrete=True`` for
    whole-year durations.
    """
    return duration(n, cal_gregorian.year, discrete=discrete)


def quarters(n: Any, *, discrete: bool = False) -> Duration:
    """Create a duration of ``n`` quarters.

    Continuous by default; pass ``discrete=True`` for whole-quarter durations.
    """
    return duration(n, cal_gregorian.quarter, discrete=discrete)


def months(n: Any, *, discrete: bool = False) -> Duration:
    """Create a duration of ``n`` months.

    Continuous by default, matching R's ``months(1)``; pass ``discrete=True`` for
    whole-month durations.
    """
    return duration(n, cal_gregorian.month, discrete=discrete)


def weeks(n: Any, *, discrete: bool = False) -> Duration:
    """Create a duration of ``n`` weeks.

    Continuous by default; pass ``discrete=True`` for whole-week durations.
    """
    return duration(n, _week_unit(cal_gregorian), discrete=discrete)


def days(n: Any, *, discrete: bool = False) -> Duration:
    """Create a duration of ``n`` days.

    Continuous by default; pass ``discrete=True`` for whole-day durations.
    """
    return duration(n, cal_gregorian.day, discrete=discrete)


def hours(n: Any, *, discrete: bool = False) -> Duration:
    """Create a duration of ``n`` hours.

    Continuous by default; pass ``discrete=True`` for whole-hour durations.
    """
    return duration(n, cal_gregorian.hour, discrete=discrete)


def minutes(n: Any, *, discrete: bool = False) -> Duration:
    """Create a duration of ``n`` minutes.

    Continuous by default; pass ``discrete=True`` for whole-minute durations.
    """
    return duration(n, cal_gregorian.minute, discrete=discrete)


def seconds(n: Any, *, discrete: bool = False) -> Duration:
    """Create a duration of ``n`` seconds.

    Continuous by default; pass ``discrete=True`` for whole-second durations.
    """
    return duration(n, cal_gregorian.second, discrete=discrete)


def milliseconds(n: Any, *, discrete: bool = False) -> Duration:
    """Create a duration of ``n`` milliseconds.

    Continuous by default; pass ``discrete=True`` for whole-millisecond durations.
    """
    return duration(n, cal_gregorian.millisecond, discrete=discrete)


def mixtime(*parts: Any) -> Mixtime:
    """Combine time vectors of different granularities into one container."""
    flattened: list[TimeVector] = []
    for part in parts:
        if isinstance(part, Mixtime):
            flattened.extend(part.parts)
        else:
            flattened.append(_as_time_vector(part))
    return Mixtime(flattened)


# ---------------------------------------------------------------------------
# Helpers


_UNIT_RANK = {
    "year": 0,
    "quarter": 1,
    "month": 2,
    "week": 3,
    "day": 4,
    "hour": 5,
    "minute": 6,
    "second": 7,
    "millisecond": 8,
    "microsecond": 9,
    "nanosecond": 10,
}


def _convert_defined(
    values: Any,
    from_unit: Unit,
    to_unit: Unit,
    calendar: Calendar,
    *,
    discrete: bool = False,
    duration: bool = False,
    anchored: bool = True,
) -> np.ndarray:
    """Convert values, leaving missing entries as ``NaN``.

    The Rust calendar kernel indexes month/year tables directly, so ``NaN``
    must never reach it.  Comparisons and ordering routinely contain missing
    values, hence this wrapper.
    """
    values = np.asarray(values, dtype=np.float64)
    result = np.full(values.shape, np.nan, dtype=np.float64)
    defined = np.isfinite(values)
    if np.any(defined):
        result[defined] = calendar.convert(
            values[defined],
            from_unit,
            to_unit,
            discrete=discrete,
            duration=duration,
            anchored=anchored,
        )
    return result


def _convert_time_values(
    values: Any,
    from_unit: Unit,
    to_unit: Unit,
    calendar: Calendar,
    *,
    discrete: bool = False,
) -> np.ndarray:
    """Context-aware conversion preserving non-finite values."""
    values = np.asarray(values, dtype=np.float64)
    result = np.full(values.shape, np.nan, dtype=np.float64)
    defined = np.isfinite(values)
    if np.any(defined):
        result[defined] = np.asarray(
            convert_values(
                values[defined],
                from_unit,
                to_unit,
                calendar,
                discrete=discrete,
            ),
            dtype=np.float64,
        )
    result[~defined] = values[~defined]
    return result


def _linear_interval(
    values: np.ndarray,
    chronon: Unit,
    common: Unit,
    calendar: Calendar,
    discrete: bool,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float64)
    start = _convert_time_values(
        values, chronon, common, calendar, discrete=discrete
    )
    if not discrete:
        return start, start
    if granules_identical(chronon, common):
        cardinality = np.ones(values.shape, dtype=np.float64)
    else:
        following = _convert_time_values(
            values + 1.0, chronon, common, calendar, discrete=True
        )
        cardinality = following - start
    return start, start + cardinality


def _cyclical_label_start(chronon: Unit, cycle: Unit) -> float:
    """Return R's 1-based or 0-based starting value for a cyclical label scheme.

    Gregorian month-of-year, quarter, day, and week labels start at 1; month
    within a quarter falls back to the generic 0-based scheme, as do the
    sub-day units.
    """
    name = chronon.name
    if name == "month" and cycle.name == "year":
        return 1.0
    if name in {"quarter", "day", "week"}:
        return 1.0
    return 0.0


def _cycle_cardinality(unit: Unit, cycle: Unit, calendar: Calendar) -> float | None:
    """Number of ``unit`` chronons in one ``cycle`` granule, or ``None``.

    Only fixed relationships are accepted; values with variable cardinality
    (such as days in a month) are not fixed cycle lengths.
    """
    if unit.name == cycle.name:
        return float(cycle.n) / float(unit.n)
    try:
        value = calendar.convert(
            np.asarray([1.0]),
            cycle,
            unit,
            discrete=False,
            duration=True,
            anchored=False,
        )[0]
    except (ValueError, NotImplementedError, TypeError):
        return None
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        return None
    return value


def _cyclical_max_cardinality(
    unit: Unit, cycle: Unit, calendar: Calendar
) -> float | None:
    fixed = _cycle_cardinality(unit, cycle, calendar)
    if fixed is not None:
        return fixed
    return {
        ("day", "year"): 366.0,
        ("day", "month"): 31.0,
        ("week", "year"): 53.0,
    }.get((unit.name, cycle.name))


def _free_cycle_length(x: "CyclicalFree") -> float | None:
    return _cycle_cardinality(x.chronon, x.cycle, x.calendar)


def _free_apply_shift(x: "CyclicalFree", shift: Any) -> "CyclicalFree":
    length = _free_cycle_length(x)
    if length is None:
        raise ValueError(
            f"The number of {x.chronon.name} chronons in one "
            f"{x.cycle.name} varies, so a free cyclical position cannot be "
            "shifted until it is located in a specific cycle"
        )
    values = np.asarray(x.values, dtype=np.float64)
    offset = np.asarray(shift, dtype=np.float64)
    if offset.ndim == 0:
        offset = offset.reshape(1)
    if offset.size not in (1, values.size):
        if values.size == 1:
            values = np.broadcast_to(values, offset.shape).copy()
        else:
            raise ValueError(
                "shift length must be 1 or match the free cyclical vector length"
            )
    values, offset = np.broadcast_arrays(values, offset)
    result = np.mod(values + offset, length)
    result = np.where(np.isnan(values) | np.isnan(offset), np.nan, result)
    if x.discrete:
        integral = np.isfinite(result) & (result == np.round(result))
        out_discrete = bool(np.all(integral | np.isnan(result)))
        if out_discrete:
            result = _coerce_values(np.round(result), True)
        else:
            out_discrete = False
            result = result.astype(np.float64)
    else:
        out_discrete = False
        result = result.astype(np.float64)
    return CyclicalFree(
        result,
        x.chronon,
        x.cycle,
        discrete=out_discrete,
        calendar=x.calendar,
    )


def _free_shift_numeric(
    x: "CyclicalFree", amount: Any, sign: int
) -> "CyclicalFree":
    values = np.asarray(amount, dtype=np.float64)
    if values.ndim == 0:
        values = values.reshape(1)
    return _free_apply_shift(x, sign * values)


def _free_duration_counts(
    x: "CyclicalFree", other: "Duration"
) -> np.ndarray:
    """Convert a duration to whole free-chronon counts for ``x``."""
    by_unit = Unit(
        other.chronon.name,
        other.chronon.n,
        other.chronon.calendar or x.calendar,
        None,
    )
    per = _cycle_cardinality(x.chronon, by_unit, x.calendar)
    if per is None:
        raise ValueError(
            f"Can't shift a free {x.chronon.name}-of-{x.cycle.name} by "
            f"{other.chronon.name}: the result is temporally indeterminate"
        )
    length = _free_cycle_length(x)
    if length is not None and per >= length:
        raise ValueError(
            f"Can't shift a free {x.chronon.name}-of-{x.cycle.name} by "
            f"a whole {x.cycle.name} or more: the result is temporally "
            "indeterminate"
        )
    amounts = np.asarray(other.values, dtype=np.float64) * per
    whole = np.abs(amounts - np.round(amounts)) < np.sqrt(
        np.finfo(np.float64).eps
    )
    if not np.all(whole | np.isnan(amounts)):
        raise ValueError(
            f"Can't shift a free {x.chronon.name}-of-{x.cycle.name} by a "
            "fractional number of its chronons: the result is temporally "
            "indeterminate"
        )
    return np.round(amounts)


def _free_shift_duration(
    x: "CyclicalFree", other: "Duration", sign: int
) -> "CyclicalFree":
    return _free_apply_shift(x, sign * _free_duration_counts(x, other))


def _free_scale_values(
    values: Any,
    from_unit: Unit,
    common: Unit,
    calendar: Calendar,
) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if from_unit.name == common.name and float(from_unit.n) == float(common.n):
        return arr
    factor = _cycle_cardinality(common, from_unit, calendar)
    if factor is None:
        raise ValueError(
            f"Cannot compare free cyclical values of {from_unit!r} and "
            f"{common!r}; their relationship is variable"
        )
    return arr * factor


def _free_subtract(left: "CyclicalFree", right: "CyclicalFree") -> "Duration":
    cycle = _common_cycle([left, right])
    if cycle is None:
        raise ValueError("Can't compare cyclical time of differing cycles.")
    common = _comparison_unit(left.chronon, right.chronon)
    x = _free_scale_values(
        left.values, left.chronon, common, left.calendar
    )
    y = _free_scale_values(
        right.values, right.chronon, common, right.calendar
    )
    result = x - y
    out_discrete = bool(
        left.discrete
        and right.discrete
        and np.all(np.isnan(result) | (result == np.round(result)))
    )
    if out_discrete:
        result = np.where(np.isnan(result), np.nan, np.round(result))
    return Duration(
        _coerce_values(result, out_discrete),
        common,
        discrete=out_discrete,
        calendar=left.calendar,
    )


def _free_relation(op: str, left: Any, right: Any) -> np.ndarray:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if op == "==":
        return left == right
    if op == "!=":
        return left != right
    if op == "<":
        return left < right
    if op == "<=":
        return left <= right
    if op == ">":
        return left > right
    if op == ">=":
        return left >= right
    raise ValueError(f"unknown comparison operator {op!r}")


def _free_vector_relation(
    left: TimeVector, right: TimeVector, op: str
) -> np.ndarray:
    left_free = isinstance(left, CyclicalFree)
    right_free = isinstance(right, CyclicalFree)
    if left_free and right_free:
        cycle = _common_cycle([left, right])
        assert cycle is not None
        common = _comparison_unit(left.chronon, right.chronon)
        x = _free_scale_values(
            left.values, left.chronon, common, left.calendar
        )
        y = _free_scale_values(
            right.values, right.chronon, common, right.calendar
        )
        return _free_relation(op, x, y)
    if left_free and isinstance(right, CyclicalTime):
        cycle = _common_cycle([left, right])
        assert cycle is not None
        common = _comparison_unit(left.chronon, right.chronon)
        x = _free_scale_values(
            left.values, left.chronon, common, left.calendar
        )
        converted = _convert_time_values(
            right.values,
            right.chronon,
            common,
            right.calendar,
            discrete=right.discrete,
        )
        y = _cyclical_positions(
            converted,
            common,
            cycle,
            right.calendar,
            common.timezone,
            continuous=not right.discrete,
        )
        return _free_relation(op, x, y)
    if isinstance(left, CyclicalTime) and right_free:
        cycle = _common_cycle([left, right])
        assert cycle is not None
        common = _comparison_unit(left.chronon, right.chronon)
        converted = _convert_time_values(
            left.values,
            left.chronon,
            common,
            left.calendar,
            discrete=left.discrete,
        )
        x = _cyclical_positions(
            converted,
            common,
            cycle,
            left.calendar,
            common.timezone,
            continuous=not left.discrete,
        )
        y = _free_scale_values(
            right.values, right.chronon, common, right.calendar
        )
        return _free_relation(op, x, y)
    raise TypeError(
        "Cannot compare underspecified cyclical time with linear time or a "
        "duration"
    )


def _free_scalar_relation(
    left: Any, right: Any, op: str
) -> bool:
    left_free = left.kind == "cyclical_free"
    right_free = right.kind == "cyclical_free"
    if left_free and right_free:
        cycle = _common_cycle([left, right])
        if cycle is None:
            raise ValueError("Can't compare cyclical time of differing cycles.")
        common = _comparison_unit(left.chronon, right.chronon)
        x = _free_scale_values(
            np.asarray([left.value]), left.chronon, common, left.calendar
        )
        y = _free_scale_values(
            np.asarray([right.value]), right.chronon, common, right.calendar
        )
        return bool(_free_relation(op, x, y)[0])
    if left_free and right.kind == "cyclical":
        cycle = _common_cycle([left, right])
        if cycle is None:
            raise ValueError("Can't compare cyclical time of differing cycles.")
        common = _comparison_unit(left.chronon, right.chronon)
        x = _free_scale_values(
            np.asarray([left.value]), left.chronon, common, left.calendar
        )
        converted = _convert_time_values(
            np.asarray([right.value]),
            right.chronon,
            common,
            right.calendar,
            discrete=right.discrete,
        )
        y = _cyclical_positions(
            converted,
            common,
            cycle,
            right.calendar,
            common.timezone,
            continuous=not right.discrete,
        )
        return bool(_free_relation(op, x, y)[0])
    if left.kind == "cyclical" and right_free:
        cycle = _common_cycle([left, right])
        if cycle is None:
            raise ValueError("Can't compare cyclical time of differing cycles.")
        common = _comparison_unit(left.chronon, right.chronon)
        converted = _convert_time_values(
            np.asarray([left.value]),
            left.chronon,
            common,
            left.calendar,
            discrete=left.discrete,
        )
        x = _cyclical_positions(
            converted,
            common,
            cycle,
            left.calendar,
            common.timezone,
            continuous=not left.discrete,
        )
        y = _free_scale_values(
            np.asarray([right.value]), right.chronon, common, right.calendar
        )
        return bool(_free_relation(op, x, y)[0])
    raise TypeError(
        "Cannot compare underspecified cyclical time with linear time or a "
        "duration"
    )


def _cyclical_positions(
    values: Any,
    chronon: Unit,
    cycle: Unit,
    calendar: Calendar,
    timezone: str | None,
    *,
    continuous: bool = False,
) -> np.ndarray:
    """Return each value's 0-based position within ``cycle``.

    Mirrors R's ``cyclical_position()``: ``chronon_parts()`` supplies the
    in-cycle position and continuous (double) values then add their fractional
    chronon part, matching upstream 0.5.2. Missing values stay ``NaN``;
    :func:`_cycle_offset` is only called for defined entries because the
    calendar kernel cannot handle ``NaN``.
    """
    values = np.asarray(values, dtype=np.float64)
    positions = np.full(values.shape, np.nan, dtype=np.float64)
    defined = np.isfinite(values)
    if np.any(defined):
        positions[defined] = [
            _cycle_offset(value, chronon, cycle, calendar, timezone)
            for value in values[defined]
        ]
        if continuous:
            positions[defined] += values[defined] - np.floor(values[defined])
    return positions


def _cyclical_interval(
    values: Any,
    chronon: Unit,
    common: Unit,
    cycle: Unit,
    calendar: Calendar,
    discrete: bool,
    timezone: str | None,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float64)
    converted = _convert_time_values(
        values, chronon, common, calendar, discrete=discrete
    )
    start = _cyclical_positions(
        converted,
        common,
        cycle,
        calendar,
        common.timezone,
        continuous=not discrete,
    )
    if not discrete:
        return start, start
    if granules_identical(chronon, common):
        cardinality = np.ones(values.shape, dtype=np.float64)
    else:
        following = _convert_time_values(
            values + 1.0, chronon, common, calendar, discrete=True
        )
        cardinality = following - converted
    return start, start + cardinality


def _cycle_key(cycle: Unit | None) -> tuple[Any, ...] | None:
    if cycle is None:
        return None
    return (
        cycle.name,
        float(cycle.n),
        cycle.timezone,
        cycle.calendar.name if cycle.calendar is not None else None,
    )


def _common_cycle(parts: Iterable[Any]) -> Unit | None:
    """Return the shared cycle of cyclical parts, or ``None``.

    A cycle is a modulus rather than a unit, so differing cycles cannot be
    reconciled: R raises instead of picking a finer common cycle.
    """
    cycle: Unit | None = None
    for part in parts:
        if getattr(part, "kind", None) not in {"cyclical", "cyclical_free"}:
            continue
        current = getattr(part, "cycle", None)
        if current is None:
            raise ValueError("cyclical time is missing its cycle")
        if cycle is None:
            cycle = current
        elif _cycle_key(current) != _cycle_key(cycle):
            raise ValueError(
                "Can't compare cyclical time of differing cycles."
            )
    return cycle


def _comparison_unit(left: Unit, right: Unit) -> Unit:
    """Return R's ``chronon_glb`` for two comparison operands."""
    from .granules import chronon_glb

    return chronon_glb(left, right)


def _argsort_proxy(
    proxy: Any,
    *,
    decreasing: bool,
    na_position: str,
) -> np.ndarray:
    """Return stable sort positions for an order proxy."""
    if na_position not in {"first", "last", "drop"}:
        raise ValueError("na_position must be 'first', 'last', or 'drop'")
    proxy = np.asarray(proxy, dtype=np.float64)
    missing = np.isnan(proxy)
    present = np.flatnonzero(~missing)
    if decreasing:
        order = present[np.argsort(-proxy[present], kind="stable")]
    else:
        order = present[np.argsort(proxy[present], kind="stable")]
    na = np.flatnonzero(missing)
    if na_position == "first":
        return np.concatenate([na, order])
    if na_position == "last":
        return np.concatenate([order, na])
    return order


def _relation(
    op: str,
    x_start: Any,
    x_end: Any,
    y_start: Any,
    y_end: Any,
) -> Any:
    """Apply R's half-open interval comparison operators."""
    if op == "==":
        return (x_start == y_start) & (x_end == y_end)
    if op == "!=":
        return ~((x_start == y_start) & (x_end == y_end))
    if op == "<":
        return x_end <= y_start
    if op == ">":
        return x_start >= y_end
    if op == "<=":
        return x_end <= y_end
    if op == ">=":
        return x_start >= y_start
    raise ValueError(f"unknown comparison operator {op!r}")


def _duration_relation(op: str, left: Any, right: Any) -> Any:
    if op == "==":
        return left == right
    if op == "!=":
        return left != right
    if op == "<":
        return left < right
    if op == ">":
        return left > right
    if op == "<=":
        return left <= right
    if op == ">=":
        return left >= right
    raise ValueError(f"unknown comparison operator {op!r}")


def _scalar_interval(
    scalar: Any,
    common: Unit,
    cycle: Unit | None,
) -> tuple[float, float]:
    """Return the half-open interval bounds of one scalar in ``common``."""
    if scalar.kind == "cyclical":
        assert cycle is not None
        start, end = _cyclical_interval(
            [scalar.value],
            scalar.chronon,
            common,
            cycle,
            scalar.calendar,
            scalar.discrete,
            scalar.timezone,
        )
    else:
        start, end = _linear_interval(
            np.asarray([scalar.value], dtype=np.float64),
            scalar.chronon,
            common,
            scalar.calendar,
            scalar.discrete,
        )
    return float(start[0]), float(end[0])


def _compare_scalars(left: Any, right: Any, op: str) -> bool:
    """Compare two scalars with R's interval semantics.

    Missing values compare equal to other missing values for ``==`` and
    ``!=`` is its negation.  Every ordering relation involving a missing value
    is ``False``.  This keeps pandas masks boolean while R would propagate a
    three-valued ``NA``.
    """
    if op == "!=":
        return not _compare_scalars(left, right, "==")
    if left.isna() or right.isna():
        return op == "==" and left.isna() and right.isna()
    if left.kind == "cyclical_free" or right.kind == "cyclical_free":
        return _free_scalar_relation(left, right, op)
    if left.kind != right.kind:
        raise TypeError(
            "Cannot compare a duration with a time point"
            if {left.kind, right.kind} == {"duration", "linear"}
            or {left.kind, right.kind} == {"duration", "cyclical"}
            else f"Cannot compare {left.kind} time with {right.kind} time"
        )

    if left.kind == "duration":
        common = _common_unit(left.chronon, right.chronon, duration=True)
        left_value = _convert_defined(
            [left.value],
            left.chronon,
            common,
            left.calendar,
            duration=True,
            anchored=False,
        )[0]
        right_value = _convert_defined(
            [right.value],
            right.chronon,
            common,
            right.calendar,
            duration=True,
            anchored=False,
        )[0]
        return bool(_duration_relation(op, left_value, right_value))

    common = _comparison_unit(left.chronon, right.chronon)
    cycle = _common_cycle([left, right]) if left.kind == "cyclical" else None
    x_start, x_end = _scalar_interval(left, common, cycle)
    y_start, y_end = _scalar_interval(right, common, cycle)
    return bool(_relation(op, x_start, x_end, y_start, y_end))


def _subtract_scalars(left: Any, right: Any) -> Any:
    """Subtract two scalars, returning a duration scalar."""
    if (left.kind == "duration") != (right.kind == "duration"):
        raise TypeError("Cannot subtract a duration from a time point")
    return (left.to_vector() - right.to_vector()).scalar(0)


def _mixtime_mode(parts: Iterable[Any]) -> str | None:
    modes = {part.kind for part in parts}
    if len(modes) > 1:
        names = " and ".join(sorted(modes))
        raise TypeError(
            f"Can't compare {names} time in a single Mixtime vector. "
            "Comparing, sorting and de-duplicating a Mixtime requires every "
            "element to share one mode of time."
        )
    return modes.pop() if modes else None


def _common_chronon(parts: Iterable[Any]) -> Unit:
    from .granules import chronon_glb

    units = [part.chronon for part in parts]
    if not units:
        return cal_gregorian.day
    return chronon_glb(units)


def _common_timezone(left: Unit, right: Unit) -> str | None:
    left_tz = None if left.timezone in (None, "") else left.timezone
    right_tz = None if right.timezone in (None, "") else right.timezone
    if left_tz is None or right_tz is None:
        return None
    if left_tz == right_tz:
        return left_tz
    return "UTC"


def _common_unit(left: Unit, right: Unit, *, duration: bool) -> Unit:
    """Return the finest unit that can represent both operands.

    Durations have no calendar anchor, so they cannot cross the calendar/fixed
    boundary. Time points can, because converting a calendar chronon to days
    uses the start of that calendar period.
    """
    if duration:
        calendar_like = {"year", "quarter", "month"}
        if (left.name in calendar_like) != (right.name in calendar_like):
            raise ValueError(
                "Cannot combine durations between calendar and fixed units; "
                "their ratio depends on where in the calendar the duration falls"
            )
    timezone = _common_timezone(left, right)
    if left.name == right.name:
        return Unit(left.name, 1, left.calendar or right.calendar, timezone)
    try:
        left_rank = _UNIT_RANK[left.name]
        right_rank = _UNIT_RANK[right.name]
    except KeyError as exc:
        raise ValueError(f"Unsupported unit: {exc.args[0]!r}") from None
    if not duration:
        calendar_like = {"year", "quarter", "month"}
        left_calendar = left.name in calendar_like
        right_calendar = right.name in calendar_like
        if left_calendar != right_calendar:
            fixed = right if left_calendar else left
            # A week does not nest in a calendar month/year, but a day nests in
            # both, so the common chronon is a day rather than a week.
            name = "day" if fixed.name == "week" else fixed.name
            return Unit(name, 1, left.calendar or right.calendar, timezone)
    finer = left if left_rank >= right_rank else right
    return Unit(finer.name, 1, left.calendar or right.calendar, timezone)


_CALENDAR_LIKE = {"year", "quarter", "month"}
_FIXED_LIKE = {
    "day",
    "week",
    "hour",
    "minute",
    "second",
    "millisecond",
    "microsecond",
    "nanosecond",
}


def _check_duration_shift(
    time_unit: Unit, duration_unit: Unit, discrete: bool
) -> None:
    """Reject cross-category duration shifts we cannot reproduce faithfully."""
    time_name = time_unit.name
    duration_name = duration_unit.name
    cross = (
        time_name in _CALENDAR_LIKE and duration_name in _FIXED_LIKE
    ) or (
        time_name in _FIXED_LIKE and duration_name in _CALENDAR_LIKE
    )
    if not cross:
        return
    if discrete:
        raise ValueError(
            f"Cannot shift {time_unit!r} time points by {duration_unit!r}; "
            "the result is temporally indeterminate"
        )
    raise NotImplementedError(
        "Continuous shifts between calendar units and fixed units are not "
        "implemented; use discrete calendar chronons or convert explicitly"
    )


def _check_discrete_shift(
    time_unit: Unit, duration_unit: Unit, converted: np.ndarray
) -> None:
    """Reject discrete shifts that R treats as temporally indeterminate."""
    time_name = time_unit.name
    duration_name = duration_unit.name
    calendar_like = {"year", "quarter", "month"}
    variable_to_fixed = {"day", "week"}
    if time_name in calendar_like and duration_name in variable_to_fixed:
        raise ValueError(
            f"Cannot shift {time_unit!r} time points by {duration_unit!r}; "
            "the result is temporally indeterminate"
        )
    if time_name in {"day", "week"} and duration_name in calendar_like:
        raise ValueError(
            f"Cannot shift {time_unit!r} time points by {duration_unit!r}; "
            "the result is temporally indeterminate"
        )
    if not np.all(np.isfinite(converted) & (converted == np.floor(converted))):
        raise ValueError(
            f"Cannot shift {time_unit!r} time points by {duration_unit!r}; "
            "the result is temporally indeterminate"
        )


_ON_INVALID_STRATEGIES = (
    "clamp",
    "previous",
    "next",
    "overflow",
    "reject",
    "error",
)


def _check_on_invalid(on_invalid: str) -> None:
    if on_invalid not in _ON_INVALID_STRATEGIES:
        raise ValueError(
            "on_invalid must be one of 'clamp', 'previous', 'next', "
            "'overflow', 'reject', or 'error'."
        )


def _signal_invalid(invalid: Any, on_invalid: str) -> None:
    mask = np.asarray(invalid, dtype=bool)
    count = int(np.sum(mask))
    if count == 0:
        return
    positions = (np.flatnonzero(mask) + 1).tolist()
    if on_invalid == "error":
        raise ValueError(
            f"{count} time point"
            f"{'s' if count != 1 else ''} did not exist in the target "
            f"granule, at position{'s' if count != 1 else ''} "
            + ", ".join(str(p) for p in positions)
            + ". Set on_invalid to 'clamp', 'previous', 'next', or "
            "'overflow' to resolve them to valid time points instead."
        )
    if on_invalid == "reject":
        warnings.warn(
            f"{count} time point{'s' if count != 1 else ''} did not exist in "
            f"the target granule and {'was' if count == 1 else 'were'} "
            "replaced with `NA`. Set on_invalid to 'clamp', 'previous', "
            "'next', or 'overflow' to resolve them to valid time points "
            "instead.",
            UserWarning,
            stacklevel=3,
        )


def _normalize_calendar(calendar: Calendar | str) -> Calendar:
    if isinstance(calendar, Calendar):
        return calendar
    if calendar in {"gregorian", "cal_gregorian"}:
        return cal_gregorian
    raise ValueError(f"Unknown calendar: {calendar!r}")


def _normalize_unit(
    unit: Unit | str,
    calendar: Calendar,
    *,
    tz: str | None = None,
) -> Unit:
    if isinstance(unit, str):
        unit = calendar.unit(unit)
    if not isinstance(unit, Unit):
        raise TypeError(f"Expected a Unit or unit name, got {type(unit)!r}")
    if unit.calendar is None:
        unit = Unit(unit.name, unit.n, calendar, unit.timezone)
    if tz is not None and unit.timezone is None:
        unit = Unit(unit.name, unit.n, unit.calendar, tz)
    return unit


def _week_unit(calendar: Calendar) -> Unit:
    return Unit("week", 1, calendar)


def _infer_discrete(data: Any, discrete: bool | None) -> bool:
    if discrete is not None:
        return bool(discrete)
    if isinstance(data, TimeVector):
        return data.discrete
    if isinstance(data, Mixtime):
        if len(data.parts) != 1:
            raise ValueError("mixtime input has multiple chronons; choose a chronon")
        return data.parts[0].discrete
    if isinstance(data, (str, bytes)) or _is_string_sequence(data):
        return True
    if _is_temporal(data):
        return True
    try:
        array = np.asarray(data)
    except (TypeError, ValueError):
        return True
    # R stores empty mixtime vectors as integer, so they are discrete even
    # when the input has a floating dtype (e.g. ``numeric(0)``).
    if array.size == 0:
        return True
    kind = array.dtype.kind
    if kind in "iu":
        return True
    if kind == "f":
        return False
    return True


def _infer_chronon(data: Any, calendar: Calendar) -> Unit:
    if isinstance(data, TimeVector):
        return data.chronon
    if isinstance(data, Mixtime):
        if len(data.parts) != 1:
            raise ValueError("mixtime input has multiple chronons; choose a chronon")
        return data.parts[0].chronon
    if isinstance(data, _dt.datetime):
        return calendar.second
    if isinstance(data, _dt.date):
        return calendar.day
    if isinstance(data, np.datetime64):
        return calendar.second
    return calendar.day


def _check_discrete_conversion(
    from_unit: Unit, to_unit: Unit, discrete: bool
) -> None:
    """Reject discrete conversions whose target chronon does not nest.

    Mirrors R mixtime 0.5.2's ``check_convert_determinate()``: a discrete
    chronon spans a whole granule, so converting it to a chronon it does not
    nest within is temporally indeterminate (for example a week to a month).
    Continuous values are instants and always convert.
    """
    if discrete and not _nests_in(from_unit, to_unit):
        raise ValueError(
            f"Cannot convert {from_unit!r} to {to_unit!r}, the result is "
            "temporally indeterminate"
        )


def _resolve_constructor_unit(
    unit: Unit, data: Any, tz: str | None
) -> Unit:
    """Inherit a timezone from context-carrying input when ``tz`` is omitted.

    R's chronon constructors inherit the timezone property from the input
    chronon unless it was explicitly set. An explicit ``tz=""`` in Python is
    an internal way to request a naive target (analogous to R's ``tz = NA``).
    """
    if tz is not None:
        return unit
    if unit.timezone is not None:
        return unit
    source_tz = _source_timezone(data)
    if source_tz is None:
        return unit
    return Unit(unit.name, unit.n, unit.calendar, source_tz)


def _source_timezone(data: Any) -> str | None:
    if isinstance(data, Mixtime):
        if len(data.parts) == 1:
            return _source_timezone(data.parts[0])
        return None
    if isinstance(data, TimeVector):
        raw = data.chronon.timezone
        if raw is None:
            raw = data.timezone
        return None if raw in (None, "") else raw
    pandas_values = _pandas_sequence(data)
    if pandas_values is not None:
        data = pandas_values
    if isinstance(data, (list, tuple, np.ndarray)):
        items = list(data)
    else:
        items = [data]
    for item in items:
        if _is_missing(item):
            continue
        zone = _temporal_zone(item)
        if zone is not None:
            return zone
    return None


def _temporal_zone(value: Any) -> str | None:
    if isinstance(value, np.datetime64):
        return None
    if type(value).__name__ == "Timestamp":
        if value.tzinfo is None:
            return None
        key = getattr(value.tzinfo, "key", None)
        if isinstance(key, str) and key:
            return key
        return "UTC" if value.utcoffset() == _dt.timedelta(0) else "UTC"
    if not isinstance(value, _dt.datetime):
        return None
    tzinfo = value.tzinfo
    if tzinfo is None or value.utcoffset() is None:
        return None
    key = getattr(tzinfo, "key", None)
    if isinstance(key, str) and key:
        return key
    if value.utcoffset() == _dt.timedelta(0):
        return "UTC"
    # Fixed-offset datetime without an IANA zone name: behave like existing
    # offset-only datetime handling and normalize to UTC.
    return "UTC"


def _values_from_data(
    data: Any,
    unit: Unit,
    *,
    discrete: bool,
    calendar: Calendar,
    tz: str | None,
) -> np.ndarray:
    if isinstance(data, TimeVector):
        if isinstance(data, Duration):
            raise ValueError(
                "Cannot convert a duration to a time point; durations have no "
                "calendar position"
            )
        _check_discrete_conversion(data.chronon, unit, data.discrete)
        values = convert_values(
            data.values,
            data.chronon,
            unit,
            calendar,
            discrete=bool(discrete),
        )
        return _coerce_values(values, discrete)
    if isinstance(data, Mixtime):
        if len(data.parts) != 1:
            raise ValueError("mixtime input has multiple chronons; choose a chronon")
        return _values_from_data(
            data.parts[0], unit, discrete=discrete, calendar=calendar, tz=tz
        )

    # pandas Series and one-dimensional indexes are accepted as input. Convert
    # them to a plain list so the existing string/temporal/numeric paths apply,
    # normalising pandas' missing sentinels to NaN along the way.
    pandas_values = _pandas_sequence(data)
    if pandas_values is not None:
        data = pandas_values

    if _is_missing(data):
        return _coerce_values([np.nan], discrete)

    # Strings and object arrays are parsed according to the chronon.
    if isinstance(data, (str, bytes)) or _is_string_sequence(data):
        return _parse_for_unit(
            data, unit, calendar=calendar, tz=unit.timezone, discrete=discrete
        )

    # Temporal scalars / arrays.
    if _is_temporal(data):
        values = _temporal_values(
            data, unit, calendar=calendar, tz=unit.timezone, discrete=discrete
        )
        return _coerce_values(values, discrete)

    # Numeric values are chronon counts for linear/cyclical time, except for
    # units with a non-zero display epoch (Gregorian years use calendar years).
    values = _as_values(data)
    if unit.name == "year":
        values = values - 1970.0
    return _coerce_values(values, discrete)


_OFFSET_SUFFIX = re.compile(r"(?:[Zz]|[+-]\d{2}:?\d{2})\s*$")


def _parse_for_unit(
    data: Any,
    unit: Unit,
    *,
    calendar: Calendar,
    tz: str | None,
    discrete: bool,
) -> np.ndarray:
    items = list(data) if not isinstance(data, (str, bytes)) else [data]
    if len(items) == 1 and isinstance(items[0], (bytes, np.bytes_)):
        items = [items[0].decode()]

    local_values: list[float] = []
    aware_indices: list[int] = []
    for index, item in enumerate(items):
        if _is_missing(item):
            local_values.append(float("nan"))
            continue
        text = item.decode() if isinstance(item, (bytes, np.bytes_)) else str(item)
        if _OFFSET_SUFFIX.search(text.strip()):
            aware_indices.append(index)
            local_values.append(float("nan"))
            continue
        local_values.append(_parse_local_string(text, unit, calendar, discrete))

    values = np.asarray(local_values, dtype=np.float64)
    # Strings carrying an explicit UTC offset describe an absolute instant;
    # convert them from UTC into the target chronon's context, matching the
    # Python API's existing offset-string normalization.
    for index in aware_indices:
        text = items[index]
        text = text.decode() if isinstance(text, (bytes, np.bytes_)) else str(text)
        seconds = float(parse_time([text], tz=None)[0])
        values[index] = float(
            from_utc(
                unit, np.asarray([seconds]), calendar, discrete=discrete
            )[0]
        )

    if has_offset(tz):
        resolved, invalid = from_local(
            unit,
            values,
            calendar,
            discrete=discrete,
            on_invalid="reject",
        )
        resolved = np.asarray(resolved, dtype=np.float64)
        if np.any(invalid):
            _warn_skipped_parse(int(np.sum(invalid)), tz)
        return _coerce_values(resolved, discrete)

    # Naive/UTC parsed values still pass through the no-offset local resolver
    # so discrete fractional input floors with the ULP-nudged floor.
    resolved, _ = from_local(
        unit,
        values,
        calendar,
        discrete=discrete,
        on_invalid="reject",
    )
    return _coerce_values(np.asarray(resolved, dtype=np.float64), discrete)


def _parse_local_string(
    text: str, unit: Unit, calendar: Calendar, discrete: bool
) -> float:
    name = unit.name
    if name == "year":
        return float(parse_year([text])[0])
    if name == "quarter":
        return float(parse_quarter([text])[0])
    if name == "month":
        return float(parse_month([text])[0])
    if name == "day":
        return float(parse_date([text], tz=None)[0])
    if name == "week":
        return float(parse_week([text], tz=None)[0])
    if name in {
        "second",
        "millisecond",
        "microsecond",
        "nanosecond",
        "minute",
        "hour",
    }:
        seconds = float(parse_time([text], tz=None)[0])
        return float(
            convert_graph(
                np.asarray([seconds]),
                calendar.second,
                unit,
                calendar,
                discrete=discrete,
            )[0]
        )
    raise ValueError(f"String parsing is not implemented for {unit!r}")


def _warn_skipped_parse(count: int, tz: str) -> None:
    phrase = (
        f"{count} value does not exist"
        if count == 1
        else f"{count} values do not exist"
    )
    verb = "was" if count == 1 else "were"
    pronoun = "It falls" if count == 1 else "They fall"
    warnings.warn(
        f'{phrase} in time zone "{tz}" and {verb} set to `NA`.\n'
        f"{pronoun} in local time skipped by a time zone change "
        "(e.g. when daylight saving starts).",
        UserWarning,
        stacklevel=3,
    )


def _temporal_values(
    data: Any,
    unit: Unit,
    *,
    calendar: Calendar,
    tz: str | None,
    discrete: bool,
) -> np.ndarray:
    if isinstance(data, (list, tuple, np.ndarray)):
        items = list(data)
    else:
        items = [data]

    out: list[float] = []
    invalid_count = 0
    for item in items:
        if _is_missing(item):
            out.append(float("nan"))
            continue
        out.append(_temporal_one(item, unit, calendar, discrete))
    values = np.asarray(out, dtype=np.float64)
    # Naive datetimes interpreted in a zoned time may land in a DST gap.
    # _temporal_one resolves those to NaN directly; count and warn once here.
    if has_offset(tz) and np.any(np.isnan(values) & ~np.asarray(
        [_is_missing(item) for item in items], dtype=bool
    )):
        invalid_count = int(
            np.sum(
                np.isnan(values)
                & ~np.asarray([_is_missing(item) for item in items], dtype=bool)
            )
        )
        if invalid_count:
            _warn_skipped_parse(invalid_count, tz)
    return values


def _temporal_one(
    item: Any,
    unit: Unit,
    calendar: Calendar,
    discrete: bool,
) -> float:
    item = _coerce_temporal_item(item)
    target_tz = unit.timezone
    target_naive = target_tz in (None, "")

    if isinstance(item, _dt.date) and not isinstance(item, _dt.datetime):
        if not target_naive:
            raise ValueError(
                "Cannot convert from timezone-naive chronon to "
                "timezone-aware chronon."
            )
        days = float((item - _EPOCH_DATE).days)
        if unit.name in {
            "second",
            "millisecond",
            "microsecond",
            "nanosecond",
            "minute",
            "hour",
        }:
            seconds = days * 86_400.0
            return float(
                convert_graph(
                    np.asarray([seconds]),
                    calendar.second,
                    unit,
                    calendar,
                    discrete=discrete,
                )[0]
            )
        return float(
            convert_graph(
                np.asarray([days]),
                calendar.day,
                unit,
                calendar,
                discrete=discrete,
            )[0]
        )

    aware = item.tzinfo is not None and item.utcoffset() is not None
    if aware:
        timestamp = float(item.timestamp())
        if target_naive:
            # Dropping a timezone keeps the local wall-clock reading.
            naive = item.replace(tzinfo=None)
            wall_seconds = float(
                naive.replace(tzinfo=_dt.timezone.utc).timestamp()
            )
            return float(
                convert_graph(
                    np.asarray([wall_seconds]),
                    calendar.second,
                    unit,
                    calendar,
                    discrete=discrete,
                )[0]
            )
        return float(
            from_utc(unit, np.asarray([timestamp]), calendar, discrete=discrete)[0]
        )

    wall_seconds = float(
        item.replace(tzinfo=_dt.timezone.utc).timestamp()
    )
    if has_offset(target_tz):
        local = float(
            convert_graph(
                np.asarray([wall_seconds]),
                calendar.second,
                unit,
                calendar,
                discrete=False,
            )[0]
        )
        resolved, invalid = from_local(
            unit,
            np.asarray([local]),
            calendar,
            discrete=discrete,
            on_invalid="reject",
        )
        if invalid[0]:
            return np.nan
        return float(resolved[0])
    return float(
        convert_graph(
            np.asarray([wall_seconds]),
            calendar.second,
            unit,
            calendar,
            discrete=discrete,
        )[0]
    )


def _coerce_temporal_item(value: Any) -> _dt.date | _dt.datetime:
    if isinstance(value, np.datetime64):
        return value.astype("datetime64[us]").item()
    if isinstance(value, _dt.datetime):
        return value
    if isinstance(value, _dt.date):
        return value
    if type(value).__name__ == "Timestamp":
        return value.to_pydatetime()
    if type(value).__name__ == "Period":
        return value.start_time.to_pydatetime()
    raise TypeError(f"Unsupported temporal value: {type(value)!r}")


def _round_for_discrete(values: np.ndarray, discrete: bool) -> np.ndarray:
    if discrete:
        return np.floor(values)
    return values


def _as_time_vector(value: Any) -> TimeVector:
    if isinstance(value, TimeVector):
        return value
    raise TypeError(f"Expected a TimeVector, got {type(value)!r}")


def _as_values(data: Any) -> np.ndarray:
    if isinstance(data, (list, tuple, np.ndarray)):
        arr = np.asarray(data, dtype=np.float64)
    else:
        arr = np.asarray([data], dtype=np.float64)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if arr.ndim != 1:
        raise ValueError("time values must be one-dimensional")
    return arr


def _coerce_values(values: Any, discrete: bool) -> np.ndarray:
    arr = _as_values(values)
    if discrete and np.all(np.isfinite(arr)) and np.all(arr == np.floor(arr)):
        return arr.astype(np.int64)
    # Continuous chronons are doubles in R, even when the parsed value is
    # integral; keep the Python storage type consistent.
    return arr.astype(np.float64)


def _pandas_sequence(data: Any) -> list[Any] | None:
    """Convert a one-dimensional pandas Series/Index to a plain list.

    pandas is optional, so this deliberately checks the type without importing
    it. Missing sentinels such as ``pd.NA`` and ``pd.NaT`` become ``NaN`` so the
    ordinary missing-value path can handle them.
    """
    if not type(data).__module__.startswith("pandas"):
        return None
    if getattr(data, "ndim", None) != 1:
        return None
    try:
        items = list(data)
    except TypeError:
        return None
    return [np.nan if _is_missing(item) else item for item in items]


def _is_string_sequence(data: Any) -> bool:
    if isinstance(data, np.ndarray):
        return data.dtype.kind in {"U", "S", "O"}
    if isinstance(data, (list, tuple)) and data:
        return all(
            isinstance(item, (str, bytes)) or _is_missing(item) for item in data
        )
    return False


def _is_temporal(data: Any) -> bool:
    if isinstance(data, (_dt.date, _dt.datetime, np.datetime64)):
        return True
    if type(data).__module__.startswith("pandas") and type(data).__name__ in {
        "Timestamp",
        "Period",
    }:
        return True
    if isinstance(data, (list, tuple, np.ndarray)) and len(data) > 0:
        for item in data:
            if _is_missing(item):
                continue
            return isinstance(item, (_dt.date, _dt.datetime, np.datetime64)) or (
                type(item).__module__.startswith("pandas")
                and type(item).__name__ in {"Timestamp", "Period"}
            )
    return False


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return True
    if isinstance(value, np.datetime64) and np.isnat(value):
        return True
    # pandas NA / NaT without importing pandas.
    return type(value).__name__ in {"NAType", "NaTType"}


def _unique_key(value: Any) -> float | None:
    """Normalise a chronon value for equality, treating all NaNs as one."""
    number = float(value)
    return None if np.isnan(number) else number


def _is_time_scalar(value: Any) -> bool:
    from .scalar import TimeScalar

    return isinstance(value, TimeScalar)


def _is_integral(value: Any) -> bool:
    return bool(np.isfinite(value)) and float(value) == np.floor(float(value))


def _month_parts(value: Any) -> tuple[int, int]:
    index = int(np.floor(value))
    year = index // 12 + 1970
    month = index % 12 + 1
    return year, month


def _quarter_parts(value: Any) -> tuple[int, int]:
    index = int(np.floor(value))
    year = index // 4 + 1970
    quarter = index % 4 + 1
    return year, quarter


def _format_year_value(value: Any, *, continuous: bool) -> str:
    if _is_missing(value):
        return "NA"
    frac = float(value) - np.floor(float(value))
    if not continuous and frac == 0.0:
        return str(int(value) + 1970)
    base = (
        str(int(value) + 1970)
        if frac == 0.0
        else f"{float(value) + 1970:.15g}"
    )
    return f"{base} {frac * 100:.1f}%"


def _fraction_suffix(value: Any, discrete: bool) -> str:
    if discrete:
        return ""
    rounded = float(round_ulp(float(value)))
    if not np.isfinite(rounded):
        return ""
    frac = rounded - np.floor(rounded)
    return f" {frac * 100:.1f}%"


def _local_display_value(value: Any, vector: "TimeVector") -> float:
    if has_offset(vector.chronon.timezone):
        return float(
            to_local(
                vector.chronon,
                np.asarray([float(value)]),
                vector.calendar,
            )[0]
        )
    return float(value)


def _timezone_abbreviation(value: Any, vector: "TimeVector") -> str:
    tz = vector.chronon.timezone or vector.timezone
    if not has_offset(tz) or not np.isfinite(float(value)):
        return ""
    start = float(
        to_utc(
            vector.chronon,
            np.asarray([float(value)]),
            vector.calendar,
        )[0]
    )
    return abbreviation_at(start, tz)


def _tz_suffix(value: Any, vector: "TimeVector") -> str:
    tz = vector.chronon.timezone or vector.timezone
    if not has_offset(tz):
        return ""
    abbr = _timezone_abbreviation(value, vector)
    return f" {abbr}" if abbr else ""


def _format_free_label(position: float, chronon: str, cycle: str) -> str:
    floor_pos = int(np.floor(float(position)))
    if chronon == "month" and cycle == "year":
        return _MONTH_ABBR[floor_pos % 12]
    if chronon == "quarter" and cycle == "year":
        return f"Q{floor_pos + 1}"
    if chronon == "day" and cycle == "year":
        return f"D{floor_pos + 1:02d}"
    if chronon == "day" and cycle == "month":
        return f"D{floor_pos + 1:02d}"
    if chronon == "day" and cycle == "week":
        return _WEEKDAY_ABBR[floor_pos % 7]
    if chronon == "week" and cycle == "year":
        return f"W{floor_pos + 1:02d}"
    if chronon == "month" and cycle == "quarter":
        return f"M{floor_pos}"
    if chronon == "hour" and cycle == "day":
        return f"h{floor_pos % 24:02d}"
    if chronon == "minute" and cycle == "hour":
        return f"m{floor_pos % 60:02d}"
    if chronon == "minute" and cycle == "day":
        minutes = floor_pos % 1440
        hour, minute = divmod(minutes, 60)
        return f"{hour:02d}:{minute:02d}"
    if chronon == "second" and cycle == "minute":
        return f"s{floor_pos % 60:02d}"
    if chronon == "second" and cycle == "day":
        seconds = floor_pos % 86_400
        hour, rem = divmod(seconds, 3600)
        minute, second = divmod(rem, 60)
        return f"{hour:02d}:{minute:02d}:{second:02d}"
    if chronon == "second" and cycle == "hour":
        seconds = floor_pos % 3600
        minute, second = divmod(seconds, 60)
        return f"{minute:02d}:{second:02d}"
    return str(floor_pos)


def _format_free_with(value: Any, vector: "CyclicalFree", fmt: str) -> str:
    if _is_missing(value):
        return "NA"
    if not np.isfinite(float(value)):
        return "Inf" if float(value) > 0 else "-Inf"
    if re.search(r"\{lin\(", fmt):
        raise ValueError(
            "Can't format underspecified cyclical time with {lin()}. It has "
            "no enclosing cycle to locate it on the time line, so use "
            "{cyc()} tokens."
        )
    out = fmt
    raw_value = float(value)
    out = re.sub(
        r"\{frac\(\.time[^}]*\)\}",
        lambda _m: (
            f"{(round_ulp(raw_value) - np.floor(round_ulp(raw_value))) * 100:.1f}%"
        ),
        out,
    )
    out = re.sub(r"\{tz\(\.time[^}]*\)\}", "", out)
    out = re.sub(r"\{loc\(\.time[^}]*\)\}", "", out)

    token_re = re.compile(
        r"\{cyc\(([\w]+)(?:\([^)]*\))?,\s*([\w]+)(?:\([^)]*\))?(?:,([^}]*))?\)\}"
    )
    matches = list(token_re.finditer(out))
    if matches:
        specs: list[tuple[Unit, Unit, str]] = []
        for match in matches:
            granule_name = match.group(1)
            cycle_name = match.group(2)
            attrs = match.group(3) or ""
            if granule_name not in vector.calendar or cycle_name not in vector.calendar:
                raise ValueError(
                    f"Unknown cyclical token {match.group(0)} for free cyclical time"
                )
            specs.append(
                (
                    vector.calendar.unit(granule_name),
                    vector.calendar.unit(cycle_name),
                    attrs,
                )
            )
        values = _free_token_values(raw_value, vector, specs)
        pieces = []
        last = 0
        for match, token_value, spec in zip(matches, values, specs):
            pieces.append(out[last:match.start()])
            pieces.append(
                _free_token_label(
                    token_value,
                    spec[0].name,
                    spec[1].name,
                    spec[2],
                    vector.calendar,
                )
            )
            last = match.end()
        pieces.append(out[last:])
        out = "".join(pieces)
    return out


def _free_token_values(
    raw: float, vector: "CyclicalFree", specs: list[tuple[Unit, Unit, str]]
) -> list[float]:
    n = len(specs)
    if n == 0:
        return []
    finest = specs[-1][0]
    scale = _cycle_cardinality(finest, vector.chronon, vector.calendar)
    if scale is None:
        scale = 1.0
    remaining = raw if scale == 1.0 else float(
        np.floor(round_ulp(raw * scale))
    )
    values = [0.0] * n
    for index in range(n - 1, 0, -1):
        unit, cycle, _attrs = specs[index]
        card = _cycle_cardinality(unit, cycle or vector.cycle, vector.calendar)
        if card is None:
            card = _cyclical_max_cardinality(
                unit, cycle or vector.cycle, vector.calendar
            )
        if card is None:
            card = 1.0
        values[index] = remaining % card
        remaining = float(np.floor(remaining / card))
    values[0] = remaining
    return values


def _free_token_label(
    value: float,
    chronon: str,
    cycle: str,
    attrs: str,
    calendar: Calendar,
) -> str:
    floor_pos = int(np.floor(float(value)))
    label_true = bool(re.search(r"label\s*=\s*T", attrs))
    abbreviate = bool(re.search(r"abbreviate\s*=\s*T", attrs))
    if chronon == "month":
        month = floor_pos % 12
        if label_true:
            return _MONTH_ABBR[month] if abbreviate else _MONTH_FULL[month]
        return f"{month + 1:02d}"
    if chronon == "quarter":
        quarter = floor_pos % 4
        return f"Q{quarter + 1}" if label_true else f"{quarter + 1:02d}"
    if chronon == "day" and cycle == "week":
        day = floor_pos % 7
        if label_true:
            return _WEEKDAY_ABBR[day] if abbreviate else _WEEKDAY_FULL[day]
        return f"{day + 1:02d}"
    if chronon == "day":
        return f"{floor_pos + 1:02d}"
    if chronon == "week":
        return f"{floor_pos + 1:02d}"
    if chronon in {"hour", "minute", "second"}:
        return f"{floor_pos:02d}"
    return str(floor_pos)


def _date_from_day(value: Any) -> _dt.date:
    return _EPOCH_DATE + _dt.timedelta(days=int(np.floor(value)))


def _datetime_from_seconds(value: Any, tz: str | None) -> _dt.datetime:
    zone = _dt.timezone.utc if _timezone_is_utc(tz) else ZoneInfo(tz)
    return _dt.datetime.fromtimestamp(float(value), tz=zone)


def _shift_count(values: np.ndarray, duration: Duration) -> int:
    time_count = len(values)
    duration_count = len(duration.values)
    if time_count == duration_count:
        return time_count
    if time_count == 1:
        return duration_count
    if duration_count == 1:
        return time_count
    raise ValueError(
        "duration length must be 1 or match the time vector length"
    )


def _fixed_seconds_for_unit(unit: Unit) -> float | None:
    factor = {
        "week": 7 * 86_400.0,
        "day": 86_400.0,
        "hour": 3_600.0,
        "minute": 60.0,
        "second": 1.0,
        "millisecond": 1e-3,
        "microsecond": 1e-6,
        "nanosecond": 1e-9,
    }.get(unit.name)
    if factor is None:
        return None
    return factor * float(unit.n)


def _fixed_nests_in(from_unit: Unit, to_unit: Unit) -> bool:
    if from_unit.name == to_unit.name:
        return float(to_unit.n) % float(from_unit.n) == 0.0
    fixed_pairs = {
        ("quarter", "year"),
        ("month", "year"),
        ("month", "quarter"),
        ("hour", "day"),
        ("minute", "day"),
        ("minute", "hour"),
        ("second", "day"),
        ("second", "hour"),
        ("second", "minute"),
        ("millisecond", "second"),
        ("microsecond", "second"),
        ("microsecond", "millisecond"),
        ("nanosecond", "second"),
        ("nanosecond", "millisecond"),
        ("nanosecond", "microsecond"),
        ("day", "week"),
    }
    return (from_unit.name, to_unit.name) in fixed_pairs


def _shift_needs_clamping(time_unit: Unit, duration_unit: Unit) -> bool:
    return _nests_in(time_unit, duration_unit) and not _fixed_nests_in(
        time_unit, duration_unit
    )


def _month_window(
    value: _dt.datetime, months: float
) -> tuple[int, int, int]:
    total = value.year * 12 + (value.month - 1) + int(months)
    year, month_index = divmod(total, 12)
    month = month_index + 1
    return year, month, monthrange(year, month)[1]


def _next_month_start(year: int, month: int) -> _dt.datetime:
    total = year * 12 + (month - 1) + 1
    next_year, next_month_index = divmod(total, 12)
    return _dt.datetime(next_year, next_month_index + 1, 1)


def _local_shift_clamped(
    local: np.ndarray,
    time_unit: Unit,
    duration_unit: Unit,
    amounts: np.ndarray,
    calendar: Calendar,
    *,
    discrete: bool = True,
    on_invalid: str = "clamp",
) -> tuple[np.ndarray, np.ndarray]:
    """Calendar-field shift preserving finer fields, resolving invalid days."""
    seconds_local = np.asarray(
        convert_graph(
            local, time_unit, calendar.second, calendar, discrete=False
        ),
        dtype=float,
    )
    out_seconds = np.full(seconds_local.shape, np.nan, dtype=float)
    invalid = np.zeros(seconds_local.shape, dtype=bool)
    unit_name = duration_unit.name
    for index, (seconds, amount) in enumerate(zip(seconds_local, amounts)):
        if not np.isfinite(seconds) or not np.isfinite(amount):
            out_seconds[index] = np.nan if np.isfinite(seconds) else seconds
            continue
        naive = _dt.datetime(1970, 1, 1) + _dt.timedelta(
            seconds=float(seconds)
        )
        if unit_name in _MONTHS_PER_UNIT:
            months = float(amount) * float(_MONTHS_PER_UNIT[unit_name])
            if not float(months).is_integer():
                raise NotImplementedError(
                    "fractional month shifts are not implemented; the shift "
                    "must be a whole number of months. Use a whole-month "
                    "duration or a day/week duration."
                )
            year, month, last_day = _month_window(naive, months)
            day_invalid = naive.day > last_day
            if day_invalid:
                if on_invalid in {"reject", "error"}:
                    invalid[index] = True
                    out_seconds[index] = np.nan
                    continue
                if on_invalid != "overflow":
                    invalid[index] = True
                if on_invalid == "clamp":
                    naive = naive.replace(year=year, month=month, day=last_day)
                elif on_invalid == "overflow":
                    naive = naive.replace(
                        year=year, month=month, day=1
                    ) + _dt.timedelta(days=naive.day - 1)
                elif on_invalid == "next":
                    next_start = _next_month_start(year, month)
                    out_seconds[index] = (
                        next_start - _dt.datetime(1970, 1, 1)
                    ).total_seconds()
                    continue
                else:  # previous
                    next_start = _next_month_start(year, month)
                    next_seconds = (
                        next_start - _dt.datetime(1970, 1, 1)
                    ).total_seconds()
                    if discrete:
                        fixed = _fixed_seconds_for_unit(time_unit)
                        if fixed is None:
                            raise ValueError(
                                "Cannot resolve previous boundary for this chronon"
                            )
                        out_seconds[index] = next_seconds - float(fixed)
                    else:
                        out_seconds[index] = next_seconds
                    continue
            else:
                naive = naive.replace(year=year, month=month, day=naive.day)
        elif unit_name in {"day", "week"}:
            factor = 7.0 if unit_name == "week" else 1.0
            naive = naive + _dt.timedelta(days=float(amount) * factor)
        else:
            fixed = _fixed_seconds_for_unit(duration_unit)
            assert fixed is not None
            naive = naive + _dt.timedelta(
                seconds=float(amount) * float(fixed)
            )
        out_seconds[index] = (
            naive.replace(tzinfo=_dt.timezone.utc)
            - _dt.datetime(1970, 1, 1, tzinfo=_dt.timezone.utc)
        ).total_seconds()
    return (
        np.asarray(
            convert_graph(
                out_seconds,
                calendar.second,
                time_unit,
                calendar,
                discrete=False,
            ),
            dtype=float,
        ),
        invalid,
    )


def _duration_amounts(
    duration: Duration, count: int, sign: int
) -> np.ndarray:
    """Broadcast a duration's values and convert to its base unit."""
    values = np.asarray(duration.values, dtype=float).reshape(-1)
    if values.size == 1:
        values = np.full(count, float(values[0]), dtype=float)
    elif values.size != count:
        raise ValueError(
            "duration length must be 1 or match the time vector length"
        )
    return values * float(duration.chronon.n) * float(sign)


def _calendar_month_amounts(
    duration: Duration, count: int, sign: int
) -> np.ndarray:
    unit = duration.chronon.name
    months = _duration_amounts(duration, count, sign) * float(
        _MONTHS_PER_UNIT[unit]
    )
    finite = np.isfinite(months)
    if np.any(finite & (months != np.floor(months))):
        raise NotImplementedError(
            "fractional month shifts are not implemented; the shift must be "
            "a whole number of months. Use a whole-month duration or a "
            "day/week duration."
        )
    return months


def _day_fraction(value: _dt.datetime) -> float:
    seconds = (
        value.hour * 3600
        + value.minute * 60
        + value.second
        + value.microsecond / 1_000_000.0
    )
    return seconds / 86_400.0


def _add_months_local(
    value: _dt.datetime, months: float
) -> _dt.datetime:
    """Add whole months, clamping the day to the target month."""
    total = value.year * 12 + (value.month - 1) + int(months)
    year, month_index = divmod(total, 12)
    month = month_index + 1
    day = min(value.day, monthrange(year, month)[1])
    return value.replace(year=year, month=month, day=day)


def _shift_date_values(
    values: np.ndarray,
    duration: Duration,
    sign: int,
    discrete: bool,
    *,
    on_invalid: str = "clamp",
) -> tuple[np.ndarray, np.ndarray]:
    count = _shift_count(values, duration)
    values = np.broadcast_to(values, count)
    unit = duration.chronon.name
    if unit in {"day", "week"}:
        amounts = _duration_amounts(duration, count, sign)
        day_factor = 7.0 if unit == "week" else 1.0
        months = None
    else:
        amounts = None
        day_factor = 1.0
        months = _calendar_month_amounts(duration, count, sign)

    out = np.empty(count, dtype=float)
    invalid = np.zeros(count, dtype=bool)
    for index in range(count):
        value = values[index]
        if _is_missing(value):
            out[index] = np.nan
            continue
        base_day = int(np.floor(float(value)))
        fraction = float(value) - base_day
        local = _dt.datetime.combine(
            _EPOCH_DATE + _dt.timedelta(days=base_day), _dt.time()
        ) + _dt.timedelta(days=fraction)

        if months is None:
            amount = float(amounts[index])
            if not np.isfinite(amount):
                out[index] = np.nan
                continue
            local += _dt.timedelta(days=amount * day_factor)
        else:
            amount = float(months[index])
            if not np.isfinite(amount):
                out[index] = np.nan
                continue
            year, month, last_day = _month_window(local, amount)
            if local.day > last_day:
                if on_invalid in {"reject", "error"}:
                    invalid[index] = True
                    out[index] = np.nan
                    continue
                if on_invalid != "overflow":
                    invalid[index] = True
                if on_invalid == "clamp":
                    local = local.replace(year=year, month=month, day=last_day)
                elif on_invalid == "overflow":
                    local = local.replace(
                        year=year, month=month, day=1
                    ) + _dt.timedelta(days=local.day - 1)
                elif on_invalid == "next":
                    local = _next_month_start(year, month)
                elif discrete:  # previous discrete: last day of target month
                    local = local.replace(year=year, month=month, day=last_day)
                else:  # previous continuous: next boundary
                    local = _next_month_start(year, month)
            else:
                local = local.replace(year=year, month=month, day=local.day)

        shifted = (local.date() - _EPOCH_DATE).days + _day_fraction(local)
        out[index] = np.floor(shifted) if discrete else shifted
    return out, invalid


def _local_naive_from_seconds(
    value: Any, tz: str | None
) -> _dt.datetime:
    return _datetime_from_seconds(value, tz).replace(tzinfo=None)


def _local_naive_resolve(
    value: _dt.datetime,
    tz: str | None,
    *,
    discrete: bool = True,
    on_invalid: str = "clamp",
) -> tuple[float, bool]:
    wall_seconds = value.replace(tzinfo=_dt.timezone.utc).timestamp()
    if tz in (None, "", "UTC"):
        return float(wall_seconds), False
    unit = Unit("second", 1, cal_gregorian, tz)
    stored, invalid = from_local(
        unit,
        np.asarray([float(wall_seconds)]),
        cal_gregorian,
        discrete=discrete,
        on_invalid=on_invalid,
    )
    return float(np.asarray(stored)[0]), bool(np.asarray(invalid)[0])


def _local_naive_to_seconds(
    value: _dt.datetime, tz: str | None
) -> float:
    """Resolve a naive local time to UTC seconds with R's default ``clamp``."""
    stored, _ = _local_naive_resolve(
        value, tz, discrete=True, on_invalid="clamp"
    )
    return stored


def _shift_datetime_values(
    values: np.ndarray,
    duration: Duration,
    sign: int,
    tz: str | None,
    *,
    discrete: bool = True,
    on_invalid: str = "clamp",
) -> tuple[np.ndarray, np.ndarray]:
    count = _shift_count(values, duration)
    values = np.broadcast_to(values, count)
    unit = duration.chronon.name
    if unit in {"day", "week"}:
        amounts = _duration_amounts(duration, count, sign)
        day_factor = 7.0 if unit == "week" else 1.0
        months = None
    else:
        amounts = None
        day_factor = 1.0
        months = _calendar_month_amounts(duration, count, sign)

    out = np.empty(count, dtype=float)
    invalid = np.zeros(count, dtype=bool)
    for index in range(count):
        value = values[index]
        if _is_missing(value):
            out[index] = np.nan
            continue
        local = _local_naive_from_seconds(value, tz)

        if months is None:
            amount = float(amounts[index])
            if not np.isfinite(amount):
                out[index] = np.nan
                continue
            local = local + _dt.timedelta(days=amount * day_factor)
        else:
            amount = float(months[index])
            if not np.isfinite(amount):
                out[index] = np.nan
                continue
            year, month, last_day = _month_window(local, amount)
            if local.day > last_day:
                if on_invalid in {"reject", "error"}:
                    invalid[index] = True
                    out[index] = np.nan
                    continue
                if on_invalid != "overflow":
                    invalid[index] = True
                if on_invalid == "clamp":
                    local = local.replace(year=year, month=month, day=last_day)
                elif on_invalid == "overflow":
                    local = local.replace(
                        year=year, month=month, day=1
                    ) + _dt.timedelta(days=local.day - 1)
                elif on_invalid == "next":
                    local = _next_month_start(year, month)
                elif discrete:  # previous discrete: last chronon of target month
                    local = local.replace(
                        year=year,
                        month=month,
                        day=last_day,
                        hour=23,
                        minute=59,
                        second=59,
                        microsecond=0,
                    )
                else:  # previous continuous: next boundary
                    local = _next_month_start(year, month)
            else:
                local = local.replace(year=year, month=month, day=local.day)

        stored, gap_invalid = _local_naive_resolve(
            local,
            tz,
            discrete=discrete,
            on_invalid=on_invalid,
        )
        out[index] = stored
        invalid[index] = invalid[index] or gap_invalid
    return out, invalid


def _cycle_offset(
    value: Any,
    chronon: Unit,
    cycle: Unit,
    calendar: Calendar,
    tz: str | None,
) -> float:
    """Return the 0-based offset of ``value`` within ``cycle``."""
    if has_offset(tz):
        value = float(
            to_local(
                chronon,
                np.asarray([float(value)]),
                calendar,
            )[0]
        )
    c = chronon.name
    y = cycle.name
    if c == "month" and y == "year":
        return float(value) % 12.0
    if c == "quarter" and y == "year":
        return float(value) % 4.0
    if c == "week" and y == "year":
        # ISO week number within the ISO year (integer position; continuous
        # values get their extra fraction added by _cyclical_positions()).
        whole = np.floor(float(value))
        date_value = _date_from_day(whole * 7.0)
        iso = date_value.isocalendar()
        return float(iso.week - 1)
    if c == "day" and y == "year":
        days, mod = _rs_day_to_year(np.asarray([float(value)]))
        return float(mod[0])
    if c == "day" and y == "month":
        months, mod = _rs_day_to_month(np.asarray([float(value)]))
        return float(mod[0])
    if c == "day" and y == "week":
        day_fraction = float(value) - np.floor(float(value))
        return float(_date_from_day(value).weekday()) + day_fraction
    if c == "second" and y == "day":
        return float(value) % 86_400.0
    # Fallback: find the start of the enclosing cycle and subtract it. This
    # works for generic cycles such as hour-of-day or month-of-quarter, and
    # preserves a continuous value's fractional position.
    cycle_index = calendar.convert(
        np.asarray([float(value)]), chronon, cycle, discrete=True
    )[0]
    base = calendar.convert(
        np.asarray([float(cycle_index)]), cycle, chronon, discrete=True
    )[0]
    return float(value) - float(base)


def _rs_day_to_year(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from . import _rs as rs

    return rs.day_to_year(values, 1.0, 1.0)


def _rs_day_to_month(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from . import _rs as rs

    return rs.day_to_month(values, 1.0, 1.0)


def _format_duration_vector(
    values: np.ndarray, unit: Unit, discrete: bool
) -> list[str]:
    plural = unit.name + "s"
    scale = float(unit.n)
    if discrete:
        out: list[str] = []
        for value in values:
            if _is_missing(value):
                out.append("NA")
                continue
            amount = int(np.trunc(float(value) * scale))
            label = unit.name if amount == 1 else plural
            out.append(f"{amount} {label}")
        return out

    decimals = 1
    for value in values:
        if _is_missing(value):
            continue
        text = f"{abs(float(value) * scale):.7g}"
        if "e" in text or "E" in text:
            continue
        decimals = max(decimals, len(text.split(".", 1)[1]) if "." in text else 0)
    out = []
    for value in values:
        if _is_missing(value):
            out.append("NA")
            continue
        amount = float(value) * scale
        out.append(f"{amount:.{decimals}f} {plural}")
    return out


# -- format token handling --------------------------------------------------


def _format_tokens(value: Any, vector: TimeVector, fmt: str) -> str:
    components = _components_for(value, vector)
    out = fmt
    # R-style component tokens.
    out = re.sub(
        r"\{lin\(([\w]+)(?:\([^)]*\))?[^}]*\)\}",
        lambda m: _component_text(components, m.group(1), cyclical=False),
        out,
    )
    out = re.sub(
        r"\{cyc\(([\w]+)(?:\([^)]*\))?,\s*([\w]+)(?:\([^)]*\))?(?:,[^}]*)?\)\}",
        lambda m: _component_text(components, m.group(1), cyclical=True),
        out,
    )
    out = re.sub(
        r"\{tz\(\.time[^}]*\)\}",
        lambda m: _timezone_abbreviation(value, vector),
        out,
    )
    out = re.sub(
        r"\{frac\(\.time[^}]*\)\}",
        lambda m: (
            _fraction_suffix(value, False).strip()
            if not vector.discrete
            else f"{(round_ulp(float(value)) - np.floor(round_ulp(float(value)))) * 100:.1f}%"
        ),
        out,
    )
    # strftime-style tokens. Use a private sentinel so literal text survives.
    abbr = _timezone_abbreviation(value, vector)
    tokens = {
        "%Y": f"{components['year']:04d}",
        "%y": f"{components['year'] % 100:02d}",
        "%m": f"{components['month']:02d}",
        "%b": _MONTH_ABBR[components["month"] - 1],
        "%B": _MONTH_FULL[components["month"] - 1],
        "%d": f"{components['day']:02d}",
        "%q": str(components["quarter"]),
        "%H": f"{components['hour']:02d}",
        "%M": f"{components['minute']:02d}",
        "%S": f"{components['second']:02d}",
        "%f": f"{components['microsecond']:06d}",
        "%j": f"{components['day_of_year']:03d}",
        "%a": _WEEKDAY_ABBR[components["weekday"]],
        "%A": _WEEKDAY_FULL[components["weekday"]],
        "%Z": abbr,
        "%%": "%",
    }
    # Replace in a single pass so ``%%Y`` is a literal ``%Y`` rather than a
    # year token that happens to be preceded by an escaped percent sign.
    out = re.sub(
        r"%(?:%|[YymbBdqHMSfjaAZ])",
        lambda match: tokens[match.group(0)],
        out,
    )
    return out


def _component_text(components: dict[str, int], name: str, *, cyclical: bool) -> str:
    if name == "year":
        return f"{components['year']:04d}"
    if name == "quarter":
        return f"Q{components['quarter']}" if cyclical else str(components["quarter"])
    if name == "month":
        return _MONTH_ABBR[components["month"] - 1] if cyclical else f"{components['month']:02d}"
    if name == "day":
        return f"{components['day']:02d}" if cyclical else str(components["day"])
    if name in {"hour", "minute", "second"}:
        return f"{components[name]:02d}"
    if name == "millisecond":
        return f"{components['microsecond'] // 1000:03d}"
    if name == "microsecond":
        return f"{components['microsecond']:06d}"
    return str(components.get(name, ""))


def _components_for(value: Any, vector: TimeVector) -> dict[str, int]:
    name = vector.chronon.name
    local_value = value
    if has_offset(vector.chronon.timezone):
        local_value = float(
            to_local(
                vector.chronon,
                np.asarray([float(value)]),
                vector.calendar,
            )[0]
        )
    if name == "year":
        year = int(np.floor(local_value)) + 1970
        return _date_components(_dt.date(year, 1, 1))
    if name == "quarter":
        year, quarter = _quarter_parts(local_value)
        month = (quarter - 1) * 3 + 1
        return _date_components(_dt.date(year, month, 1)) | {"quarter": quarter}
    if name == "month":
        year, month = _month_parts(local_value)
        return _date_components(_dt.date(year, month, 1)) | {"quarter": (month - 1) // 3 + 1}
    if name == "week":
        return _date_components(
            _date_from_day(np.floor(float(local_value)) * 7.0)
        )
    if name == "day":
        return _date_components(_date_from_day(local_value))
    if name in {
        "hour",
        "minute",
        "second",
        "millisecond",
        "microsecond",
        "nanosecond",
    }:
        seconds = float(
            convert_graph(
                np.asarray([local_value]),
                vector.chronon,
                vector.calendar.second,
                vector.calendar,
                discrete=False,
            )[0]
        )
        dt = _datetime_from_seconds(seconds, "UTC")
        return _date_components(dt) | {
            "hour": dt.hour,
            "minute": dt.minute,
            "second": dt.second,
            "microsecond": dt.microsecond,
        }
    return _date_components(_EPOCH_DATE)


def _date_components(value: _dt.date | _dt.datetime) -> dict[str, int]:
    return {
        "year": value.year,
        "month": value.month,
        "day": value.day,
        "quarter": (value.month - 1) // 3 + 1,
        "day_of_year": value.timetuple().tm_yday,
        "weekday": value.weekday(),
        "hour": getattr(value, "hour", 0),
        "minute": getattr(value, "minute", 0),
        "second": getattr(value, "second", 0),
        "microsecond": getattr(value, "microsecond", 0),
    }
