"""Low-level timezone-aware chronon conversions.

This mirrors the time-zone context layer in R mixtime 0.5.2: stored values for
a zoned chronon are absolute bucket indices, while local wall-clock values are
counts of the same chronon in the zone's reading.  Keeping these operations in
a small module avoids import cycles between ``time``, ``components`` and
``timezones``.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import replace
from functools import lru_cache
from zoneinfo import ZoneInfo

import numpy as np

from .units import Calendar, Unit, cal_gregorian

_UTC_ZONES = {None, "", "UTC"}
_FIXED_SECONDS = {
    "day": 86_400.0,
    "hour": 3_600.0,
    "minute": 60.0,
    "second": 1.0,
    "millisecond": 1e-3,
    "microsecond": 1e-6,
    "nanosecond": 1e-9,
}
_EPOCH = _dt.datetime(1970, 1, 1, tzinfo=_dt.timezone.utc)


def has_offset(tz: str | None) -> bool:
    """Return whether ``tz`` is a named zone with UTC offsets (not naive/UTC)."""
    return tz not in _UTC_ZONES


def _naive_tz(tz: str | None) -> bool:
    return tz is None or tz == ""


def inherit_props(target: Unit, parent: Unit) -> Unit:
    """Inherit unset calendar/timezone properties like R's granule_inherit_props.

    An explicit empty-string timezone is treated as a deliberate naive context
    (the Python analogue of R's explicit ``tz = NA``), while ``None`` is an
    unset property that inherits from the parent.
    """
    calendar = target.calendar if target.calendar is not None else parent.calendar
    timezone = target.timezone
    if timezone is None:
        timezone = parent.timezone
    if (
        calendar is target.calendar
        and timezone == target.timezone
        and target.calendar is not None
    ):
        return target
    return Unit(target.name, target.n, calendar, timezone)


def granules_identical(left: Unit, right: Unit) -> bool:
    """Whether two chronons are physically identical (calendar aside)."""
    return (
        left.name == right.name
        and float(left.n) == float(right.n)
        and left.timezone == right.timezone
    )


def is_local_unit(unit: Unit) -> bool:
    """Whether stored values are local wall-clock readings (naive or UTC)."""
    return not has_offset(unit.timezone)


def check_context(from_unit: Unit, to_unit: Unit) -> None:
    """Reject a naive-to-aware conversion, matching R 0.5.2."""
    if not _naive_tz(to_unit.timezone) and _naive_tz(from_unit.timezone):
        raise ValueError(
            "Cannot convert from timezone-naive chronon to timezone-aware chronon."
        )


def _shares_frame(from_unit: Unit, to_unit: Unit) -> bool:
    return (
        from_unit.timezone == to_unit.timezone
        and is_local_unit(from_unit)
        and is_local_unit(to_unit)
    )


def _drops_context(from_unit: Unit, to_unit: Unit) -> bool:
    return (not _naive_tz(from_unit.timezone)) and _naive_tz(to_unit.timezone)


def _gains_context(from_unit: Unit, to_unit: Unit) -> bool:
    return _drops_context(to_unit, from_unit)


def convert_graph(
    values,
    from_unit: Unit,
    to_unit: Unit,
    calendar: Calendar = cal_gregorian,
    *,
    discrete: bool = False,
):
    """Context-blind chronon conversion (R's ``chronon_convert_graph()``).

    Finite values are converted through the calendar graph and, when
    ``discrete`` is true, floored with the ULP-nudged floor R uses. ``NA`` and
    infinities pass through unchanged.
    """
    arr = np.asarray(values, dtype=np.float64)
    scalar = np.ndim(values) == 0
    if granules_identical(from_unit, to_unit):
        out = floor_ulp(arr) if discrete else arr.copy()
        return out[()] if scalar else out
    finite = np.isfinite(arr)
    out = arr.copy()
    if np.any(finite):
        converted = calendar.convert(
            arr[finite],
            from_unit,
            to_unit,
            discrete=False,
            duration=False,
            anchored=True,
        )
        converted = np.asarray(converted, dtype=np.float64)
        if discrete:
            converted = np.asarray(floor_ulp(converted), dtype=np.float64)
        out[finite] = converted
    return out[()] if scalar else out


def convert_values(
    values,
    from_unit: Unit,
    to_unit: Unit,
    calendar: Calendar = cal_gregorian,
    *,
    discrete: bool = False,
):
    """Convert stored chronon values with R 0.5.2 context rules.

    The target chronon inherits an unset timezone from the source. Naive to
    timezone-aware conversion is rejected; timezone-aware to naive keeps the
    local wall-clock reading; differing contexts go through absolute UTC
    seconds.
    """
    target = inherit_props(to_unit, from_unit)
    check_context(from_unit, target)
    arr = np.asarray(values, dtype=np.float64)
    scalar = np.ndim(values) == 0

    if granules_identical(from_unit, target):
        out = floor_ulp(arr) if discrete else arr.copy()
    elif _shares_frame(from_unit, target):
        out = np.asarray(
            convert_graph(arr, from_unit, target, calendar, discrete=discrete),
            dtype=np.float64,
        )
    elif _drops_context(from_unit, target):
        local = np.asarray(to_local(from_unit, arr, calendar), dtype=np.float64)
        out = np.asarray(
            convert_graph(local, from_unit, target, calendar, discrete=discrete),
            dtype=np.float64,
        )
    elif _gains_context(from_unit, target):
        local = np.asarray(
            convert_graph(arr, from_unit, target, calendar, discrete=False),
            dtype=np.float64,
        )
        out, _ = from_local(
            target, local, calendar, discrete=discrete, on_invalid="clamp"
        )
        out = np.asarray(out, dtype=np.float64)
    else:
        seconds = np.asarray(
            to_utc(from_unit, arr, calendar), dtype=np.float64
        )
        out = np.asarray(
            from_utc(target, seconds, calendar, discrete=discrete),
            dtype=np.float64,
        )
    return out[()] if scalar else out


def _zone(tz: str) -> ZoneInfo:
    return ZoneInfo(tz)


def floor_ulp(x):
    arr = np.asarray(x, dtype=np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        result = np.floor(arr + 8 * np.finfo(float).eps * np.maximum(np.abs(arr), 1.0))
    out = np.where(np.isfinite(arr), result, arr)
    return out[()] if np.ndim(x) == 0 else out


def round_ulp(x):
    arr = np.asarray(x, dtype=np.float64)
    rounded = np.round(arr)
    with np.errstate(invalid="ignore"):
        near = np.abs(arr - rounded) <= 8 * np.finfo(float).eps * np.maximum(
            np.abs(arr), 1.0
        )
    out = np.where(near & np.isfinite(arr), rounded, arr)
    return out[()] if np.ndim(x) == 0 else out


@lru_cache(maxsize=131072)
def _offset_at_scalar(seconds: float, tz: str) -> float:
    if not np.isfinite(seconds):
        return float("nan")
    value = _dt.datetime.fromtimestamp(float(seconds), tz=_zone(tz))
    offset = value.utcoffset()
    return 0.0 if offset is None else offset.total_seconds()


def offset_at(seconds, tz: str):
    arr = np.asarray(seconds, dtype=np.float64)
    vals = np.asarray(
        [_offset_at_scalar(float(s), tz) for s in arr.ravel()], dtype=float
    ).reshape(arr.shape)
    return vals[()] if np.ndim(seconds) == 0 else vals


@lru_cache(maxsize=131072)
def _abbreviation_at_scalar(seconds: float, tz: str) -> str:
    if not np.isfinite(seconds):
        return ""
    value = _dt.datetime.fromtimestamp(float(seconds), tz=_zone(tz))
    return value.tzname() or ""


def abbreviation_at(seconds, tz: str):
    arr = np.asarray(seconds, dtype=np.float64)
    vals = np.asarray(
        [_abbreviation_at_scalar(float(s), tz) for s in arr.ravel()], dtype=object
    ).reshape(arr.shape)
    return vals.item() if np.ndim(seconds) == 0 else vals


def offsets_around(seconds, tz: str) -> dict[str, np.ndarray]:
    arr = np.asarray(seconds, dtype=np.float64)
    before = offset_at(arr - 172_800.0, tz)
    after = offset_at(arr + 172_800.0, tz)
    return {"before": np.asarray(before, dtype=float), "after": np.asarray(after, dtype=float)}


def label_to_local_seconds(labels, unit: Unit, calendar: Calendar = cal_gregorian):
    labels_arr = np.asarray(labels, dtype=np.float64)
    scalar = np.ndim(labels) == 0
    name = unit.name
    n = float(unit.n)
    if name in _FIXED_SECONDS:
        out = labels_arr * (_FIXED_SECONDS[name] * n)
    else:
        out = convert_graph(
            labels_arr, unit, calendar.second, calendar, discrete=False
        )
    out = np.asarray(out, dtype=np.float64)
    return out[()] if scalar else out


def local_seconds_to_label(seconds, unit: Unit, calendar: Calendar = cal_gregorian, *, discrete: bool):
    seconds_arr = np.asarray(seconds, dtype=np.float64)
    scalar = np.ndim(seconds) == 0
    name = unit.name
    n = float(unit.n)
    if name in _FIXED_SECONDS:
        out = seconds_arr / (_FIXED_SECONDS[name] * n)
        if discrete:
            out = floor_ulp(out)
    else:
        out = convert_graph(
            seconds_arr, calendar.second, unit, calendar, discrete=discrete
        )
    out = np.asarray(out, dtype=np.float64)
    return out[()] if scalar else out


def _label_length(labels, unit: Unit, calendar: Calendar):
    labels_arr = np.asarray(labels, dtype=np.float64)
    start = label_to_local_seconds(labels_arr, unit, calendar)
    end = label_to_local_seconds(labels_arr + 1.0, unit, calendar)
    return np.asarray(end, dtype=np.float64) - np.asarray(start, dtype=np.float64)


def _bucket_start_impl(indices, unit: Unit, calendar: Calendar, tz: str):
    idx = np.asarray(indices, dtype=np.float64)
    local = np.asarray(label_to_local_seconds(idx, unit, calendar), dtype=np.float64)
    unit_len = _label_length(idx, unit, calendar)
    around = offsets_around(local, tz)
    before = around["before"]
    after = around["after"]

    def start_with(offset, k_idx, k_local, k_unit):
        shift = np.trunc(offset / k_unit)
        s = np.array(k_local, dtype=np.float64, copy=True)
        shifted = shift != 0
        if np.any(shifted):
            s[shifted] = label_to_local_seconds(
                k_idx[shifted] + shift[shifted], unit, calendar
            )
        return s - offset

    start = start_with(before, idx, local, unit_len)
    near = np.isfinite(before) & np.isfinite(after) & (before != after)
    if np.any(near):
        near_idx = idx[near]
        near_local = local[near]
        near_unit = unit_len[near]
        off_b = before[near]
        off_a = after[near]
        cand_b = start_with(off_b, near_idx, near_local, near_unit)
        cand_a = start_with(off_a, near_idx, near_local, near_unit)
        check_b = offset_at(cand_b, tz)
        check_a = offset_at(cand_a, tz)
        valid_b = np.isfinite(check_b) & (check_b == off_b)
        valid_a = np.isfinite(check_a) & (check_a == off_a)
        cand_b = np.where(valid_b, cand_b, np.nan)
        cand_a = np.where(valid_a, cand_a, np.nan)
        found = np.fmin(cand_b, cand_a)
        start[near] = np.where(np.isfinite(found), found, start[near])
    return start


def bucket_start(unit: Unit, indices, calendar: Calendar, tz: str):
    scalar = np.ndim(indices) == 0
    out = _bucket_start_impl(indices, unit, calendar, tz)
    if scalar:
        return float(np.asarray(out))
    return out


def bucket_label(unit: Unit, indices, calendar: Calendar, tz: str):
    scalar = np.ndim(indices) == 0
    idx = np.asarray(indices, dtype=np.float64)
    local = np.asarray(label_to_local_seconds(idx, unit, calendar), dtype=np.float64)
    unit_len = _label_length(idx, unit, calendar)
    around = offsets_around(local, tz)
    before = around["before"]
    after = around["after"]
    label = idx + np.trunc(before / unit_len)
    near = np.isfinite(before) & np.isfinite(after) & (before != after)
    if np.any(near):
        near_idx = idx[near]
        s = _bucket_start_impl(near_idx, unit, calendar, tz)
        offset_s = offset_at(s, tz)
        local_at_start = s + offset_s
        near_label = local_seconds_to_label(
            local_at_start, unit, calendar, discrete=True
        )
        label[near] = near_label
    if scalar:
        return float(np.asarray(label))
    return label


def chronon_to_local(unit: Unit, values, calendar: Calendar, tz: str | None):
    if not has_offset(tz):
        arr = np.asarray(values, dtype=np.float64)
        return arr[()] if np.ndim(values) == 0 else arr
    arr = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(arr)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    if np.any(finite):
        vals = arr[finite]
        i = np.asarray(floor_ulp(vals), dtype=np.float64)
        labels = np.asarray(bucket_label(unit, i, calendar, tz), dtype=np.float64)
        out[finite] = labels + (vals - i)
    return out[()] if np.ndim(values) == 0 else out


def chronon_to_utc(unit: Unit, values, calendar: Calendar, tz: str | None):
    arr = np.asarray(values, dtype=np.float64)
    if not has_offset(tz):
        out = convert_graph(
            arr, unit, calendar.second, calendar, discrete=False
        )
        return out[()] if np.ndim(values) == 0 else out
    finite = np.isfinite(arr)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    if not np.any(finite):
        return out[()] if np.ndim(values) == 0 else out
    vals = arr[finite]
    i = np.asarray(floor_ulp(vals), dtype=np.float64)
    f = vals - i
    starts = np.asarray(bucket_start(unit, i, calendar, tz), dtype=np.float64)
    frac = f != 0
    if np.any(frac):
        end = np.asarray(
            bucket_start(unit, i[frac] + 1.0, calendar, tz), dtype=np.float64
        )
        starts[frac] = starts[frac] + f[frac] * (end - starts[frac])
    out[finite] = starts
    return out[()] if np.ndim(values) == 0 else out


def chronon_from_utc(
    unit: Unit,
    seconds,
    calendar: Calendar,
    tz: str | None,
    *,
    discrete: bool,
):
    arr = np.asarray(seconds, dtype=np.float64)
    if not has_offset(tz):
        out = convert_graph(
            arr, calendar.second, unit, calendar, discrete=discrete
        )
        return out[()] if np.ndim(seconds) == 0 else out
    finite = np.isfinite(arr)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    if not np.any(finite):
        return out[()] if np.ndim(seconds) == 0 else out
    vals = arr[finite]
    offset = np.asarray(offset_at(vals, tz), dtype=np.float64)
    label = np.asarray(
        local_seconds_to_label(vals + offset, unit, calendar, discrete=True),
        dtype=np.float64,
    )
    unit_len = _label_length(label, unit, calendar)
    idx = label - np.trunc(offset / unit_len)
    if discrete:
        result = idx
    else:
        bounds = np.asarray(
            bucket_start(unit, np.concatenate([idx, idx + 1.0]), calendar, tz),
            dtype=np.float64,
        )
        start = bounds[: len(idx)]
        end = bounds[len(idx):]
        with np.errstate(divide="ignore", invalid="ignore"):
            result = idx + (vals - start) / (end - start)
    out[finite] = result
    return out[()] if np.ndim(seconds) == 0 else out


def local_candidates(unit: Unit, local_values, calendar: Calendar, tz: str) -> dict[str, np.ndarray]:
    x = np.asarray(local_values, dtype=np.float64)
    label = np.asarray(floor_ulp(x), dtype=np.float64)
    local = np.asarray(label_to_local_seconds(label, unit, calendar), dtype=np.float64)
    unit_len = _label_length(label, unit, calendar)
    around = offsets_around(local, tz)
    before = around["before"]
    after = around["after"]
    first = label - np.trunc(before / unit_len)
    second = label - np.trunc(after / unit_len)
    near = np.isfinite(before) & np.isfinite(after) & (before != after) & np.isfinite(label)
    if np.any(near):
        near_label = label[near]
        near_unit = unit_len[near]
        near_before = before[near]
        near_after = after[near]
        m = near_label.size
        offset = np.concatenate([near_before, near_after])
        unit_rep = np.concatenate([near_unit, near_unit])
        label_rep = np.concatenate([near_label, near_label])
        candidate = label_rep - np.trunc(offset / unit_rep)
        matched_label = np.asarray(
            bucket_label(unit, candidate, calendar, tz), dtype=np.float64
        )
        ok = np.isfinite(matched_label) & (matched_label == label_rep)
        candidate = np.where(ok, candidate, np.nan)
        first[near] = candidate[:m]
        second[near] = candidate[m:]
    ambiguous = (
        np.isfinite(first) & np.isfinite(second) & (first != second)
    )
    gap = np.isnan(first) & np.isnan(second) & np.isfinite(label)
    return {
        "label": label,
        "local": local,
        "before": before,
        "after": after,
        "first": first,
        "second": second,
        "ambiguous": ambiguous,
        "gap": gap,
    }


def _find_transition_between(lo: float, hi: float, tz: str) -> float:
    """Find the first UTC transition instant between ``lo`` and ``hi``."""
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return float("nan")
    if hi < lo:
        lo, hi = hi, lo
    start_off = _offset_at_scalar(lo, tz)
    span = hi - lo
    # Gap size is at most a few hours in practice; scan in a minute steps.
    steps = max(int(np.ceil(span / 60.0)), 1)
    prev_t = lo
    prev_off = start_off
    for step in range(1, steps + 1):
        t = min(lo + step * 60.0, hi)
        off = _offset_at_scalar(t, tz)
        if off != prev_off:
            a, b = prev_t, t
            while b - a > 1e-6:
                mid = (a + b) / 2.0
                if _offset_at_scalar(mid, tz) == prev_off:
                    a = mid
                else:
                    b = mid
            return b
        prev_t, prev_off = t, off
    return float("nan")


def resolve_gap_values(
    unit: Unit,
    x_local,
    before,
    after,
    calendar: Calendar,
    tz: str,
    *,
    discrete: bool,
    on_invalid: str = "clamp",
):
    x = np.asarray(x_local, dtype=np.float64)
    before_arr = np.asarray(before, dtype=np.float64)
    after_arr = np.asarray(after, dtype=np.float64)
    n = x.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if on_invalid in {"reject", "error"}:
        return out
    local_seconds = np.asarray(
        label_to_local_seconds(x, unit, calendar), dtype=np.float64
    )
    if on_invalid in {"clamp", "overflow"}:
        s = local_seconds - (after_arr if on_invalid == "clamp" else before_arr)
        return np.asarray(
            chronon_from_utc(unit, s, calendar, tz, discrete=discrete),
            dtype=np.float64,
        )
    # previous / next: the transition itself, adjusted to the previous granule
    # for discrete time when asked for "previous".
    for i in range(n):
        transition = _find_transition_between(
            local_seconds[i] - after_arr[i],
            local_seconds[i] - before_arr[i],
            tz,
        )
        if not np.isfinite(transition):
            continue
        value = float(
            chronon_from_utc(unit, np.asarray([transition]), calendar, tz, discrete=discrete)[0]
        )
        if discrete and on_invalid == "previous":
            value = float(
                chronon_from_utc(unit, np.asarray([transition]), calendar, tz, discrete=True)[0]
            ) - 1.0
        out[i] = value
    return out


def local_values(
    unit: Unit,
    x_local,
    buckets,
    candidates: dict[str, np.ndarray],
    calendar: Calendar,
    tz: str,
    *,
    discrete: bool,
    on_invalid: str = "clamp",
    literal_mask: np.ndarray | None = None,
    literal_values: np.ndarray | None = None,
):
    """Resolve local readings ``x`` to stored buckets, handling gaps."""
    x = np.asarray(x_local, dtype=np.float64)
    i = np.asarray(buckets, dtype=np.float64)
    label = candidates["label"]
    value = i.copy() if discrete else i + (x - label)
    gap = np.asarray(candidates["gap"], dtype=bool).copy()
    invalid = gap.copy()
    if literal_mask is not None:
        literal = np.asarray(literal_mask, dtype=bool)
        gap = gap & ~literal
        invalid = invalid & ~literal
        if literal_values is not None:
            value[literal] = np.asarray(literal_values, dtype=np.float64)[literal]
    if np.any(gap):
        value[gap] = resolve_gap_values(
            unit,
            x[gap],
            np.asarray(candidates["before"])[gap],
            np.asarray(candidates["after"])[gap],
            calendar,
            tz,
            discrete=discrete,
            on_invalid=on_invalid,
        )
    return value, invalid


def chronon_from_local(
    unit: Unit,
    local_input,
    calendar: Calendar,
    tz: str | None,
    *,
    discrete: bool,
    on_invalid: str = "clamp",
):
    arr = np.asarray(local_input, dtype=np.float64)
    if not has_offset(tz):
        out = floor_ulp(arr) if discrete else arr.copy()
        invalid = np.zeros(arr.shape, dtype=bool)
        return (out[()] if np.ndim(local_input) == 0 else out), invalid
    finite = np.isfinite(arr)
    ch = local_candidates(unit, arr, calendar, tz)
    first = ch["first"]
    second = ch["second"]
    with np.errstate(invalid="ignore"):
        i = np.where(
            np.isfinite(first) & np.isfinite(second),
            np.minimum(first, second),
            np.where(np.isfinite(first), first, second),
        )
    value, invalid = local_values(
        unit,
        arr,
        i,
        ch,
        calendar,
        tz,
        discrete=discrete,
        on_invalid=on_invalid,
    )
    value = np.where(finite, value, np.nan)
    return (value[()] if np.ndim(local_input) == 0 else value), invalid


def to_local(unit: Unit, values, calendar: Calendar = cal_gregorian):
    """Stored values -> local wall-clock values in ``unit``'s context."""
    return chronon_to_local(unit, values, calendar, unit.timezone)


def to_utc(unit: Unit, values, calendar: Calendar = cal_gregorian):
    """Stored values -> continuous UTC seconds in ``unit``'s context."""
    return chronon_to_utc(unit, values, calendar, unit.timezone)


def from_utc(
    unit: Unit,
    seconds,
    calendar: Calendar = cal_gregorian,
    *,
    discrete: bool,
):
    """UTC seconds -> stored values in ``unit``'s context."""
    return chronon_from_utc(unit, seconds, calendar, unit.timezone, discrete=discrete)


def from_local(
    unit: Unit,
    local_input,
    calendar: Calendar = cal_gregorian,
    *,
    discrete: bool,
    on_invalid: str = "clamp",
):
    """Local wall-clock values -> stored values in ``unit``'s context."""
    return chronon_from_local(
        unit, local_input, calendar, unit.timezone,
        discrete=discrete, on_invalid=on_invalid,
    )


def convert_stored(
    values,
    from_unit: Unit,
    to_unit: Unit,
    calendar: Calendar,
    tz: str | None = None,
    *,
    discrete: bool,
):
    """Backward-compatible alias for :func:`convert_values`."""
    if tz is not None and from_unit.timezone is None:
        from_unit = Unit(from_unit.name, from_unit.n, from_unit.calendar, tz)
    if tz is not None and to_unit.timezone is None:
        to_unit = Unit(to_unit.name, to_unit.n, to_unit.calendar, tz)
    out = convert_values(values, from_unit, to_unit, calendar, discrete=discrete)
    return out
