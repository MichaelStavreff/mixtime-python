"""Component extraction and composition.

The Python API mirrors the intent of R mixtime's ``time_components()`` and
``time_compose()`` without copying its formula syntax. Components are described
with :func:`lin` and :func:`cyc`, and composition accepts those descriptions
paired with values::

    time_components(x, year=lin("year"), month=cyc("month", "year"))
    time_compose(lin("year", 1980), cyc("month", "year", 3))

``cyc()`` values are 1-indexed positions within the cycle, matching R's
formula convention. ``time_components()`` columns, like R's, store absolute
chronon counts; formatting reduces them to the position within the cycle, and
``as_numeric()`` returns R's ``as.numeric()`` display position.
"""

from __future__ import annotations

from dataclasses import dataclass
import warnings
from typing import Any

import numpy as np

from .predicates import _as_granule
from .time import (
    CyclicalFree,
    CyclicalTime,
    Duration,
    LinearTime,
    Mixtime,
    TimeVector,
    _check_on_invalid,
    _cycle_offset,
    _signal_invalid,
)
from .tzconvert import (
    abbreviation_at,
    convert_graph,
    convert_values,
    floor_ulp,
    from_utc,
    has_offset,
    inherit_props,
    is_local_unit,
    local_candidates,
    local_values as _tz_local_values,
    round_ulp,
    to_local,
)
from .units import Calendar, Unit, _nests_in, cal_gregorian

_UNSET = object()
_AMBIGUOUS_UNSET = object()


@dataclass(frozen=True)
class ComponentSpec:
    """A ``lin()`` or ``cyc()`` component description."""

    kind: str
    granule: Unit | str | Duration
    cycle: Unit | str | Duration | None = None


@dataclass(frozen=True)
class ComponentValue:
    """A component description paired with values for ``time_compose()``."""

    spec: ComponentSpec
    value: Any


def lin(granule: Unit | str | Duration, value: Any = _UNSET) -> ComponentSpec | ComponentValue:
    """Describe a linear component, optionally paired with a value."""
    spec = ComponentSpec("linear", granule)
    return spec if value is _UNSET else ComponentValue(spec, value)


def cyc(
    granule: Unit | str | Duration,
    cycle: Unit | str | Duration,
    value: Any = _UNSET,
) -> ComponentSpec | ComponentValue:
    """Describe a cyclical component, optionally paired with a 1-indexed value."""
    spec = ComponentSpec("cyclical", granule, cycle)
    return spec if value is _UNSET else ComponentValue(spec, value)


def time_components(
    x: TimeVector | Mixtime, **components: ComponentSpec
) -> dict[str, TimeVector | Mixtime]:
    """Extract named linear and cyclical components from ``x``.

    For a ``Mixtime`` input each returned column is a ``Mixtime`` whose parts
    correspond to the input parts. For a single time vector each column is a
    ``LinearTime`` or ``CyclicalTime``.
    """
    if not components:
        raise ValueError("time_components() needs at least one component")
    for name, spec in components.items():
        if not isinstance(spec, ComponentSpec):
            raise TypeError(
                f"component {name!r} must be created with lin() or cyc()"
            )

    if isinstance(x, Mixtime):
        parts = list(x.parts)
        return {
            name: Mixtime([_component_one(part, spec) for part in parts])
            for name, spec in components.items()
        }
    if not isinstance(x, TimeVector) or isinstance(x, Duration):
        raise TypeError("time_components() expects a time vector or Mixtime")

    return {name: _component_one(x, spec) for name, spec in components.items()}


def time_compose(
    *components: ComponentValue | ComponentSpec | tuple[ComponentSpec, Any] | TimeVector,
    discrete: bool = True,
    calendar: Calendar = cal_gregorian,
    on_ambiguous: Any = _AMBIGUOUS_UNSET,
    offset: Any = None,
    on_invalid: str = "clamp",
) -> TimeVector:
    """Compose a time vector from linear and cyclical components.

    Each argument is a :class:`ComponentValue` (for example
    ``lin("year", 1980)``), a ``(spec, value)`` pair, or an already-tagged
    ``LinearTime``/``CyclicalTime``. Cyclical values are 1-indexed.

    Timezone-aware components are composed in local wall-clock time and then
    resolved to stored absolute values. Ambiguous local times are controlled
    with ``on_ambiguous`` (``"earliest"``, ``"latest"``, ``"reject"``, or
    ``"error"``); ``offset`` may be a fixed-length duration or timezone
    abbreviation to disambiguate or resolve skipped local times.
    """
    ambiguous_chosen = on_ambiguous is not _AMBIGUOUS_UNSET
    if not ambiguous_chosen:
        on_ambiguous = "earliest"
    if on_ambiguous not in {"earliest", "latest", "reject", "error"}:
        raise ValueError(
            "on_ambiguous must be one of 'earliest', 'latest', 'reject', "
            "or 'error'."
        )
    _check_on_invalid(on_invalid)

    if not components:
        raise ValueError("time_compose() needs at least one component")

    normalized = [_compose_one(component, calendar) for component in components]
    arrays = [np.asarray(item["value"], dtype=float) for item in normalized]
    arrays = [value.reshape(1) if value.ndim == 0 else value for value in arrays]
    for value in arrays:
        if value.ndim != 1:
            raise ValueError("component values must be one-dimensional")
    arrays = np.broadcast_arrays(*arrays)
    for item, values in zip(normalized, arrays):
        item["value"] = values
        if item.get("absolute") is not None:
            absolute = np.asarray(item["absolute"], dtype=float)
            if absolute.ndim == 0:
                absolute = absolute.reshape(1)
            item["absolute"] = np.broadcast_to(absolute, values.shape)

    linear = [item for item in normalized if item["cycle"] is None]
    if len(linear) > 1:
        raise ValueError("time_compose() accepts at most one linear anchor")

    if linear:
        root_index = normalized.index(linear[0])
        root_cycle = None
    else:
        supplied = [item["chronon"] for item in normalized]
        roots = [
            index
            for index, item in enumerate(normalized)
            if not any(_same_unit(item["cycle"], unit) for unit in supplied)
        ]
        if len(roots) != 1:
            raise ValueError(
                "time_compose() needs a single connected chain of cyclical "
                "components, or one linear anchor"
            )
        root_index = roots[0]
        root_cycle = normalized[root_index]["cycle"]

    chain = [root_index]
    frontier = normalized[root_index]["chronon"]
    remaining = set(range(len(normalized))) - {root_index}
    while remaining:
        matches = [
            index
            for index in remaining
            if _same_unit(normalized[index]["cycle"], frontier)
        ]
        if not matches:
            raise ValueError(
                "time_compose() components do not form one connected chain"
            )
        if len(matches) > 1:
            raise ValueError(
                "time_compose() found multiple components for the same cycle"
            )
        index = matches[0]
        chain.append(index)
        remaining.remove(index)
        frontier = normalized[index]["chronon"]

    if root_cycle is not None:
        previous = normalized[chain[0]]["chronon"]
        for index in chain[1:]:
            chronon = normalized[index]["chronon"]
            if not _link_cardinality_is_fixed(chronon, previous):
                raise ValueError(
                    f"Can't collapse {chronon.name}-of-{previous.name} "
                    "without a lin() component: the number of "
                    f"{chronon.name} granules in a {previous.name} varies, "
                    "so the position isn't a fixed offset in the larger cycle. "
                    "Locate it with a lin() component or an existing linear "
                    "vector."
                )
            previous = chronon

    anchor = normalized[chain[0]]
    running_count = np.asarray(anchor["value"], dtype=float).copy()
    running_chronon = anchor["chronon"]
    keep = np.isfinite(running_count)

    for index in chain[1:]:
        link = normalized[index]
        chronon = link["chronon"]
        base = calendar.convert(
            running_count[keep], running_chronon, chronon, discrete=True
        )
        end = calendar.convert(
            running_count[keep] + 1.0, running_chronon, chronon, discrete=True
        )
        cardinality = np.asarray(end, dtype=float) - np.asarray(base, dtype=float)
        offset_values = np.asarray(link["value"], dtype=float)[keep]
        finite = np.isfinite(offset_values)
        bad = finite & ((offset_values < 0) | (offset_values >= cardinality))
        if np.any(bad):
            raise ValueError(
                f"Invalid position for {chronon.name} granules within "
                f"{running_chronon.name}"
            )

        new_count = running_count.copy()
        new_count[keep] = np.asarray(base) + offset_values
        next_keep = keep.copy()
        next_keep[keep] = finite
        running_count = new_count
        running_chronon = chronon
        keep = next_keep

    if discrete:
        rounded = np.where(
            np.isfinite(running_count), np.rint(running_count), running_count
        )
        values: np.ndarray = rounded
        if not np.any(np.isinf(values)):
            values = _coerce_composed_integer(values)
    else:
        values = running_count

    if root_cycle is not None:
        if offset is not None:
            raise ValueError(
                "offset can only be used when composing time zone aware time."
            )
        # Underspecified cyclical results have no enclosing absolute time, so
        # the time zone is dropped just like R's mt_cyclical_free constructor.
        chronon = _drop_unit_timezone(running_chronon)
        cycle = _drop_unit_timezone(root_cycle)
        return CyclicalFree(
            values,
            chronon,
            cycle,
            discrete=discrete,
            calendar=calendar,
        )

    timezone = None if running_chronon.timezone in (None, "") else running_chronon.timezone
    values = _compose_resolve_local(
        values,
        running_chronon,
        root=anchor,
        calendar=calendar,
        discrete=discrete,
        on_ambiguous=on_ambiguous,
        ambiguous_chosen=ambiguous_chosen,
        offset=offset,
        on_invalid=on_invalid,
    )
    return LinearTime(
        values,
        running_chronon,
        discrete=discrete,
        calendar=calendar,
        timezone=timezone,
    )


def _coerce_composed_integer(values: np.ndarray) -> np.ndarray:
    if not np.any(np.isinf(values)) and np.all(
        np.isnan(values) | (values == np.floor(values))
    ):
        if np.all(np.isfinite(values)):
            return values.astype(np.int64)
    return values.astype(float)


def _drop_unit_timezone(unit: Unit) -> Unit:
    return Unit(unit.name, unit.n, unit.calendar, None)


def _compose_resolve_local(
    local_values: Any,
    chronon: Unit,
    *,
    root: dict[str, Any],
    calendar: Calendar,
    discrete: bool,
    on_ambiguous: str,
    ambiguous_chosen: bool,
    offset: Any,
    on_invalid: str = "clamp",
) -> np.ndarray:
    local = np.asarray(local_values, dtype=np.float64)
    tz = chronon.timezone
    if not has_offset(tz):
        if offset is not None:
            raise ValueError(
                "offset can only be used when composing time zone aware time."
            )
        return local
    n = local.shape[0]
    ch = local_candidates(chronon, local, calendar, tz)
    both_nan = np.isnan(ch["first"]) & np.isnan(ch["second"])
    i = np.where(
        both_nan,
        np.nan,
        np.fmin(ch["first"], ch["second"]),
    )
    unresolved = np.asarray(ch["ambiguous"], dtype=bool).copy()

    absolute = root.get("absolute")
    if absolute is not None and np.any(unresolved):
        k = np.flatnonzero(unresolved)
        root_chronon = root["chronon"]
        abs_values = np.asarray(absolute, dtype=float)
        a = floor_ulp(abs_values[k])
        first_converted = np.asarray(
            convert_values(
                ch["first"][k],
                chronon,
                root_chronon,
                calendar,
                discrete=True,
            ),
            dtype=float,
        )
        second_converted = np.asarray(
            convert_values(
                ch["second"][k],
                chronon,
                root_chronon,
                calendar,
                discrete=True,
            ),
            dtype=float,
        )
        first_ok = (first_converted == a) & np.isfinite(first_converted)
        second_ok = (second_converted == a) & np.isfinite(second_converted)
        pick = np.logical_xor(first_ok, second_ok)
        choose_second = k[pick & second_ok]
        i[choose_second] = ch["second"][choose_second]
        unresolved[k[pick]] = False

    literal = np.zeros(n, dtype=bool)
    literal_values = None
    if offset is not None:
        off = _compose_offset(offset, n, chronon, ch, calendar)
        given = ~np.isnan(off)
        is_first = (
            given
            & (off == ch["before"])
            & np.isfinite(ch["first"])
        )
        is_second = (
            given
            & ~is_first
            & (off == ch["after"])
            & np.isfinite(ch["second"])
        )
        literal = (
            given
            & np.asarray(ch["gap"], dtype=bool)
            & ((off == ch["before"]) | (off == ch["after"]))
        )
        mismatch = given & ~(is_first | is_second | literal)
        if np.any(mismatch):
            k = np.flatnonzero(mismatch)
            given_text = _offset_display(offset, n, k)
            raise ValueError(
                "`offset` doesn't match the UTC offset of "
                f"{len(k)} composed time"
                f"{'s' if len(k) != 1 else ''} in time zone \"{tz}\"."
                f" At position(s): "
                + ", ".join(
                    f"{int(pos) + 1} ({text})"
                    for pos, text in zip(k, given_text)
                )
            )
        i[is_second] = ch["second"][is_second]
        unresolved[given] = False
        if np.any(literal):
            local_lit = local[literal]
            second_unit = Unit("second", 1, calendar, None)
            seconds_local = np.asarray(
                convert_graph(
                    local_lit,
                    chronon,
                    second_unit,
                    calendar,
                    discrete=False,
                ),
                dtype=float,
            )
            seconds = seconds_local - off[literal]
            lit_vals = np.asarray(
                from_utc(chronon, seconds, calendar, discrete=discrete),
                dtype=float,
            )
            literal_values = np.full(n, np.nan, dtype=float)
            literal_values[literal] = lit_vals

    if np.any(unresolved):
        if on_ambiguous == "latest":
            i[unresolved] = np.fmax(ch["first"], ch["second"])[unresolved]
        elif on_ambiguous in {"reject", "error"}:
            i[unresolved] = np.nan
        _signal_ambiguous(
            unresolved, on_ambiguous, ambiguous_chosen, tz
        )

    value, invalid = _tz_local_values(
        chronon,
        local,
        i,
        ch,
        calendar,
        tz,
        discrete=discrete,
        on_invalid=on_invalid,
        literal_mask=literal,
        literal_values=literal_values,
    )
    _signal_invalid(invalid, on_invalid)
    return np.asarray(value, dtype=float)


def _offset_display(offset: Any, n: int, indices: np.ndarray) -> list[str]:
    if isinstance(offset, str) or (
        isinstance(offset, (list, tuple, np.ndarray))
        and not isinstance(offset, Duration)
        and len(offset) > 0
        and isinstance(offset[0], str)
    ):
        values = [offset] * n if isinstance(offset, str) else list(offset)
        values = [values[i % len(values)] for i in range(n)]
        return [str(values[int(i)]) for i in indices]
    return [str(i + 1) for i in indices]


def _signal_ambiguous(
    ambiguous: np.ndarray,
    on_ambiguous: str,
    chosen: bool,
    tz: str,
) -> None:
    count = int(np.sum(ambiguous))
    if count == 0:
        return
    positions = np.flatnonzero(ambiguous) + 1
    where = (
        "It occurs twice" if count == 1 else "They occur twice"
    ) + (
        " in local time repeated by a time zone change (e.g. when daylight "
        "saving ends), at position(s) "
        + ", ".join(str(int(p)) for p in positions[:5])
        + (", ..." if len(positions) > 5 else "")
        + "."
    )
    hint = (
        "Supply the UTC offset or time zone abbreviation of each time with "
        "offset, include a timezone-aware lin() component finer than the "
        "repeated time, or compose in UTC."
    )
    if on_ambiguous == "error":
        raise ValueError(
            f"{count} composed time"
            f"{'s' if count != 1 else ''} "
            f"{'is' if count == 1 else 'are'} ambiguous in time zone "
            f"\"{tz}\". {where} {hint}"
        )
    if on_ambiguous == "reject":
        warnings.warn(
            f"{count} composed time"
            f"{'s' if count != 1 else ''} "
            f"{'is' if count == 1 else 'are'} ambiguous in time zone "
            f"\"{tz}\" and {'was' if count == 1 else 'were'} replaced with `NA`. "
            f"{where} {hint}",
            UserWarning,
            stacklevel=3,
        )
        return
    if not chosen:
        warnings.warn(
            f"{count} composed time"
            f"{'s' if count != 1 else ''} "
            f"{'is' if count == 1 else 'are'} ambiguous in time zone "
            f"\"{tz}\" and {'was' if count == 1 else 'were'} resolved to "
            f"{'its' if count == 1 else 'their'} earliest occurrence. "
            f"{where} {hint}",
            UserWarning,
            stacklevel=3,
        )


_FIXED_DURATION_SECONDS = {
    "week": 7 * 86_400.0,
    "day": 86_400.0,
    "hour": 3_600.0,
    "minute": 60.0,
    "second": 1.0,
    "millisecond": 1e-3,
    "microsecond": 1e-6,
    "nanosecond": 1e-9,
}


def _fixed_duration_seconds(unit: Unit) -> float | None:
    factor = _FIXED_DURATION_SECONDS.get(unit.name)
    if factor is None:
        return None
    return factor * float(unit.n)


def _offset_seconds_values(offset: Any, n: int) -> np.ndarray:
    if isinstance(offset, Duration):
        parts = [offset]
    elif isinstance(offset, Mixtime) and all(
        isinstance(part, Duration) for part in offset.parts
    ):
        parts = list(offset.parts)
    else:
        raise ValueError(
            "`offset` must be a duration or time zone abbreviations. "
            "For example offset=hours(11), offset=tz_offset(x) or "
            "offset='AEDT'."
        )
    for part in parts:
        if _fixed_duration_seconds(part.chronon) is None:
            raise ValueError(
                "`offset` must be a duration of fixed length, such as hours "
                "or minutes."
            )
    chunks = [
        np.asarray(part.values, dtype=float)
        * float(_fixed_duration_seconds(part.chronon))
        for part in parts
    ]
    values = np.concatenate(chunks) if chunks else np.asarray([], dtype=float)
    if values.size == 1:
        return np.full(n, float(values[0]), dtype=float)
    if values.size != n:
        raise ValueError("offset must have length 1 or match the composed times")
    return values


def _compose_offset(
    offset: Any,
    n: int,
    chronon: Unit,
    ch: dict[str, np.ndarray],
    calendar: Calendar,
) -> np.ndarray:
    is_character = isinstance(offset, str) or (
        isinstance(offset, (list, tuple, np.ndarray))
        and len(offset) > 0
        and isinstance(offset[0], str)
    )
    if is_character:
        if isinstance(offset, str):
            abbr = np.full(n, offset, dtype=object)
        else:
            values = list(offset)
            if len(values) != 1 and len(values) != n:
                raise ValueError(
                    "offset must have length 1 or match the composed times"
                )
            abbr = np.asarray(
                [values[i % len(values)] for i in range(n)], dtype=object
            )
        off = np.full(n, np.nan, dtype=float)
        tz = chronon.timezone
        for index in range(n):
            if _is_missing_offset(abbr[index]) or not np.isfinite(ch["local"][index]):
                continue
            a = str(abbr[index])
            before_abbr = abbreviation_at(float(ch["local"][index] - 172800.0), tz)
            after_abbr = abbreviation_at(float(ch["local"][index] + 172800.0), tz)
            same = (
                before_abbr == after_abbr
                and ch["before"][index] != ch["after"][index]
                and a == before_abbr
                and bool(ch["ambiguous"][index] or ch["gap"][index])
            )
            if same:
                raise ValueError(
                    f"Time zone abbreviation \"{a}\" is used on both sides of "
                    f"a UTC offset change in \"{tz}\", so it can't tell "
                    f"repeated local times apart at position {index + 1}. "
                    "Supply offset as a duration instead."
                )
            if a == before_abbr:
                off[index] = ch["before"][index]
            elif a == after_abbr:
                off[index] = ch["after"][index]
            else:
                off[index] = np.inf
        return off
    if isinstance(offset, (Duration, Mixtime)):
        return _offset_seconds_values(offset, n)
    raise ValueError(
        "`offset` must be a duration or time zone abbreviations. "
        "For example offset=hours(11), offset=tz_offset(x) or offset='AEDT'."
    )


def _is_missing_offset(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(np.isnan(value))
    except (TypeError, ValueError):
        return False


def _component_one(x: TimeVector, spec: ComponentSpec) -> TimeVector:
    if isinstance(x, Duration):
        raise TypeError("durations have no calendar components")
    unit = inherit_props(_as_granule(spec.granule, x.calendar), x.chronon)
    cycle = (
        inherit_props(_as_granule(spec.cycle, x.calendar), x.chronon)
        if spec.kind == "cyclical" and spec.cycle is not None
        else None
    )
    if spec.kind not in {"linear", "cyclical"}:
        raise ValueError(f"Unknown component kind: {spec.kind!r}")
    if spec.kind == "cyclical" and cycle is None:
        raise ValueError("cyc() needs a cycle")

    values = np.asarray(x.values, dtype=float)
    special = ~np.isfinite(values)
    keep = ~special
    determinable = (not x.discrete) or _nests_in(x.chronon, unit)
    nonlocal_target = has_offset(unit.timezone)

    out = np.full(len(x), np.nan, dtype=float)
    if spec.kind == "linear":
        out[special] = values[special]
    output_discrete = True if nonlocal_target and determinable else x.discrete
    if determinable and np.any(keep):
        if nonlocal_target:
            converted = np.asarray(
                convert_values(
                    values[keep],
                    x.chronon,
                    unit,
                    x.calendar,
                    discrete=True,
                ),
                dtype=float,
            )
            output_discrete = True
        else:
            local = np.asarray(
                to_local(x.chronon, round_ulp(values), x.calendar),
                dtype=float,
            )
            local = floor_ulp(local) if x.discrete else round_ulp(local)
            if _same_unit(x.chronon, unit):
                converted = local[keep]
            else:
                converted = np.asarray(
                    convert_graph(
                        local[keep],
                        x.chronon,
                        unit,
                        x.calendar,
                        discrete=True,
                    ),
                    dtype=float,
                )
            output_discrete = x.discrete
        out[keep] = converted

    out_tz = None if unit.timezone in (None, "") else unit.timezone
    if spec.kind == "linear":
        return LinearTime(
            out,
            unit,
            discrete=output_discrete,
            calendar=x.calendar,
            timezone=out_tz,
        )
    assert cycle is not None
    return CyclicalTime(
        out,
        unit,
        cycle,
        discrete=output_discrete,
        calendar=x.calendar,
        timezone=out_tz,
    )


def _compose_one(component: Any, calendar) -> dict[str, Any]:
    if isinstance(component, ComponentValue):
        spec = component.spec
        value = component.value
        if isinstance(value, TimeVector):
            value = value.as_numeric()
        chronon = _as_granule(spec.granule, calendar)
        if spec.kind == "linear":
            return {
                "chronon": chronon,
                "cycle": None,
                "value": np.asarray(value, dtype=float) - _chronon_epoch(chronon),
                "absolute": None,
            }
        if spec.kind == "cyclical":
            if spec.cycle is None:
                raise ValueError("cyc() needs a cycle")
            cycle = _as_granule(spec.cycle, calendar)
            return {
                "chronon": chronon,
                "cycle": cycle,
                "value": np.asarray(value, dtype=float) - 1.0,
                "absolute": None,
            }
        raise ValueError(f"Unknown component kind: {spec.kind!r}")

    if isinstance(component, ComponentSpec):
        raise TypeError("time_compose() components need values; use lin(..., value)")

    if isinstance(component, tuple) and len(component) == 2:
        spec, value = component
        if not isinstance(spec, ComponentSpec):
            raise TypeError("expected a (lin()/cyc() spec, value) pair")
        return _compose_one(ComponentValue(spec, value), calendar)

    if isinstance(component, Mixtime):
        if len(component.parts) != 1:
            raise ValueError(
                "each time_compose() component must have one consistent chronon"
            )
        component = component.parts[0]

    if isinstance(component, Duration):
        raise TypeError("durations are not time_compose() components")

    if isinstance(component, CyclicalFree):
        assert component.cycle is not None
        return {
            "chronon": component.chronon,
            "cycle": component.cycle,
            "value": np.asarray(component.values, dtype=float).copy(),
            "absolute": None,
        }

    if isinstance(component, (LinearTime, CyclicalTime)):
        values = np.asarray(component.values, dtype=float)
        chronon = component.chronon
        local = np.asarray(
            to_local(chronon, values, component.calendar), dtype=float
        )
        if isinstance(component, LinearTime):
            absolute = None if is_local_unit(chronon) else values.copy()
            return {
                "chronon": chronon,
                "cycle": None,
                "value": local,
                "absolute": absolute,
            }
        assert component.cycle is not None
        offsets = np.full(len(values), np.nan, dtype=float)
        keep = np.isfinite(values)
        offsets[keep] = [
            _cycle_offset(
                value,
                component.chronon,
                component.cycle,
                component.calendar,
                component.chronon.timezone,
            )
            for value in values[keep]
        ]
        return {
            "chronon": component.chronon,
            "cycle": component.cycle,
            "value": offsets,
            "absolute": None,
        }

    raise TypeError(
        "time_compose() components must be lin()/cyc() values, (spec, value) "
        "pairs, or linear/cyclical time vectors"
    )


def _same_unit(left: Unit | None, right: Unit | None) -> bool:
    if left is None or right is None:
        return left is right
    left_tz = None if left.timezone in (None, "") else left.timezone
    right_tz = None if right.timezone in (None, "") else right.timezone
    return (
        left.name == right.name
        and float(left.n) == float(right.n)
        and left_tz == right_tz
    )


_FIXED_CARDINALITY_EDGES = (
    ("quarter", "year"),
    ("month", "year"),
    ("month", "quarter"),
    ("hour", "day"),
    ("minute", "hour"),
    ("second", "minute"),
    ("millisecond", "second"),
    ("microsecond", "millisecond"),
    ("nanosecond", "microsecond"),
    ("day", "week"),
)


def _link_cardinality_is_fixed(chronon: Unit, cycle: Unit) -> bool:
    """Return whether the granule cardinality between two units is fixed.

    Mirrors R's fixed-cardinality edges: same-unit conversions and the
    context-independent chains month/quarter/year, sub-day to day, and
    day-to-week. Calendar-variable pairs such as day-of-month or
    week-of-year are not fixed.
    """
    if chronon.name == cycle.name:
        return True
    adjacency: dict[str, set[str]] = {}
    for fine, coarse in _FIXED_CARDINALITY_EDGES:
        adjacency.setdefault(fine, set()).add(coarse)
        adjacency.setdefault(coarse, set()).add(fine)
    seen = {chronon.name}
    stack = [chronon.name]
    while stack:
        name = stack.pop()
        if name == cycle.name:
            return True
        for neighbour in adjacency.get(name, ()):
            if neighbour not in seen:
                seen.add(neighbour)
                stack.append(neighbour)
    return False


def _chronon_epoch(unit: Unit) -> float:
    # R's Gregorian year chronon displays real-world years; every other
    # chronon's linear count starts at zero.
    return 1970.0 if unit.name == "year" else 0.0
