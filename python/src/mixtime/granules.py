"""Common chronon selection for Gregorian time vectors.

R mixtime's ``chronon_glb()`` and ``chronon_lub()`` walk its chronon graph.
This port uses the same partial order explicitly: calendar units
(year > quarter > month) and civil units (week > day > hour > ...) share the
day-and-finer chain, while week and calendar units are otherwise incomparable.
"""

from __future__ import annotations

import warnings
from math import gcd
from typing import Any

from .time import Mixtime, TimeVector
from .units import Unit, _nests_in, cal_gregorian

_BASE_ORDER = (
    "year",
    "quarter",
    "month",
    "week",
    "day",
    "hour",
    "minute",
    "second",
    "millisecond",
    "microsecond",
    "nanosecond",
)


def chronon_glb(*objects: Any, ptype: Unit | str | None = None) -> Unit:
    """Return the greatest lower bound of the supplied chronons.

    This is the closest common chronon that is no coarser than every input,
    for example ``day`` for a month and a week. ``ptype`` is returned as-is
    when supplied, matching R's current unchecked behaviour.
    """
    units = _collect_units(objects)
    if ptype is not None:
        return _normalize_unit(ptype)
    if not units:
        raise ValueError("chronon_glb() needs at least one chronon")
    return _bound(units, finest=False)


def chronon_lub(*objects: Any, ptype: Unit | str | None = None) -> Unit:
    """Return the least upper bound of the supplied chronons.

    This is the closest common chronon that is no finer than every input.
    Week and calendar units have no common coarser chronon, so that combination
    raises ``ValueError``.
    """
    units = _collect_units(objects)
    if ptype is not None:
        return _normalize_unit(ptype)
    if not units:
        raise ValueError("chronon_lub() needs at least one chronon")
    return _bound(units, finest=True)


def chronon_common(*objects: Any, ptype: Unit | str | None = None) -> Unit:
    """Deprecated alias for :func:`chronon_glb`.

    R mixtime 0.5.x warns on every use because ``chronon_glb()`` names the
    bound explicitly. Python mirrors that with a ``DeprecationWarning``.
    """
    warnings.warn(
        "chronon_common() is deprecated; use chronon_glb() instead",
        DeprecationWarning,
        stacklevel=2,
    )
    return chronon_glb(*objects, ptype=ptype)


_FIXED_ADJACENCY = {
    "year": {"quarter", "month"},
    "quarter": {"year", "month"},
    "month": {"year", "quarter"},
    "day": {"hour", "week"},
    "week": {"day"},
    "hour": {"day", "minute"},
    "minute": {"hour", "second"},
    "second": {"minute", "millisecond"},
    "millisecond": {"second", "microsecond"},
    "microsecond": {"millisecond", "nanosecond"},
    "nanosecond": {"microsecond"},
}


def chronon_cardinality_is_fixed(left: Unit | str, right: Unit | str) -> bool:
    """Return whether two chronons have a constant, context-free ratio.

    Mirrors R 0.5.2's ``chronon_cardinality_is_fixed()``: same unit classes
    and units connected only by fixed-cardinality relationships (months and
    years, sub-day to day, day/week) are fixed; pairs such as days/month or
    weeks/year vary with the calendar position.
    """
    left_unit = _normalize_unit(left)
    right_unit = _normalize_unit(right)
    if left_unit.name == right_unit.name:
        return True
    seen = {left_unit.name}
    stack = [left_unit.name]
    while stack:
        current = stack.pop()
        if current == right_unit.name:
            return True
        for neighbour in _FIXED_ADJACENCY.get(current, ()):
            if neighbour not in seen:
                seen.add(neighbour)
                stack.append(neighbour)
    return False


def _collect_units(objects: tuple[Any, ...]) -> list[Unit]:
    units: list[Unit] = []

    def add(value: Any) -> None:
        """Collect one object's chronons, recursing into sequences and parts."""
        if isinstance(value, (list, tuple)):
            for item in value:
                add(item)
        elif isinstance(value, Mixtime):
            for part in value.parts:
                add(part)
        elif isinstance(value, Unit):
            units.append(value)
        elif isinstance(value, str):
            units.append(cal_gregorian.unit(value))
        elif isinstance(value, TimeVector):
            units.append(value.chronon)
        else:
            raise TypeError(
                "chronon bounds expect time vectors, units, unit names, or "
                "Mixtime objects"
            )

    for obj in objects:
        add(obj)
    return units


def _normalize_unit(value: Unit | str) -> Unit:
    if isinstance(value, Unit):
        return value
    if isinstance(value, str):
        return cal_gregorian.unit(value)
    raise TypeError("ptype must be a Unit or unit name")


def _bound(units: list[Unit], *, finest: bool) -> Unit:
    names = [unit.name for unit in units]
    if len(set(names)) == 1:
        return _make_unit(units, names[0], _gcd_n([unit.n for unit in units]))

    candidates = reversed(_BASE_ORDER) if finest else _BASE_ORDER
    for name in candidates:
        candidate = cal_gregorian.unit(name)
        if finest:
            compatible = all(
                _nests_in(cal_gregorian.unit(unit.name), candidate)
                for unit in units
            )
        else:
            compatible = all(
                _nests_in(candidate, cal_gregorian.unit(unit.name))
                for unit in units
            )
        if compatible:
            return _make_unit(units, name, 1)

    if finest:
        raise ValueError(
            "One or more of the provided chronons do not share a common "
            "coarser chronon."
        )
    raise ValueError("No common chronon found")


def _shared_timezone(units: list[Unit]) -> str | None:
    raw = [None if unit.timezone in (None, "") else unit.timezone for unit in units]
    if any(tz is None for tz in raw):
        return None
    unique = set(raw)
    if len(unique) == 1:
        return next(iter(unique))
    # Differing known zones reconcile at UTC, matching R's
    # granule_inherit_shared_props().
    return "UTC"


def _make_unit(units: list[Unit], name: str, n: int) -> Unit:
    timezone = _shared_timezone(units)
    calendar = next((unit.calendar for unit in units if unit.calendar), None)
    if calendar is not None and name in calendar:
        return calendar.unit(name, n, tz=timezone)
    return cal_gregorian.unit(name, n, tz=timezone)


def _gcd_n(values: list[int | float]) -> int:
    integers: list[int] = []
    for value in values:
        numeric = float(value)
        if not numeric.is_integer():
            return 1
        integers.append(int(numeric))
    result = 0
    for value in integers:
        result = gcd(result, value)
    return max(1, result)
