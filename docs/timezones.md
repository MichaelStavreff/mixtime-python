# Timezones

`datetime` values are stored as UTC seconds since the epoch. Pass `tz=` to
interpret naive input and to format in a named zone:

```python
import datetime as dt
from zoneinfo import ZoneInfo

import mixtime as mt

x = mt.datetime("2024-01-15 12:34:56", tz="UTC")
y = mt.datetime("2024-01-15 12:34:56+11:00", tz="Australia/Sydney")
print(y.format())

ny = mt.datetime("2024-07-15 12:00:00", tz="America/New_York")
print(mt.tz_name(ny))          # ['America/New_York']
print(mt.tz_abbreviation(ny))  # ['EDT']
print(mt.tz_offset(ny).format())  # ['-14400.0 seconds']

changes = mt.tz_transitions(
    dt.datetime(2024, 1, 1, tzinfo=ZoneInfo("America/New_York")),
    dt.datetime(2024, 12, 31, tzinfo=ZoneInfo("America/New_York")),
)
print(changes["time"].format())
# ['2024-03-10 07:00:00 0.0%', '2024-11-03 06:00:00 0.0%']
```

`tz_name()` returns `None` for naive time; `tz_abbreviation()` returns an empty
string there, matching R. `tz_offset()` returns a `Duration` in each element's
own chronon: seconds for `datetime`, days for `date`, months for `yearmonth`,
and so on. Zoned chronon conversions and arithmetic follow R's local/UTC
context rules: conversions between zoned chronons go through absolute UTC
time, timezone-aware strings resolve local wall-clock times (skipped local
times warn and become `NA`, ambiguous local times choose the earliest
occurrence), and default formatting appends the zone abbreviation for all
non-UTC named chronons, matching R. Pass `tz=""` to request an explicitly naive
target/context, analogous to R's `tz = NA`.
