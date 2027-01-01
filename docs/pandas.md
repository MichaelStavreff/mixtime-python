# pandas columns

pandas is optional. Install `mixtime[pandas]` and use `to_pandas_series()` when
a column should carry mixtime's `"mixtime"` extension dtype:

```python
import pandas as pd
import mixtime as mt

when = mt.mixtime(
    mt.yearmonth(["2024-01", "2024-02"]),
    mt.date(["2024-03-01", None]),
)
series = when.to_pandas_series(name="when")
frame = pd.DataFrame({"when": series, "value": [1, 2, 3, 4]})

print(series.dtype)       # mixtime
print(series.iloc[0])     # 2024 Jan (a TimeScalar)
print(series.iloc[0].chronon.name)  # month
print(frame["when"].isna().tolist())  # [False, False, False, True]
```

`pd.Series(mt.MixtimeArray(x))` is equivalent. The extension array supports
`isna`, `take`, `fillna`, `where`, `concat`, slicing, `shift()`/`diff()`,
`cummin()`/`cummax()`, `astype(object)`, `astype(str)`/`astype("string")`,
`astype("category")`, duration shifts (`series + months(1)`), mixed
time-point differences (`series - series`, `scalar - series`), and
`to_numpy()` (object array of `TimeScalar`). String conversion uses
`TimeScalar.format()`; pandas string dtypes keep missing values as `NA`, while
NumPy unicode arrays use the literal `"NA"` because they cannot represent
missing values. `to_csv()` and `to_json()` use the same formatted strings, with
missing values as an empty field or `null`. Columns sort chronologically even when granularities are
mixed, and comparisons, `between()`, `min()`/`max()`,
`idxmin()`/`idxmax()`, `groupby()`, `merge()`, `drop_duplicates()`, `unique()`,
and `value_counts()` follow the same interval rules as the core vectors;
`value_counts()` also honours `dropna` even though `pd.isna` cannot inspect a
bare `TimeScalar`.
`MixtimeArray.nlargest()`/`nsmallest()` are available directly; `TimeVector`
and `Mixtime` also expose them for chronological top/bottom selection. pandas'
`Series.nlargest()`/`nsmallest()` reject non-numeric extension dtypes before
dispatching, so use `series.sort_values(ascending=False).head(n)` instead.
`diff()` follows mixed subtraction: discrete values with different chronons
raise rather than guessing an anchor. `Series.interpolate()` and
`Series.quantile()` are intentionally unsupported: neither has a well-defined R
equivalent for mixed chronons, so pandas raises `NotImplementedError`.
`to_pandas()` remains available for a
`PeriodIndex`/`DatetimeIndex`; it is a separate API and is not changed by the
extension dtype.

Arrow and Parquet export require `pyarrow` (install `mixtime[pandas,arrow]` or
`pyarrow` separately). `MixtimeArray.__arrow_array__()` writes a struct with
the value plus chronon, kind, discreteness, cycle, calendar, and timezone
metadata, and `MixtimeDtype.__from_arrow__()` rebuilds the extension array.
`DataFrame.to_parquet()` and `pd.read_parquet()` therefore round-trip mixtime
columns without reducing them to formatted strings.
