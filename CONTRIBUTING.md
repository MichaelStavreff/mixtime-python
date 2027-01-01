# Contributing

## Upstream sync

The port is pinned to CRAN `mixtime` **0.5.2** (`upstream/mixtime`). The
procedure below was first exercised on 2026-10-23 from a **clean shell**
(`env -i`, no profile) against GitHub `main` (`mixtime 0.4.0.9000`), starting
from the 0.4.0 baseline. It was used again on 2026-12-31 to update from CRAN
0.4.0 to CRAN 0.5.2 using the extracted CRAN source and the isolated library
`/tmp/opencode/Rlib-mixtime052` (with `mixtime` dependencies S7 >= 1.0.0,
vecvec >= 1.5.0, and tzdb). The current pin is 0.5.2; see `DECISION.md` for the
Phase A behavior and fixture changes.

1. **Snapshot the current fixtures.** Keep a copy for reconciliation:
   ```sh
   mkdir -p /tmp/opencode/fixtures_before
   cp fixtures/{fixtures.json,crosscheck.json,time_model.json} /tmp/opencode/fixtures_before/
   ```
2. **Install the new R source into an isolated library.** Do not touch the
   system R library:
   ```sh
   mkdir -p /tmp/opencode/Rlib-mixtime052
   R_LIBS=/tmp/opencode/Rlib-mixtime052 R CMD INSTALL \
     --library=/tmp/opencode/Rlib-mixtime052 /path/to/new/mixtime
   ```
   `mixtime` 0.5.2 needs `S7 (>= 1.0.0)` and `vecvec (>= 1.5.0)` in that
   library as well; `tzdb` is compiled through cpp11.
3. **Replace the pinned upstream source.** `upstream/mixtime` is read-only, so
   unlock it first:
   ```sh
   chmod -R u+w upstream/mixtime
   rm -rf upstream/mixtime
   cp -r /path/to/new/mixtime upstream/mixtime
   chmod -R a-w upstream/mixtime
   ```
4. **Regenerate the fixtures from the R original:**
   ```sh
   R_LIBS=/tmp/opencode/Rlib-mixtime052 just fixtures
   ```
5. **Rerun both suites.** This rebuilds the Rust extension before pytest:
   ```sh
   just test
   ```
6. **Reconcile the diffs.** Compare `cases` and `inputs`, not just the
   `package_version` metadata. The timed script does this automatically:
   ```sh
   python3 - <<'PY'
   import json
   from pathlib import Path
   before = Path("/tmp/opencode/fixtures_before")
   after = Path("fixtures")
   for name in ("fixtures.json", "crosscheck.json", "time_model.json"):
       b = json.loads((before / name).read_text())
       a = json.loads((after / name).read_text())
       if name == "time_model.json":
           keys = sorted((set(b) | set(a)) - {"package_version"})
           diffs = [key for key in keys if a.get(key) != b.get(key)]
           status = "identical" if not diffs else f"changed: {', '.join(diffs)}"
           print(name, status, b["package_version"], "->", a["package_version"])
       else:
           same = b.get("cases") == a.get("cases") and b.get("inputs") == a.get("inputs")
           print(name, same, b.get("package_version"), "->", a.get("package_version"))
   PY
   If numeric cases differ, fix the port or document an intentional divergence;
   never loosen a tolerance to hide a diff. If only `package_version` changed,
   the port is numerically compatible.
7. **Record the outcome.** Update version pins and this file, or revert to the
   pinned CRAN release if the bump was a rehearsal. Do not leave `upstream/`
   and the fixtures on different versions.

The whole loop is scripted in
[`benchmarks/sync_timing.sh`](benchmarks/sync_timing.sh).
The clean-shell invocation used for the timing was:

```sh
env -i HOME="$HOME" PATH="/path/to/just:/usr/bin:/bin" \
  R_LIBS=/path/to/Rlib BEFORE_FIXTURES=/tmp/mixtime-fixtures-before \
  bash --noprofile --norc -c \
  'cd /path/to/pytime && ./benchmarks/sync_timing.sh /path/to/mixtime-main'
```

Measured wall-clock on the 2026-10-23 kernel-only 0.4.0.9000 rehearsal
(14 Rust tests, 19 Python tests; the current suite includes the time-model
fixtures): **24.41 s** total (install + replace 9.57 s, regenerate fixtures
1.15 s, Rust + Python suites 13.61 s, reconciliation 0.08 s). Both kernel
fixture files had identical `cases` and `inputs`; only `package_version` changed
(`0.4.0` → `0.4.0.9000`). That rehearsal was reverted to the 0.4.0 baseline.
The current pin is CRAN `0.5.2`, updated on 2026-12-31; its regenerated
time-model fixtures contain the intentional 0.5.2 behavior changes recorded in
`DECISION.md`, and both suites pass (14 Rust, 360 Python).

### Environment-specific dependencies

| Dependency | Value / requirement | Why it matters |
|---|---|---|
| `R_LIBS` | `/tmp/opencode/Rlib-mixtime052` (or `/path/to/Rlib`) | mixtime and its R dependencies are not in the system library |
| `just` | on `PATH` | task entrypoint |
| `HOME` | your home directory | cargo/uv caches and R's user library (cpp11 headers) |
| R | 4.6.1, plus `jsonlite` | fixture generation |
| Rust | 1.98.1 (`cargo`, `rustc`) | rebuilds the PyO3 extension |
| Python / uv | 3.14.7 / 0.13.4 | pytest environment |
| C++ compiler | `g++` (C++20) | mixtime's compiled timezone code |
| Network | first run only | downloading the new R source and crates |
| `BEFORE_FIXTURES` | `/tmp/mixtime-fixtures-before` | reconciliation snapshot |

A fresh machine needs R + `jsonlite`, the mixtime dependency chain, a Rust
toolchain, uv, just, and a C++20 compiler. CI can skip R unless it regenerates
fixtures.

## Tests without `just`

`just` is optional. The underlying commands are:

```sh
# Rust unit and property tests
cd rust && cargo test

# Python tests (rebuild the extension first)
cd python && uv sync --reinstall-package mixtime && uv run pytest
```

## Publishing a release

The package is published as a single `mixtime` distribution; the Rust extension
is bundled as `mixtime._rs`. Publishing uses PyPI Trusted Publishing:

1. Bump `version` in `python/pyproject.toml` and run `uv lock` in `python/`.
2. Commit and push to `main`.
3. Tag the release and push the tag:
   ```sh
   git tag -a vX.Y.Z -m "mixtime X.Y.Z"
   git push origin vX.Y.Z
   ```
   The `Publish` workflow builds `cp39-abi3` wheels for manylinux x86_64,
   macOS arm64, macOS x86_64, and Windows x64, plus an sdist, then publishes
   them. One wheel per platform covers Python 3.9 and newer; free-threaded
   builds install from the sdist.
4. To publish an existing tag without moving it, run the `Publish` workflow
   manually with the tag as `ref`.

PyPI trusts `.github/workflows/publish.yml` and the `pypi` environment. Keep the
pending publisher for `mixtime` only; `mixtime-rs` is no longer a separate
project.

## Credit and license

The original R package is **mixtime** by
[Mitchell O'Hara-Wild](https://github.com/mitchelloharawild) and contributors:
<https://github.com/mitchelloharawild/mixtime>. The upstream package is MIT
licensed. This port is independent and is not affiliated with the upstream
project.
